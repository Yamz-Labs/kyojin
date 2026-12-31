"""Grouped K-quant MoE decode (fq_moe_kq_grouped_mixed_q8) micro-bench on synthetic experts: us per MoE layer call vs the weight-bytes floor.

  python tools/fq_moe_decode_bench.py [--K 1536 --I 1536 --E 512 --topk 8] [--fug 4 --fd 0] [--R 1,2,4] [--bw 857]
fmt ids: 0 q4_k, 1 q5_k, 2 q6_k, 3 iq4_xs, 4 q3_k. Random top-k per call (cold weights), CUDA-graph timed. Random weight bits: same work, same bytes.
"""
import argparse, os, sys
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
import torch
from kyojin_core.ext import load_ext

BYTES = {0: 144, 1: 176, 2: 210, 3: 136, 4: 110}


def graph_us(fn, reps=4):
    s = torch.cuda.Stream()
    s.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(s):
        fn()
    torch.cuda.synchronize()
    g = torch.cuda.CUDAGraph()
    with torch.cuda.graph(g):
        fn()
    best = 1e9
    for _ in range(reps):
        torch.cuda.synchronize()
        a, b = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
        a.record()
        g.replay()
        b.record()
        torch.cuda.synchronize()
        best = min(best, a.elapsed_time(b) * 1e3)
    return best


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--K", type=int, default=1536)
    ap.add_argument("--I", type=int, default=1536)
    ap.add_argument("--E", type=int, default=512)
    ap.add_argument("--topk", type=int, default=8)
    ap.add_argument("--fug", type=int, default=0)
    ap.add_argument("--fd", type=int, default=0)
    ap.add_argument("--R", default="1,2,4")
    ap.add_argument("--bw", type=float, default=857.0)
    ap.add_argument("--dump", default="", help="save the last call's output to PREFIX_R<R>.pt (same seed: compare variants)")
    ap.add_argument("--calls", type=int, default=16, help="distinct random routings per graph")
    a = ap.parse_args()
    torch.manual_seed(1234)
    ext = load_ext()
    K, I, E = a.K, a.I, a.E
    gs = (K // 256) * BYTES[a.fug]
    ds = (I // 256) * BYTES[a.fd]
    dev = "cuda"
    gate = torch.randint(0, 255, (E, I, gs), dtype=torch.uint8, device=dev)
    up = torch.randint(0, 255, (E, I, gs), dtype=torch.uint8, device=dev)
    down = torch.randint(0, 255, (E, K, ds), dtype=torch.uint8, device=dev)
    # finite fp16 scales (0.01) so outputs are comparable between kernel variants: (offsets of d / dmin per fmt)
    for t, d in ((gate, a.fug), (up, a.fug), (down, a.fd)):
        v = t.view(t.shape[0], t.shape[1], -1, BYTES[d])
        for off in {0: (0, 2), 1: (0, 2), 2: (208,), 3: (0,), 4: (108,)}[d]:
            v[..., off] = 0x47
            v[..., off + 1] = 0x24
    gp = torch.tensor([gate[e].data_ptr() for e in range(E)], dtype=torch.int64, device=dev)
    upp = torch.tensor([up[e].data_ptr() for e in range(E)], dtype=torch.int64, device=dev)
    dp = torch.tensor([down[e].data_ptr() for e in range(E)], dtype=torch.int64, device=dev)
    for R in [int(r) for r in a.R.split(",")]:
        S = R * a.topk
        h = (torch.randn(R, K, device=dev) * 0.3).half()
        sels = []
        for _ in range(a.calls):
            sels.append(torch.stack([torch.randperm(E, device=dev)[:a.topk] for _ in range(R)]).reshape(-1).to(torch.int64))
        wts = torch.full((S,), 1.0 / a.topk, dtype=torch.half, device=dev)
        partial = torch.empty(S, K, dtype=torch.float32, device=dev)
        out = torch.empty(R, K, dtype=torch.float32, device=dev)

        def run():
            for sel in sels:
                ext.fq_moe_kq_grouped_mixed_q8(h, sel, wts, gp, upp, dp, gs, gs, ds, a.fug, a.fd, partial, out)

        us = graph_us(run) / a.calls
        uniq = sum(len(set(s.tolist())) for s in sels) / a.calls
        byts = uniq * (2 * I * gs + K * ds)
        fl = byts / a.bw / 1e3
        if a.dump:
            torch.save(out.clone().cpu(), f"{a.dump}_R{R}.pt")
        print(f"moe fug={a.fug} fd={a.fd} K={K} I={I} R={R} topk={a.topk} uniq={uniq:.1f} {byts/1e6:6.1f} MB {us:7.1f} us floor {fl:6.1f} us {100*fl/us:5.1f}%", flush=True)


if __name__ == "__main__":
    main()
