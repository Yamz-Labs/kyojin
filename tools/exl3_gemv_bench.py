"""EXL3 one-row (decode, M=1) GEMV microbench on SYNTHETIC trellis tensors at real model shapes (no model load).

Per shape: a rotating pool of independent weight copies (defeats L2) is launched back to back inside one CUDA graph; prints us per launch,
GB/s over the bytes the kernel must read (trellis + suh + svh), % of --bw (857 GB/s = measured copy on a 3090), the CUPTI kernel time, and a
hash of the outputs. Modes: --shapes q27|IN:OUT,...  (single linears)  |  --groups (sibling classes: singles vs sliced mgemm vs pair/tri)
  --chain (next-launch prefetch hints, dead end)  |  --save DIR (outputs per shape; tools/exl3_gemv_cmp.py A B compares two builds bitwise)
Usage: python tools/exl3_gemv_bench.py [--bits 4] [--shapes q27] [--pool 8] [--bw 857] [--groups] [--save DIR]"""
from __future__ import annotations

import argparse
import hashlib
import os
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
import torch

from kyojin_core.ext.exl3_linear import LinearEXL3

Q27 = {  # name: (in, out)
    "gdn_qkv": (5120, 10240), "gdn_z": (5120, 6144), "gdn_out": (6144, 5120), "attn_q": (5120, 12288),
    "attn_kv": (5120, 1024), "attn_o": (6144, 5120), "mlp_gate": (5120, 17408), "mlp_down": (17408, 5120),
}


def make(inf, outf, bits, seed, mul1=True):
    g = torch.Generator(device="cuda").manual_seed(seed)
    tr = torch.randint(-32768, 32767, (inf // 16, outf // 16, 16 * bits), dtype=torch.int16, device="cuda", generator=g)
    suh = (torch.randn(inf, device="cuda", generator=g) * 0.5).half()
    svh = (torch.randn(outf, device="cuda", generator=g) * 0.5).half()
    m1 = torch.zeros(1, dtype=torch.int32, device="cuda") if mul1 else None
    return LinearEXL3(None, inf, outf, suh=suh, svh=svh, trellis=tr, mul1=m1)


GROUPS = {  # sibling classes sharing one input row: name: (in, [outs])
    "gdn_qkv+z": (5120, [10240, 6144]), "attn_qkv": (5120, [12288, 1024, 1024]), "mlp_gate+up": (5120, [17408, 17408]),
    "gdn_qkv+z+ab": (5120, [10240, 6144, 128, 128]),
}


def graph_time(fn, reps):
    s = torch.cuda.Stream()
    s.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(s):
        for _ in range(2):
            fn()
    torch.cuda.current_stream().wait_stream(s)
    g = torch.cuda.CUDAGraph()
    with torch.cuda.graph(g):
        for _ in range(reps):
            fn()
    g.replay(); torch.cuda.synchronize()
    e0, e1 = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
    best = 1e9
    for _ in range(5):
        e0.record(); g.replay(); e1.record(); torch.cuda.synchronize()
        best = min(best, e0.elapsed_time(e1) * 1000 / reps)
    return best


def kernel_us(fn):
    """mean CUPTI duration (us) of the kernels one call of fn launches, summed per call (graph gaps excluded)"""
    from torch.profiler import profile, ProfilerActivity
    fn(); torch.cuda.synchronize()
    with profile(activities=[ProfilerActivity.CUDA]) as p:
        for _ in range(4):
            fn()
        torch.cuda.synchronize()
    tot = sum(e.device_time_total for e in p.key_averages() if e.device_type == torch.autograd.DeviceType.CUDA and "Memcpy" not in e.key)
    return tot / 4


def groups_main(a):
    from kyojin_core.backends import linear_merge as LMC
    from kyojin_core.ext import load_ext
    ext = load_ext()
    for name, (inf, outs) in GROUPS.items():
        if a.only and a.only not in name:
            continue
        ls = [[make(inf, o, a.bits, 1000 * j + i) for j, o in enumerate(outs)] for i in range(a.pool)]
        x = (torch.randn(1, inf, device="cuda") * 0.3).half()
        by = sum(l.trellis.numel() * 2 + l.suh.numel() * 2 + l.svh.numel() * 2 for l in ls[0])
        fl = by / a.bw / 1e3
        res = {}
        res["singles"] = graph_time(lambda: [l.forward(x) for gp in ls for l in gp], 4) / a.pool
        res["singles_k"] = kernel_us(lambda: [l.forward(x) for gp in ls for l in gp]) / a.pool
        plans = [LMC.sliced_plan(gp, "cuda", ext) for gp in ls]
        if plans[0] is not None:
            grps = [LMC.SlicedLaunch(pl, ext, "cuda") for pl in plans]
            res["mgemm"] = graph_time(lambda: [g.launch(x, 1) for g in grps], 4) / a.pool
            res["mgemm_k"] = kernel_us(lambda: [g.launch(x, 1) for g in grps]) / a.pool
        if len(outs) == 2 and outs[0] == outs[1]:
            gs = [(torch.empty(1, outs[0], dtype=torch.float16, device="cuda"), torch.empty(1, outs[0], dtype=torch.float16, device="cuda")) for _ in ls]
            res["pair"] = graph_time(lambda: [ext.exl3_gemv_int8_pair(x, gp[0].trellis, g[0], gp[0].suh, gp[0].svh, gp[1].trellis, g[1], gp[1].suh, gp[1].svh) for gp, g in zip(ls, gs)], 4) / a.pool
        if len(outs) == 2 and outs[0] > outs[1]:        # two different widths: the tri kernel with an empty third matrix
            gs = [[torch.empty(1, o, dtype=torch.float16, device="cuda") for o in outs] for _ in ls]
            e3 = torch.empty(1, 0, dtype=torch.float16, device="cuda")
            def tri2(gp, g):
                t3 = gp[0].trellis[:, :0, :]
                return ext.exl3_gemv_int8_tri(x, gp[0].trellis, g[0], gp[0].suh, gp[0].svh, gp[1].trellis, g[1], gp[1].suh, gp[1].svh, t3, e3, gp[0].suh, gp[0].svh)
            ok = all(tri2(gp, g) for gp, g in zip(ls, gs))
            if ok:
                torch.cuda.synchronize()
                ref = [[l.forward(x) for l in gp] for gp in ls]
                err = max(float((r.float() - y.float()).abs().max() / r.float().abs().max()) for rr, g in zip(ref, gs) for r, y in zip(rr, g))
                res["tri2"] = graph_time(lambda: [tri2(gp, g) for gp, g in zip(ls, gs)], 4) / a.pool
                res["tri2_k"] = kernel_us(lambda: [tri2(gp, g) for gp, g in zip(ls, gs)]) / a.pool
                print(f"  tri2 max rel err vs singles {err:.2e}")
            else:
                print("  tri2 refused")
        if len(outs) == 3:
            gs = [[torch.empty(1, o, dtype=torch.float16, device="cuda") for o in outs] for _ in ls]
            res["tri"] = graph_time(lambda: [ext.exl3_gemv_int8_tri(x, gp[0].trellis, g[0], gp[0].suh, gp[0].svh, gp[1].trellis, g[1], gp[1].suh, gp[1].svh, gp[2].trellis, g[2], gp[2].suh, gp[2].svh) for gp, g in zip(ls, gs)], 4) / a.pool
        print(f"GROUP {name:14s} {by/1e6:6.1f} MB floor {fl:6.1f} us | " + "  ".join(f"{k} {v:6.1f} us {100*fl/v:4.0f}%" for k, v in res.items()), flush=True)


def chain_main(a):
    """next-launch weight prefetch: a chain of K=4 linears (one decoder layer's shapes, pool layers), each launch told where the next
    one's weights start (ext.exl3_sq_set_next); prints chain time per layer vs the same chain without hints, for several byte budgets"""
    from kyojin_core.ext import load_ext
    ext = load_ext()
    seq = [(5120, 10240), (5120, 6144), (6144, 5120), (5120, 17408), (5120, 17408), (17408, 5120)]
    layers = [[make(i, o, a.bits, 50 * l + j) for j, (i, o) in enumerate(seq)] for l in range(a.pool)]
    flat = [lin for ly in layers for lin in ly]
    x = (torch.randn(1, 17408, device="cuda") * 0.3).half()
    xs = [x[:, :l.in_features].contiguous() for l in flat]
    by = sum(l.trellis.numel() * 2 for l in flat[:len(seq)])
    def run(budget_mb):
        def go():
            for i, l in enumerate(flat):
                if budget_mb and i + 1 < len(flat):
                    nx = flat[i + 1].trellis
                    ext.exl3_sq_set_next(nx.data_ptr(), min(int(budget_mb * 2**20), nx.numel() * 2))
                l.forward(xs[i])
        return go
    print(f"chain {len(seq)} linears/layer, {by/1e6:.1f} MB/layer floor {by/a.bw/1e3:.1f} us")
    for mb in [0, 1, 2, 3, 4, 5, 6]:
        t = graph_time(run(mb), 2) / a.pool
        print(f"  prefetch {mb} MB: {t:7.1f} us/layer  {100*by/a.bw/1e3/t:5.1f}% floor", flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--bits", type=int, default=4)
    ap.add_argument("--shapes", default="q27")
    ap.add_argument("--pool", type=int, default=8)
    ap.add_argument("--bw", type=float, default=857.0)
    ap.add_argument("--reps", type=int, default=20)
    ap.add_argument("--dump", default=None)
    ap.add_argument("--only", default=None)
    ap.add_argument("--save", default=None, help="save the outputs of each shape to DIR/<name>.pt (A/B compare: tools/exl3_gemv_cmp.py)")
    ap.add_argument("--groups", action="store_true")
    ap.add_argument("--chain", action="store_true")
    a = ap.parse_args()
    if a.groups:
        return groups_main(a)
    if a.chain:
        return chain_main(a)
    shapes = Q27 if a.shapes in ("q27", "all") else {s: tuple(map(int, s.split(":"))) for s in a.shapes.split(",")}
    h = hashlib.sha256()
    tot_us = tot_b = 0.0
    for name, (inf, outf) in shapes.items():
        pool = [make(inf, outf, a.bits, 100 + i) for i in range(a.pool)]
        x = (torch.randn(1, inf, device="cuda", generator=torch.Generator(device="cuda").manual_seed(7)) * 0.3).half()
        ys = [None] * a.pool
        for i, l in enumerate(pool):
            ys[i] = l.forward(x)
        torch.cuda.synchronize()
        if a.save:
            os.makedirs(a.save, exist_ok=True)
            torch.save([y.cpu() for y in ys], os.path.join(a.save, f"{name}.pt"))
        hs = hashlib.sha256()
        for y in ys:
            hs.update(y.view(torch.int16).cpu().numpy().tobytes())
        h.update(hs.digest())
        g = torch.cuda.CUDAGraph()
        s = torch.cuda.Stream()
        s.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(s):
            for _ in range(2):
                for l in pool:
                    l.forward(x)
        torch.cuda.current_stream().wait_stream(s)
        with torch.cuda.graph(g):
            for _ in range(a.reps):
                for l in pool:
                    l.forward(x)
        g.replay(); torch.cuda.synchronize()
        e0, e1 = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
        best = 1e9
        for _ in range(5):
            e0.record(); g.replay(); e1.record(); torch.cuda.synchronize()
            best = min(best, e0.elapsed_time(e1) * 1000 / (a.reps * a.pool))
        ku = kernel_us(lambda: [l.forward(x) for l in pool]) / a.pool
        by = pool[0].trellis.numel() * 2 + pool[0].suh.numel() * 2 + pool[0].svh.numel() * 2
        gbs = by / best / 1e3
        print(f"{name:10s} {inf:6d}x{outf:6d} K={a.bits} {best:8.2f} us  {by/1e6:7.2f} MB  {gbs:6.1f} GB/s  {100*gbs/a.bw:5.1f}% floor {by/a.bw/1e3:7.2f} us | kernel {ku:7.2f} us {by/ku/1e3:6.1f} GB/s {100*by/ku/1e3/a.bw:5.1f}% h {hs.hexdigest()[:6]}", flush=True)
        tot_us += best; tot_b += by
    print(f"SUM {tot_us:.1f} us  {tot_b/tot_us/1e3:.1f} GB/s  {100*tot_b/tot_us/1e3/a.bw:.1f}%  hash {h.hexdigest()[:16]}")
    if a.dump:
        open(a.dump, "w").write(h.hexdigest())


if __name__ == "__main__":
    main()
