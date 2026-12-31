"""Synthetic microbench of the gathered absorbed DSA latent attention (triton_dsa_gather): the Triton two-pass latent_attn vs the HIP WMMA kernel
(rocm/kernels/dsa_lat_gather_pf),
no model load. Real shapes: GLM-5.3 (H 64, latent 512, NoPE) and Hy4 (H 32, latent 512 + rope 64, sinks), 2048-row chunks at positions --ns,
k-pool 4 top 511 pools (~2048 keys/row, bench_mla_ck_pf.dsa_allow). Prints ms per layer-chunk, absorbed TF/s, and the max error of both
kernels vs an fp64 reference on --check rows.
Usage: python tools/bench_dsa_gather.py [--model glm|hy4 --ns 2048,4096,6144 --reps 3 --check 64]"""
import argparse, os, sys, time
import torch
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from bench_mla_ck_pf import _time, dsa_allow
from kyojin_core.backends import triton_dsa_gather as G
from kyojin_core.graph.ops import get_ops

SHAPES = {"glm": dict(H=64, P=0, sinks=False), "hy4": dict(H=32, P=64, sinks=True)}


def ref_rows(q_hm, pool, idx, cnt, scale, D_c, sinks, rows):
    out = []
    for r in rows:
        ids = idx[r, :int(cnt[r])].long()
        k = pool[ids].double()
        s = (q_hm[:, r].double() @ k.T) * scale
        if sinks is not None:
            s = torch.cat([s, sinks.double()[:, None]], 1)
        p = torch.softmax(s, 1)[:, :ids.numel()]
        out.append(p @ k[:, :D_c])
    return torch.stack(out, 1)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="glm")
    ap.add_argument("--ns", default="2048,4096,6144")
    ap.add_argument("--T", type=int, default=2048)
    ap.add_argument("--reps", type=int, default=3)
    ap.add_argument("--check", type=int, default=64)
    ap.add_argument("--no2p", type=int, default=0)
    ap.add_argument("--hip", type=int, default=1)
    a = ap.parse_args()
    sh = SHAPES[a.model]
    H, P, D_c, dev, T = sh["H"], sh["P"], 512, "cuda", a.T
    D = D_c + P
    g = torch.Generator(device=dev).manual_seed(0)
    t0 = time.time()
    for n in (int(x) for x in a.ns.split(",")):
        N = n + T
        pool = (torch.randn(N, D, device=dev, generator=g) * 0.5).half()
        q_hm = (torch.randn(H, T, D, device=dev, generator=g) * 0.5).half()
        sinks = torch.randn(H, device=dev, generator=g) if sh["sinks"] else None
        am = dsa_allow(n, T, 4, 511, g, dev)
        kern = G.TritonLists(get_ops("torch"), torch.float16)
        idx, cnt = kern.lists(kern.visible(am, n, T, am), n)
        scale = 1.0 / 16.0
        flop = 2.0 * H * float(cnt.sum()) * (D + D_c)
        rows = torch.linspace(0, T - 1, a.check).long().tolist()
        ref = ref_rows(q_hm, pool, idx, cnt, scale, D_c, sinks, rows) if a.check else None
        res = []
        if not a.no2p:
            t2, o2 = _time(lambda: G.latent_attn(q_hm, pool, idx, cnt, scale, D_c, sinks), a.reps)
            e2 = (o2[:, rows].double() - ref).abs().max().item() if a.check else float("nan")
            res.append(f"2p {t2:6.2f} ms {flop / t2 / 1e9:5.1f} TF err {e2:.1e}")
        if a.hip:
            from kyojin_core.backends.rocm.kernels import dsa_lat_gather_pf as HK
            th, oh = _time(lambda: HK.latent_attn(q_hm, pool, idx, cnt, scale, D_c, sinks), a.reps)
            eh = (oh[:, rows].double() - ref).abs().max().item() if a.check else float("nan")
            res.append(f"hip {th:6.2f} ms {flop / th / 1e9:5.1f} TF err {eh:.1e}")
        print(f"{a.model} H{H} D{D} n={n} T={T} keys/row {float(cnt.float().mean()):.0f} floor {flop / 50e9:.1f} ms | " + " | ".join(res), flush=True)
    print(f"[bench {time.time() - t0:.0f} s]")


if __name__ == "__main__":
    main()
