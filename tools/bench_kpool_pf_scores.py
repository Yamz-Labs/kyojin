"""Synthetic microbench of the k-pool indexer prefill scorer (DSA top-k selection of GLM-5 / Hy4 MLA layers), no model load.
sc[t, p] = sum_h wt[t, h] * relu(iq[t, h] . pk[p]) * d^-0.5, -inf for invisible groups, then top (top_k / kpool) groups per row.
Arms: 'einsum' = torch_ref default (fp32 [T * H, P] temporary), 'split' / 'ieee' = kpool_triton.kpool_pf_scores_f32 (GEMM form: fp16 hi/lo x3 / ieee dot),
Reports ms per call (median), max |err| vs an fp64 reference and the
fraction of rows whose selected group set differs from the fp64 selection. Default shapes = GLM-5.3 (H 32, d 128, kpool 4, top_k 2048),
8K prefill in 2048-row chunks (chunks with P <= top_k / kpool skip the indexer).
Usage: python tools/bench_kpool_pf_scores.py [--T 2048 --ctx 8192 --H 32 --d 128 --kpool 4 --topk 2048 --reps 5 --cfg 4:64:16:4,4:64:32:4 --ieee 4:64:32:4]"""
import argparse
import math

import torch

from kyojin_core.backends.kpool_triton import kpool_pf_scores_f32


def _time(fn, reps):
    ts, out = [], None
    for r in range(reps + 1):
        torch.cuda.synchronize()
        e0, e1 = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
        e0.record()
        out = fn()
        e1.record()
        torch.cuda.synchronize()
        if r:
            ts.append(e0.elapsed_time(e1))
    return sorted(ts)[len(ts) // 2], out


def _vis(T, P, start, k, dev):
    pos = torch.arange(start, start + T, device=dev)
    gend = torch.arange(P, device=dev) * k + (k - 1)
    return gend[None] < pos[:, None]                                    # select_tail (GLM / Hy4 configs)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--T", type=int, default=2048)
    ap.add_argument("--ctx", type=int, default=8192)
    ap.add_argument("--H", type=int, default=32)
    ap.add_argument("--d", type=int, default=128)
    ap.add_argument("--kpool", type=int, default=4)
    ap.add_argument("--topk", type=int, default=2048)
    ap.add_argument("--reps", type=int, default=5)
    ap.add_argument("--cfg", default="4:64:32:4", help="fp32-grade split tiles TB:BP:BD:num_warps (TB tokens = TB * H rows), comma separated")
    ap.add_argument("--ieee", default="", help="also time the ieee fp32 dot at this TB:BP:BD:num_warps")
    a = ap.parse_args()
    dev, T, H, d, k = "cuda", a.T, a.H, a.d, a.kpool
    g = torch.Generator(device=dev).manual_seed(0)
    n_top = a.topk // k - 1
    tot = {}
    for start in range(0, a.ctx, T):
        P = (start + T) // k
        if P <= a.topk // k:
            continue
        iq = torch.randn(T, H, d, device=dev, generator=g)
        pk = torch.randn(P, d, device=dev, generator=g)
        wt = torch.randn(T, H, device=dev, generator=g) * H ** -0.5
        vis = _vis(T, P, start, k, dev)
        ref = (torch.relu(torch.einsum("shd,pd->shp", iq.double(), pk.double()) * d ** -0.5) * wt.double()[:, :, None]).sum(1)
        ref = torch.where(vis, ref, torch.full_like(ref, -math.inf))
        sel_ref = ref.topk(n_top, dim=1).indices.sort(1).values

        def einsum():
            sc = (torch.relu(torch.einsum("shd,pd->shp", iq, pk) * d ** -0.5) * wt[:, :, None]).sum(1)
            return torch.where(vis, sc, torch.full_like(sc, -math.inf))
        arms = {"einsum": einsum}
        ws = wt * d ** -0.5
        for c in a.cfg.split(","):
            tb, bp, bd, nw = (int(x) for x in c.split(":"))
            arms[f"split {c}"] = lambda tb=tb, bp=bp, bd=bd, nw=nw: kpool_pf_scores_f32(iq, pk, ws, start, k, True, "split", tb, bp, bd, nw)
        if a.ieee:
            arms["ieee " + a.ieee] = lambda c=[int(x) for x in a.ieee.split(":")]: kpool_pf_scores_f32(iq, pk, ws, start, k, True, "ieee", *c)
        flops = 2.0 * T * H * d * P
        for name, fn in arms.items():
            ms, sc = _time(fn, a.reps)
            fin = torch.isfinite(ref)
            err = (sc[fin].double() - ref[fin]).abs().max().item()
            assert torch.equal(torch.isfinite(sc), fin), name
            sel = sc.topk(n_top, dim=1).indices.sort(1).values
            dif = (sel != sel_ref).any(1).float().mean().item()
            tot[name] = tot.get(name, 0.0) + ms
            print(f"start {start:5d} P {P:4d} {name:16s} {ms:7.3f} ms  {flops / ms / 1e9:6.2f} TF/s  max|err| {err:.2e}  rows with another top-k set {dif:.4f}", flush=True)
    print("per", a.ctx, "prefill per indexer layer:", "  ".join(f"{n} {v:.2f} ms" for n, v in tot.items()))


if __name__ == "__main__":
    main()
