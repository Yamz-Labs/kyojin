#!/usr/bin/env python3
# SPDX-License-Identifier: MIT
"""Microbench of the glm k-pool prefill indexer pieces at long context (one prefill chunk): fp32-grade scores (split), one-dot fp16
scores, top_set over P, and set agreement of the fp16 selection against the exact one. Run on the GPU lane under its gpulock."""
import sys, time, torch
from kyojin_core.backends import kpool_pf as KP
from kyojin_core.backends import kpool_triton as KT

def tm(f, n=3):
    f(); torch.cuda.synchronize(); t = time.perf_counter()
    for _ in range(n): r = f()
    torch.cuda.synchronize(); return (time.perf_counter() - t) / n * 1e3, r

def main():
    T = int(sys.argv[1]) if len(sys.argv) > 1 else 8192
    ctx = int(sys.argv[2]) if len(sys.argv) > 2 else 131072
    H, d, k, n_top = 32, 128, 4, 511
    P = ctx // k; start = ctx - T
    g = torch.Generator(device="cuda").manual_seed(0)
    iq = torch.randn(T, H, d, device="cuda", generator=g)
    pk = torch.randn(P, d, device="cuda", generator=g)
    wt = torch.rand(T, H, device="cuda", generator=g) / (d * H) ** .5
    ms, sc = tm(lambda: KP.scores_f32(iq, pk, wt, start, k, True)); print(f"T={T} ctx={ctx} P={P}: scores split {ms:.1f} ms")
    ms16, s16 = tm(lambda: KT.kpool_pf_scores_f32(iq, pk, wt, start, k, True, "split")); print(f"scores fp16 1-dot (mode (unsupported, removed)) {ms16:.1f} ms")
    for tb, bp, bd in ((4, 128, 32), (8, 64, 32), (4, 64, 64), (8, 128, 32)):
        try: print(f"  fp16 tile tb={tb} bp={bp} bd={bd}: {tm(lambda: KT.kpool_pf_scores_f32(iq, pk, wt, start, k, True, 'fp16', tb, bp, bd, 4))[0]:.1f} ms")
        except Exception as e: print("  tile", tb, bp, bd, "failed", type(e).__name__)
    ms2, s_ieee = tm(lambda: KT.kpool_pf_scores_f32(iq, pk, wt, start, k, True, "ieee"), 1); print(f"scores ieee {ms2:.1f} ms")
    mt, o = tm(lambda: KP.top_set(sc, n_top)); print(f"top_set n={n_top} {mt:.1f} ms")
    a = torch.sort(o, 1).values; b = torch.sort(KP.top_set(s16, n_top), 1).values
    diff = (a != b).any(1).float().mean().item(); print(f"rows whose fp16 top-{n_top} set differs from split: {diff*100:.2f} %")
    ov = torch.tensor([len(set(x.tolist()) & set(y.tolist())) / n_top for x, y in zip(o[::64].cpu(), KP.top_set(s16, n_top)[::64].cpu())]).mean().item()
    print(f"mean set overlap {ov*100:.3f} %")
main()
