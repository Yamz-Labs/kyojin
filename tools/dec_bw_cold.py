"""Cold-weight (cache-defeating: 24 distinct copies cycled) us per call of the Strix Nano decode projections vs bytes / 238 GB/s.
usage: python tools/dec_bw_cold.py"""
import os, sys
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
import torch
from kyojin_core.backends import fastops_triton as ft
from kyojin_core.backends.rocm.kernels import fused_proj as fp
dev = "cuda"; CEIL = 238.0; NC = 24
F = fp.FusedProj(dict(K=3072))
def cold(name, mk, call, nbytes, n=96):
    ws = [mk() for _ in range(NC)]
    for i in range(NC): call(ws[i])
    torch.cuda.synchronize(); a, b = torch.cuda.Event(True), torch.cuda.Event(True); a.record()
    for i in range(n): call(ws[i % NC])
    b.record(); torch.cuda.synchronize(); us = a.elapsed_time(b) / n * 1000
    fl = nbytes / CEIL / 1e3
    print(f"{name:30s} {us:7.1f} us  floor {fl:6.1f} us  x{us / fl:4.2f}", flush=True)
def bf(r, k): return lambda: torch.randn(r, k, device=dev, dtype=torch.bfloat16)
x = lambda k: torch.randn(1, k, device=dev, dtype=torch.float32)
for r, k in ((3072, 1536), (3072, 4096), (3072, 12288), (3072, 768), (512, 3072), (4096, 3072)):
    xx = x(k)
    w0 = bf(r, k)(); err = (ft.dense_gemv(xx, w0, out_dtype=torch.float32).double() - (xx.double() @ w0.double().T)).abs().max().item(); print(f"   max abs err vs fp64: {err:.2e}")
    cold(f"dense_gemv {r}x{k}", bf(r, k), lambda w: ft.dense_gemv(xx, w, out_dtype=torch.float32), r * k * 2)
x3 = x(3072)
for r in (16896, 1536) if os.environ.get("ONLY_DENSE") != "1" else ():
    def call(w, r=r):
        segs = [fp.Seg(w, None, r, 3072, 0, fp.F_BF)]
        P = F.params(segs, [x3, None, None], 1); F.run(segs, [x3, None, None], 1, P)
    cold(f"fproj bf16 {r}x3072", bf(r, 3072), call, r * 3072 * 2, 48 if r > 8000 else 96)
print("COLDDONE")
