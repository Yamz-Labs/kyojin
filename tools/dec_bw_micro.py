"""Achieved weight-read GB/s of the Strix decode projections (no model load): fused_proj bf16 (GDN qkv / z), dense_gemv (o_proj, lm_head), vs a raw read ceiling.
usage: python tools/dec_bw_micro.py"""
import os, sys
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
import torch
from kyojin_core.backends import fastops_triton as ft
from kyojin_core.backends.rocm.kernels import fused_proj as fp
dev = "cuda"
def t_us(f, n=100):
    for _ in range(5): f()
    torch.cuda.synchronize(); a, b = torch.cuda.Event(True), torch.cuda.Event(True); a.record()
    for _ in range(n): f()
    b.record(); torch.cuda.synchronize(); return a.elapsed_time(b) / n * 1000
def rep(name, us, nbytes): print(f"{name:34s} {us:8.1f} us  {nbytes / us / 1e3:6.1f} GB/s", flush=True)
big = torch.empty(512 * 1024 * 1024 // 2, dtype=torch.bfloat16, device=dev).normal_()
rep("torch sum 512MB (read ceiling)", t_us(lambda: big.sum(), 20), big.numel() * 2)
F = fp.FusedProj(dict(K=3072))
x = torch.randn(1, 3072, device=dev, dtype=torch.float32)
for rows in (16896, 1536, 4096):
    w = torch.randn(rows, 3072, device=dev, dtype=torch.bfloat16)
    segs = [fp.Seg(w, None, rows, 3072, 0, fp.F_BF)]
    P = F.params(segs, [x, None, None], 1)
    rep(f"fproj bf16 {rows}x3072", t_us(lambda: F.run(segs, [x, None, None], 1, P)), w.numel() * 2)
xb = torch.randn(1, 1536, device=dev, dtype=torch.float32); wo = torch.randn(3072, 1536, device=dev, dtype=torch.bfloat16)
rep("dense_gemv o 3072x1536", t_us(lambda: ft.dense_gemv(xb, wo, out_dtype=torch.float32)), wo.numel() * 2)
xm = torch.randn(1, 4096, device=dev, dtype=torch.float32); wm = torch.randn(3072, 4096, device=dev, dtype=torch.bfloat16)
rep("dense_gemv 3072x4096", t_us(lambda: ft.dense_gemv(xm, wm, out_dtype=torch.float32)), wm.numel() * 2)
x3 = torch.randn(1, 3072, device=dev, dtype=torch.float32); wl = torch.randn(262144, 3072, device=dev, dtype=torch.bfloat16)
rep("dense_gemv lm_head 262144x3072", t_us(lambda: ft.dense_gemv(x3, wl, out_dtype=torch.float32), 20), wl.numel() * 2)
print("MICRODONE")
