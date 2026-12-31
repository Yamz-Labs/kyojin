#!/usr/bin/env python3
"""Op bench of the prefill group_linear (block-scaled fp8 o_a, grouped low-rank o-proj: ERNIE hc_hybrid): arms = the in-tree Triton kernel (fp8 decode inside
every M tile) vs one dequant pass to fp16 + a grouped GEMM. Checks max |diff| of each arm vs the first. HIP/CUDA.
  python tools/bench_group_linear_pf.py --T 2048 --G 8 --K 4096 --R 1024"""
import argparse, os, sys, time
import torch
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
from kyojin_core.backends import fuse_triton as F

ap = argparse.ArgumentParser()
ap.add_argument("--T", type=int, default=2048); ap.add_argument("--G", type=int, default=8)
ap.add_argument("--K", type=int, default=4096); ap.add_argument("--R", type=int, default=1024)
ap.add_argument("--iters", type=int, default=10); ap.add_argument("--dtype", default="float16")
a = ap.parse_args()
dt = getattr(torch, a.dtype)
dev = "cuda"
torch.manual_seed(0)
w8 = (torch.randn(a.G * a.R, a.K, device=dev) * 0.5).to(torch.float8_e4m3fn)
sc = (torch.rand(-(-a.G * a.R // 128), a.K // 128, device=dev) * 0.02 + 0.005).float()
w8.fp8_scale = sc
x = torch.randn(a.T, a.G * a.K, device=dev, dtype=dt)


def dq(w8, sc, dt):
    full = sc.repeat_interleave(128, 0).repeat_interleave(128, 1)[: w8.shape[0], : w8.shape[1]]
    return (w8.float() * full).to(dt)


def arm_triton():
    return F.group_linear(x, groups=a.G, weight=w8)


def arm_dq_bmm():
    w = dq(w8, sc, dt).view(a.G, a.R, a.K)
    xg = x.view(a.T, a.G, a.K).transpose(0, 1).contiguous()
    y = torch.bmm(xg, w.transpose(1, 2))
    return y.transpose(0, 1).reshape(a.T, a.G * a.R)


def arm_dq_loop():
    w = dq(w8, sc, dt).view(a.G, a.R, a.K)
    y = torch.empty(a.T, a.G * a.R, device=dev, dtype=dt)
    for g in range(a.G):
        torch.mm(x[:, g * a.K:(g + 1) * a.K], w[g].t(), out=y[:, g * a.R:(g + 1) * a.R])
    return y


def arm_dq_only():
    return dq(w8, sc, dt)


def bench(fn):
    for _ in range(3): fn()
    torch.cuda.synchronize(); ts = []
    for _ in range(a.iters):
        t = time.time(); fn(); torch.cuda.synchronize(); ts.append(time.time() - t)
    ts.sort(); return ts[len(ts) // 2] * 1e3


flop = 2 * a.T * a.G * a.R * a.K
ref = None
for name, fn in (("triton_inplace", arm_triton), ("dq_only", arm_dq_only), ("dq+bmm", arm_dq_bmm), ("dq+loop_mm", arm_dq_loop)):
    ms = bench(fn)
    y = fn()
    d = ""
    if name != "dq_only":
        if ref is None: ref = y.float()
        d = f" max|diff| vs first {(y.float() - ref).abs().max().item():.3e}"
    print(f"{name:16s} {ms:8.3f} ms  {flop / ms / 1e9:6.1f} TFLOP/s{d}", flush=True)
