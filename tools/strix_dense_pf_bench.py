"""Strix dense prefill GEMM microbench (synthetic, no model): fp16 torch.matmul (hipBLAS/hipBLASLt) at M rows over linear shapes, TFLOPS vs --peak,
plus the EXL3 reconstruct (trellis -> fp16 W) cost when --exl3 (KYOJIN ext). usage: python tools/strix_dense_pf_bench.py [--m 8192] [--shapes IN:OUT,...] [--peak 59.4] [--exl3 --bits 3]"""
import argparse, os, sys, time
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__))); sys.path.insert(0, ROOT)
import torch
ap = argparse.ArgumentParser(); ap.add_argument("--m", type=int, default=8192); ap.add_argument("--peak", type=float, default=59.4)
ap.add_argument("--shapes", default="6144:6144,6144:12288,12288:6144,6144:2048,2048:6144,4096:4096,4096:11008,11008:4096"); ap.add_argument("--reps", type=int, default=10)
ap.add_argument("--exl3", action="store_true"); ap.add_argument("--bits", type=int, default=3)
a = ap.parse_args()
dev = "cuda"


def tm(f, reps):
    for _ in range(3): f()
    torch.cuda.synchronize(); ts = []
    for _ in range(reps):
        s = torch.cuda.Event(enable_timing=True); e = torch.cuda.Event(enable_timing=True); s.record(); f(); e.record(); torch.cuda.synchronize(); ts.append(s.elapsed_time(e))
    return sorted(ts)[len(ts) // 2]


for sh in a.shapes.split(","):
    i, o = map(int, sh.split(":"))
    x = torch.randn(a.m, i, device=dev, dtype=torch.float16); w = torch.randn(o, i, device=dev, dtype=torch.float16) * 0.02
    ms = tm(lambda: x @ w.t(), a.reps); tf = 2 * a.m * i * o / ms / 1e9
    line = f"M{a.m} {i}x{o}: fp16 matmul {ms:.2f} ms = {tf:.1f} TF ({100 * tf / a.peak:.0f}% of {a.peak}) floor {2 * a.m * i * o / a.peak / 1e9:.2f} ms"
    if a.exl3:
        from kyojin_core.ext.exl3_linear import LinearEXL3  # noqa
        line += " | exl3: see exl3_gemv_bench make(); reconstruct timing TODO"
    print(line, flush=True)
