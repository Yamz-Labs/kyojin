#!/usr/bin/env python3
# SPDX-License-Identifier: MIT
"""EXL3 reconstruct_had_slice (fused trellis decode + both-side Hadamard -> fp16 weights for the prefill hgemm): time per matrix and
read+write bandwidth vs the measured copy bandwidth. Synthetic trellis at the given [k, n] shapes (no model load).
usage: python tools/bench_exl3_reconstruct.py [--shapes 5120x17408,17408x5120,5120x5120] [--K 4] [--cb mul1] [--reps 20]"""
import argparse
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
import torch  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("--shapes", default="5120x17408,17408x5120,5120x10240,5120x6144,6144x5120")
ap.add_argument("--K", type=int, default=4)
ap.add_argument("--cb", default="mul1", choices=("mul1", "mcg", "plain"))
ap.add_argument("--reps", type=int, default=20)
ap.add_argument("--fn", default="had", choices=("had", "plain"), help="had = reconstruct_had_slice, plain = reconstruct_slice (no Hadamard)")
a = ap.parse_args()

from kyojin_core.ext import load_ext  # noqa: E402

ext = load_ext()
dev = "cuda"


def t_ms(fn):
    fn(); torch.cuda.synchronize()
    e0, e1 = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
    e0.record()
    for _ in range(a.reps):
        fn()
    e1.record(); torch.cuda.synchronize()
    return e0.elapsed_time(e1) / a.reps


big = torch.empty(256 << 20, dtype=torch.uint8, device=dev)
bw = 2 * big.numel() / t_ms(lambda: big.clone()) / 1e6        # GB/s, read + write
print(f"copy bandwidth {bw:.0f} GB/s (read + write)", flush=True)
g = torch.Generator(device=dev).manual_seed(0)
tot_ms = tot_fl = 0.0
for s in a.shapes.split(","):
    k, n = map(int, s.split("x"))
    packed = torch.randint(0, 1 << 16, (k // 16, n // 16, 16 * a.K), dtype=torch.int32, device=dev, generator=g).to(torch.uint16)
    suh = (torch.randint(0, 2, (k,), device=dev, generator=g) * 2 - 1).half()
    svh = (torch.randint(0, 2, (n,), device=dev, generator=g) * 2 - 1).half()
    w = torch.empty((k, n), dtype=torch.float16, device=dev)
    if a.fn == "had":
        ms = t_ms(lambda: ext.reconstruct_had_slice(w, packed, suh, svh, float(a.K), a.cb == "mcg", a.cb == "mul1", 0))
    else:
        ms = t_ms(lambda: ext.reconstruct_slice(w, packed, float(a.K), a.cb == "mcg", a.cb == "mul1", 0))
    nbytes = k * n * 2 + packed.numel() * 2
    fl = nbytes / bw / 1e6
    tot_ms += ms; tot_fl += fl
    print(f"[{k:5d} x {n:5d}] K{a.K} {a.cb}: {ms:6.3f} ms  {nbytes / ms / 1e6:5.0f} GB/s  floor {fl:6.3f} ms ({100 * fl / ms:3.0f}%)  "
          f"finite {bool(torch.isfinite(w).all())}", flush=True)
print(f"TOTAL {tot_ms:.3f} ms floor {tot_fl:.3f} ms ({100 * tot_fl / tot_ms:.0f}%)")
