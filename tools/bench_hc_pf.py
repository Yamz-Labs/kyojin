#!/usr/bin/env python3
# SPDX-License-Identifier: MIT
"""Prefill-row op bench of the gated hyper-connection pair (hc_residual_gated_mix = residual + norm + mix, and hc_gated_mix): ms per call and the
per-kernel breakdown (torch profiler), no model load. usage: python tools/bench_hc_pf.py [--T 2048] [--dump out.pt] [--dtype bf16|fp16]"""
import argparse

import torch

from kyojin_core.backends import fastops_triton as ft, fuse_triton as fs
from kyojin_core.ext import portable_glue

ap = argparse.ArgumentParser()
ap.add_argument("--T", type=int, default=2048); ap.add_argument("--iters", type=int, default=10)
ap.add_argument("--dtype", default="bf16"); ap.add_argument("--dump", default="")
a = ap.parse_args()
T, hc, D, R = a.T, 4, 2048, 256
dt = {"bf16": torch.bfloat16, "fp16": torch.float16}[a.dtype]
g = torch.Generator(device="cuda").manual_seed(3)
r = lambda *s, sc=1.0: (torch.randn(*s, device="cuda", generator=g) * sc).to(dt)
x, out = r(T, hc, D), r(T, D)
post = torch.rand(T, hc, device="cuda", generator=g)
norm = r(hc * D, sc=0.1)
down, up, inject = r(R, hc * D, sc=0.02), r(hc * D, R, sc=0.02), r(hc, hc * D, sc=0.02)
kw = dict(hc=hc, eps=1e-6, use_combine=True, norm=norm, down=down, up=up, inject=inject)


def t_ms(f):
    f(); torch.cuda.synchronize()
    best = 9e9
    for _ in range(a.iters):
        s, e = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
        s.record(); f(); e.record(); torch.cuda.synchronize(); best = min(best, s.elapsed_time(e))
    return best


res = lambda: ft.hc_residual_gated_mix(x, post, out, x.dtype, **kw)
mix = lambda: ft.hc_gated_mix(x, **kw)
print(f"T={T} {a.dtype}: hc_residual_gated_mix {t_ms(res):.3f} ms, hc_gated_mix {t_ms(mix):.3f} ms, hc_residual alone {t_ms(lambda: portable_glue.try_portable_hc_residual(x, post, out, None, x.dtype)):.3f} ms", flush=True)
from torch.profiler import ProfilerActivity, profile
with profile(activities=[ProfilerActivity.CUDA]) as p:
    for _ in range(3):
        res(); mix()
    torch.cuda.synchronize()
print(p.key_averages().table(sort_by="cuda_time_total", row_limit=12, max_name_column_width=50))
if a.dump:
    xs, m = res()
    torch.save({"x": xs.cpu(), "m": [t.cpu() for t in (m if isinstance(m, tuple) else (m,))], "m2": [t.cpu() for t in mix()]}, a.dump)
