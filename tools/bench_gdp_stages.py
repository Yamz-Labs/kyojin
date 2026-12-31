#!/usr/bin/env python3
# SPDX-License-Identifier: MIT
"""Per-stage ms/layer of the gated-DeltaProduct prefill on one GPU (Nano shapes, T rows, no model): gates+projections excluded.
Stages: conv+silu, scan, gated rmsnorm (gdp_triton kernels), plus the whole gdp(). usage: python tools/bench_gdp_stages.py [--T 8192] [--iters 5]"""
import argparse

import torch
import triton


ap = argparse.ArgumentParser()
ap.add_argument("--T", type=int, default=8192); ap.add_argument("--iters", type=int, default=5)
ap.add_argument("--dump", default="", help="save the output + state to this .pt (bit-identity compare across versions)")
a = ap.parse_args()
n_k = n_v = 24; dk, dv, hh, ck = 128, 64, 3, 4
T = a.T
C = n_k * dk + n_k * hh * dk + n_v * hh * dv
dev, dt = "cuda", torch.bfloat16
g = torch.Generator(device=dev).manual_seed(5)
r = lambda *s: torch.randn(*s, device=dev, generator=g)
conv = (r(C, ck) * 0.5).to(dt); norm = (torch.rand(n_v * dv, device=dev, generator=g) + 0.5).to(dt)
A_log, dtb = r(n_v).to(dt), r(n_v).to(dt)
m, z, aa, bb = r(T, C).to(dt), r(T, n_v * dv).to(dt), r(T, n_v).to(dt), r(T, n_v * hh).to(dt)
kw = dict(n_k=n_k, n_v=n_v, dk=dk, dv=dv, conv_k=ck, eps=1e-5, conv=conv, norm=norm, A_log=A_log, dt_bias=dtb, gate_act="silu", n_hh=hh, gate_first=True, dtype=dt)


def ms(f):
    f(); torch.cuda.synchronize()
    best = 9e9
    for _ in range(a.iters):
        s, e = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
        s.record(); f(); e.record(); torch.cuda.synchronize(); best = min(best, s.elapsed_time(e))
    return best


st = {}
full = lambda: gdp(m, z, aa, bb, st, **kw)
out = full()
print(f"T={T} gdp total {ms(full):.2f} ms/layer", flush=True)
st2 = {}
gdp(m[:8], z[:8], aa[:8], bb[:8], st2, **kw)
BC = 256
taps = conv.reshape(C, ck).contiguous(); y = torch.empty_like(m)
print(f"  conv+silu {ms(lambda: G._conv_silu_k[(triton.cdiv(C, BC),)](m, st2['hist'], taps, y, y, T, C, CK=ck, BC=BC, REC=False, num_warps=4)):.2f} ms", flush=True)
o = torch.empty((T, n_v * dv), dtype=torch.float32, device=dev); BV = min(dv, 16)
Sc = st2["S"].clone()
scan = lambda: G._scan_k[(n_v, dv // BV)](y, aa, bb, A_log, dtb, Sc, o, o, T, C, float(dk) ** -0.5, n_v // n_k, NK=n_k, NV=n_v, NHH=hh, DK=dk, DV=dv, BV=BV, REC=False, num_warps=G.scan_warps())
print(f"  scan      {ms(scan):.2f} ms", flush=True)
res = torch.empty((T, n_v * dv), dtype=dt, device=dev)
print(f"  gnorm     {ms(lambda: G._gnorm_k[(T, n_v)](o, z, norm, res, 1e-5, NW_PER_HEAD=True, GATE_FIRST=True, SIGMOID=False, DV=dv, num_warps=1)):.2f} ms", flush=True)
if a.dump:
    s0 = {}
    o0 = gdp(m, z, aa, bb, s0, **kw)
    torch.save({"out": o0.cpu(), "S": s0["S"].cpu(), "hist": s0["hist"].cpu()}, a.dump)
    print("dumped", a.dump)
