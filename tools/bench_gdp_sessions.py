#!/usr/bin/env python3
# SPDX-License-Identifier: MIT
"""gdp_sessions (one conv + scan + norm launch for N sessions) vs the per-session gdp() loop, Nano shapes (24 heads, dk 128, dv 64, 3 Householder, conv 4):
bit-equality of outputs and states, and per-layer wall (host + device) over many calls. usage: python tools/bench_gdp_sessions.py [--n 1,2,4,8] [--iters 200]"""
import argparse, time

import torch

from gdp_call import gdp, gdp_sessions

ap = argparse.ArgumentParser()
ap.add_argument("--n", default="1,2,4,8"); ap.add_argument("--iters", type=int, default=200)
a = ap.parse_args()
n_k = n_v = 24; dk, dv, hh, ck = 128, 64, 3, 4
C = n_k * dk + n_k * hh * dk + n_v * hh * dv
dev, dt = "cuda", torch.bfloat16
g = torch.Generator(device=dev).manual_seed(5)
r = lambda *s: torch.randn(*s, device=dev, generator=g)
conv = (r(C, ck) * 0.5).to(dt); norm = (torch.rand(n_v * dv, device=dev, generator=g) + 0.5).to(dt)
A_log, dtb = r(n_v).to(dt), r(n_v).to(dt)
kw = dict(n_k=n_k, n_v=n_v, dk=dk, dv=dv, conv_k=ck, eps=1e-5, conv=conv, norm=norm, A_log=A_log, dt_bias=dtb, gate_act="silu", n_hh=hh, gate_first=True, dtype=dt)
for N in [int(x) for x in a.n.split(",")]:
    for T in (1, 3):
        s1, s2 = [{} for _ in range(N)], [{} for _ in range(N)]
        for _ in range(3):
            m, z, aa, bb = r(N * T, C).to(dt), r(N * T, n_v * dv).to(dt), r(N * T, n_v).to(dt), r(N * T, n_v * hh).to(dt)
            ref = torch.cat([gdp(m[i * T:(i + 1) * T], z[i * T:(i + 1) * T], aa[i * T:(i + 1) * T], bb[i * T:(i + 1) * T], s1[i], **kw) for i in range(N)], 0)
            out = gdp_sessions(m, z, aa, bb, s2, T, **kw)
            assert out is not None and torch.equal(out, ref), (N, T)
        assert all(torch.equal(x["S"], y["S"]) and torch.equal(x["hist"], y["hist"]) for x, y in zip(s1, s2)), (N, T)
        def loop():
            return torch.cat([gdp(m[i * T:(i + 1) * T], z[i * T:(i + 1) * T], aa[i * T:(i + 1) * T], bb[i * T:(i + 1) * T], s1[i], **kw) for i in range(N)], 0)
        def sess():
            return gdp_sessions(m, z, aa, bb, s2, T, **kw)
        res = {}
        for name, f in (("loop", loop), ("sessions", sess), ("loop", loop), ("sessions", sess)):
            for _ in range(10):
                f()
            torch.cuda.synchronize(); t0 = time.perf_counter()
            for _ in range(a.iters):
                f()
            torch.cuda.synchronize(); res[name] = min(res.get(name, 9e9), (time.perf_counter() - t0) / a.iters * 1e6)
        print(f"N={N} T={T} exact ok | per layer: loop {res['loop']:.0f} us, sessions {res['sessions']:.0f} us ({res['loop'] / res['sessions']:.2f}x)", flush=True)
