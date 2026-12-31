"""Recurrent-family (gated_delta) micro profile on mlx: ms of ONE gdn layer per phase, split projections / conv+gate prep / recurrence / gated norm / out projection,
with the bytes-read ceiling of each part (unified-memory bandwidth BW_GBS) and the matmul FLOPs. Synthetic bf16 weights at the real geometry of a pack (cells only as args).
usage: recur_prof.py [--T 1,2048] [--geom gdp|gdn] [--bw 800] [--n 30]
geom gdp : delta-product (n_hh=3), 24 heads, dk=128 dv=64, hidden 3072   |   geom gdn : plain delta, n_k=16 n_v=32 dk=dv=128, hidden 2048 (grid of the gdn blocks)"""
import argparse, time, sys, os
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import mlx.core as mx
from kyojin_core.ext.mlx import gdn_fuse as GF
from kyojin_core.ext.mlx.linattn_delta import delta_scan

ap = argparse.ArgumentParser()
ap.add_argument("--T", default="1,2048"); ap.add_argument("--geom", default="gdp"); ap.add_argument("--bw", type=float, default=800.0)
ap.add_argument("--n", type=int, default=30)
a = ap.parse_args()
G = {"gdp": dict(H=3072, n_k=24, n_v=24, dk=128, dv=64, n_hh=3), "gdn": dict(H=2048, n_k=16, n_v=32, dk=128, dv=128, n_hh=1)}[a.geom]
H, n_k, n_v, dk, dv, n_hh = (G[k] for k in ("H", "n_k", "n_v", "dk", "dv", "n_hh"))
dt = mx.bfloat16; conv_k = 4; eps = 1e-6
C = n_k * dk * (1 + n_hh) + n_v * dv * n_hh if n_hh > 1 else 2 * n_k * dk + n_v * dv
if n_hh > 1:
    C = n_k * dk + n_k * dk * n_hh + n_v * dv * n_hh
    C_proj = C
mx.random.seed(0)
r = lambda *s: (mx.random.normal(s) * 0.02).astype(dt)
Wq, Wz, Wa, Wb, Wo = r(C, H), r(n_v * dv, H), r(n_v * (1 if n_hh == 1 else 1), H), r(n_v * n_hh, H), r(H, n_v * dv)
conv = r(C, conv_k); A_log = r(n_v).astype(mx.float32); dt_bias = r(n_v).astype(mx.float32); norm = mx.ones((n_v * dv,), dtype=mx.float32)
mx.eval(Wq, Wz, Wa, Wb, Wo, conv, A_log, dt_bias, norm)
kw = dict(n_k=n_k, n_v=n_v, dk=dk, dv=dv, conv_k=conv_k, eps=eps, conv=conv, A_log=A_log, dt_bias=dt_bias, norm=norm, gate_act="silu", n_hh=n_hh, gate_first=False)


def tm(f, n=a.n):
    for _ in range(3):
        mx.eval(f())
    mx.synchronize(); t = time.perf_counter()
    for _ in range(n):
        mx.eval(f())
    mx.synchronize()
    return (time.perf_counter() - t) / n * 1e3


for T in [int(x) for x in a.T.split(",")]:
    x = r(T, H); hist = mx.zeros((conv_k - 1, C), dtype=dt); S = mx.zeros((1, n_v, dv, dk), dtype=mx.float32)
    mx.eval(x)
    proj = lambda: (x @ Wq.T, x @ Wz.T, x @ Wa.T, x @ Wb.T)
    mixed, zz, a_o, b_o = proj(); mx.eval(mixed, zz, a_o, b_o)
    out = r(T, n_v * dv)
    res = {}
    res["proj(qkv,z,a,b)"] = (tm(proj), (Wq.size + Wz.size + Wa.size + Wb.size) * 2, 2 * T * H * (Wq.shape[0] + Wz.shape[0] + Wa.shape[0] + Wb.shape[0]))
    res["core(conv+gate+rec+norm)"] = (tm(lambda: GF.GDP.rows((mixed, zz, a_o, b_o), hist, S, None, **kw)[0]) if n_hh > 1 else 0.0,
                                       (T * (C + n_v * dv) * 2) + S.size * 4 * 2 + C * conv_k * 2, 0)
    res["out_proj"] = (tm(lambda: out @ Wo.T), Wo.size * 2, 2 * T * H * n_v * dv)
    if n_hh > 1 and T >= 48:
        # split inside the core: conv+prep kernel(s) vs scan vs post (gated norm); the calls of GDP.front / GDP.rule on prompt rows
        gamma = mx.exp(-mx.exp(A_log) * mx.logaddexp(a_o.astype(mx.float32) + dt_bias, 0.0)); beta = mx.sigmoid(b_o.astype(mx.float32)).reshape(T, n_v, n_hh)
        qe, ke, ve = GF._gdp_prep_exact(mixed, hist, conv, n_k, n_v, dk, dv, n_hh, conv_k); mx.eval(qe, ke, ve)
        be = beta.transpose(0, 2, 1).reshape(1, T * n_hh, n_v).astype(dt)
        ge = mx.concatenate([gamma[:, None, :], mx.ones((T, n_hh - 1, n_v), mx.float32)], 1).reshape(1, T * n_hh, n_v); mx.eval(be, ge)
        res["  core.prep(conv+silu+l2)"] = (tm(lambda: GF._gdp_prep_exact(mixed, hist, conv, n_k, n_v, dk, dv, n_hh, conv_k)[0]), T * C * 2 + T * n_hh * n_v * (2 * dk + dv) * 2, 0)
        res["  core.scan(recurrence)"] = (tm(lambda: delta_scan(qe, ke, ve, ge, be, S, 48, mx.fast.gated_delta_update)[0]), T * n_hh * n_v * (2 * dk + dv) * 2 + S.size * 8, 0)
    tot = res["proj(qkv,z,a,b)"][0] + res["core(conv+gate+rec+norm)"][0] + res["out_proj"][0]
    print(f"== geom {a.geom} T={T} ({'decode' if T <= 8 else 'prefill chunk'}) one layer: total {tot:.3f} ms  (x layers = per step)")
    for k, (ms, by, fl) in res.items():
        ceil_bw = by / (a.bw * 1e9) * 1e3
        print(f"  {k:28s} {ms:8.3f} ms  bytes {by / 1e6:8.2f} MB  BW-floor {ceil_bw:7.3f} ms  ({100 * ceil_bw / ms if ms else 0:5.1f}% of time)  GFLOP {fl / 1e9:7.2f}")
