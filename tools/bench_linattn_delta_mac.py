"""Microbench + reference check of the Mac chunked delta-rule scan (GDN) on synthetic tensors at real shapes. No model load.
usage: gpulock mac python tools/bench_linattn_delta_mac.py [--T 8192] [--Hk 16] [--Hv 48] [--impl nax,stock]"""
import argparse, time, sys, os
import mlx.core as mx

def mk(T, Hk, Hv, D, seed=0, dt=mx.bfloat16):
    mx.random.seed(seed)
    q = mx.random.normal((1, T, Hk, D)); k = mx.random.normal((1, T, Hk, D)); v = mx.random.normal((1, T, Hv, D)) * 0.5
    q = (q / mx.sqrt((q * q).sum(-1, keepdims=True))).astype(dt); k = (k / mx.sqrt((k * k).sum(-1, keepdims=True))).astype(dt); v = v.astype(dt)
    g = mx.exp(-mx.random.uniform(0.0, 0.2, (1, T, Hv)))      # decay in (0.8, 1)
    beta = mx.sigmoid(mx.random.normal((1, T, Hv)))
    S = mx.zeros((1, Hv, D, D), dtype=mx.float32)
    return q, k, v, g.astype(mx.float32), beta.astype(mx.float32), S

def ref(q, k, v, g, beta, S):
    """fp32 sequential delta rule (token by token): S <- g S + beta (v - g S k) k^T ; y = S q."""
    B, T, Hk, D = q.shape; Hv = v.shape[2]; r = Hv // Hk
    qf, kf, vf = q.astype(mx.float32), k.astype(mx.float32), v.astype(mx.float32)
    qf = mx.repeat(qf, r, axis=2); kf = mx.repeat(kf, r, axis=2)
    ys = []
    for t in range(T):
        S = S * g[:, t, :, None, None]
        kv = (S * kf[:, t, :, None, :]).sum(-1)
        d = (vf[:, t] - kv) * beta[:, t, :, None]
        S = S + d[..., None] * kf[:, t, :, None, :]
        ys.append((S * qf[:, t, :, None, :]).sum(-1))
        if t % 64 == 63: mx.eval(S)
    return mx.stack(ys, 1), S

def impls():
    d = {}
    from kyojin_core.ext.mlx.linattn_delta import gated_delta_chunked
    d["chunk_p1"] = lambda *a: gated_delta_chunked(*a, p=1, dvt=8)
    d["chunk_p4"] = lambda *a: gated_delta_chunked(*a, p=4, dvt=2)
    return d

def bench(fn, args, n=10, warm_s=0.5):
    t0 = time.perf_counter()
    while time.perf_counter() - t0 < warm_s: mx.eval(fn(*args))     # GPU clocks ramp up under load: a cold kernel reads up to 2x slower
    mx.synchronize(); ts = []
    for _ in range(n):
        t0 = time.perf_counter(); mx.eval(fn(*args)); mx.synchronize(); ts.append((time.perf_counter() - t0) * 1e3)
    ts.sort(); return ts[len(ts) // 2], ts[0]

if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("--T", type=int, default=8192); ap.add_argument("--Hk", type=int, default=16); ap.add_argument("--Hv", type=int, default=48)
    ap.add_argument("--D", type=int, default=128); ap.add_argument("--check", type=int, default=0, help="T for the fp32 reference check (0 = skip)"); ap.add_argument("--n", type=int, default=10)
    a = ap.parse_args()
    I = impls()
    if a.check:
        args = mk(a.check, a.Hk, a.Hv, a.D); yr, Sr = ref(*args); mx.eval(yr, Sr)
        for name, f in I.items():
            y, S = f(*args); mx.eval(y, S)
            print(f"check {name}: y max|d|={float(mx.abs(y.astype(mx.float32) - yr).max()):.3e} rel={float(mx.abs(y.astype(mx.float32) - yr).max() / mx.abs(yr).max()):.3e} S rel={float(mx.abs(S - Sr).max() / mx.abs(Sr).max()):.3e}")
    args = mk(a.T, a.Hk, a.Hv, a.D)
    D = a.D; fl = a.T // 16 * a.Hv * (3 * 16 * D * D * 2 + 2 * 16 * 16 * D * 2)
    by = (args[0].size + args[1].size + args[2].size * 2) * 2
    for name, f in I.items():
        med, mn = bench(f, args, a.n)
        print(f"{name}: T={a.T} Hk={a.Hk} Hv={a.Hv} median {med:.2f} ms min {mn:.2f} ms | min-FLOP {fl/1e9:.1f} GF -> {fl/med/1e9:.2f} TF/s | io {by/1e6:.0f} MB -> {by/med/1e6:.0f} GB/s")
