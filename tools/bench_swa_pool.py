#!/usr/bin/env python3
"""ERNIE-class window + pool + sink attention prefill core (attn_swa_pool, contiguous chunk), synthetic tensors at the real shapes.

Times the query-blocked loop of MlxSwaPool.attn_swa_pool (the backend code, copied call for call: one score / softmax / PV per block of
qb rows) against one batched form (all blocks in batched matmuls), same fp32 math. Prints ms, max abs diff, and the FLOP floor
(QK + PV over the visible pairs at --peak TF/s).
Usage: PYTHONPATH=. python tools/bench_swa_pool.py [--T 8192] [--p0 0] [--H 64] [--hd 512] [--W 128] [--ratio 128] [--qb 128] [--reps 3]
"""
from __future__ import annotations

import argparse
import time

import mlx.core as mx

from kyojin_core.backends.mlx_swa_pool import _KIT, mm32
from kyojin_core.graph import swa_block as SB
from kyojin_core.graph.ops import get_ops


def loop_ref(q3, keys, kpos, pos, pool, sinks, *, window, ratio, scale, qb):
    T, H, hd = q3.shape
    W = keys.shape[0] - T
    f32 = mx.float32
    pool_idx = mx.arange(pool.shape[0], dtype=mx.int32)[None, :] if (pool is not None and pool.shape[0]) else None
    sink_col = sinks.astype(f32)[None, :, None]
    outs = []
    for b0 in range(0, T, qb):
        b1 = min(b0 + qb, T)
        tb = b1 - b0
        qb3, pb, kb, kpb = q3[b0:b1], pos[b0:b1], keys[b0:W + b1], kpos[b0:W + b1]
        vis = (kpb[None, :] <= pb[:, None]) & ((pb[:, None] - kpb[None, :]) < window) & (kpb[None, :] >= 0)
        parts = [mx.where(vis[:, None, :], mm32(qb3.reshape(tb * H, hd), kb.T).reshape(tb, H, -1) * scale, -mx.inf)]
        vals = [kb]
        if pool_idx is not None:
            pv = (pool_idx + 1) * ratio <= (pb[:, None] + 1)
            parts.append(mx.where(pv[:, None, :], mm32(qb3.reshape(tb * H, hd), pool.T).reshape(tb, H, -1) * scale, -mx.inf))
            vals.append(pool)
        parts.append(mx.broadcast_to(sink_col, (tb, H, 1)))
        p = mx.softmax(mx.concatenate(parts, -1), axis=-1, precise=True)
        ob, off = 0, 0
        for v in vals:
            ob = ob + mm32(p[..., off:off + v.shape[0]].reshape(tb * H, -1), v).reshape(tb, H, hd)
            off += v.shape[0]
        outs.append(ob)
    return mx.concatenate(outs, 0)


def timeit(fn, reps):
    mx.eval(fn())
    mx.synchronize()
    ts = []
    for _ in range(reps):
        t0 = time.perf_counter()
        mx.eval(fn())
        mx.synchronize()
        ts.append(time.perf_counter() - t0)
    ts.sort()
    return ts[len(ts) // 2] * 1e3


def main():
    ap = argparse.ArgumentParser()
    for n, d in (("T", 8192), ("p0", 0), ("H", 64), ("hd", 512), ("W", 128), ("ratio", 128), ("qb", 128), ("reps", 3)):
        ap.add_argument("--" + n, type=int, default=d)
    ap.add_argument("--peak", type=float, default=81.4)
    ap.add_argument("--sdpa", action="store_true", help="also time the fused-SDPA form (fp32 / bf16 / fp16, qb 32/64/128)")
    a = ap.parse_args()
    T, p0, H, hd, W = a.T, a.p0, a.H, a.hd, a.W
    mx.random.seed(0)
    q3 = mx.random.normal((T, H, hd)) * 0.05
    keys = mx.random.normal((W + T, hd))
    pos = mx.arange(p0, p0 + T, dtype=mx.int32)
    wpos = mx.arange(p0 - W, p0, dtype=mx.int32)
    kpos = mx.concatenate([mx.where(wpos >= 0, wpos, -1), pos])
    npool = (p0 + T) // a.ratio
    pool = mx.random.normal((npool, hd)) if a.ratio else None
    sinks = mx.random.normal((H,))
    kw = dict(window=W, ratio=a.ratio, scale=hd ** -0.5, qb=a.qb)
    ref = lambda: loop_ref(q3, keys, kpos, pos, pool, sinks, **kw)  # noqa: E731
    new = lambda: SB.swa_blocks(get_ops("mlx"), _KIT, q3, keys, kpos, pos, pool, sinks, **kw)  # noqa: E731
    vis_pairs = sum(min(p0 + t + 1, W) + (p0 + t + 1) // a.ratio for t in range(T))
    floor = 4.0 * H * hd * vis_pairs / (a.peak * 1e12) * 1e3
    t_ref, t_new = timeit(ref, a.reps), timeit(new, a.reps)
    err = float(mx.abs(ref() - new()).max())
    print(f"swa_pool T={T} p0={p0} H{H} hd{hd} W{W} pool {npool} qb {a.qb}: floor {floor:.2f} ms | loop {t_ref:.2f} ms ({100 * floor / t_ref:.1f}%) "
          f"| batched {t_new:.2f} ms ({100 * floor / t_new:.1f}%) | maxdiff {err:.2e}", flush=True)
    if a.sdpa:
        r = ref()
        mx.eval(r)
        for dt in (mx.float32, mx.bfloat16, mx.float16):
            for qb in (32, 64, 128):
                fn = lambda: SB.swa_blocks_fused(get_ops("mlx"), _KIT, q3, keys, kpos, pos, pool, sinks, window=W, ratio=a.ratio, scale=hd ** -0.5, qb=qb, dtype=dt)  # noqa: E731
                t = timeit(fn, a.reps)
                e = mx.abs(fn() - r)
                print(f"  sdpa {str(dt).split('.')[-1]:8s} qb {qb:3d}: {t:.2f} ms ({100 * floor / t:.1f}%) maxdiff {float(e.max()):.2e} "
                      f"mean {float(e.mean()):.2e}", flush=True)


if __name__ == "__main__":
    main()
