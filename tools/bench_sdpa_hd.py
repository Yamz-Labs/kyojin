#!/usr/bin/env python3
"""Causal GQA prompt attention microbench at real model shapes (synthetic tensors, no model load).

Cases (name H KV D): q27 24 4 256, q35 16 2 256, ernie_mla (non-absorbed MLA prefill form: per-head K/V, Dk = Dv = 256, head sinks) 64 64 256.
For one chunk of T rows at position p0, prints ms per call of the stock mx.fast.scaled_dot_product_attention (mask "causal" at p0 = 0,
bool mask otherwise: the shapes the backends pass) and of ext.mlx.attn_flash_pf when it takes the shape, with the FLOP floor (QK + PV over
the live causal pairs at --peak TF/s) and the max abs error of the flash kernel vs the stock path.
The flash column stays empty at hd 256 (the flash kernel does not take it).
Usage: PYTHONPATH=. python tools/bench_sdpa_hd.py [--cases q27,q35,ernie_mla] [--T 8192] [--p0 0] [--reps 5] [--peak 81.4] [--only sdpa|flash] [--causal-br]
"""
from __future__ import annotations

import argparse
import time

import mlx.core as mx

CASES = {"q27": (24, 4, 256, False), "q35": (16, 2, 256, False), "ernie_mla": (64, 64, 256, True)}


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
    ap.add_argument("--cases", default="q27,q35,ernie_mla")
    ap.add_argument("--T", type=int, default=8192)
    ap.add_argument("--p0", type=int, default=0)
    ap.add_argument("--reps", type=int, default=5)
    ap.add_argument("--peak", type=float, default=81.4)
    ap.add_argument("--only", default="")
    ap.add_argument("--causal-br", action="store_true", help="p0 > 0: mask 'causal' (bottom-right) instead of the bool [T, S] mask")
    a = ap.parse_args()
    T, p0 = a.T, a.p0
    S = p0 + T
    dt = mx.bfloat16
    for name in a.cases.split(","):
        H, KV, D, sink = CASES[name]
        mx.random.seed(0)
        q = mx.random.normal((1, H, T, D)).astype(dt)
        k = mx.random.normal((1, KV, S, D)).astype(dt)
        v = mx.random.normal((1, KV, S, D)).astype(dt)
        sk = (mx.random.normal((H,)) * 2).astype(dt) if sink else None
        scale = D ** -0.5
        pairs = T * p0 + T * (T + 1) // 2
        floor = 4.0 * H * D * pairs / (a.peak * 1e12) * 1e3
        if p0 == 0 or a.causal_br:
            mask = "causal"                                                # MLX aligns it bottom-right: query t sees keys <= p0 + t
        else:
            mask = (mx.arange(S)[None, :] <= (mx.arange(T)[:, None] + p0))[None, None]
        ref = lambda: mx.fast.scaled_dot_product_attention(q, k, v, scale=scale, mask=mask, sinks=sk)  # noqa: E731
        line = f"{name:10s} H{H} KV{KV} D{D} T={T} p0={p0}: floor {floor:7.2f} ms"
        if a.only in ("", "sdpa"):
            ms = timeit(ref, a.reps)
            line += f" | sdpa {ms:8.2f} ms ({100 * floor / ms:5.1f}%)"
        if a.only in ("", "flash"):
            from kyojin_core.ext.mlx import attn_flash_pf as AF
            q3, k3, v3 = q[0], k[0], v[0]                                  # head-major, as the callers' caches hold them
            qpos = mx.arange(p0, S).astype(mx.float32)
            kpos = mx.arange(S).astype(mx.float32)
            sk2 = None if sk is None else sk.astype(mx.float32)
            if AF.supported(q3, k3, v3, None, sk2, head_major=True):
                fl = lambda: AF.attend(q3, k3, v3, qpos, kpos, scale=scale, sinks=sk2, out_dtype=dt, head_major=True)  # noqa: E731
                ms = timeit(fl, a.reps)
                err = float(mx.abs(fl().astype(mx.float32) - ref()[0].transpose(1, 0, 2).reshape(T, H * D).astype(mx.float32)).max())
                line += f" | flash {ms:8.2f} ms ({100 * floor / ms:5.1f}%) maxerr {err:.2e}"
            else:
                line += " | flash n/a"
        print(line, flush=True)
        del q, k, v


if __name__ == "__main__":
    main()
