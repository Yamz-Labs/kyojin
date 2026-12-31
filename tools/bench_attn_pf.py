#!/usr/bin/env python3
"""Mac prefill attention op microbench (Inkling2 relbias+sink GQA shapes by default): one chunk of T rows at position p0.

Prints ms per call for the backend op `attn_gqa_bias_sink` (global and SWA layers), the stock `mx.fast.scaled_dot_product_attention`
causal reference at the same shapes (no bias), a bf16 GEMM peak probe, and the FLOP floor of the op (QK + PV, live pairs only).
Usage: PYTHONPATH=. python tools/bench_attn_pf.py [--T 8192] [--p0 0] [--dtype bf16] [--reps 5] [--only op|sdpa|mm]
"""
from __future__ import annotations

import argparse
import time

import mlx.core as mx

from kyojin_core.backends.mlx import MLXBackend
from kyojin_core.backends.mlx_mla import FixedBiasSinkKV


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


def live_pairs(T, p0, window):
    n = 0
    for t in range(T):
        q = p0 + t
        n += min(q + 1, window) if window else q + 1
    return n


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--T", type=int, default=8192)
    ap.add_argument("--p0", type=int, default=0)
    ap.add_argument("--H", type=int, default=24)
    ap.add_argument("--KV", type=int, default=8)
    ap.add_argument("--hd", type=int, default=128)
    ap.add_argument("--ext", type=int, default=1024)
    ap.add_argument("--window", type=int, default=1024)
    ap.add_argument("--dtype", default="bf16")
    ap.add_argument("--reps", type=int, default=5)
    ap.add_argument("--peak", type=float, default=0.0, help="TF/s used for the floor (0 = the GEMM probe)")
    ap.add_argument("--only", default="")
    ap.add_argument("--nobias", action="store_true", help="flash: no rel-bias table (cost split)")
    ap.add_argument("--sweep", default="", help="list of NSG (simdgroups of 16 rows per threadgroup) for the flash kernel, e.g. 2,4")
    a = ap.parse_args()
    dt = {"bf16": mx.bfloat16, "f16": mx.float16, "f32": mx.float32}[a.dtype]
    T, H, KV, hd = a.T, a.H, a.KV, a.hd
    mx.random.seed(0)
    q = (mx.random.normal((T, H * hd)) * 0.5).astype(dt)
    k = (mx.random.normal((T, KV * hd)) * 0.5).astype(dt)
    v = mx.random.normal((T, KV * hd)).astype(dt)
    tab = (mx.random.normal((T, H, a.ext)) * 0.3).astype(mx.float32)
    sinks = mx.random.normal((T, H)).astype(mx.float32)
    pos = mx.arange(a.p0, a.p0 + T).astype(mx.int32)
    be = MLXBackend()
    peak = a.peak
    if not a.only or a.only == "mm":
        n = 8192
        A = mx.random.normal((n, n)).astype(mx.bfloat16)
        B = mx.random.normal((n, n)).astype(mx.bfloat16)
        ms = timeit(lambda: A @ B, a.reps)
        tf = 2 * n ** 3 / ms / 1e9
        print(f"gemm bf16 {n}^3: {ms:.2f} ms = {tf:.1f} TF/s")
        peak = peak or tf
    for name, glob, win in (("global", True, 0), ("swa", False, a.window)):
        pairs = live_pairs(T, a.p0, win)
        flop = 4.0 * pairs * H * hd
        floor = flop / (peak * 1e9) if peak else float("nan")
        if not a.only or a.only == "op":
            def op():
                st = FixedBiasSinkKV(a.p0 + T + 16)
                if a.p0:
                    st["k"] = mx.zeros(((win or a.p0 + T + 16), KV, hd), dtype=dt)
                    st["v"] = mx.zeros_like(st["k"])
                    st["kpos"] = mx.where(mx.arange(st["k"].shape[0]) < a.p0, mx.arange(st["k"].shape[0]), 1e9).astype(mx.float32)
                    st["last_p0"] = mx.zeros((1,), dtype=mx.int32)
                return be.attn_gqa_bias_sink(q, k, v, tab, sinks, pos, n_head=H, n_kv=KV, head_dim=hd, glob=glob,
                                             window=win, ext=a.ext, state=st)
            ms = timeit(op, a.reps)
            print(f"op {name:6s} T={T} p0={a.p0}: {ms:8.2f} ms  {flop / ms / 1e9:6.2f} TF/s  floor {floor:7.2f} ms  ({100 * floor / ms:5.1f}% of floor)")
        if not a.only or a.only in ("flash", "op"):
            from kyojin_core.ext.mlx import attn_flash_pf as AF
            nsg0 = AF.NSG
            P = min(a.p0, win) if win else a.p0
            Kf = mx.concatenate([mx.zeros((P, KV, hd), dtype=dt), k.reshape(T, KV, hd)]) if P else k.reshape(T, KV, hd)
            Vf = mx.concatenate([mx.zeros((P, KV, hd), dtype=dt), v.reshape(T, KV, hd)]) if P else v.reshape(T, KV, hd)
            posf = pos.astype(mx.float32)
            kposf = mx.concatenate([mx.arange(a.p0 - P, a.p0).astype(mx.float32), posf]) if P else posf
            q3 = q.astype(mx.float32).reshape(T, H, hd)
            tab_f = None if a.nobias else tab
            mx.eval(Kf, Vf, kposf, q3)
            ms = timeit(lambda: AF.attend(q3, Kf, Vf, posf, kposf, scale=hd ** -0.5, tab=tab_f, sinks=sinks, window=win), a.reps)
            print(f"flash {name:6s} T={T} p0={a.p0}: {ms:8.2f} ms  {flop / ms / 1e9:6.2f} TF/s  floor {floor:7.2f} ms  ({100 * floor / ms:5.1f}% of floor)")
            for cfg in filter(None, a.sweep.split(",")):
                nsg = int(cfg)
                AF.NSG = nsg
                try:
                    ms = timeit(lambda: AF.attend(q3, Kf, Vf, posf, kposf, scale=hd ** -0.5, tab=tab_f, sinks=sinks, window=win), a.reps)
                    print(f"  sweep NSG={nsg} {name}: {ms:8.2f} ms ({100 * floor / ms:5.1f}% of floor)", flush=True)
                except Exception as e:  # noqa: BLE001
                    print(f"  sweep NSG={nsg} {name}: FAIL {str(e).splitlines()[0][:120]}")
            AF.NSG = nsg0
        if not a.only or a.only == "sdpa":
            qh = q.reshape(1, T, H, hd).transpose(0, 2, 1, 3)
            kh = k.reshape(1, T, KV, hd).transpose(0, 2, 1, 3)
            vh = v.reshape(1, T, KV, hd).transpose(0, 2, 1, 3)
            if win:
                continue
            ms = timeit(lambda: mx.fast.scaled_dot_product_attention(qh, kh, vh, scale=hd ** -0.5, mask="causal"), a.reps)
            print(f"sdpa causal (no bias) T={T}: {ms:8.2f} ms  {flop / ms / 1e9:6.2f} TF/s  ({100 * floor / ms:5.1f}% of floor)")


if __name__ == "__main__":
    main()
