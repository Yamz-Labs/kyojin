#!/usr/bin/env python3
# SPDX-License-Identifier: MIT
"""Dense prefill GEMM microbench at real shapes (synthetic tensors, no model): fp16 matmul vs nvfp4 qmm vs the int8 NAX path (foreign_pfi8: quant_rows
activations + per-call weight re-grid + gemm_i8), with the int8 result's relative rms error against the fp16 product. One JSON line.
usage: PYTHONPATH=. python tools/bench_dense_pf.py [--rows 8192] [--shapes 5120x17408,17408x5120]  (KxN)"""
import argparse, json, time
import mlx.core as mx
from kyojin_core.ext.mlx import foreign_pfi8 as PI8, foreign_pfq8 as Q8


def tm(fn, reps):
    for _ in range(2):
        mx.eval(fn())
    ts = []
    for _ in range(reps):
        mx.synchronize(); t0 = time.perf_counter(); mx.eval(fn()); mx.synchronize(); ts.append(time.perf_counter() - t0)
    return sorted(ts)[len(ts) // 2] * 1e3


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--rows", type=int, default=8192)
    ap.add_argument("--shapes", default="5120x17408,17408x5120")
    ap.add_argument("--reps", type=int, default=8)
    a = ap.parse_args()
    M = a.rows
    res = {"rows": M, "shapes": {}}
    for sh in a.shapes.split(","):
        K, N = (int(v) for v in sh.split("x"))
        fl = 2.0 * M * K * N
        x = (mx.random.normal((M, K)) * 0.5).astype(mx.float16)
        w = (mx.random.normal((N, K)) * 0.02).astype(mx.float16)
        x[:, 7] = x[:, 7] * 40                          # one outlier channel, as in real residual streams
        mx.eval(x, w)
        wq, ws = mx.quantize(w, mode="nvfp4")[:2]; mx.eval(wq, ws)
        r = {}
        r["nvfp4_qmm_ms"] = tm(lambda: mx.quantized_matmul(x, wq, ws, None, transpose=True, mode="nvfp4"), a.reps)
        ref = (x @ w.T).astype(mx.float32)
        for qb in (0, 128, 64):
            tag = f"i8_qb{qb}" if qb else "i8_v1"
            xi, xs = Q8.quant_rows(x, qb or PI8.BK)
            w8, w8s = PI8.weights(type("D", (), {"n": N, "k": K, "fmt": "dense", "w": w})(), qb); mx.eval(xi, xs, w8, w8s)
            r[f"{tag}_gemm_ms"] = tm(lambda: PI8.gemm_i8(xi, xs, w8, w8s, qb or PI8.BK, qb or PI8.BK), a.reps)
            r[f"{tag}_full_ms"] = tm(lambda: PI8.gemm_i8(*Q8.quant_rows(x, qb or PI8.BK), *PI8.weights(type("D", (), {"n": N, "k": K, "fmt": "dense", "w": w})(), qb),
                                                         qb or PI8.BK, qb or PI8.BK), a.reps)
            y8 = PI8.gemm_i8(xi, xs, w8, w8s, qb or PI8.BK, qb or PI8.BK).astype(mx.float32)
            r[f"{tag}_rel_rms"] = round(float(mx.sqrt(mx.mean((y8 - ref) ** 2)) / mx.sqrt(mx.mean(ref ** 2))), 5)
        for k_ in list(r):
            if k_.endswith("_ms"):
                r[k_.replace("_ms", "_tf")] = round(fl / (r[k_] * 1e-3) / 1e12, 1)
                r[k_] = round(r[k_], 2)
        res["shapes"][sh] = r
    print(json.dumps(res))


if __name__ == "__main__":
    main()
