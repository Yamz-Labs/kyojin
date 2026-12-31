# SPDX-License-Identifier: MIT
"""fp32 multi-row GEMVs of the decode / verify step: out [R, N] = x [R, K] @ w[N, K]^T (x fp32, fp32 accumulate, fp32 out), one or two weights in ONE launch, each
weight row read ONCE for all R rows: `gemv_rows` (fp32 weight, 2 <= R <= 8) and `gemv_dual` (two weights of one shape in their stored bf16 / f16 / f32, 1 <= R <= 8).

Why: MLX's fp32 matmul at M = 2..8 takes the GEMM path (measured 150-220 us for the 512 x 4096 compressor projection of ERNIE, against 48 us for the one-row GEMV and an 8 us read floor), so a verify step
(MTP rows) paid 3-4x the single-row step in every swa_pool layer; and that compressor read two fp32 copies of a bf16 [512, 4096] pair (8.4 MB each) with two launches. One simdgroup per output column
(float4 strides over K, R accumulators per weight, simd_sum). Generic: shapes and dtypes only. The fp32 values of a bf16 / f16 weight are exact; the fp32 sum order differs from MLX's (1e-7 relative).
Row-invariant: a row's value does not depend on R."""
from __future__ import annotations

import mlx.core as mx
from . import kernels as KN

ENABLE = True                  # the two-weight form
NSG = 4


def _source(nw: int) -> str:
    """The kernel over `nw` weights w0.. (dtype WT) -> out0.. ."""
    def each(line: str, indent: int = 4) -> str:
        return "".join(" " * indent + line.replace("#", str(j)) + "\n" for j in range(nw))

    return ("""
    const uint sg = simdgroup_index_in_threadgroup;
    const uint lane = thread_index_in_simdgroup;
    const uint n = threadgroup_position_in_grid.x * NSG + sg;
    if (n >= N) return;
""" + each("const device WT* a# = w# + ulong(n) * K;") + each("float acc#[R];")
            + "    for (uint r = 0; r < R; ++r) {\n" + each("acc#[r] = 0.0f;", 8) + "    }\n"
            + "    for (uint i = lane * 4; i < K; i += 128) {\n"
            + each("const float4 v# = float4(float(a#[i]), float(a#[i + 1]), float(a#[i + 2]), float(a#[i + 3]));", 8)
            + "        for (uint r = 0; r < R; ++r) {\n            const float4 xv = *((const device float4*)(x + ulong(r) * K + i));\n"
            + each("acc#[r] += dot(v#, xv);", 12) + "        }\n    }\n    for (uint r = 0; r < R; ++r) {\n"
            + each("const float s# = simd_sum(acc#[r]);", 8) + each("if (lane == 0) out#[ulong(r) * N + n] = s#;", 8) + "    }\n")


def _launch(name: str, x, weights: tuple) -> list:
    R, K = x.shape
    N, nw = weights[0].shape[0], len(weights)
    kern = KN._kern((name, nw), name, "x w0 w1" if nw == 2 else "x w0", "out0 out1" if nw == 2 else "out0", lambda: _source(nw), "")
    return kern(inputs=[mx.contiguous(a) for a in (x, *weights)], template=[("WT", weights[0].dtype), ("R", R), ("K", K), ("N", N), ("NSG", NSG)],
                grid=(-(-N // NSG) * NSG * 32, 1, 1), threadgroup=(NSG * 32, 1, 1), output_shapes=[(R, N)] * nw, output_dtypes=[mx.float32] * nw)


def _fits(x, w, rows: int) -> bool:
    return (mx.default_device() == mx.gpu and x.ndim == 2 and w.ndim == 2 and rows <= x.shape[0] <= 8 and x.shape[1] == w.shape[1] and w.shape[1] % 4 == 0
            and x.dtype == mx.float32)


def supported(x, w0, w1=None) -> bool:
    """`gemv_rows(x, w0)`, or with `w1` `gemv_dual(x, w0, w1)`, takes these arrays."""
    if w1 is None:
        return _fits(x, w0, 2) and w0.dtype == mx.float32
    return ENABLE and _fits(x, w0, 1) and w0.shape == w1.shape and w0.dtype == w1.dtype and w0.dtype in (mx.bfloat16, mx.float16, mx.float32)


def gemv_rows(x, w):
    """x [R, K] f32, w [N, K] f32 (row-major) -> [R, N] f32"""
    return _launch("kyojin_gemv_rows32", x, (w,))[0]


def gemv_dual(x, w0, w1):
    """x [R, K] f32; w0, w1 [N, K] row-major -> ([R, N] f32, [R, N] f32)"""
    o = _launch("kyojin_gemv_dual", x, (w0, w1))
    return o[0], o[1]
