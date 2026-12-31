# SPDX-License-Identifier: MIT
"""Dense 16-bit GEMV for decode / verify rows: out [R, N] = x [R, K] @ w [N, K]^T, w fp16 or bf16 (row-major, as stored), x in w's dtype,
1 <= R <= 8, fp32 accumulate, out in w's dtype (the dtype MLX's matmul returns for the same operands).

Why: MLX's 1-row GEMV reads 14 MB fp16 attention projections at ~450-490 GB/s (45 % of the 1052 GB/s copy roof) and 1-5 MB ones at 130-290
(verify4u census, ink2 8K decode: the dense linears are the largest gap of the step). Here a threadgroup owns RT output columns and ALL its
TPG threads split K (in-threadgroup split-K): every thread streams 16-byte chunks of the RT weight rows (consecutive threads = consecutive chunks:
one coalesced 2-4 KB read per row and step), the R x RT fp32 partials are reduced by simd_sum + a threadgroup sum in the same launch
(no second kernel, no atomics: deterministic). A row's result does not depend on R (row-invariant), so 1-row and verify rows agree.
Rounding: fp32 sums in a different order than MLX's (not bitwise vs stock; ~1e-3 relative at fp16 output, same as any fp16 GEMV).
Generic: shapes and dtypes only; `use(x, w)` holds the measured routing rule (microbench sweep, tools/gemv16_bench.py)."""
from __future__ import annotations

import mlx.core as mx
from . import kernels as KN
from .metal_src import unary_text

_DT = {mx.float16: "half", mx.bfloat16: "bf16"}

_HEADER = r"""
inline void unpack8(uint4 u, thread float4& lo, thread float4& hi, half) {
    lo = float4(as_type<half4>(u.xy)); hi = float4(as_type<half4>(u.zw));
}
inline float bf(uint b) { return as_type<float>(b << 16); }
inline void unpack8(uint4 u, thread float4& lo, thread float4& hi, bfloat16_t) {
    lo = float4(bf(u.x & 0xFFFFu), bf(u.x >> 16), bf(u.y & 0xFFFFu), bf(u.y >> 16));
    hi = float4(bf(u.z & 0xFFFFu), bf(u.z >> 16), bf(u.w & 0xFFFFu), bf(u.w >> 16));
}
"""

# split-K tail shared with gemv8sk: per-simdgroup partials -> threadgroup sum of the RT x R outputs, @STORE@ writes one
_REDUCE = """\
    threadgroup float red[TPG / 32][RT * R];
    for (uint a = 0; a < RT; ++a) for (uint r = 0; r < R; ++r) {
        const float s = simd_sum(acc[a][r]);
        if (lane == 0) red[sg][a * R + r] = s;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid < RT * R) {
        const uint a = tid / R, r = tid % R, n = n0 + a;
        if (n < N) {
            float s = 0.0f;
            for (uint g = 0; g < TPG / 32; ++g) s += red[g][tid];
            @STORE@
        }
    }
"""

_SRC = r"""
    const uint tid = thread_position_in_threadgroup.x;
    const uint sg = tid / 32, lane = tid % 32;
    const uint n0 = threadgroup_position_in_grid.x * RT;
    const uint NV = K / 8;
    float acc[RT][R];
    for (uint a = 0; a < RT; ++a) for (uint r = 0; r < R; ++r) acc[a][r] = 0.0f;
    const device uint4* xv = (const device uint4*)x;
    const device uint4* wv = (const device uint4*)w;
    for (uint j = 0; j < (NV + TPG - 1) / TPG; ++j) {
        const uint v = tid + j * TPG;
        if (NV % TPG != 0 && v >= NV) break;
        float4 xl[R], xh[R];
        for (uint r = 0; r < R; ++r) unpack8(xv[ulong(r) * NV + v], xl[r], xh[r], T(0));
        uint4 wr[RT];
        for (uint a = 0; a < RT; ++a) wr[a] = (n0 + a < N) ? wv[ulong(n0 + a) * NV + v] : uint4(0);
        for (uint a = 0; a < RT; ++a) {
            float4 lo, hi;
            unpack8(wr[a], lo, hi, T(0));
            for (uint r = 0; r < R; ++r) acc[a][r] += dot(lo, xl[r]) + dot(hi, xh[r]);
        }
    }
""" + _REDUCE.replace("@STORE@", "const float v = float(T(s)); out[ulong(r) * N + n] = T(UNARY);")


MIN_N, MAX_BYTES = 128, 40 << 20


def use(x, w) -> bool:
    """routing rule from the sweep (fp16, R = 1, compiled dependent chain, distinct weights): faster than MLX's GEMV for N >= 128 output columns
    up to 40 MiB of weight (x1.3-2.3 at 1.8-28 MB, tie at 14 MB K = 3072, tie at 33.6 MB, 8600 x 2304 39.6 MB 49.3 -> 42.2 us, median of 3 runs);
    above, MLX's kernel is at ~810-870 GB/s too (ties / losses at 84 MB) and N < 128 (0.5 MB) loses -> stock there"""
    return eligible(x, w) and w.shape[0] >= MIN_N and w.nbytes <= MAX_BYTES


def eligible(x, w) -> bool:
    """operand contract (not the speed rule): GPU, x [R <= 8, K], w [N, K] 16-bit row-major, same dtype, K % 8 == 0"""
    return (mx.default_device() == mx.gpu and x.ndim == 2 and w.ndim == 2 and 1 <= x.shape[0] <= 8 and x.shape[1] == w.shape[1]
            and w.shape[1] % 8 == 0 and w.dtype in _DT and x.dtype == w.dtype)


def gemv(x, w, tpg: int = 512, rt: int = 1, act=None, limit: float = 0.0):
    """x [R, K], w [N, K] (16-bit, same dtype) -> [R, N] in w's dtype. Default (TPG, RT) = 512 x 1: the robust winner of the 1-row sweep (12 shapes
    0.1-40 MB, census/g16_r1b.json). act: a non-gated activation (metal_src.unary_text) of the rounded product, in fp32, rounded once"""
    R, K = x.shape
    N = w.shape[0]
    T = "half" if w.dtype == mx.float16 else "bfloat16_t"
    return KN._kern((act, limit), f"kyojin_gemv16_{T}" + (f"_{act}" if act else ""), "x w", "out", lambda: _SRC.replace("UNARY", unary_text("v", act, limit)), _HEADER)(inputs=[mx.contiguous(x), mx.contiguous(w)], template=[("T", w.dtype), ("R", R), ("K", K), ("N", N), ("TPG", tpg), ("RT", rt)],
                      grid=(-(-N // rt) * tpg, 1, 1), threadgroup=(tpg, 1, 1), output_shapes=[(R, N)], output_dtypes=[w.dtype])[0]
