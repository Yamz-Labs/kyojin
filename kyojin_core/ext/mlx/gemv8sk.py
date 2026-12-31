# SPDX-License-Identifier: MIT
"""One-row (decode / verify) GEMV of a one-byte stored weight (foreign formats q8_0 / fp8 / fp8b, DevPack layout): out [R, N] = x [R, K] @ w [N, K]^T, fp16 x / out,
fp32 accumulate. The in-threadgroup split-K design of gemv16: a threadgroup owns RT output rows and ALL its TPG threads split K, every thread streams 16-byte
chunks (16 weights) of the RT rows (consecutive threads = consecutive chunks: coalesced reads), the R x RT fp32 partials are reduced by simd_sum + a
threadgroup sum in the same launch (no second kernel, no atomics: deterministic, row-invariant).

Why: the stock one-byte GEMV (foreign_metal.gemv_source, 8-bit) gives a simdgroup 2 NBR output rows and walks K in serial 512-wide chunks: on the large hy4 Q8_0
linears it reads at 85-87 % of the 1052 GB/s roof, on the small ones (N * K <= ~5 M: shared-expert / routed MLPs 3072 x 1536, q_a, kv_a, indexer) at 37-49 %
(too few threadgroups for the machine, each with a long serial K loop). Rounding: fp32 sums in another order than the stock kernel (not bitwise; ~1e-3
relative at fp16 output). Generic: format + shape only; `use(dp, R)` holds the measured routing rule (microbench sweep, roofmac lin8sk bench)."""
from __future__ import annotations

import mlx.core as mx

from . import foreign_metal as FM
from . import gemv16 as G16
from . import kernels as KN


_SRC = r"""
    const uint tid = thread_position_in_threadgroup.x;
    const uint sg = tid / 32, lane = tid % 32;
    const uint n0 = threadgroup_position_in_grid.x * RT;
    const uint NV = K / 16, UPR = K / 32;
    float acc[RT][R];
    for (uint a = 0; a < RT; ++a) for (uint r = 0; r < R; ++r) acc[a][r] = 0.0f;
    const device uint4* xv = (const device uint4*)x;
    const device uint4* q4 = (const device uint4*)qs;
    for (uint j = 0; j < (NV + TPG - 1) / TPG; ++j) {
        const uint v = tid + j * TPG;
        if (NV % TPG != 0 && v >= NV) break;
        uint4 wr[RT];
        for (uint a = 0; a < RT; ++a) wr[a] = (n0 + a < N) ? q4[ulong(n0 + a) * NV + v] : uint4(0u);
        for (uint a = 0; a < RT; ++a) {
            float4 w4[4];
            @DEC@
            @SC@
            for (uint r = 0; r < R; ++r) {                    // x chunk loaded per row at use (cache-resident): registers do not grow with R
                const uint4 x0 = xv[ulong(r) * (K / 8) + 2u * v], x1 = xv[ulong(r) * (K / 8) + 2u * v + 1u];
                acc[a][r] += (dot(w4[0], float4(as_type<half4>(x0.xy))) + dot(w4[1], float4(as_type<half4>(x0.zw)))
                              + dot(w4[2], float4(as_type<half4>(x1.xy))) + dot(w4[3], float4(as_type<half4>(x1.zw)))) @MUL@;
            }
        }
    }
""" + G16._REDUCE.replace("@STORE@", "y[ulong(r) * N + n] = half(clamp(s * gs[n], -65504.0f, 65504.0f));")

_DEC_Q8 = "for (uint i = 0; i < 4; ++i) w4[i] = float4(as_type<char4>(wr[a][i]));"
# the bits of an e4m3 byte moved into a half are 2^-8 of its value (subnormals included): two bytes a lane, the 2^8 goes to the scale; no table read
_DEC_E4 = ("{ const uint4 u = wr[a]; const uint4 l = u & 0x00FF00FFu, h = (u >> 8) & 0x00FF00FFu; const uint4 lo = ((l & 0x007F007Fu) << 7) | ((l & 0x00800080u) << 8), hi = ((h & 0x007F007Fu) << 7)"
           " | ((h & 0x00800080u) << 8); for (uint i = 0; i < 4; ++i) { const half2 e = as_type<half2>(lo[i]), o = as_type<half2>(hi[i]); w4[i] = float4(e.x, o.x, e.y, o.y); } }")


def source(fmt: str) -> str:
    meta, up = fmt in FM.META8, "" if fmt == "q8_0" else " * 256.0f"
    return (_SRC.replace("@DEC@", _DEC_Q8 if fmt == "q8_0" else _DEC_E4)
            .replace("@SC@", "const float sc = (n0 + a < N) ? float(mt[ulong(n0 + a) * UPR + v / 2u])" + up + " : 0.0f;" if meta else "")
            .replace("@MUL@", "* sc" if meta else up))


def _kernel(fmt: str):
    return KN._kern(("gemv8sk", fmt), name=f"kyojin_gemv8sk_{fmt}", input_names=FM.inputs(fmt), output_names=["y"], source=source(fmt),
                    header=FM.header(fmt) if fmt != "q8_0" else "")


def gemv(dp, x2, tpg: int = 256, rt: int = 4):
    """x2 [R, K] fp16 @ (DevPack dp, one-byte format, not stacked)^T -> [R, N] fp16"""
    R, K = x2.shape
    ins = [mx.contiguous(x2), dp.qs] + ([dp.meta] if dp.fmt in FM.META8 else []) + [dp.gs]
    return _kernel(dp.fmt)(inputs=ins, template=[("R", R), ("K", K), ("N", dp.n), ("TPG", tpg), ("RT", rt)],
                           grid=(-(-dp.n // rt) * tpg, 1, 1), threadgroup=(tpg, 1, 1), output_shapes=[(R, dp.n)], output_dtypes=[mx.float16])[0]


MIN_K = 2048
# (threads, output rows of a threadgroup, largest K). fp8 / fp8b, dependent chain of distinct weights, stock GEMV or 256 x 1 with the table -> 128 x 2 with the bits, us at 1 | 4
# rows: 3072 x 4096 30.5 -> 28.7 | 35.6 -> 30.1, 6656 x 6144 141 -> 86 | 177 -> 107, 12288 x 3072 130 -> 81 | 167 -> 99, 3072 x 12288 146 -> 85 | 170 -> 103; K 16384 ties
SHAPE = {"q8_0": (256, 1, 8192), "fp8": (128, 2, 12288), "fp8b": (128, 2, 12288)}


def use(dp, R: int) -> bool:
    """routing rule from the sweep (Q8_0, compiled dependent chain, distinct weights, 1052 GB/s roof; R 1 / 4 / 8 = the stock GEMV8 rows): the stock kernel walks K
    in serial 512-wide chunks with two barriers each, so from K = 2048 the split-K launch is ahead at every measured N and R (R1: 3072 x 16384 59.3 -> 52.9 us
    = 86 -> 96 % roof, 3072 x 8192 34.0 -> 28.3, 3072 x 576 11.5 -> 9.1; R8: 3072 x 1536 20.4 -> 16.0, 8192 x 3072 56.9 -> 48.3). Below (K 1024-1536) the
    stock chunks are few and it ties or wins; at K = 16384 it loses from R 4 (R8 106.8 -> 132.6) -> stock there. One config per format for every R
    and the rule does not depend on R: a row's result does not depend on how many rows ride with it (row-invariant)."""
    return (not dp.E and dp.fmt in FM.FORMATS8 and MIN_K <= dp.k <= SHAPE[dp.fmt][2] and dp.k % 32 == 0 and 1 <= R <= 8 and mx.default_device() == mx.gpu)
