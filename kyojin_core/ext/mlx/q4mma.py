# SPDX-License-Identifier: MIT
"""Few-row (1..8) GEMV for MLX affine 4-bit, group 64, on simdgroup_matrix: the weights are decoded ONCE per tile (half2 magic-number decode,
fma with scale and bias) and multiply all rows in one 8x8x8 MMA (C^T = W x^T, weights = A operand straight from registers), so 4..8 rows cost
about one row of decode ALU instead of MLX qmv_wide's R fp32 FMAs per weight. Row results do not depend on the number of rows (fixed k order,
padded rows are zero), 1 row included.

    xt = prep_x(x)                       # x [R, K] bf16/fp16 (R <= 8) -> half [K, 8] (transposed, zero padded); shared by every linear of the same input
    y  = q4mma(xt, w, scales, biases, R) # [R, N] in the dtype of the scales
Fragment layout of simdgroup_matrix 8x8: element 0/1 at (fm, fn)/(fm, fn+1), fm = 4 bit4(lane) + ((lane >> 1) & 3), fn = 4 bit3(lane) + 2 bit0(lane).
Lane (fm, c = fn / 2) decodes row n = fm of each of NT n-tiles: its uint4 holds k = 32c .. 32c+31 of a 128-k block; tile (q, j) pairs nibbles
j and j + 4 of word q, i.e. columns fn, fn+1 <-> k = 32c + 8q + j, +4. The B operand (x^T) row l = fm uses the same map with c = fm >> 1, e = fm & 1."""
from __future__ import annotations

import mlx.core as mx

from . import kernels as KN

_SRC = r"""
    const uint lane = thread_index_in_simdgroup;
    const uint warp = simdgroup_index_in_threadgroup;
    const uint tid = thread_position_in_threadgroup.x;
    const uint blk = threadgroup_position_in_grid.x;
    const uint fm = ((lane >> 4) & 1u) * 4u + ((lane >> 1) & 3u);
    const uint c = ((lane >> 3) & 1u) * 2u + (lane & 1u);
    const uint fn = c * 2u;
    const uint n0 = blk * (8u * NT);
    constexpr uint KB = K / 128, KW = K / 8, KG = K / 64;

    simdgroup_matrix<float, 8, 8> acc[NT];
    uint rowt[NT];
    _Pragma("clang loop unroll(full)") for (uint t = 0; t < NT; ++t) {
        acc[t] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
        rowt[t] = min(n0 + 8u * t + fm, uint(N) - 1u);
    }
    for (uint kb = warp; kb < KB; kb += WS) {
        uint4 wv[NT]; half2 s2[NT], b2[NT];
        const uint g = kb * 2u + (c >> 1);
        _Pragma("clang loop unroll(full)") for (uint t = 0; t < NT; ++t) {
            wv[t] = ((const device uint4*)(w + ulong(rowt[t]) * KW + kb * 16u))[c];
            s2[t] = half2(half(float(sc[ulong(rowt[t]) * KG + g])));
            b2[t] = half2(half(float(bi[ulong(rowt[t]) * KG + g])));
        }
        const device half* xb = xt + ulong(kb * 128u + 32u * (fm >> 1) + 4u * (fm & 1u)) * 8u + fn;
        _Pragma("clang loop unroll(full)") for (uint q = 0; q < 4; ++q) {
            _Pragma("clang loop unroll(full)") for (uint j = 0; j < 4; ++j) {
                const half2 bv = *((const device half2*)(xb + (8u * q + j) * 8u));
                simdgroup_matrix<half, 8, 8> B;
                B.thread_elements()[0] = bv.x; B.thread_elements()[1] = bv.y;
                _Pragma("clang loop unroll(full)") for (uint t = 0; t < NT; ++t) {
                    const uint u = wv[t][q];
                    const half2 h = as_type<half2>(((u >> (4u * j)) & 0x000F000Fu) | 0x64006400u) - half2(1024.0h);
                    const half2 w2 = fma(s2[t], h, b2[t]);
                    simdgroup_matrix<half, 8, 8> A;
                    A.thread_elements()[0] = w2.x; A.thread_elements()[1] = w2.y;
                    simdgroup_multiply_accumulate(acc[t], A, B, acc[t]);
                }
            }
        }
    }
    threadgroup float red[WS][8 * NT][8];
    _Pragma("clang loop unroll(full)") for (uint t = 0; t < NT; ++t) {
        red[warp][8u * t + fm][fn] = acc[t].thread_elements()[0];
        red[warp][8u * t + fm][fn + 1u] = acc[t].thread_elements()[1];
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint idx = tid; idx < 64u * NT; idx += 32u * WS) {
        const uint nl = idx >> 3, r = idx & 7u;
        if (r < MR && n0 + nl < uint(N)) {
            float v = 0.0f;
            _Pragma("clang loop unroll(full)") for (uint s = 0; s < WS; ++s) v += red[s][nl][r];
            y[ulong(r) * N + n0 + nl] = static_cast<OT>(v);
        }
    }
"""
_PREP = r"""
    const uint k = thread_position_in_grid.x;
    if (k >= uint(K)) return;
    device half4* o = (device half4*)(xt + ulong(k) * XW);
    for (uint r4 = 0; r4 < XW / 4; ++r4) {
        half v[4];
        for (uint i = 0; i < 4; ++i) { const uint r = 4 * r4 + i; v[i] = r < MR ? half(x[ulong(r) * K + k]) : half(0.0f); }
        o[r4] = half4(v[0], v[1], v[2], v[3]);
    }
"""


def _kern(name, inputs, outputs, source, header=""):
    return KN._cache.get((name,)) or KN._kern((name,), name=name, input_names=inputs, output_names=outputs, source=source, header=header)


def prep_x(x: mx.array) -> mx.array:
    """x [..., K] with at most 16 rows in total -> half [K, 8] (<= 8 rows) or [K, 16] (9..16 rows), zero padded rows."""
    K = x.shape[-1]
    R = x.size // K
    XW = 8 if R <= 8 else 16
    return _kern("kyojin_q4mma_prep", ["x"], ["xt"], _PREP)(inputs=[x.reshape(R, K)], template=[("K", K), ("MR", R), ("XW", XW)], grid=(K, 1, 1), threadgroup=(256, 1, 1),
                      output_shapes=[(K, XW)], output_dtypes=[mx.float16])[0]


def q4mma(xt: mx.array, w: mx.array, scales: mx.array, biases: mx.array, rows: int, nt: int = 4, ws: int = 4) -> mx.array:
    """y [rows, N] = x @ dequant(w).T for affine 4-bit group 64; xt = prep_x(x); rows <= 8; K % 128 == 0."""
    N, K = w.shape[0], w.shape[1] * 8
    assert K % 128 == 0 and rows <= 8 and scales.shape[1] == K // 64
    ntg = (N + 8 * nt - 1) // (8 * nt)
    return _kern("kyojin_q4mma", ["w", "sc", "bi", "xt"], ["y"], _SRC, "#include <metal_simdgroup_matrix>\n")(inputs=[w, scales, biases, xt], template=[("K", K), ("N", N), ("NT", nt), ("WS", ws), ("MR", rows), ("OT", scales.dtype)],
                     grid=(ntg * 32 * ws, 1, 1), threadgroup=(32 * ws, 1, 1), output_shapes=[(rows, N)], output_dtypes=[scales.dtype])[0]
