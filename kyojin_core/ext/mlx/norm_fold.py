# SPDX-License-Identifier: MIT
# The order of the adds of _PRODUCT follows MLX, mlx/backend/metal/kernels/gemv.h (MIT), Copyright (c) 2023-2024 Apple Inc.
"""The readers of a pending RMSNorm (graph/lazy_fold "norm": the row h, its weight, eps, and the squares of h per 128 columns that the launch of h stored) that are no
trellis product: the norm alone, and a small dense 16-bit product that computes it in its own launch. (rowinv.rowdot, the router's product, does too.) One fp16 row, a multiple of 128 columns wide.

A Metal barrier waits for every launch before it. A small product that reads the norm's output beside a trellis group that computes the norm itself needs a barrier of
its own after the long launch: it then runs alone. With the norm inside, both start together."""
from __future__ import annotations

import mlx.core as mx

from . import kernels as KN
from . import metal_src as S

_HEAD = """    const uint KD = D, warp = simdgroup_index_in_threadgroup, lane = thread_index_in_simdgroup;
    threadgroup float sq_[32];
"""
_NORM = """    const uint i = threadgroup_position_in_grid.x * 256 + warp * 32 + lane;
    if (i < KD / 4) ((device half4*)n)[i] = ((const device half4*)nw)[i] * half4(float4(((const device half4*)x)[i]) * inv_);
"""
# y [N] = m [N, D] n: MLX's one-row GEMV (gemv.h, bm1 bn8 sm1 sn32 tm4 tn4: 4 rows of m a threadgroup, simdgroup g and lane l on columns 128 g + 4 l .. + 3 of every
# 1024, fp32, the lanes summed by halves and then the simdgroups in order), n computed as it is read: the bits of the product of the stored norm
_PRODUCT = """    const uint row = min(threadgroup_position_in_grid.x * 4, uint(N) - 4);
    const device half4* mp = (const device half4*)(m + ulong(row) * KD);
    float r[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    for (uint i = warp * 32 + lane; i < KD / 4; i += 256) {
        const float4 v = float4(((const device half4*)nw)[i] * half4(float4(((const device half4*)x)[i]) * inv_));
        #pragma unroll
        for (uint t = 0; t < 4; ++t) {
            const half4 a = mp[i + t * (KD / 4)];
            r[t] += a.x * v.x; r[t] += a.y * v.y; r[t] += a.z * v.z; r[t] += a.w * v.w;
        }
    }
    threadgroup float red[8][4];
    #pragma unroll
    for (uint t = 0; t < 4; ++t) {
        for (ushort s = 16; s >= 1; s >>= 1) r[t] += simd_shuffle_down(r[t], s);
        if (lane == 0) red[warp][t] = r[t];
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (warp == 0 && lane < 4) {
        float a = red[0][lane];
        for (uint g = 1; g < 8; ++g) a += red[g][lane];
        y[row + lane] = half(a);
    }
"""


def _tag(eps: float) -> str:
    return KN.fold_key(eps)[1]


def norm(h: mx.array, w: mx.array, eps: float, sq: mx.array) -> mx.array:
    """rms_norm(h) * w [1, D] from the stored squares: no pass over h before the first output."""
    D = h.shape[-1]
    k = KN._kern(("nf_norm", eps), name=f"kyojin_norm_sq{_tag(eps)}", input_names=["x", "nw", "hsq"], output_names=["n"], source=lambda: _HEAD + S.norm_scale(eps) + _NORM)
    return k(inputs=[h, w, sq], template=[("D", D)], grid=(-(-D // 1024) * 256, 1, 1), threadgroup=(256, 1, 1), output_shapes=[h.shape], output_dtypes=[h.dtype])[0]


def product(note, m: mx.array) -> mx.array | None:
    """(rms_norm(h) * w) @ m^T [1, N] in one launch, m [N >= 4, D] fp16; note: the "norm" operands (None: nothing pending). None where the kernel does not apply."""
    if note is None or note[3] is None or m.dtype != mx.float16 or m.ndim != 2 or m.shape[0] < 4 or m.shape[1] != note[0].shape[-1]:
        return None
    h, w, eps, sq = note
    N, D = m.shape
    k = KN._kern(("nf_product", eps), name=f"kyojin_norm_gemv{_tag(eps)}", input_names=["x", "nw", "hsq", "m"], output_names=["y"], source=lambda: _HEAD + S.norm_scale(eps) + _PRODUCT)
    return k(inputs=[h, w, sq, m], template=[("D", D), ("N", N)], grid=(-(-N // 4) * 256, 1, 1), threadgroup=(256, 1, 1), output_shapes=[(1, N)], output_dtypes=[m.dtype])[0]
