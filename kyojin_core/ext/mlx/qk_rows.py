# SPDX-License-Identifier: MIT
"""The q and k heads of the rows of a decode step or a verify pass (each at its own position), normalised, scaled and rotated in one launch: per head RMSNorm (with or without a weight), q times a constant, neox rotary over
the whole head (or none), with the bits of mx.fast.rms_norm, the 16-bit product and mx.fast.rope behind each other. A simdgroup owns one head: four values a lane
for the sum of squares, two rotary pairs a lane read again from device memory, so no threadgroup memory and no barrier.
M5 Ultra, 30B dense NVFP4 pack, 52 layers, ctx 1024, step by turns: 17.90 -> 17.54 ms with the sigmoid gate in the attention's last launch (engine/fused_seams.gqa_row)."""
from __future__ import annotations

import math

import mlx.core as mx

from . import kernels as KN

HEAD_MAX = 128                      # one simdgroup of four values a lane
ROWS_MAX = 128
SGN = 4                             # simdgroups per threadgroup

_SRC = r"""
    const uint lane = thread_index_in_simdgroup, h = threadgroup_position_in_grid.x * uint(SGN) + simdgroup_index_in_threadgroup;
    if (h >= uint(HQ + HK)) return;
    const bool isq = h < uint(HQ);
    const uint row = threadgroup_position_in_grid.y, at = (row * uint(isq ? HQ : HK) + (isq ? h : h - uint(HQ))) * uint(HD);
    const long xs = isq ? q_strides[1] : k_strides[1];                 // slices of one product are read where they are
    device const T* x = (isq ? q : k) + long(row) * (isq ? q_strides[0] : k_strides[0]) + long(isq ? h : h - uint(HQ)) * long(HD) * xs;
    device T* y = (isq ? yq : yk) + at;
    float acc = 0.0f;
    for (uint j = 4u * lane; j < min(4u * lane + 4u, uint(HD)); ++j) { const float v = float(x[long(j) * xs]); acc += v * v; }
    const float inv = metal::rsqrt(simd_sum(acc) / float(HD) + prm[0]);
    const T by = T(prm[1]);
    const auto unit = [&](uint j) {
      T v = T(float(x[long(j) * xs]) * inv);
      @WEIGHT@
      return SCALED && isq ? T(v * by) : v;
    };
    if (ROT) {
      constexpr uint H2 = uint(HD) / 2u;
      for (uint p = lane; p < H2; p += 32u) {
        const float th = float(pos[row]) * metal::exp2(-(float(p) / float(H2)) * prm[2]);
        const float c = metal::fast::cos(th), s = metal::fast::sin(th), a = float(unit(p)), b = float(unit(p + H2));
        y[p] = T(a * c - b * s);
        y[p + H2] = T(a * s + b * c);
      }
    } else {
      for (uint j = 4u * lane; j < min(4u * lane + 4u, uint(HD)); ++j) y[j] = unit(j);
    }
"""


def takes(q, k, head_dim: int, weights=()) -> bool:
    return (q.dtype == k.dtype and q.dtype in (mx.float16, mx.bfloat16) and q.ndim == k.ndim == 2 and 1 <= q.shape[0] == k.shape[0] <= ROWS_MAX and head_dim % 4 == 0
            and head_dim <= HEAD_MAX and q.shape[1] % head_dim == k.shape[1] % head_dim == 0 and all(w.shape == (head_dim,) and w.dtype == q.dtype for w in weights)
            and mx.default_device() == mx.gpu)


def norm_rope(q, k, pos, *, head_dim: int, eps: float, scale: float = 1.0, weights=(), base: float = 0.0):
    """q [R, HQ * hd], k [R, HK * hd], pos [R] -> the same shapes. weights: () or (q's, k's) of [hd]; base 0: no rotary"""
    w = bool(weights)
    kern = KN._kern((w,), "kyojin_qk_rows" + ("_w" if w else ""), "q k pos prm" + (" wq wk" if w else ""), "yq yk",
                    lambda: _SRC.replace("@WEIGHT@", "v = T((isq ? wq[j] : wk[j]) * v);" if w else ""), "", ensure_row_contiguous=False)
    HQ, HK = q.shape[1] // head_dim, k.shape[1] // head_dim
    prm = mx.array([eps, scale, math.log2(base) if base else 0.0], dtype=mx.float32)
    return tuple(kern(inputs=[q, k, mx.contiguous(pos.astype(mx.int32)), prm, *map(mx.contiguous, weights)], template=[("T", q.dtype), ("HQ", HQ), ("HK", HK), ("HD", head_dim), ("ROT", bool(base)),
                                                                                  ("SCALED", scale != 1.0), ("SGN", SGN)],
                      grid=(-(-(HQ + HK) // SGN) * SGN * 32, q.shape[0], 1), threadgroup=(SGN * 32, 1, 1), output_shapes=[q.shape, k.shape], output_dtypes=[q.dtype] * 2))
