# SPDX-License-Identifier: MIT
"""KDA (kimi delta attention, glm5_next linear-attention layers) prompt-row kernels, vendored from V1 kyojin-mac kyojin_mlx/kda_pf.py (flag glm_kda_pf, served GLM-5.3 default):
  prework    ONE kernel: causal 4-tap conv + silu + L2 norm of q / k (+ the q scale), q / k / v written as [1, T, H, 128]; the next conv state is the last 3 input rows.
  norm_gate  ONE kernel: o_norm (rms_norm) * sigmoid(gate).
The prework and norm-gate kernels follow oMLX (Apache-2.0, https://github.com/jundot/omlx), omlx/patches/glm53_kda_prework.py (one simdgroup per row and head, four channels per
lane), as in V1. Used by backends/mlx_kda.kda for eager prompt rows ."""
from __future__ import annotations

import mlx.core as mx
from . import kernels as KN

RB = 16                    # rows per simdgroup of the prework kernel (conv window reused)

_PRE_SRC = r"""
    const uint lane = thread_position_in_threadgroup.x;
    const uint rb = threadgroup_position_in_grid.y;
    const uint lh = threadgroup_position_in_grid.z;                        // 0..H-1 q heads, H..2H-1 k heads, 2H..3H-1 v heads
    const uint S = uint(s_len);
    const bool is_q = lh < uint(H);
    const bool is_k = (lh >= uint(H)) && (lh < 2u * uint(H));
    const uint head = is_q ? lh : (is_k ? lh - uint(H) : lh - 2u * uint(H));
    const uint ch = lh * uint(D) + lane * 4;                               // first of this lane's 4 channels, in [0, 3 H D)
    float w[4][4];
    for (uint i = 0; i < 4; ++i) { for (uint t = 0; t < 4; ++t) { w[i][t] = float(conv_w[(ch + i) * 4 + t]); } }
    const uint r0 = rb * uint(RB);
    const uint r1 = min(r0 + uint(RB), S);
    T win[3][4];                                                           // inputs of rows r-3, r-2, r-1
    for (uint j = 0; j < 3; ++j) {
        const int rr = int(r0) - 3 + int(j);
        for (uint i = 0; i < 4; ++i) {
            win[j][i] = (rr < 0) ? conv_state[uint(3 + rr) * uint(C) + ch + i] : qkv[uint(rr) * uint(RS) + ch + i];
        }
    }
    for (uint r = r0; r < r1; ++r) {
        T cur[4];
        for (uint i = 0; i < 4; ++i) { cur[i] = qkv[r * uint(RS) + ch + i]; }
        T act[4];
        float sumsq = 0.0f;
        for (uint i = 0; i < 4; ++i) {
            const float acc = float(win[0][i]) * w[i][0] + float(win[1][i]) * w[i][1] + float(win[2][i]) * w[i][2] + float(cur[i]) * w[i][3];
            const T conv = T(acc);
            auto sy = 1 / (1 + metal::precise::exp(metal::abs(conv)));      // MLX Sigmoid, in the array type T (every intermediate rounded like the compiled stock silu)
            const T sg = (conv < T(0)) ? sy : 1 - sy;
            act[i] = conv * sg;
            const float f = float(act[i]);
            sumsq += f * f;
        }
        for (uint i = 0; i < 4; ++i) { win[0][i] = win[1][i]; win[1][i] = win[2][i]; win[2][i] = cur[i]; }
        const uint ob = (r * uint(H) + head) * uint(D) + lane * 4;
        if (is_q || is_k) {
            const float tv = simd_sum(sumsq);                                    // as the stock rms_norm kernel
            const float inv = metal::precise::rsqrt(tv / float(D) + consts[2]);   // the stock rms_norm (eps = 1e-6 / D): T(x * inv), then * scale in T
            for (uint i = 0; i < 4; ++i) {
                const T r = T(float(act[i]) * inv);
                if (is_q) { q_out[ob + i] = T(float(r) * consts[0]); } else { k_out[ob + i] = T(float(r) * consts[1]); }
            }
        } else {
            for (uint i = 0; i < 4; ++i) { v_out[ob + i] = act[i]; }
        }
    }
"""

_NG_SRC = r"""
    const uint lane = thread_position_in_threadgroup.x;
    const uint row = threadgroup_position_in_grid.y;
    const uint head = threadgroup_position_in_grid.z;
    const uint base = (row * uint(H) + head) * uint(D) + lane * 4;
    float xs[4];
    float sumsq = 0.0f;
    for (uint i = 0; i < 4; ++i) { xs[i] = float(y[base + i]); sumsq += xs[i] * xs[i]; }
    const float tv = simd_sum(sumsq);
    const float inv = metal::precise::rsqrt(tv / float(D) + epsv[0]);
    for (uint i = 0; i < 4; ++i) {
        const T r = T(xs[i] * inv);                                            // the stock o_norm: w * T(x * inv), both rounded
        const T nrm = T(float(norm_w[lane * 4 + i]) * float(r));
        const T zv = z[base + i];
        auto sy = 1 / (1 + metal::precise::exp(metal::abs(zv)));              // mx.sigmoid in T
        const T sg = (zv < T(0)) ? sy : 1 - sy;
        out[base + i] = nrm * sg;
    }
"""

def _consts(dtype, dim):
    """[scale^2, scale, eps] as the stock path sees them: python float scalars times a T array are rounded to T first; eps stays a float32 kernel argument"""
    sc = dim ** -0.5
    return mx.concatenate([mx.array([sc ** 2, sc], dtype=dtype).astype(mx.float32), mx.array([1e-6 / dim], dtype=mx.float32)])


def prework(qkv, conv_state, conv_w, heads, dim):
    """qkv [1, S, 3 H D] (the qkv_proj output), conv_state [1, 3, 3 H D], conv_w [3 H D, 4, 1] -> q, k, v [1, S, H, D] and the next conv state [1, 3, 3 H D]."""
    S, C = qkv.shape[1], qkv.shape[2]
    q, k, v = KN._kern(None, "kyojin_glm_kda_pre", "qkv conv_state conv_w consts s_len", "q_out k_out v_out", _PRE_SRC, "")(
        inputs=[qkv, conv_state, conv_w, _consts(qkv.dtype, dim), mx.array(S, dtype=mx.int32)],
        template=[("T", qkv.dtype), ("H", heads), ("D", dim), ("C", C), ("RS", C), ("RB", RB)],
        grid=(32, (S + RB - 1) // RB, 3 * heads), threadgroup=(32, 1, 1),
        output_shapes=[(1, S, heads, dim)] * 3, output_dtypes=[qkv.dtype] * 3)
    return q, k, v, mx.contiguous(qkv[:, S - 3:, :])


def norm_gate(y, gate, norm_w, eps, heads, dim):
    """y, gate [1, S, H, D] -> o_norm(y) * sigmoid(gate) as [1, S, H D]."""
    return KN._kern(None, "kyojin_glm_kda_normgate", "y z norm_w epsv", "out", _NG_SRC, "")(inputs=[y, gate, norm_w, mx.array([eps], dtype=mx.float32)], template=[("T", y.dtype), ("H", heads), ("D", dim)],
                            grid=(32, y.shape[1], heads), threadgroup=(32, 1, 1), output_shapes=[(1, y.shape[1], heads * dim)], output_dtypes=[y.dtype])[0]
