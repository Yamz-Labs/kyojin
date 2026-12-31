# SPDX-License-Identifier: MIT
"""GLM-5.3 mHC glue at decode, two launches per branch (G3b).

Stock decode (L = 1) of one hyper-connection branch is: astype fp32, rms_norm of the 4 streams, the [24, 4H] mix GEMV (rowdot), the sinkhorn + collapse
kernel, the input RMSNorm of the branch, [branch], then the compiled expand (post * out + comb^T @ residual: a multiply, a matmul, an add, two casts).
About ten launches per branch, ~20 per layer, ~900 per token, almost all of them tiny.

Here a branch is
    B  (`_B`)  one threadgroup per token: reduces the partial sums handed over by the previous kernel, mixes = dots * rsqrt(mean(x^2) + eps),
               pre / post / comb (sigmoid, softmax, 20 sinkhorn iterations in simdgroup 0), collapse of the 4 streams with pre, RMSNorm of the
               collapsed row with the branch's input norm weight -> the branch input, plus post / comb for the expand;
    [branch]
    A  (`_A`)  the expand (the new 4 streams in the model dtype) FUSED with the partial sums the NEXT branch's B needs: for every (stream, 64-wide chunk) a
               threadgroup produces x_new, rounds it to the model dtype, and reduces sum(x^2) and the 24 dot products with the next branch's mix weight.
So the glue is 2 launches per branch (the first branch of a pass: a partial-sums-only A, no expand; the last branch: expand only).

Exactness: sinkhorn / sigmoid / softmax are the stock kernel's arithmetic (fp32, metal::fast::exp). The mix is dot(x, fn) * rsqrt(mean(x^2) + eps) instead
of dot(x * rsqrt, fn): same value up to fp32 rounding (1e-7 relative). Every token is reduced independently in a fixed order, so a row has the same bits
alone or in a batch of rows (row invariance)."""
from __future__ import annotations

import functools
import textwrap

import mlx.core as mx

from . import kernels as KN
from . import msl as MSL


CW = 64                                                                 # hidden positions per A threadgroup (4 streams x 64 = 256 threads)
NPART = 25                                                              # sum(x^2) + 24 dot products

_SRC_A = r"""
    const uint tid = thread_position_in_threadgroup.x;
    const uint lane = thread_index_in_simdgroup, sg = simdgroup_index_in_threadgroup;
    const uint c = threadgroup_position_in_grid.x, tok = threadgroup_position_in_grid.y;
    constexpr uint K = 4 * H, NC = H / 64;
    const uint s = tid >> 6, h = c * 64 + (tid & 63);
    float v;
    EXPAND_BODY
    threadgroup float red[8 * 25];
    float acc[25];
    NEXT_BODY
"""

_EXPAND = r"""
    const device float* pcp = pc + tok * 20;
    float y = pcp[s] * float(o[tok * H + h]);
    for (uint j = 0; j < 4; ++j) y += pcp[4 + j * 4 + s] * float(x[(tok * 4 + j) * H + h]);
    const T yt = static_cast<T>(metal::is_same_v<T, half> ? metal::clamp(y, -65504.0f, 65504.0f) : y);
    xn[(tok * 4 + s) * H + h] = yt;
    v = float(yt);
"""
_NOEXPAND = r"""
    v = float(x[(tok * 4 + s) * H + h]);
"""
_NEXT = r"""
    acc[0] = v * v;
    for (uint j = 0; j < 24; ++j) acc[1 + j] = v * fn[j * K + s * H + h];
    for (uint i = 0; i < 25; ++i) {
        const float r = simd_sum(acc[i]);
        if (lane == 0) red[sg * 25 + i] = r;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid < 25) {
        float t = 0.0f;
        for (uint g = 0; g < 8; ++g) t += red[g * 25 + tid];
        part[(tok * NC + c) * 25 + tid] = t;
    }
"""


@functools.lru_cache(maxsize=None)
def _kernel_a(expand: bool, nxt: bool):
    src = _SRC_A.replace("EXPAND_BODY", _EXPAND if expand else _NOEXPAND).replace("NEXT_BODY", _NEXT if nxt else "")
    ins = (["o", "pc"] if expand else []) + ["x"] + (["fn"] if nxt else [])
    outs = (["xn"] if expand else []) + (["part"] if nxt else [])
    if not nxt:
        src = src.replace("threadgroup float red[8 * 25];", "").replace("float acc[25];", "")
    return KN._kern(None, f"kyojin_glm_hc_a{int(expand)}{int(nxt)}", ins, outs, src, "")


# comb: sinkhorn (msl) of one token's 4x4 matrix over a simdgroup (lanes 0-3 hold a row each)
SINKHORN = ('''    float4 v = (float4(mixv[8 + llane * 4], mixv[9 + llane * 4], mixv[10 + llane * 4], mixv[11 + llane * 4]) * comb_scale
                 + *(const device float4*)(base + 8 + llane * 4)) * active;
''' + MSL.sinkhorn(4) + '''
    if (lane < 4u) *(device float4*)(pc + tok * 20 + 4 + lane * 4) = r;
''')

_SRC_B = r"""
    const uint tid = thread_position_in_threadgroup.x;
    const uint lane = thread_index_in_simdgroup, sg = simdgroup_index_in_threadgroup;
    const uint tok = threadgroup_position_in_grid.x;
    constexpr uint K = 4 * H, NC = H / 64, NV = H / 1024;
    constexpr float EPS = EPS_INT * 1e-9f;
    constexpr float NEPS = NEPS_INT * 1e-9f;
    threadgroup float red[8 * 25];
    threadgroup float tot[25];
    threadgroup float mixv[24];
    threadgroup float pre_s[4];
    threadgroup float wsum[8];

    // 1. the partial sums of the previous kernel, fixed order
    if (tid < 200) {
        const uint j = tid % 25, g = tid / 25;
        float a = 0.0f;
        for (uint cc = g; cc < NC; cc += 8) a += part[(tok * NC + cc) * 25 + j];
        red[g * 25 + j] = a;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid < 25) {
        float t = 0.0f;
        for (uint g = 0; g < 8; ++g) t += red[g * 25 + tid];
        tot[tid] = t;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const float rs = metal::precise::rsqrt(tot[0] / float(K) + MEPS);
    if (tid < 24) mixv[tid] = tot[1 + tid] * rs;
    threadgroup_barrier(mem_flags::mem_threadgroup);

    // 2. pre / post / comb (the stock sinkhorn kernel's arithmetic), simdgroup 0
    if (sg == 0) {
        const float pre_scale = scale[0], post_scale = scale[1], comb_scale = scale[2];
        const float active = (lane < 4u) ? 1.0f : 0.0f;
        const uint llane = metal::min(lane, 3u);
        float pre_z = mixv[llane] * pre_scale + base[llane];
        float post_z = mixv[4 + llane] * post_scale + base[4 + llane];
        float pre_v = 1.0f / (1.0f + metal::fast::exp(-pre_z)) + EPS;
        float post_v = 2.0f / (1.0f + metal::fast::exp(-post_z));
        if (lane < 4u) {
            pre_s[lane] = pre_v;
            pc[tok * 20 + lane] = post_v;
        }
""" + textwrap.indent(SINKHORN, "    ") + r"""    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    // 3. collapse of the 4 streams with pre (rounded to the model dtype, as the stock kernel's output), sum of squares of the rounded row
    const float p0 = pre_s[0], p1 = pre_s[1], p2 = pre_s[2], p3 = pre_s[3];
    float4 col[NV];
    float ss = 0.0f;
    for (uint i = 0; i < NV; ++i) {
        const uint h4 = tid + i * 256;
        const device vec<T, 4>* xp = (const device vec<T, 4>*)(x + tok * 4 * H) + h4;
        float4 a = p0 * float4(xp[0]);
        a = metal::fma(float4(p1), float4(xp[H / 4]), a);
        a = metal::fma(float4(p2), float4(xp[2 * (H / 4)]), a);
        a = metal::fma(float4(p3), float4(xp[3 * (H / 4)]), a);
        a = float4(vec<T, 4>(a));
        col[i] = a;
        ss += a.x * a.x + a.y * a.y + a.z * a.z + a.w * a.w;
    }
    ss = simd_sum(ss);
    if (lane == 0) wsum[sg] = ss;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float t = 0.0f;
    for (uint g = 0; g < 8; ++g) t += wsum[g];
    const float nrm = metal::precise::rsqrt(t / float(H) + NEPS);

    // 4. the branch's input RMSNorm (mlx rms_norm: w * T(x * nrm))
    for (uint i = 0; i < NV; ++i) {
        const uint h4 = tid + i * 256;
        const vec<T, 4> q = vec<T, 4>(col[i] * nrm);
        const vec<T, 4> w4 = ((const device vec<T, 4>*)nw)[h4];
        ((device vec<T, 4>*)xo)[tok * (H / 4) + h4] = w4 * q;
    }
"""


@functools.lru_cache(maxsize=None)
def _kernel_b():
    src = _SRC_B.replace("MEPS", "NEPS")
    return KN._kern(None, "kyojin_glm_hc_b", "x part scale base nw", "xo pc", src, "")


def partials(x, fn):
    """The partial sums of x (a stream state, no expand) against mix weight fn: [T, H/64, 25]."""
    B, L, _, H = x.shape
    T = B * L
    return _kernel_a(False, True)(inputs=[x, fn], template=[("T", x.dtype), ("H", H)], grid=((H // CW) * 256, T, 1), threadgroup=(256, 1, 1),
                                   output_shapes=[(T, H // CW, NPART)], output_dtypes=[mx.float32])[0]


def _norm_w(w, dt):
    """The branch norm weight in the activation dtype."""
    return w if w.dtype == dt else w.astype(dt)


def pre(x, part, hc, norm_w, norm_eps):
    """B: (branch input [B, L, H] in x dtype, post/comb [T, 20] fp32)."""
    B, L, _, H = x.shape
    T = B * L
    xo, pc = _kernel_b()(inputs=[x, part, hc.scale, hc.base, _norm_w(norm_w, x.dtype)],
                         template=[("T", x.dtype), ("H", H), ("ITERS", hc.sinkhorn_iters), ("EPS_INT", round(hc.hc_eps / 1e-9)), ("NEPS_INT", round(norm_eps / 1e-9))],
                         grid=(T * 256, 1, 1), threadgroup=(256, 1, 1), output_shapes=[(B, L, H), (T, 20)], output_dtypes=[x.dtype, mx.float32])
    return xo, pc


def expand(out, x, pc, fn_next):
    """A: the new streams [B, L, 4, H] (and the partial sums against fn_next, or None)."""
    B, L, _, H = x.shape
    T = B * L
    nxt = fn_next is not None
    k = _kernel_a(True, nxt)
    shapes = [x.shape] + ([(T, H // CW, NPART)] if nxt else [])
    dts = [x.dtype] + ([mx.float32] if nxt else [])
    r = k(inputs=[out, pc, x] + ([fn_next] if nxt else []), template=[("T", x.dtype), ("H", H)], grid=((H // CW) * 256, T, 1), threadgroup=(256, 1, 1),
          output_shapes=shapes, output_dtypes=dts)
    return (r[0], r[1]) if nxt else (r[0], None)
