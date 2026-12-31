# SPDX-License-Identifier: MIT
"""Residual add + RMSNorm in one launch (and the routed-expert combine folded into it): the add of every sub-layer feeds the next norm."""
from __future__ import annotations

import mlx.core as mx

from . import gpu_port_glue as _gpg
from . import kernels as KN
from . import norm_fold as NF
from kyojin_core.graph.lazy_fold import _lazy_get, _lazy_put


def add_rms(x, r, norm):
    """(x + r, rms_norm(x + r)) in one launch; `norm` is an nn.RMSNorm. Falls back to the stock pair off-GPU or for odd dtypes."""
    if (
        mx.default_device() != mx.gpu
        or x.dtype not in (mx.float16, mx.bfloat16)
        or r.dtype != x.dtype
        or getattr(norm, "weight", None) is None
        or norm.weight.dtype != x.dtype
        or norm.weight.shape != (x.shape[-1],)
        or x.shape != r.shape
        or x.size == 0
    ):
        h = x + r
        return h, norm(h)
    for y, o in ((x, r), (r, x)):
        plus = _lazy_get(y, "plus")
        if plus is not None:                                   # one fp16 row out of a product that can add o itself: the norm is left to the products that read it
            h, sq = plus[0](o)
            p = (h, norm.weight, float(norm.eps), sq)
            return h, _lazy_put(NF.norm(*p), "norm", p)
    return _gpg.add_rmsnorm(x, r, norm.weight, float(norm.eps))


# The MoE block's weighted combine (sum_k score_k * y_k + sigmoid(shared gate) * shared) folded into the add + norm that follows it: the combined output is
# rounded to T (saturated on fp16) exactly as the stock combine writes it, then added to the stream; one launch and one pass less per MoE layer.
_ADDNORM_MOE_SRC = """
    // fp16 stream: the sum saturates at the fp16 range (an inf would become a NaN row at the next norm); the sum of two halves rounds once, as the stock add does
    #define SUM(a, b) static_cast<T>(is_same<T, half>::value ? clamp((float)(a) + (float)(b), -65504.0f, 65504.0f) : (float)(a) + (float)(b))
    uint row = threadgroup_position_in_grid.x;
    uint lid = thread_position_in_threadgroup.x;
    uint sl = thread_index_in_simdgroup, sg = simdgroup_index_in_threadgroup;
    uint ntg = threads_per_threadgroup.x;
    threadgroup float part[32];
    if (sg == 0) part[sl] = 0.0f;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const device T* xp = x + row * H;
    float acc = 0.0f;
    for (uint i0 = lid * 4; i0 < H; i0 += ntg * 4) {
        for (uint i = 0; i < 4; i++) {
            uint c = i0 + i;
            if (c < H) {
                float a = 0.0f;
                for (uint k = 0; k < K; k++) a = fma(float(y[(row * K + k) * H + c]), scs[row * K + k], a);     // fused multiply-adds: the combine launch's contraction
                a = fma(sgs[row], float(sh[row * H + c]), a);
                T pv = static_cast<T>(is_same<T, half>::value ? clamp(a, -65504.0f, 65504.0f) : a);
                T hv = SUM(xp[c], pv);
                hout[row * H + c] = hv;
                float f = (float)hv;
                acc += f * f;
            }
        }
    }
    acc = simd_sum(acc);
    if (sl == 0) part[sg] = acc;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (sg == 0) {
        float t = simd_sum(part[sl]);
        if (sl == 0) part[0] = metal::precise::rsqrt(t / (float)H + eps[0]);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float inv = part[0];
    for (uint i0 = lid * 4; i0 < H; i0 += ntg * 4) {
        for (uint i = 0; i < 4; i++) {
            if (i0 + i < H) {
                T hv = hout[row * H + i0 + i];             // this thread wrote the element in the first pass
                nout[row * H + i0 + i] = w[i0 + i] * static_cast<T>((float)hv * inv);
            }
        }
    }
"""


def add_rms_moe(x, pend, norm):
    """add_rms(x, combine(pend), norm) in one launch; pend = (y, scs, sgs, sh, T, K, H, lead, value). Same bits as the combine launch followed by add_rms."""
    y, scs, sgs, sh = pend.y, pend.scs, pend.sgs, pend.sh
    if x.dtype != mx.float16 or y.dtype != x.dtype or sh.dtype != x.dtype or norm.weight.dtype != x.dtype or x.ndim != 2 or x.shape[-1] != pend.H or x.shape[0] != pend.T:
        return add_rms(x, pend.value(), norm)
    kern = KN._kern(None, "kyojin_add_rms_moe", "x y scs sgs sh w eps", "hout nout", _ADDNORM_MOE_SRC, "#pragma METAL fp contract(off)\n")
    e = KN.const(("eps", norm.eps), lambda: mx.array([norm.eps], dtype=mx.float32))
    H = pend.H
    rows = x.shape[0]
    tg = min(1024, 32 * (-(-H // 128)))
    h, n = kern(inputs=[x, y, scs, sgs, sh, norm.weight, e], template=[("T", x.dtype), ("H", H), ("K", pend.K)], grid=(rows * tg, 1, 1), threadgroup=(tg, 1, 1),
                     output_shapes=[x.shape, x.shape], output_dtypes=[x.dtype, x.dtype])
    return h, n
