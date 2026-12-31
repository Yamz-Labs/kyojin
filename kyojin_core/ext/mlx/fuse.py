# SPDX-License-Identifier: MIT
"""Launch cuts for the decode step: small ops that the stock model spreads over many kernels become one kernel each, with the arithmetic of the
stock sequence (same formulas, same summation order, `fp contract(off)`), so the result is bit-identical to the unfused path. tests/test_fuse.py
compares every kernel with the stock op sequence on many random inputs (ties and extremes included).

Why: a decode token of a 40-layer model is ~5000 launches; the CPU needs ~5 us per launch (python build + encode), so on a wide GPU (M5 Ultra) the
step is CPU bound, not bandwidth bound. Every launch removed is ~5 us of the token time.

Each cut has a switch (module attribute, ENABLED turns all off) to A/B inside one process. Every kernel is row independent: a row gets
the same bits whatever the number of rows (multi-user decode and speculative verify rely on it).

  router_select   sqrt(softplus(logits)) + correction bias, top-k by (value desc, index asc), weights normalised and scaled: 14 launches -> 2
  mhc_pre_identity, mhc_post_expand   the identity-form hyper-connection around a sub-layer (split + collapse + norm; norm + expand)
  mixvec          the mHC mix vector (RMSNorm of the flattened streams, then the 2 hc linear) in one launch
"""
from __future__ import annotations

import textwrap

import mlx.core as mx
from . import kernels as KN
from .msl import tg_rms
from .rowinv import pick_ks


ENABLED = True

_HEADER = "#pragma METAL fp contract(off)\n"

# log1p of mlx/backend/metal/kernels/utils.h (Goldberg), so that softplus matches mx.logaddexp(x, 0) bit for bit
_LOG1P = r"""
inline float k_log1p(float x) {
  float xp1 = 1.0f + x;
  if (xp1 == metal::numeric_limits<float>::max()) { return metal::numeric_limits<float>::max(); }
  if (xp1 == 1.0f) { return x; }
  return x * (metal::log(xp1) / (xp1 - 1.0f));
}
"""

_ROUTER = r"""
    // one threadgroup (128 threads) per row: scores, selection key, K rounds of (min key, min index), normalised weights.
    const uint r = threadgroup_position_in_grid.x;
    const uint t = thread_position_in_threadgroup.x;
    const uint sg = simdgroup_index_in_threadgroup;
    const uint lane = thread_index_in_simdgroup;
    threadgroup float sval[E];
    threadgroup float skey[E];
    threadgroup float rk[4];
    threadgroup uint ri[4];
    threadgroup uint chosen[K];
    const float inf = metal::numeric_limits<float>::infinity();
    for (uint e = t; e < E; e += 128) {
        const float x = lg[ulong(r) * E + e];
        const float maxv = metal::max(x, 0.0f);
        const float minv = metal::min(x, 0.0f);
        float sp = (minv == -inf || maxv == inf) ? maxv : (maxv + k_log1p(metal::exp(minv - maxv)));
        if (metal::isnan(x)) { sp = metal::numeric_limits<float>::quiet_NaN(); }
        const float s = metal::precise::sqrt(sp);
        sval[e] = s;
        const float b = BIAS_EXPR;
        const float kv = -(s + b);
        // every unpicked key is < +inf (the picked mark): a NaN or -inf score ranks last (FLT_MAX, lowest id first), so each round picks a valid
        // expert even on an all-NaN row (else no compare holds, chosen = 0xffffffff -> id -1 and skey / sval indexed out of bounds); finite keys unchanged
        skey[e] = metal::isnan(kv) ? metal::numeric_limits<float>::max() : metal::min(kv, metal::numeric_limits<float>::max());
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint j = 0; j < K; ++j) {
        float bk = inf;
        uint bi = 0xffffffffu;
        for (uint e = t; e < E; e += 128) {
            const float k = skey[e];
            if (k < bk || (k == bk && e < bi)) { bk = k; bi = e; }
        }
        const float mk = simd_min(bk);
        const uint mi = simd_min(bk == mk ? bi : 0xffffffffu);
        if (lane == 0) { rk[sg] = mk; ri[sg] = mi; }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (t == 0) {
            float fk = rk[0];
            uint fi = ri[0];
            for (uint g = 1; g < 4; ++g) {
                if (rk[g] < fk || (rk[g] == fk && ri[g] < fi)) { fk = rk[g]; fi = ri[g]; }
            }
            chosen[j] = fi;
            if (fi < E) { skey[fi] = inf; }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    if (t == 0) {
        float w[K];
        float sum = 0.0f;
        for (uint j = 0; j < K; ++j) { w[j] = sval[chosen[j]]; sum += w[j]; }
        const float den = sum + par[1];
        for (uint j = 0; j < K; ++j) {
            ids[ulong(r) * K + j] = int(chosen[j]);
            const float wn = NORM ? (w[j] / den) : w[j];
            wts[ulong(r) * K + j] = wn * par[0];
        }
    }
"""


def router_select(logits: mx.array, bias: mx.array, top_k: int, norm: bool, scale: float) -> tuple[mx.array, mx.array]:
    """logits fp32 [R, E] (router matmul), bias fp32 [E] -> (ids int32 [R, K], weights fp32 [R, K]); the stock sequence
    scores = sqrt(softplus(logits)); ids = argpartition(-(scores + bias), K - 1)[:K]; w = take(scores, ids); w = w / (w.sum() + 1e-20); w * scale."""
    kern = KN._kern((), "kyojin_router_select0", "lg bias par", "ids wts",       # keyed by name: a content key would hold the two new lambdas, one kernel per call
        lambda: _ROUTER.replace("BIAS_EXPR", "bias[e]"), lambda: _HEADER + _LOG1P)
    R, E = logits.shape
    if not 0 < top_k <= E:                                                         # K rounds each pick a distinct unpicked expert: needs K <= E
        raise ValueError(f"router_select: top_k {top_k} outside 1..{E}")
    return kern(inputs=[logits, bias, _prm(scale, 1e-20)], template=[("E", E), ("K", top_k), ("NORM", bool(norm))], grid=(128 * R, 1, 1), threadgroup=(128, 1, 1),
                output_shapes=[(R, top_k), (R, top_k)], output_dtypes=[mx.int32, mx.float32])


# ------------------------------------------------------------------------------------------- mHC identity form (2 hc mix rows, no comb)
# The identity form of the hyper-connection (foreign_skeleton_hc: fn has 2 hc rows, no sinkhorn, the residual passes as is). Its seams in two
# launches around the sub-layer (the mix itself is mixvec, any T and N = 2 hc):
#   mhc_pre_identity     split (pre / post sigmoids) + collapse (_PRE's sum) [+ the sub-layer's pre rms_norm]   (stock: ~13 launches + 1 norm)
# Any stream dtype T (fp32 / fp16 / bf16), any hc (HC), any D % 4 == 0, one threadgroup of 1024 threads per row (row independent). The arithmetic is
# the stock op sequence of foreign_skeleton_hc + foreign_skeleton.Norm (fp contract off; each stock op rounds to its output dtype, the kernel
# rounds at the same points; mx.sigmoid's 1 / (1 + exp(-|z|)) form). The row reduction of the norms is the rms_looped / single-row layout of MLX
# (thread lid owns 4 lid .. 4 lid + 3 of every 4096, rounds in order, two-level simd_sum, precise rsqrt), the text of _MIXVEC.
# No clamp at the fp16 range: the stock identity path has none either.
def _collapse(indent: int, use: str) -> str:
    """This thread's elements of sum_j pre_j x_j (c, rounded to T as ct), `use` run on each."""
    return textwrap.indent(_COLLAPSE.replace("USE", use), " " * indent)


_COLLAPSE = """\
for (uint r = 0; r < ROUNDS; ++r) {
    const uint off = r * 4096 + lid * 4;
    if (off + 4 <= D) {
        for (uint i = 0; i < 4; ++i) {
            float c = 0.0f;
            for (uint j = 0; j < HC; ++j) { c += pre[j] * float(xr[j * D + off + i]); }
            const float ct = float(static_cast<T>(metal::is_same_v<T, half> ? metal::clamp(c, -65504.0f, 65504.0f) : c));
            USE
        }
    }
}
"""
_PRE_ID = r"""
    // mixes [R, 2 HC] fp32, scale [>= 2], base [2 HC], prm = [eps, magnitude, post_eps, norm_eps] fp32, x [R, HC, D] T, nw [D] T (NORM only)
    // -> y [R, D] T = T(sum_j pre_j x_j) or its rms_norm (NORM), post [R, HC] fp32
    const uint b = threadgroup_position_in_grid.y;
    const uint lid = thread_position_in_threadgroup.x;
    const uint sgi = simdgroup_index_in_threadgroup, lane = thread_index_in_simdgroup;
    threadgroup float local_sums[32];
    threadgroup float local_inv[1];
    const float s0 = scale[0], s1 = scale[1];
    float pre[HC];
    for (uint j = 0; j < HC; ++j) {
        const float z = mixes[b * 2 * HC + j] * s0 + base[j];
        const float e = 1.0f / (1.0f + metal::precise::exp(-metal::abs(z)));
        pre[j] = ((z < 0.0f) ? 1.0f - e : e) + prm[0];
    }
    if (lid < HC) {
        const float z = mixes[b * 2 * HC + HC + lid] * s1 + base[HC + lid];
        const float e = 1.0f / (1.0f + metal::precise::exp(-metal::abs(z)));
        float p = prm[1] * ((z < 0.0f) ? 1.0f - e : e);
        if (POST_EPS) { p = p + prm[0]; }
        post[b * HC + lid] = p;
    }
    const device T* xr = x + ulong(b) * HC * D;
    device T* yr = y + ulong(b) * D;
    float acc = 0.0f;
""" + _collapse(4, "if (NORM) { acc += ct * ct; } else { yr[off + i] = static_cast<T>(metal::is_same_v<T, half> ? metal::clamp(c, -65504.0f, 65504.0f) : c); }") + r"""    if (NORM) {
        acc = simd_sum(acc);
""" + tg_rms(8, "D", "prm[3]") + r"""
        const float inv = local_inv[0];
""" + _collapse(8, "yr[off + i] = static_cast<T>(float(nw[off + i]) * float(static_cast<T>(ct * inv)));") + r"""    }
"""


def _prm(*vals) -> mx.array:
    return KN.const(("prm",) + vals, lambda: mx.array(list(vals), dtype=mx.float32))


def mhc_pre_identity(x: mx.array, mixes: mx.array, scale: mx.array, base: mx.array, eps: float, magnitude: float, post_eps: bool,
                     nw: mx.array | None = None, norm_eps: float = 0.0) -> tuple[mx.array, mx.array]:
    """x [R, hc, D] stream (T), mixes [R, 2 hc] / scale / base fp32 -> (y [R, D] T, post [R, hc] fp32). y = collapse(x, pre) as T, or
    rms_norm(that, nw, norm_eps) when nw (dtype T, shape [D]) is given. Equals foreign_skeleton_hc.split (identity form) + collapse [+ Norm]."""
    R, H, D = x.shape
    norm = nw is not None
    k = KN._kern(None, "kyojin_mhc_pre_identity", "mixes scale base prm x nw", "y post", _PRE_ID, _HEADER)
    y, post = k(inputs=[mixes, scale, base, _prm(eps, magnitude, eps, norm_eps), x, nw if norm else x],
                template=[("T", x.dtype), ("HC", H), ("D", D), ("ROUNDS", -(-D // 4096)), ("NORM", norm), ("POST_EPS", bool(post_eps))],
                grid=(1024, R, 1), threadgroup=(1024, 1, 1), output_shapes=[(R, D), (R, H)], output_dtypes=[x.dtype, mx.float32])
    return y, post


# ------------------------------------------------------------------------------- mHC mix vector: RMSNorm then small linear in one launch
# one threadgroup of 1024 threads per (output o, row b):
#   phase 1 (all threads): inv = rsqrt(mean(x^2) + eps) over the K row, mlx rms_looped's element split, per-thread order and two-level simd_sum
#   phase 2 (simdgroups 0..KS-1): y[b, o] = sum_k w[o, k] * (x[k] * inv), the k order and the reduction of rowinv.rowdot (fma, fp contract off)
_MIXVEC = r"""
    const uint o = threadgroup_position_in_grid.x;
    const uint b = threadgroup_position_in_grid.y;
    const uint lid = thread_position_in_threadgroup.x;
    const uint sgi = simdgroup_index_in_threadgroup;
    const uint lane = thread_index_in_simdgroup;
    threadgroup float local_sums[32];
    threadgroup float part[KS];
    threadgroup float local_inv[1];
    const device T* xr = x + ulong(b) * K;
    float acc = 0.0f;
    for (uint r = 0; r < ROUNDS; ++r) {
        const uint off = r * 4096 + lid * 4;
        if (off + 4 <= K) {
            for (uint i = 0; i < 4; ++i) {
                const float v = float(xr[off + i]);
                acc += v * v;
            }
        }
    }
    acc = simd_sum(acc);
""" + tg_rms(4, "K", "eps[0]") + r"""
    const float inv = local_inv[0];
    if (sgi < KS) {
        const device W* wp = w + ulong(o) * K;
        float d = 0.0f;
        for (uint kk = (sgi * 32 + lane) * 8; kk < K; kk += 256 * KS) {
            float wv[8];
            for (uint j = 0; j < 8; ++j) { wv[j] = (kk + j < K) ? float(wp[kk + j]) : 0.0f; }
            for (uint j = 0; j < 8; ++j) {
                const float t = (kk + j < K) ? float(xr[kk + j]) * inv : 0.0f;
                d = fma(wv[j], t, d);
            }
        }
        const float t = simd_sum(d);
        if (lane == 0) { part[sgi] = t; }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (sgi == 0 && lane == 0) {
        float s = part[0];
        for (uint i = 1; i < KS; ++i) { s += part[i]; }
        y[ulong(b) * N + o] = s;
    }
"""
def mixvec(x: mx.array, fn: mx.array, eps: float) -> mx.array:
    """x [B, K] (fp16 / bf16 / fp32, K = hc_mult * hidden) and fn [N, K] fp32 -> [B, N] fp32, equals
    rowdot(mx.fast.rms_norm(x.astype(mx.float32), None, eps), fn); None when the shapes do not fit the kernel."""
    B, K = x.shape
    N = fn.shape[0]
    if K % 4 or K < 4096 or fn.shape[1] != K or fn.dtype != mx.float32 or x.dtype not in (mx.float16, mx.bfloat16, mx.float32):
        return None
    ks = pick_ks(K, N)
    if 32 * ks > 1024:                                                              # the rms layout needs exactly 1024 threads
        return None
    kern = KN._kern(None, "kyojin_glue_mixvec", "x w eps", "y", _MIXVEC, _HEADER)
    return kern(inputs=[x, fn, _prm(eps)], template=[("T", x.dtype), ("W", fn.dtype), ("K", K), ("N", N), ("KS", ks), ("ROUNDS", -(-K // 4096))],
                 grid=(N * 1024, B, 1), threadgroup=(1024, 1, 1), output_shapes=[(B, N)], output_dtypes=[mx.float32])[0]
