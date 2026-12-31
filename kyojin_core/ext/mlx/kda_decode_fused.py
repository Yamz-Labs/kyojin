# SPDX-License-Identifier: MIT
# Adapted from oMLX (https://github.com/jundot/omlx), Apache-2.0,
# omlx/patches/mlx_vlm_glm5_next_compat/decode_kernels.py (`kda_decode_step`, `_KDA_SOURCE`): the one-dispatch KDA layer body (one 1024-thread
# threadgroup per head: short conv + SiLU, q / k norms, gate projections, vector-gated delta rule, gated output norm). Re-written here for this
# repository's layout (separate fp8 qkv GEMV and bf16 fbg_a / f_b / g_b, stock rms_norm q / k, B >= 1) and its stock rounding sites.
"""GLM-5.3 linear-attention (KDA) decode body in ONE launch (G10b).

Stock decode of a Glm5NextLinearAttention layer (L <= 8 tokens) around its two projection GEMVs is: concat of the conv state, depthwise conv, silu, a
cache slice copy, split, two rms_norm + two scalar multiplies, the fbg_a split, the f_b matmul, sigmoid(b), compute_g_safe, the gated-delta kernel,
the g_b matmul, o_norm, sigmoid, a multiply (plus dtype casts): ~20 launches. Here, after `qkv = qkv_proj(x)` and `fbg = fbg_a_proj(x)` (the stock
modules, untouched), ONE kernel per layer does

    conv (4 taps) + silu + new conv state | f_b / g_b projections of the head's 128 rows | q / k rms norms | g = exp(lb * sigmoid(exp(A_log) * (a + dt_bias))),
    beta = sigmoid(b) | the vector-gated delta rule (stock arithmetic, fp32 state in registers) | o_norm * sigmoid(gate)

and its output feeds `o_proj`. Rounding sites mirror the stock graph (conv -> T, silu -> T, rms_norm -> T, scalar multiply -> T, projection -> T,
o_norm -> norm weight dtype, sigmoid -> T, product -> T). The two small projections (K = 128) are summed per quad in a different order than MLX's gemv
(fp32 accumulate, different association): allclose, not bit equal; every token is computed independently (row invariance).
The caller (backends/mlx_kda) keeps prefill rows, masks and spec-recording caches on the op-by-op graph."""
from __future__ import annotations

import mlx.core as mx

from . import gdn_kda_src as REC
from . import kernels as KN
from . import msl as MSL


_SRC = r"""
  constexpr int CK = 4;
  constexpr int NROW = CK - 1 + TOK;
  constexpr int NP = 3 * QKV;
  const uint tid = thread_position_in_threadgroup.x;
  const uint lane = thread_index_in_simdgroup;
  const uint sg = simdgroup_index_in_threadgroup;
  const int h = int(threadgroup_position_in_grid.x);
  const int bi = int(threadgroup_position_in_grid.y);
  const device T* qkv_b = qkv + size_t(bi) * TOK * NP;
  const device T* fbg_b = fbg + size_t(bi) * TOK * FBG_W;
  const device T* cs_b = conv_state + size_t(bi) * 3 * NP;
  const device float* st_b = state_in + size_t(bi) * HEADS * DK * DK;
  device T* cso_b = conv_state_out + size_t(bi) * 3 * NP;
  device float* sto_b = state_out + size_t(bi) * HEADS * DK * DK;
  device OT* y_b = y + size_t(bi) * TOK * QKV;
  const float eps_qk = consts[0];
  const float norm_eps = consts[1];
  const float lower = consts[2];

  threadgroup T qs[TOK][DK];
  threadgroup T ks[TOK][DK];
  threadgroup T vs[TOK][DK];
  threadgroup T as_[TOK][DK];
  threadgroup T gates[TOK][DK];
  threadgroup T ys[TOK][DK];
  threadgroup float gs[TOK][DK];
  threadgroup T betas[TOK];

  // ---- 1. short conv + silu (stock: conv -> T, silu -> T) and the new conv state ----
  if (tid < uint(3 * DK)) {
    const int part = int(tid) / DK;
    const int i = int(tid) % DK;
    const int gc = part * QKV + h * DK + i;
    T win[NROW];
    for (int r = 0; r < CK - 1; r++) win[r] = cs_b[r * NP + gc];
    for (int t = 0; t < TOK; t++) win[CK - 1 + t] = qkv_b[t * NP + gc];
    const device T* w = conv_w + gc * CK;
    for (int t = 0; t < TOK; t++) {
      const T sv = static_cast<T>(ky_conv_silu<T>(w, win[t], win[t + 1], win[t + 2], win[t + 3]));
      if (part == 0) qs[t][i] = sv; else if (part == 1) ks[t][i] = sv; else vs[t][i] = sv;
    }
    for (int r = 0; r < CK - 1; r++) cso_b[r * NP + gc] = win[TOK + r];
  }

  // ---- 3a. f_b / g_b rows of this head (K = 128), one quad per row: 256 rows x 4 lanes ----
  {
    const int quad = int(tid) / 4;
    const int ql = int(tid) % 4;
    const int which = quad / DK;              // 0: f_b (a), 1: g_b (gate)
    const int i = quad % DK;
    const int row = h * DK + i;
    const device T* wl = (which == 0 ? fb_w : gb_w) + size_t(row) * 128 + ql * 32;
    float wv[32];
    for (int j = 0; j < 32; j++) wv[j] = static_cast<float>(wl[j]);
    for (int t = 0; t < TOK; t++) {
      const device T* xin = fbg_b + t * FBG_W + (which == 0 ? OFF_FA : OFF_GA) + ql * 32;
      float acc = 0.0f;
      for (int j = 0; j < 32; j++) acc += wv[j] * static_cast<float>(xin[j]);
      acc += simd_shuffle_xor(acc, 1);
      acc += simd_shuffle_xor(acc, 2);
      if (ql == 0) {
        if (which == 0) as_[t][i] = static_cast<T>(acc); else gates[t][i] = static_cast<T>(acc);
      }
    }
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);

  // ---- 2. rms_norm(q, k) (eps_qk) then the scalar scale: both rounded to T like the stock graph ----
  if (sg < uint(2 * TOK)) {
    const int t = int(sg) / 2;
    const bool is_q = (sg % 2) == 0;
    threadgroup T* row = is_q ? qs[t] : ks[t];
    float x[4];
    for (int e = 0; e < 4; e++) x[e] = static_cast<float>(row[4 * lane + e]);
    ky_qk_norm<T>(x, eps_qk, is_q ? 0.0078125f : 0.08838834764831845f);
    for (int e = 0; e < 4; e++) row[4 * lane + e] = static_cast<T>(x[e]);
  }

  // ---- 3b. g (compute_g_safe), beta = sigmoid(b) ----
  if (tid < uint(TOK * DK)) {
    const int t = int(tid) / DK;
    const int i = int(tid) % DK;
    const float ea = metal::precise::exp(a_log[h]);
    const float s1 = static_cast<float>(as_[t][i]) + dt_bias[h * DK + i];
    const float s2 = ea * s1;
    const float s3 = ky_sig(s2);
    gs[t][i] = metal::precise::exp(lower * s3);
  }
  if (tid < uint(TOK)) {
    const float bb = static_cast<float>(fbg_b[tid * FBG_W + OFF_B + h]);
    betas[tid] = static_cast<T>(ky_sig(bb));
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);

  // ---- 4. vector-gated delta rule (stock gated_delta_step_vec statements) ----
  for (int j = 0; j < DK / 32; j++) {
    const int dv_idx = int(sg) + 32 * j;
    constexpr int n_per_t = DK / 32;
    const int dk_idx = int(lane);
    float state[n_per_t];
    for (int i = 0; i < n_per_t; ++i) state[i] = st_b[(size_t(h) * DK + dv_idx) * DK + n_per_t * dk_idx + i];
    for (int t = 0; t < TOK; ++t) {
      float kv_mem = 0.0f;
      for (int i = 0; i < n_per_t; ++i) {
        const int s_idx = n_per_t * dk_idx + i;
        state[i] = state[i] * gs[t][s_idx];
        kv_mem += state[i] * static_cast<float>(ks[t][s_idx]);
      }
      kv_mem = simd_sum(kv_mem);
      const float delta = (static_cast<float>(vs[t][dv_idx]) - kv_mem) * static_cast<float>(betas[t]);
      float out = 0.0f;
      for (int i = 0; i < n_per_t; ++i) {
        const int s_idx = n_per_t * dk_idx + i;
        state[i] = state[i] + static_cast<float>(ks[t][s_idx]) * delta;
        out += state[i] * static_cast<float>(qs[t][s_idx]);
      }
      out = simd_sum(out);
      if (lane == 0) ys[t][dv_idx] = static_cast<T>(out);
      if (SPEC != 0 && t + 1 < TOK) {      // speculative verify: the post-token state of every row but the last (the cache keeps them for a partial accept)
        for (int i = 0; i < n_per_t; ++i) inter[((((size_t(bi) * (TOK - 1) + size_t(t)) * HEADS + size_t(h)) * DK + size_t(dv_idx)) * DK) + n_per_t * dk_idx + i] = state[i];
      }
    }
    for (int i = 0; i < n_per_t; ++i) sto_b[(size_t(h) * DK + dv_idx) * DK + n_per_t * dk_idx + i] = state[i];
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);

  // ---- 5. o_norm (rms_norm with weight) * sigmoid(gate) ----
  if (sg < uint(TOK)) {
    const int t = int(sg);
    float x[4];
    for (int e = 0; e < 4; e++) x[e] = static_cast<float>(ys[t][4 * lane + e]);
    const float r = ky_rinv(x, norm_eps);
    for (int e = 0; e < 4; e++) {
      const int c = 4 * lane + e;
      const float wx = static_cast<float>(static_cast<WT>(static_cast<float>(norm_w[c]) * (x[e] * r)));
      const float gf = static_cast<float>(gates[t][c]);
      const float gsg = static_cast<float>(static_cast<T>(ky_sig(gf)));
      y_b[t * QKV + h * DK + c] = static_cast<OT>(wx * gsg);
    }
  }
"""

_W_DENSE = """    const device T* wl = (which == 0 ? fb_w : gb_w) + size_t(row) * 128 + ql * 32;
    float wv[32];
    for (int j = 0; j < 32; j++) wv[j] = static_cast<float>(wl[j]);
"""
# q8_0 small projections as stored (DevPack: qs = the int8 codes as uint32 [N, 32], mt = one fp16 scale per 32-block [N, 4], gs = a float per row): the
# quad lane's 32 columns are exactly one block, so its weights are code * scale * row scale in fp32 (the exact stored values, no resident copy).
_W_Q8 = """    const device char* wl = (const device char*)(which == 0 ? fb_qs : gb_qs) + size_t(row) * 128 + ql * 32;
    const float s8 = which == 0 ? static_cast<float>(fb_mt[row * 4 + ql]) * fb_gs[row] : static_cast<float>(gb_mt[row * 4 + ql]) * gb_gs[row];
    float wv[32];
    for (int j = 0; j < 32; j++) wv[j] = static_cast<float>(wl[j]) * s8;
"""
assert _SRC.count(_W_DENSE) == 1


MS_SLOTS = 8        # sessions of one launch over separate states: 13 + 2 buffers with the q8 projections, + 2 per session = Metal's 31
_CONSTS = ("eps_qk", "norm_eps", "lower")


def _sessions_src(src, K, consts):
    """batch row bi reads its own [1, H, 128, 128] array si<bi> and writes so<bi>; the constants are in the source (their buffer is a session's)"""
    def put(src, old, new):
        assert src.count(old) == 1, old
        return src.replace(old, new)
    for i, (name, v) in enumerate(zip(_CONSTS, consts)):
        src = put(src, f"const float {name} = consts[{i}];", f"const float {name} = {float(v)!r}f;")
    src = put(src, "state_in + size_t(bi) * HEADS * DK * DK", MSL.pick("si", K, cond="bi == {}"))
    return put(src, "state_out + size_t(bi) * HEADS * DK * DK", MSL.pick("so", K, cond="bi == {}")).replace("if (SPEC != 0 && t + 1 < TOK) {", "if (false) {").replace("inter[", "sto_b[")


def _kernel(q8=False, K=0, consts=()):
    """K = 0: state [B, H, 128, 128] in and out. K > 0: B = K sessions, each state in its own buffer."""
    w_in = ["fb_qs", "fb_mt", "fb_gs", "gb_qs", "gb_mt", "gb_gs"] if q8 else ["fb_w", "gb_w"]
    src = lambda: _SRC.replace(_W_DENSE, _W_Q8) if q8 else _SRC                                    # noqa: E731
    name, head = "kyojin_glm_kda_dec" + ("_q8" if q8 else ""), ["qkv", "fbg", "conv_w", "conv_state"]
    if K:
        return KN._kern((q8, K, consts), f"{name}_ms{K}", head + [f"si{i}" for i in range(K)] + ["a_log", "dt_bias", "norm_w"] + w_in,
                        ["y", "conv_state_out"] + [f"so{i}" for i in range(K)], lambda: _sessions_src(src(), K, consts), REC.HEADER)
    return KN._kern(q8, name, head + ["state_in", "a_log", "dt_bias", "norm_w"] + w_in + ["consts"], "y conv_state_out state_out inter", src, REC.HEADER)


def kda_decode(qkv, fbg, conv_w, conv_state, state, a_log, dt_bias, norm_w, fb_w, gb_w, consts, *, heads, out_dtype, steps=False):
    """qkv [B, T, 3 * H * 128], fbg [B, T, 320] -> y [B, T, H * 128] (out_dtype), new conv state [B, 3, 3HD], new recurrent state [B, H, 128, 128] fp32.
    steps=True (speculative verify, T > 1): a fourth output, the post-token states of rows 0 .. T - 2, [B, T - 1, H, 128, 128] fp32 (what the stock kernel's state_steps returns).
    state: one array, or the list of B <= MS_SLOTS sessions' own [1, H, 128, 128] arrays (the new state is a list then). consts: (q / k eps, norm eps, lower bound).
    fb_w / gb_w: dense [H * 128, 128] in the qkv dtype, or both q8_0 as stored: (qs uint32 [H * 128, 32], mt fp16 [H * 128, 4], gs fp32 [H * 128])."""
    B, T, NP = qkv.shape
    P = heads * 128
    spec = bool(steps) and T > 1
    q8 = isinstance(fb_w, tuple)
    w_in = list(fb_w) + list(gb_w) if q8 else [fb_w, gb_w]
    own = list(state) if isinstance(state, (list, tuple)) else None
    if own is not None:
        assert len(own) == B <= MS_SLOTS and not spec
        kern, inputs = _kernel(q8, B, tuple(consts)), [qkv, fbg, conv_w, conv_state, *own, a_log, dt_bias, norm_w, *w_in]
        states, dts = [(1, heads, 128, 128)] * B, [mx.float32] * B
    else:
        kern, inputs = _kernel(q8), [qkv, fbg, conv_w, conv_state, state, a_log, dt_bias, norm_w, *w_in, mx.array(consts, dtype=mx.float32)]
        states, dts = [(B, heads, 128, 128), (B, T - 1, heads, 128, 128) if spec else (1,)], [mx.float32] * 2
    out = kern(
        inputs=inputs,
        template=[("T", qkv.dtype), ("WT", norm_w.dtype), ("OT", out_dtype), ("TOK", T), ("DK", 128), ("QKV", P), ("HEADS", heads),
                  ("FBG_W", fbg.shape[-1]), ("OFF_FA", 0), ("OFF_B", 128), ("OFF_GA", 128 + heads), ("SPEC", 1 if spec else 0)],
        grid=(1024 * heads, B, 1), threadgroup=(1024, 1, 1),
        output_shapes=[(B, T, P), (B, 3, NP), *states],
        output_dtypes=[out_dtype, qkv.dtype, *dts])
    return (out[0], out[1], list(out[2:])) if own is not None else out[: 4 if spec else 3]
