# SPDX-License-Identifier: MIT
"""Generic Metal sampling kernels (MLX): Gumbel-Max top_k/top_p/min_p sampling of one row, and Leviathan rejection of point-mass drafts.

Two devices, one row draw (filter the row, then Gumbel-argmax over the kept ids):
- `sample_1row(logits, sp, key)`: one [.., V] logits row -> [1] uint32 token. For V >= 8192 the scan is split over 64
  threadgroups (max -> logit histogram -> candidate gather -> rank/gumbel final, fast route 1 when the nucleus/top-k fits a
  shortlist, exact radix-descent route 2 otherwise); smaller vocabularies use the 1-TG `reject` kernel with one row.
- `reject(logits, draft_ids, sp, keys)`: the draw of every row [rows, V] in one kernel, one threadgroup per row -> [rows, 2]
  uint32 (`accept_flag, tok_id`). With a point-mass draft the target argmax equals the draft iff the draft is accepted,
  otherwise it is the residual draw: no probabilities on the host or device. The last row is the bonus row. Stochastic draft
  rows take the host rule (spec.sampler.host_row). Kernel math follows an MIT-licensed Gumbel-Max blueprint (attribution by shape).
A row with no logit above -inf (all NaN / -inf) draws 0xFFFFFFFF (graph/token_guard.NO_TOKEN), never token 0.
Zero model branches, zero knobs; generic by (vocab, rows, dtype); Metal only (caller checks `mx.metal.is_available()`).
"""
from __future__ import annotations

import textwrap
import math

import mlx.core as mx
import numpy as np

from kyojin_core.engine.sampler_params import law

from . import kernels as KN

__all__ = ["sample_1row", "reject", "FAST_MIN_V", "FAST_NG"]
FAST_MIN_V = 8192
FAST_NG = 64
_REJECT_TG = 1024
REJECT_ROWS = 16                                     # rows one `reject` launch takes

_HEADER = r"""
static inline uint kj_float_key(float x) {
  const uint u = as_type<uint>(x);
  return (u & 0x80000000u) ? ~u : (u ^ 0x80000000u);
}
static inline float kj_draw_unkey(uint k) {
  return as_type<float>((k & 0x80000000u) ? (k ^ 0x80000000u) : ~k);
}
static inline float kj_draw_val(float raw, float inv_t) {
  if (!(raw == raw)) return -INFINITY;
  if (raw == INFINITY) return as_type<float>(0x7f7fffffu);
  const float x = raw * inv_t;
  if (x == 0.0f) return 0.0f;
  return metal::min(x, as_type<float>(0x7f7ffffeu));
}
static inline uint kj_draw_mix(uint h) {
  h ^= h >> 16; h *= 0x7FEB352Du; h ^= h >> 15; h *= 0x846CA68Bu; h ^= h >> 16;
  return h;
}
static inline float kj_draw_gumbel(uint id, uint k0, uint k1) {
  const uint h = kj_draw_mix(kj_draw_mix(id * 0x9E3779B1u + k0) + k1);
  const float u = (float(h >> 9) + 0.5f) * 1.1920928955078125e-7f;
  return -metal::precise::log(-metal::precise::log(u));
}
static inline uint kj_draw_bin(float m, float v) { return uint(metal::min(m - v, 31.0f)); }
// a lane keeps (score s, id i): the larger score wins, then the smaller id; 0xFFFFFFFF = no id
static inline void kj_take(float s, uint i, thread float& best, thread uint& bi) {
  if (i != 0xFFFFFFFFu && (bi == 0xFFFFFFFFu || s > best || (s == best && i < bi))) { best = s; bi = i; }
}
static inline void kj_fold(threadgroup const float* s, threadgroup const uint* i, uint n, thread float& best, thread uint& bi) {
  for (uint g = 0u; g < n; ++g) kj_take(s[g], i[g], best, bi);
}
// (top score, lowest id holding it) of a simdgroup's lanes
#define SD_PUBLISH(best, bi, out_s, out_i) { const float sb_ = metal::simd_max(best); const uint c_ = metal::simd_min(best == sb_ ? bi : 0xFFFFFFFFu); if (lane == 0u) { out_s = sb_; out_i = c_; } }
// shortlist bound from the 32-bin nat histogram (lane = bin, c = its count): first bin that surely holds top_k ids / the top_p mass, and the ids up to it
static inline void kj_cut(uint c, uint lane, bool do_k, uint top_k, float top_p, thread uint& cut, thread uint& total) {
  const uint cc = metal::simd_prefix_exclusive_sum(c) + c;
  const float lo = lane < 31u ? float(c) * metal::precise::exp(-float(lane + 1u)) : 0.0f;
  const float up = float(c) * metal::precise::exp(-float(lane));
  const float head = metal::simd_prefix_exclusive_sum(lo) + lo;
  const float all = metal::simd_sum(up);
  const float tail = all - (metal::simd_prefix_exclusive_sum(up) + up);
  const float p = metal::max(top_p, 1.17549435e-38f);
  const bool enough = do_k ? cc >= top_k : head * (1.0f - p) >= p * (tail * 1.001f + all * 1e-6f);
  cut = metal::simd_min(enough ? lane : 0xFFu);
  total = metal::simd_sum(lane == cut ? cc : 0u);
}
#define SD_CAP uint(TG)
#define SD_VAL(j) kj_draw_val(float(v_logits[base + (j)]), inv_t)
#define SD_INK ((!do_k) || (k >= kth))
// the filter of a ranked shortlist entry (route 1)
#define SD_KEEP (rank == 0u || ((!do_p || above <= metal::max(top_p, 1.17549435e-38f) * zs) && (!do_m || kj_draw_unkey(kt) - m >= lmp)))
#define SD_BARRIER threadgroup_barrier(metal::mem_flags::mem_threadgroup)
#define SD_SHIFT(r) ((r) < 6u ? 27u - 5u * (r) : 0u)
#define SD_BINS(r) ((r) < 6u ? 32u : 4u)
#define SD_UP(r) ((r) < 6u ? 32u - 5u * (r) : 2u)
// this lane's first slot when every lane takes c_ slots, in (simdgroup, lane) order
#define SD_OFFSET(out_v, c_) { const uint pre_ = metal::simd_prefix_exclusive_sum(c_); const uint tot_ = metal::simd_sum(c_); if (lane == 0u) pu[0][sg] = tot_; SD_BARRIER; \
  uint b_ = pre_; for (uint g = 0u; g < sg; ++g) b_ += pu[0][g]; out_v = b_; SD_BARRIER; }
#define SD_COUNT(out_v, val, expr) { uint c_ = 0u; uint ko = 0u; for (uint j = 0u; j < n; ++j) { const uint k = kj_float_key(val); const bool ink = SD_INK; c_ += (expr) ? 1u : 0u; } SD_OFFSET(out_v, c_) }
"""
_BLK_gu1 = r"""const float inv_t = fparams[0];
const float top_p = fparams[1];
const float lmp = fparams[2];
const uint top_k = uparams[0];
const bool do_m = uparams[1] != 0u;
"""
_BLK_do = r"""const bool do_k = top_k > 0u && top_k < uint(V);
const bool do_p = top_p < 1.0f;
"""
_BLK_chunk = r"""const uint chunk = (uint(V) + 63u) / 64u;
const uint g_start = g * chunk;
const uint g_end = (g_start < uint(V)) ? metal::min(g_start + chunk, uint(V)) : g_start;
"""
_SD_TG = r"""threadgroup uint pu[32][32];
threadgroup float pf[32][32];
threadgroup uint su[4];
threadgroup float sf[2];
threadgroup uint pi[32];
threadgroup uint ck[SD_CAP];
threadgroup float ce[SD_CAP];
threadgroup uint ci[SD_CAP];"""


# the three selection passes REJECT (values already drawn: SD_VAL(j) reads them) and FINAL (draws from the logits) share; {VAL} = how element j is read
_SD_RANK = r"""const uint kt = have ? ck[t] : 0u;
uint rank = 0u, gt = 0u;
float above = 0.0f;
if (have) for (uint q = 0u; q < total; ++q) {
  const uint kq = ck[q];
  const bool before = kq > kt || (kq == kt && q < t);
  rank += before ? 1u : 0u;
  if (kq > kt) gt += 1u;
  above += before ? ce[q] : 0.0f;
}
const bool ink = have && (!do_k || gt < top_k);
float zs = 0.0f;
if (do_p) {
  const float s = metal::simd_sum(ink ? ce[t] : 0.0f);
  if (lane == 0u) pf[2][sg] = s;
  SD_BARRIER;
  for (uint g = 0u; g < NSG; ++g) zs += pf[2][g];"""
_SD_KTH = r"""uint above = 0u;
for (uint r = 0u; r < 7u; ++r) {
  const uint shift = SD_SHIFT(r), nb = SD_BINS(r), up = SD_UP(r);
  uint bins[32];
  for (uint d = 0u; d < nb; ++d) bins[d] = 0u;
  for (uint j = 0u; j < n; ++j) {
    const uint k = kj_float_key({VAL});
    if (r == 0u || (k >> up) == (kth >> up)) bins[(k >> shift) & (nb - 1u)] += 1u;
  }
  for (uint d = 0u; d < nb; ++d) { const uint c = metal::simd_sum(bins[d]); if (lane == 0u) pu[d][sg] = c; }
  SD_BARRIER;
  if (sg == 0u) {
    uint t = 0u;
    if (lane < nb) for (uint g = 0u; g < NSG; ++g) t += pu[nb - 1u - lane][g];
    const uint exc = above + metal::simd_prefix_exclusive_sum(t);
    const uint sel = metal::min(metal::simd_min((lane < nb && exc + t >= top_k) ? lane : 0xFFu), nb - 1u);
    above = metal::simd_sum(lane == sel ? exc : 0u);
    if (lane == 0u) su[0] = nb - 1u - sel;
  }
  SD_BARRIER;
  kth |= su[0] << shift;
}"""
_SD_TAU = r"""float above = 0.0f, lim = 0.0f;
for (uint r = 0u; r < 7u; ++r) {
  const uint shift = SD_SHIFT(r), nb = SD_BINS(r), up = SD_UP(r);
  float bins[32];
  for (uint d = 0u; d < nb; ++d) bins[d] = 0.0f;
  {
    uint ko = 0u;
    for (uint j = 0u; j < n; ++j) {
      const float v = {VAL};
      const uint k = kj_float_key(v);
      const bool ink = SD_INK;
      if (ink && v > -INFINITY && (r == 0u || (k >> up) == (tau >> up))) bins[(k >> shift) & (nb - 1u)] += metal::precise::exp(v - m);
    }
  }
  for (uint d = 0u; d < nb; ++d) { const float c = metal::simd_sum(bins[d]); if (lane == 0u) pf[d][sg] = c; }
  SD_BARRIER;
  if (sg == 0u) {
    float t = 0.0f;
    if (lane < nb) for (uint g = 0u; g < NSG; ++g) t += pf[nb - 1u - lane][g];
    if (r == 0u) lim = metal::max(top_p, 1.17549435e-38f) * metal::simd_sum(t);
    const float exc = above + metal::simd_prefix_exclusive_sum(t);
    const uint sel = metal::min(metal::simd_min((lane < nb && exc + t >= lim) ? lane : 0xFFu), nb - 1u);
    above = metal::simd_sum(lane == sel ? exc : 0.0f);
    if (lane == 0u) { su[0] = nb - 1u - sel; sf[0] = above; sf[1] = lim; }
  }
  SD_BARRIER;
  tau |= su[0] << shift;
}
s_gt = sf[0];
pz = sf[1];
e_tau = metal::precise::exp(kj_draw_unkey(tau) - m);"""
# route 2: exact radix descents for the k-th key and the nucleus threshold, then one pass over the kept ids ({USE} runs for each, with v, k, id)
_SD_ROUTE2 = r"""uint kth = 0u;
if (do_k) {
{KTH}
}
const bool nuc = do_p;
uint tau = 0u, base_p = 0u;
float s_gt = 0.0f, e_tau = 0.0f, pz = 0.0f;
if (nuc) {
{TAU}
  SD_COUNT(base_p, {VAL}, ink && k == tau)
}
uint ko = 0u, po = 0u;
for (uint j = 0u; j < n; ++j) {
  const float v = {VAL};
  const uint k = kj_float_key(v);
  const bool ink = SD_INK;
  const uint id = i0 + j;
  const bool is_top = (k == max_k && id == max_i);
  const uint p_idx = (nuc && ink && k == tau) ? (base_p + po++) : 0u;
  const bool keep = is_top || (ink && (!nuc || k > tau || (k == tau && s_gt + float(p_idx) * e_tau <= pz)) && (!do_m || v - m >= lmp));
  if (keep && v > -INFINITY) {
{USE}
  }
}"""


def _sd(body: str, indent: int, **parts) -> str:
    for name, text in parts.items():
        body = body.replace("{" + name + "}", text)
    return textwrap.indent(body, " " * indent)


def _draw_route2(indent: int, val: str) -> str:
    """route 2 with the draw over the kept ids: (best, bi) <- argmax of (v - m) + gumbel(id)."""
    use = """    const float s = (v - m) + kj_draw_gumbel(id, key0, key1);
    if (s > best || (s == best && id < bi)) { best = s; bi = id; }"""
    return _sd(_SD_ROUTE2, indent, KTH=_sd(_SD_KTH, 2, VAL=val), TAU=_sd(_SD_TAU, 2, VAL=val), USE=use, VAL=val)


def _draw_route1(indent: int, rest: str, n_rest: str) -> str:
    """rank the shortlist ck / ce / ci (one entry per lane), filter it and draw; `rest` = the mass outside it, `n_rest` slots."""
    return _sd(_SD_RANK + """
    if (!do_k) for (uint g = 0u; g < {N}; ++g) zs += {REST}[g];
}
if (ink && SD_KEEP) {
  best = (kj_draw_unkey(kt) - m) + kj_draw_gumbel(ci[t], key0, key1);
  bi = ci[t];
}""", indent, REST=rest, N=n_rest)


# the winner of the lanes' (best, bi): larger score, then smaller id -> fi
_SD_WINNER = r"""SD_PUBLISH(best, bi, pf[0][sg], pi[sg])
SD_BARRIER;
if (sg == 0u && lane == 0u) {
  float fb = -INFINITY;
  uint fi = 0xFFFFFFFFu;
  kj_fold(pf[0], pi, NSG, fb, fi);
"""

# one threadgroup per row
_REJECT_SRC = r"""
const uint sg = simdgroup_index_in_threadgroup;
const uint lane = thread_index_in_simdgroup;
const uint row = threadgroup_position_in_grid.x;
const uint NSG = uint(TG) / 32u;
const uint STRIPE = (uint(V) + uint(TG) - 1u) / uint(TG);
const uint i0 = (sg * 32u + lane) * STRIPE;
const uint n = i0 < uint(V) ? metal::min(STRIPE, uint(V) - i0) : 0u;
""" + _BLK_gu1 + _BLK_do + r"""const uint total_rows = uparams[2];
const size_t base = size_t(row) * V + i0;
const uint key0 = keys[row * 6u + 4u], key1 = keys[row * 6u + 5u];     // the bonus pair: the one Gumbel draw of a row
""" + _SD_TG + r"""
float m = -INFINITY;
uint max_i = 0u;
{
  float s = -INFINITY;
  uint si = 0xFFFFFFFFu;
  for (uint j = 0u; j < n; ++j) {
    const float v = SD_VAL(j);
    const uint id = i0 + j;
    if (v > s || (v == s && id < si)) { s = v; si = id; }
  }
  SD_PUBLISH(s, si, pf[0][sg], pi[sg])
  SD_BARRIER;
  uint mi = 0xFFFFFFFFu;
  kj_fold(pf[0], pi, NSG, m, mi);
  max_i = (mi == 0xFFFFFFFFu) ? 0u : mi;
  SD_BARRIER;
}
float best = -INFINITY;
uint bi = 0xFFFFFFFFu;
if (m > -INFINITY) {
  uint route = 2u, cut = 0u, total = 0u;
  uint lc[32];
  if (do_k || do_p) {
    for (uint d = 0u; d < 32u; ++d) lc[d] = 0u;
    for (uint j = 0u; j < n; ++j) {
      const float v = SD_VAL(j);
      if (v > -INFINITY) lc[kj_draw_bin(m, v)] += 1u;
    }
    for (uint d = 0u; d < 32u; ++d) { const uint c = metal::simd_sum(lc[d]); if (lane == 0u) pu[d][sg] = c; }
    SD_BARRIER;
    if (sg == 0u) {
      uint c = 0u;
      for (uint g = 0u; g < NSG; ++g) c += pu[lane][g];
      uint cut_, total_;
      kj_cut(c, lane, do_k, top_k, top_p, cut_, total_);
      if (lane == 0u) { su[0] = cut_; su[1] = total_; }
    }
    SD_BARRIER;
    cut = su[0];
    total = su[1];
    route = (cut < 31u && total > 0u && total <= SD_CAP) ? 1u : 2u;
  }
  if (route == 1u) {
    uint mine = 0u;
    for (uint d = 0u; d <= cut; ++d) mine += lc[d];
    uint at;
    SD_OFFSET(at, mine)
    float rest = 0.0f;
    for (uint j = 0u; j < n; ++j) {
      const float v = SD_VAL(j);
      if (v > -INFINITY) {
        if (kj_draw_bin(m, v) <= cut) { ck[at] = kj_float_key(v); ce[at] = metal::precise::exp(v - m); ci[at] = i0 + j; ++at; }
        else if (!do_k) rest += metal::precise::exp(v - m);
      }
    }
    rest = metal::simd_sum(rest);
    if (lane == 0u) pf[1][sg] = rest;
    SD_BARRIER;
    const uint t = sg * 32u + lane;
    const bool have = t < total;
""" + _draw_route1(4, "pf[1]", "NSG") + r"""
  } else {
    const uint max_k = kj_float_key(m);
""" + _draw_route2(4, "SD_VAL(j)") + r"""
  }
}
""" + _SD_WINNER + r"""  const uint tok = !(m > -INFINITY) ? 0xFFFFFFFFu : (fi == 0xFFFFFFFFu) ? max_i : fi;
  out[row * 2u + 0u] = (row + 1u < total_rows && tok == draft_ids[row]) ? 1u : 0u;
  out[row * 2u + 1u] = tok;
}
"""
_BLK_gux1 = r"""const uint tid = thread_index_in_threadgroup;
const uint lane = thread_index_in_simdgroup;
const uint sg = simdgroup_index_in_threadgroup;
const uint g = threadgroup_position_in_grid.x;
"""
_MAX_SRC = r"""
// Pass 1 of 64-TG 1-row Gumbel-Max draw: per-TG raw logit maxima (`block_max[64]`), skipped when unfiltered.
""" + _BLK_gux1 + _BLK_chunk + r"""float s = -INFINITY;
for (uint idx = g_start + tid; idx < g_end; idx += 256u) {
  const float raw = float(logits[idx]);
  if (raw == raw) s = metal::max(s, raw);
}
s = metal::simd_max(s);
threadgroup float pf[8];
if (lane == 0u) pf[sg] = s;
SD_BARRIER;
if (sg == 0u) {
  const float v = (lane < 8u) ? pf[lane] : -INFINITY;
  const float mx = metal::simd_max(v);
  if (lane == 0u) block_max[g] = mx;
}
"""
_HIST_SRC = r"""
// Pass 2 of 64-TG 1-row Gumbel-Max draw: reduces block_max to m, then either runs 64-TG Gumbel-max directly
// (unfiltered / min_p-only) or builds the 64x32 nat histogram tg_hist.
""" + _BLK_gux1 + _BLK_gu1 + _BLK_do + _BLK_chunk + r"""threadgroup float pf[8];
threadgroup uint pi[8];
threadgroup float sm_val[1];
float m = -INFINITY;
{
  const uint n_bm = uint(block_max_shape[0]);
  float rm = -INFINITY;
  for (uint i = tid; i < n_bm; i += 256u) {
    const float bm = block_max[i];
    if (bm == bm) rm = metal::max(rm, bm);
  }
  rm = metal::simd_max(rm);
  if (lane == 0u) pf[sg] = rm;
  SD_BARRIER;
  if (sg == 0u) {
    const float lv = (lane < 8u) ? pf[lane] : -INFINITY;
    const float grm = metal::simd_max(lv);
    if (lane == 0u) sm_val[0] = kj_draw_val(grm, inv_t);
  }
  SD_BARRIER;
  m = sm_val[0];
}
if (g == 0u && tid == 0u) row_m[0] = m;
if (!do_k && !do_p) {
  const uint key0 = keys[0], key1 = keys[1];
  float best = -INFINITY;
  uint bi = 0xFFFFFFFFu;
  if (m > -INFINITY) {
    for (uint idx = g_start + tid; idx < g_end; idx += 256u) {
      const float v = kj_draw_val(float(logits[idx]), inv_t);
      if (v > -INFINITY && (!do_m || v - m >= lmp)) {
        const float s = (v - m) + kj_draw_gumbel(idx, key0, key1);
        if (s > best || (s == best && idx < bi)) { best = s; bi = idx; }
      }
    }
  }
  SD_PUBLISH(best, bi, pf[sg], pi[sg])
  SD_BARRIER;
  if (sg == 0u && lane == 0u) {
    float fb = -INFINITY;
    uint fi = 0xFFFFFFFFu;
    kj_fold(pf, pi, 8u, fb, fi);
    tg_best_v[g] = fb;
    tg_best_i[g] = fi;
  }
  return;
}
if (!(m > -INFINITY)) {
  if (tid < 32u) tg_hist[g * 32u + tid] = 0u;
  return;
}
uint lc[32];
for (uint d = 0u; d < 32u; ++d) lc[d] = 0u;
for (uint idx = g_start + tid; idx < g_end; idx += 256u) {
  const float v = kj_draw_val(float(logits[idx]), inv_t);
  if (v > -INFINITY) lc[kj_draw_bin(m, v)] += 1u;
}
threadgroup uint pu[32][8];
for (uint d = 0u; d < 32u; ++d) {
  const uint c = metal::simd_sum(lc[d]);
  if (lane == 0u) pu[d][sg] = c;
}
SD_BARRIER;
if (sg == 0u) {
  uint c = 0u;
  for (uint s = 0u; s < 8u; ++s) c += pu[lane][s];
  tg_hist[g * 32u + lane] = c;
}
"""
_GATHER_SRC = r"""
// Pass 3 of 64-TG 1-row Gumbel-Max draw: reduces tg_hist to (cut, total, tg_off); when cut < 31 && total <= CAP,
// gathers all bin <= cut candidates in strict ascending id order plus tg_rest tail mass.
""" + _BLK_gux1 + r"""const float inv_t = fparams[0];
const float top_p = fparams[1];
const uint top_k = uparams[0];
""" + _BLK_do + r"""if (!do_k && !do_p) {
  if (g == 0u && tid == 0u) { meta[0] = 0u; meta[1] = 31u; meta[2] = 0u; }
  return;
}
const float m = row_m[0];
if (!(m > -INFINITY)) {
  if (g == 0u && tid == 0u) { meta[0] = 0u; meta[1] = 31u; meta[2] = 0u; }
  return;
}
threadgroup uint su[3];
if (sg == 0u) {
  uint c_pre = 0u;
  uint c_all = 0u;
  for (uint h = 0u; h < 64u; ++h) {
    const uint v = tg_hist[h * 32u + lane];
    if (h < g) c_pre += v;
    c_all += v;
  }
  uint cut, total;
  kj_cut(c_all, lane, do_k, top_k, top_p, cut, total);
  const uint tg_off = metal::simd_sum(lane <= cut ? c_pre : 0u);
  if (lane == 0u) { su[0] = cut; su[1] = total; su[2] = tg_off; }
}
SD_BARRIER;
const uint cut = su[0];
const uint total = su[1];
const uint route = (cut < 31u && total > 0u && total <= uint(CAP)) ? 1u : 2u;
if (g == 0u && tid == 0u) { meta[0] = route; meta[1] = cut; meta[2] = total; }
if (route != 1u) return;
""" + _BLK_chunk + r"""uint cursor = su[2];
float rest = 0.0f;
threadgroup uint pu[8];
threadgroup float pf[8];
for (uint base = g_start; base < g_end; base += 256u) {
  const uint idx = base + tid;
  const bool in_b = idx < g_end;
  const float v = in_b ? kj_draw_val(float(logits[idx]), inv_t) : -INFINITY;
  const bool hit = in_b && (v > -INFINITY) && (kj_draw_bin(m, v) <= cut);
  if (in_b && !hit && !do_k && do_p && v > -INFINITY) {
    rest += metal::precise::exp(v - m);
  }
  const uint h = hit ? 1u : 0u;
  const uint pre = metal::simd_prefix_exclusive_sum(h);
  const uint sgt = metal::simd_sum(h);
  if (lane == 0u) pu[sg] = sgt;
  SD_BARRIER;
  uint off = cursor + pre;
  for (uint s = 0u; s < sg; ++s) off += pu[s];
  if (hit) {
    cand_k[off] = kj_float_key(v);
    cand_e[off] = metal::precise::exp(v - m);
    cand_i[off] = idx;
  }
  for (uint s = 0u; s < 8u; ++s) cursor += pu[s];
  SD_BARRIER;
}
rest = metal::simd_sum(rest);
if (lane == 0u) pf[sg] = rest;
SD_BARRIER;
if (sg == 0u) {
  const float lv = (lane < 8u) ? pf[lane] : 0.0f;
  const float rs = metal::simd_sum(lv);
  if (lane == 0u) tg_rest[g] = rs;
}
"""
_FINAL_SRC = r"""
// Pass 4 (1 TG) of 64-TG 1-row Gumbel-Max draw: reduces 64 TG pairs when unfiltered, ranks the <= 1024 shortlist
// for route 1, or runs exact route-2 radix descents fallback when route == 2.
const uint sg = simdgroup_index_in_threadgroup;
const uint lane = thread_index_in_simdgroup;
const uint NSG = uint(TG) / 32u;
""" + _BLK_gu1 + _BLK_do + r"""const uint key0 = keys[0], key1 = keys[1];
if (!do_k && !do_p) {
  if (sg == 0u) {
    float v0 = tg_best_v[lane];
    uint i0_ = tg_best_i[lane];
    const float v1 = tg_best_v[lane + 32u];
    const uint i1_ = tg_best_i[lane + 32u];
    kj_take(v1, i1_, v0, i0_);
    const float sb = metal::simd_max(i0_ != 0xFFFFFFFFu ? v0 : -INFINITY);
    const uint fi = metal::simd_min((i0_ != 0xFFFFFFFFu && v0 == sb) ? i0_ : 0xFFFFFFFFu);
    if (lane == 0u) tok[0] = fi;
  }
  return;
}
const float m = row_m[0];
if (!(m > -INFINITY)) {
  if (sg == 0u && lane == 0u) tok[0] = 0xFFFFFFFFu;
  return;
}
""" + _SD_TG + r"""
const uint route = meta[0];
float best = -INFINITY;
uint bi = 0xFFFFFFFFu;
if (route == 1u) {
  const uint total = meta[2];
  const uint t = sg * 32u + lane;
  const bool have = t < total;
  if (have) {
    ck[t] = cand_k[t];
    ce[t] = cand_e[t];
    ci[t] = cand_i[t];
  }
  SD_BARRIER;
""" + _draw_route1(2, "tg_rest", "64u") + r"""
} else {
  const uint STRIPE = (uint(V) + uint(TG) - 1u) / uint(TG);
  const uint i0 = (sg * 32u + lane) * STRIPE;
  const uint n = i0 < uint(V) ? metal::min(STRIPE, uint(V) - i0) : 0u;
  const uint max_k = kj_float_key(m);
  uint max_i = 0xFFFFFFFFu;
  {
    uint li = 0xFFFFFFFFu;
    for (uint j = 0u; j < n; ++j) {
      if (kj_float_key(kj_draw_val(float(logits[i0 + j]), inv_t)) == max_k) { li = i0 + j; break; }
    }
    const uint si = metal::simd_min(li);
    if (lane == 0u) pi[sg] = si;
    SD_BARRIER;
    for (uint g = 0u; g < NSG; ++g) max_i = metal::min(max_i, pi[g]);
    SD_BARRIER;
  }
""" + _draw_route2(2, "kj_draw_val(float(logits[i0 + j]), inv_t)") + r"""
}
""" + _SD_WINNER + r"""  tok[0] = fi;
}
"""

def _fparams(sp):
    temp, top_p, top_k, min_p = law(sp)
    do_m = int(min_p > 0.0)
    lmp = math.log(max(min_p, 1e-38)) if do_m else -math.inf
    key = (str(mx.default_device()), temp, top_p, lmp, top_k, do_m)
    return KN.const(("gumbel",) + key, lambda: mx.array([1.0 / temp, top_p, lmp], dtype=mx.float32)), top_k, do_m


def reject(logits, draft_ids, sp, keys):
    """The draw of every row of `logits` [rows, V] -> [rows, 2] uint32 (`accept, tok`): accept = the draw equals `draft_ids[row]`.

    `draft_ids` [rows] uint32, the last row is the bonus row and its entry is ignored. `keys` [rows, 6] uint32: (accept,
    residual, bonus) Gumbel pairs of each row, as the picker hands them out; the draw takes the bonus pair.
    """
    v = logits.reshape(-1, logits.shape[-1]) if logits.ndim != 2 else logits
    k = int(len(draft_ids)) if not isinstance(draft_ids, mx.array) else int(draft_ids.shape[0])
    V = int(v.shape[-1])
    assert 1 <= k <= REJECT_ROWS and v.shape[0] == k, (v.shape, k)
    assert v.dtype in (mx.float16, mx.bfloat16, mx.float32), v.dtype
    dids = (draft_ids.reshape(k) if isinstance(draft_ids, mx.array) else mx.array(np.asarray(draft_ids, dtype=np.uint32).reshape(k), dtype=mx.uint32))
    fparams, top_k, do_m = _fparams(sp)
    uparams = mx.array([top_k, do_m, k], dtype=mx.uint32)
    key_arr = keys if isinstance(keys, mx.array) else mx.array(np.asarray(keys, dtype=np.uint32).reshape(k * 6), dtype=mx.uint32)
    if key_arr.dtype != mx.uint32:
        key_arr = key_arr.astype(mx.uint32)
    assert key_arr.size == k * 6
    tmpl = [("T", v.dtype), ("V", V), ("TG", _REJECT_TG)]
    kern = KN._kern(None, "kyojin_gumbel_reject", "v_logits draft_ids fparams uparams keys", "out", _REJECT_SRC, _HEADER)
    return kern(inputs=[v, dids, fparams, uparams, key_arr], template=tmpl, grid=(_REJECT_TG * k, 1, 1),
                         threadgroup=(_REJECT_TG, 1, 1), output_shapes=[(k, 2)], output_dtypes=[mx.uint32])[0]


def _sample_1row64(v, sp, key):
    """The four kernels of the 64-TG 1-row draw (max, histogram, gather, final)."""
    V = int(v.shape[-1])
    fparams, top_k, do_m = _fparams(sp)
    uparams = mx.array([top_k, do_m], dtype=mx.uint32)
    keys = mx.array(np.asarray(key, dtype=np.uint32).reshape(2))
    tmpl = [("T", v.dtype), ("V", V)]

    def run(name, src, ins: dict, outs: dict, *, tg: int = 256, groups: int = FAST_NG, extra=()):
        """ins: name -> array; outs: name -> (size, dtype)."""
        kern = KN._kern(None, "kyojin_gumbel_1row_" + name, list(ins), list(outs), src, _HEADER)
        return kern(inputs=list(ins.values()), template=tmpl + list(extra), grid=(groups * tg, 1, 1), threadgroup=(tg, 1, 1),
                    output_shapes=[(n,) for n, _ in outs.values()], output_dtypes=[d for _, d in outs.values()])

    u, f, n = mx.uint32, mx.float32, _REJECT_TG
    block_max, = run("max", _MAX_SRC, dict(logits=v), dict(block_max=(FAST_NG, f)))
    row_m, tg_hist, tg_best_v, tg_best_i = run("hist", _HIST_SRC, dict(logits=v, block_max=block_max, fparams=fparams, uparams=uparams, keys=keys),
                                               dict(row_m=(1, f), tg_hist=(FAST_NG * 32, u), tg_best_v=(FAST_NG, f), tg_best_i=(FAST_NG, u)))
    meta, cand_k, cand_e, cand_i, tg_rest = run("gather", _GATHER_SRC, dict(logits=v, row_m=row_m, tg_hist=tg_hist, fparams=fparams, uparams=uparams),
                                                dict(meta=(3, u), cand_k=(n, u), cand_e=(n, f), cand_i=(n, u), tg_rest=(FAST_NG, f)), extra=[("CAP", n)])
    return run("final", _FINAL_SRC, dict(logits=v, row_m=row_m, meta=meta, cand_k=cand_k, cand_e=cand_e, cand_i=cand_i, tg_rest=tg_rest,
                                         tg_best_v=tg_best_v, tg_best_i=tg_best_i, fparams=fparams, uparams=uparams, keys=keys),
               dict(tok=(1, u)), tg=n, groups=1, extra=[("TG", n)])[0]


def sample_1row(logits, sp, key):
    """[V] or [1, V] logits -> [1] uint32 token, Gumbel-Max structured sampling with the server Sampling law.
    `key`: (k0, k1) uint32 pair. Uses the 64-TG pipeline for V >= 8192, else the 1-TG kernel."""
    if logits.ndim == 2:
        assert logits.shape[0] == 1, "sample_1row takes a single row"
    v = logits.reshape(-1) if logits.ndim != 1 else logits
    V = int(v.shape[0])
    if V >= FAST_MIN_V:
        return _sample_1row64(v, sp, key)
    kp = np.asarray(key, dtype=np.uint32).reshape(2)
    return reject(v.reshape(1, V), [0], sp, np.array([[0, 0, 0, 0, kp[0], kp[1]]], dtype=np.uint32))[:, 1]  # [1] uint32 token column
