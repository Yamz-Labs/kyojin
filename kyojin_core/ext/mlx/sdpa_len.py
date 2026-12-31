"""Decode attention of one query row over the first `n` keys of a fixed-shape KV buffer, `n` read on the device: T = 1, any GQA ratio, head dim
64 / 128 / 256. Op class: attention + KV read in plain decode over a preallocated cache (one compiled program per capacity bucket).

Why: a bucketed decode step keeps the K / V views at the bucket length S and hides the dead rows (live .. S) with a bool mask. MLX's mask path is
the generic 2-pass vector kernel (K / V re-read per query head, a mask load and branch per key), and its GQA de-duplicated kernel exists for head
dims 64 / 128 only and takes no mask. Here the live length is an int32 array input (no mask, no re-trace when it moves), the dead rows are never
read, and each K / V row is read once per `hpt` heads of its group.

Kernel: MLX's sdpa_vector_2pass_1_gqa + sdpa_vector_2pass_2 (sdpa_vector.h, MIT, Copyright (c) 2023-26 Apple Inc.) with the key count read from
`n`, any head dim / group size, fp32 partials. Pass 1: grid (kv head, batch, key block), one simdgroup per (query head slice, key sub-chunk);
pass 2 merges the `nb` block partials of each query head."""
from __future__ import annotations

import sys
from types import SimpleNamespace

import mlx.core as mx

from kyojin_core.graph.ops import get_ops
from kyojin_core.kv import len_attn as LA
from . import kernels as KN

ENABLE = True                       # routed by the decode attention of the fixed-shape KV stores (tests monkeypatch it off: the stock bool-mask path)
# key blocks per kv head: about SIMD_TARGET simdgroups in flight (B * Hk * G * nb), a power of two in [32, 128] (the merge reads 32 partials per simd
# step). M5 Max, chained compiled, live 81 % of the bucket, us per layer: Hq 16 Hk 2 D 256 10K nb 32 / 64 / 128 / 256 65.1 / 41.1 / 33.9 / -,
# 33K 180.5 / 103.8 / 74.4 / 75.2; Hq 24 Hk 4 D 256 10K 68.6 / 45.7 / 48.6 / 49.4, 33K 215.4 / 130.5 / 139.8 / -; Hq 32 Hk 8 D 128 10K
# 118.1 / 86.4 / 79.2 / 86.4 (stock bool mask 51.0 / 111.1 / 63.3 / 183.8 / 126.1)
SIMD_TARGET = 2048
TOK_BLOCKS = 128                    # token-gather prefill: key blocks per (row, head); the stock 2-pass vector kernel uses the same count for these shapes (bit-identical merge)
NB_MIN, NB_MAX = 32, 128
HPT = 2                             # query heads per simdgroup (hpt 1 / 3 measured 1.3-2x slower; 4 at G 8 D 256 exceeds the threadgroup memory)
#                                     D 64 takes 4 (Routes.hpt): M5 Ultra, Hq 32 Hk 8, 32K keys 141 -> 107 us a layer, 8K 67 -> 60; D 128 / 256 tie
MIN_KEYS = 1024                     # shorter buffers stay on the stock kernel (Hq 16 Hk 2 D 256 1K: 20.1 vs stock bool 29.6 us, launch-bound below)
_TG_BYTES = 32768                   # threadgroup memory of the partial exchange: G * HPT * (D + 2) floats

_BLK_sd1 = r"""    const float sc = scale[0];

    float qr[HPT][QPT];
    for (int j = 0; j < HPT; j++) {
        const device T_* qp = q + long(base_head + h0 + j) * D + sl * QPT;
        for (int i = 0; i < QPT; i++) qr[j][i] = sc * float(qp[i]);
    }
    float m[HPT], s[HPT], o[HPT][QPT];
    for (int j = 0; j < HPT; j++) {
        m[j] = -FLT_MAX;
        s[j] = 0.0f;
        for (int i = 0; i < QPT; i++) o[j][i] = 0.0f;
    }
"""
_BLK_sd2 = r"""    const uint sl = thread_index_in_simdgroup;
    const int kvh = threadgroup_position_in_grid.x;
    const int b = threadgroup_position_in_grid.y;
    const int blk = threadgroup_position_in_grid.z;
    const int g = thread_position_in_threadgroup.y;
    constexpr int QPT = D / 32;
"""
_SM_ACCUM = r"""        for (int j = 0; j < HPT; j++) {
            float x = 0.0f;
            for (int i = 0; i < QPT; i++) x += qr[j][i] * kr[i];
            x = simd_sum(x);
            const float nm = max(m[j], x);
            const float f = fast::exp(m[j] - nm);
            const float e = fast::exp(x - nm);
            m[j] = nm;
            s[j] = s[j] * f + e;
            for (int i = 0; i < QPT; i++) o[j][i] = o[j][i] * f + e * vr[i];
        }
    }"""

_SM_PART = r"""        const float inv = s[j] > 0.0f ? 1.0f / s[j] : 0.0f;
        for (int i = 0; i < QPT; i++) o_sh[slot * D + sl * QPT + i] = o[j][i] * inv;
        if (sl == 0) { se_sh[slot] = s[j]; mx_sh[slot] = m[j]; }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float gm = -FLT_MAX;
    for (int c = 0; c < HPT; c++) gm = max(gm, mx_sh[g * HPT + c]);
    float den = 0.0f;
    float acc[QPT];
    for (int i = 0; i < QPT; i++) acc[i] = 0.0f;
    for (int c = 0; c < HPT; c++) {
        const float w = se_sh[g * HPT + c] * fast::exp(mx_sh[g * HPT + c] - gm);
        den += w;
        for (int i = 0; i < QPT; i++) acc[i] += w * o_sh[(g * HPT + c) * D + sl * QPT + i];
    }
    const long row = long(base_head + g) * NB + blk;
    for (int i = 0; i < QPT; i++) part[row * D + sl * QPT + i] = acc[i];
    if (sl == 0) { sums[row] = den; maxs[row] = gm; }"""


_P1 = r"""
""" + _BLK_sd2 + r"""    constexpr int NT = G / HPT;
    const int cc = g / NT;
    const int h0 = (g % NT) * HPT;
    const int base_head = (b * HK + kvh) * G;
    const int lo = WIN > 0 ? max(0, n[0] - WIN) : 0;      // a window reads its last WIN keys only
    const int N = n[0] - lo;
    const int chunk = (N + NB - 1) / NB;
    const int kstart = blk * chunk;
    const int kend = min(N, kstart + chunk);
    const int sub = (chunk + HPT - 1) / HPT;
    const int s0 = kstart + cc * sub;
    const int s1 = min(kend, s0 + sub);
    const long ks = k_strides[2], vs = v_strides[2];
    const device T_* kp = k + b * k_strides[0] + kvh * k_strides[1] + long(lo + max(s0, 0)) * ks + sl * QPT;
    const device T_* vp = v + b * v_strides[0] + kvh * v_strides[1] + long(lo + max(s0, 0)) * vs + sl * QPT;
""" + _BLK_sd1 + r"""    for (int t = s0; t < s1; t++) {
        float kr[QPT], vr[QPT];
        for (int i = 0; i < QPT; i++) kr[i] = float(kp[i]);
        for (int i = 0; i < QPT; i++) vr[i] = float(vp[i]);
        kp += ks;
        vp += vs;
""" + _SM_ACCUM + r"""
    threadgroup float o_sh[G * HPT * D];
    threadgroup float se_sh[G * HPT];
    threadgroup float mx_sh[G * HPT];
    for (int j = 0; j < HPT; j++) {
        const int slot = (h0 + j) * HPT + cc;
""" + _SM_PART + r"""
"""

_P2 = r"""
    const int head = threadgroup_position_in_grid.x;
    const uint sg = simdgroup_index_in_threadgroup;
    const uint sl = thread_index_in_simdgroup;
    constexpr int EPT = D / 32;
    const device float* P = part + long(head) * NB * D + sg * D + sl * EPT;
    const device float* S = sums + long(head) * NB;
    const device float* M = maxs + long(head) * NB;
    float mm = -FLT_MAX;
    for (int c = 0; c < NB / 32; c++) mm = max(mm, M[sl + 32 * c]);
    mm = simd_max(mm);
    float den = 0.0f;
    for (int c = 0; c < NB / 32; c++) den += fast::exp(M[sl + 32 * c] - mm) * S[sl + 32 * c];
    den = simd_sum(den);
    float o[EPT];
    for (int i = 0; i < EPT; i++) o[i] = 0.0f;
    for (int c = 0; c < NB / 32; c++) {
        const float f = fast::exp(M[sg + 32 * c] - mm);
        for (int i = 0; i < EPT; i++) o[i] += f * P[long(c) * 32 * D + i];
    }
    threadgroup float tr[32 * 32];
    for (int i = 0; i < EPT; i++) {
        tr[sl * 32 + sg] = o[i];
        threadgroup_barrier(mem_flags::mem_threadgroup);
        o[i] = simd_sum(tr[sg * 32 + sl]);
        o[i] = den == 0.0f ? o[i] : o[i] / den;
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    if (sl == 0) {
        for (int i = 0; i < EPT; i++) out[long(head) * D + sg * EPT + i] = @OUT@;
    }
"""
_GATED = _P2.replace("@OUT@", "gated(T_(o[i]), float(gate[long(head) * D + sg * EPT + i]))")
_P2 = _P2.replace("@OUT@", "(T_)o[i]")
# x * sigmoid(g) of graph/block_math.sigmoid_gate: fp32, rounded once; the sigmoid is MLX's
_GATE_FN = """template <typename T> inline T gated(T x, float g) {
  const float e = 1.0f / (1.0f + metal::precise::exp(metal::abs(g)));
  return T(float(x) * (g < 0 ? e : 1.0f - e));
}
"""

_P1_BLK = r"""
""" + _BLK_sd2 + r"""    constexpr int NT = G / HPT;
    const int cc_g = g / NT;
    const int h0 = (g % NT) * HPT;
    const int base_head = (b * HK + kvh) * G;
    const int S_MAX = k_shape[2];
    const int cc_v = cc[b];
    const int qe_v = min(qe[b], S_MAX);
    const bool dense = (cc_v <= BSEL);
    const int tail_start = cc_v * R;
    const int N = dense ? qe_v : (BSEL * R + max(0, qe_v - tail_start));
    const int chunk = (N + NB - 1) / NB;
    const int kstart = blk * chunk;
    const int kend = min(N, kstart + chunk);
    const int sub = (chunk + HPT - 1) / HPT;
    const int s0 = kstart + cc_g * sub;
    const int s1 = min(kend, s0 + sub);
    const long ks = k_strides[2], vs = v_strides[2];
    const int kshare = KSHARE;
    const long bko = kshare ? 0 : long(b) * k_strides[0];
    const long bvo = kshare ? 0 : long(b) * v_strides[0];
    const device T_* kbase = k + bko + kvh * k_strides[1] + sl * QPT;
    const device T_* vbase = v + bvo + kvh * v_strides[1] + sl * QPT;
""" + _BLK_sd1 + r"""    for (int t = s0; t < s1; t++) {
        int kt;
        if (dense) {
            kt = t;
        } else if (t < BSEL * R) {
            const int bid = blk_ids[b * BSEL + t / R];
            if (bid < 0 || bid >= cc_v) continue;
            kt = bid * R + (t % R);
        } else {
            kt = tail_start + (t - BSEL * R);
        }
        if (kt < 0 || kt >= S_MAX) continue;
        const device T_* kp = kbase + long(kt) * ks;
        const device T_* vp = vbase + long(kt) * vs;
        float kr[QPT], vr[QPT];
        for (int i = 0; i < QPT; i++) kr[i] = float(kp[i]);
        for (int i = 0; i < QPT; i++) vr[i] = float(vp[i]);
""" + _SM_ACCUM + r"""
    threadgroup float o_sh[G * HPT * D];
    threadgroup float se_sh[G * HPT];
    threadgroup float mx_sh[G * HPT];
    for (int j = 0; j < HPT; j++) {
        const int slot = (h0 + j) * HPT + cc_g;
""" + _SM_PART + r"""
"""
_P1_TOK = r"""
""" + _BLK_sd2 + r"""    const int h0 = g * HPT;
    const int base_head = (b * HK + kvh) * G;
    const int S_MAX = k_shape[2];
    const long ks = k_strides[2], vs = v_strides[2];
    const device T_* kbase = k + kvh * k_strides[1] + sl * QPT;
    const device T_* vbase = v + kvh * v_strides[1] + sl * QPT;
""" + _BLK_sd1 + r"""    // MLX sdpa_vector_2pass_1 order: block `blk` takes keys blk, blk + NB, blk + 2 NB ... one at a time (online softmax per query head)
    for (int t = blk; t < KSEL; t += NB) {
        if (!ok[b * KSEL + t]) continue;
        const int kt = tok_ids[b * KSEL + t];
        if (kt < 0 || kt >= S_MAX) continue;
        const device T_* kp = kbase + long(kt) * ks;
        const device T_* vp = vbase + long(kt) * vs;
        float kr[QPT], vr[QPT];
        for (int i = 0; i < QPT; i++) kr[i] = float(kp[i]);
        for (int i = 0; i < QPT; i++) vr[i] = float(vp[i]);
""" + _SM_ACCUM + r"""
    for (int j = 0; j < HPT; j++) {
        const long row = long(base_head + h0 + j) * NB + blk;
        for (int i = 0; i < QPT; i++) part[row * D + sl * QPT + i] = float(T_(o[j][i]));      // the stock kernel stores its partials in the input dtype
        if (sl == 0) { sums[row] = s[j]; maxs[row] = m[j]; }
    }
"""


_PART = "part sums maxs"
_SPECS = {"p1": ("kyojin_sdpa_len_p1", "q k v n scale", _PART, _P1), "p1_tok": ("kyojin_sdpa_tok_p1", "q k v tok_ids ok scale", _PART, _P1_TOK),
          "p1_blk": ("kyojin_sdpa_blk_p1", "q k v blk_ids cc qe scale", _PART, _P1_BLK), "p2": ("kyojin_sdpa_len_p2", _PART, "out", _P2),
          "p2_gate": ("kyojin_sdpa_len_p2_gate", _PART + " gate", "out", _GATED, _GATE_FN)}


def _kern(name):
    spec = _SPECS[name]
    return KN._kern(None, *spec, *([""] if len(spec) == 4 else []), **({} if name[:2] == "p2" else {"ensure_row_contiguous": False}))


def _two_pass(p1, p2, inputs, template, Hk: int, ty: int, groups: int, nb: int, Q: int, D: int, dtype, gate=None):
    """pass 1 (`groups` threadgroups of `ty` simdgroups per kv head, `nb` key blocks) -> per-block partials, pass 2 merges them: [Q query heads, D].
    gate [Q * D values]: pass 2 is its gated form and multiplies by sigmoid(gate)"""
    rows = Q * nb
    part, sums, maxs = p1(inputs=inputs, template=template, grid=(32 * Hk, groups, nb), threadgroup=(32, ty, 1),
                          output_shapes=[(rows, D), (rows,), (rows,)], output_dtypes=[mx.float32] * 3)
    return p2(inputs=[part, sums, maxs] + ([] if gate is None else [gate]), template=[("D", D), ("NB", nb), ("T_", dtype)], grid=(1024 * Q, 1, 1), threadgroup=(1024, 1, 1),
              output_shapes=[(Q, D)], output_dtypes=[dtype])[0]


_KIT = SimpleNamespace(o=get_ops("mlx"), contiguous=mx.contiguous,
                       two_pass=lambda kind, *a, gate=None: _two_pass(_kern(kind), _kern("p2" if gate is None else "p2_gate"), *a, gate=gate))
_R = LA.Routes(_KIT, sys.modules[__name__])          # the routes over these kernels and this module's device table
routes, routes_rows, routes_tokens, supported, nblocks, _hpt = _R.routes, _R.routes_rows, _R.routes_tokens, _R.supported, _R.nblocks, _R.hpt
sdpa_len, sdpa_blocks, sdpa_blocks_rows, sdpa_tokens_rows, allow_rows = _R.decode, _R.blocks, _R.blocks_rows, _R.tokens_rows, _R.allow_rows
