# SPDX-License-Identifier: MIT
"""GLM-5.3 prefill routed-expert MoE GEMM on int8 activations x int8 weight tiles, accumulated in int32 on the M5 Neural Accelerator (Metal 4 `mpp::tensor_ops::matmul2d`,
int8_t x int8_t -> int32_t, ~2x the fp16 rate: measured 125-146 TOPS against 69-82 TFLOPS at the 65536-slot expert shapes). Served through the NVFP4
PackedExperts prefill (backends/mlx_moe_experts: Q8Grouped / warm_qexperts). STATUS_pfq8.md has the measurements; the full-model PPL / KL gate has NOT been run.

Weight side: the NVFP4 experts stay resident as stored (an int8 pack of the routed experts would be 7.25 GB per layer, 304 GB for 42 MoE layers). the kernel decodes the stored
nibbles + UE4M3 block scales to int8 per K step in threadgroup memory (table lookup + one integer multiply-add per byte, see the tile source): code = rint(e2m1 * e4 * 127 /
(6 * emax_row)), ONE int8 scale per (expert, output row) over the full K reduction, round half EVEN (v1 rounded ties up: 0.7-0.9 % of the elements, +0.004 code of bias). The E2M1
side is lossless (doubled values are integers in [-12, 12]); the row-wide re-quantization of the 16-wide block scale is the approximation. The row maxima of the block scales (fp32 [E, n]) are
cached on the stack.

Activation side: dynamic int8, one scale amax / 127 per row, so the int32 partials of every K step add up exactly. A row with amax / rms = R loses ~ R / 440 of
relative accuracy (0.9 % on gaussian rows, 11 % at R = 50: sink / BOS tokens, SwiGLU spikes). `quant_rows` (MoE input) and `glu_quant` (the gate activation fused
with the quantization) write codes and scales in one launch each; both need k % 128 == 0 (`Q8Grouped.takes`).

`gmm_i8_raw`, `quant_rows`, `glu_quant` and `gather_i8` need the GPU."""
from __future__ import annotations

import dataclasses

import mlx.core as mx
import numpy as np

from kyojin_core.graph import packed_experts as PX
from kyojin_core.graph import grouped_experts as GE
from kyojin_core.graph.grouped_experts import Grouped, Takes, run as run_grouped
from kyojin_core.graph.moe_block import fp16_rows
from kyojin_core.graph.ops import get_ops
from kyojin_core.weights.ggml_dequant import ue4m3

from . import kernels as KN
from . import metal_nax as MN
from .metal_src import glu_text



_GATHER_I8 = r"""
    const uint col = thread_position_in_grid.x;
    const uint s = thread_position_in_grid.y;
    if (col >= uint(KIN) / 16u) return;
    const uint p = col * 16u;
    uint4 v = *(device const uint4*)(x + ulong(order[s] / uint(K)) * uint(KIN) + p);
    v = (v & 0xFF0000FFu) | ((v >> 8) & 0x0000FF00u) | ((v << 8) & 0x00FF0000u);                       // perm4: bytes 1 and 2 of every word swap (the order the tile decode writes)
    *(device uint4*)(o + ulong(s) * uint(KIN) + p) = v;
"""


def gather_i8(x_i8, order, K: int):
    """x_i8 int8 [T, k] -> int8 [S, k]: row s = x_i8[order[s] // K], columns K-permuted by perm4 (the order gmm_i8_raw consumes)."""
    S, k = int(order.shape[0]), int(x_i8.shape[1])
    assert k % 16 == 0
    cols = k // 16
    tgx = 256 if cols % 256 == 0 else (128 if cols % 128 == 0 else (64 if cols % 64 == 0 else (32 if cols % 32 == 0 else 16)))
    tgy = max(1, min(S, 256 // tgx))
    kern = KN._kern(("pfq8_gather2",), name="kyojin_pfq8_gather2", input_names=["x", "order"], output_names=["o"], header="", source=_GATHER_I8)
    return kern(inputs=[x_i8, order], template=[("KIN", k), ("K", K)], grid=(cols, S, 1), threadgroup=(tgx, tgy, 1), output_shapes=[(S, k)], output_dtypes=[mx.int8])[0]


def _emax(sc, E: int, n: int, k: int):
    """(row_emax, row_fm) fp32 [E, n] of the UE4M3 block scales; sc(e) = the scale bytes of experts [e, e + 24)."""
    tab = mx.array(ue4m3(np.arange(256) & 127))                                     # the sign bit of a stored block scale is ignored
    em = mx.concatenate([mx.max(tab[sc(e).reshape(-1, n, k // 16)], axis=-1) for e in range(0, E, 24)], axis=0)
    em = mx.where(em > 0, em, mx.ones_like(em)).astype(mx.float32)
    return em, (127.0 / 6.0) / em


_FP4_TILE_HDR = None
_K2 = (0, 1, 2, 3, 4, 6, 8, 12)                      # doubled E2M1 magnitudes


def _lut_text():
    """256-entry constant table indexed by one stored byte (two E2M1 nibbles, low nibble = lower k): lane0 | lane1 << 16 with lane = (signed doubled value) + 12 in [0, 24]."""
    def lane(n):
        v = _K2[n & 7] * (-1 if n & 8 else 1)
        return v + 12
    return "constant uint PFQ8_T[256] = {" + ",".join(str(lane(i & 15) | (lane(i >> 4) << 16)) + "u" for i in range(256)) + "};\n"


def _hdr():
    global _FP4_TILE_HDR
    if _FP4_TILE_HDR is None:
        from . import foreign_kqnax as NX
        _FP4_TILE_HDR = NX._mlx_headers() + "\nusing namespace metal;\nusing namespace mpp::tensor_ops;\n" + _lut_text()
    return _FP4_TILE_HDR


# Tile schedule of oMLX / foreign_kqnax with int8 operands: a threadgroup (32 x 2 x BM / 32 = 2 BM / 32 simdgroups) owns a BM x 64 output tile of ONE expert; per K step
# (BK) the 64 x BK weight tile is decoded once from the stored NVFP4 bytes + UE4M3 block scales to int8 in threadgroup memory (ONE int8 scale per weight row, applied in
# the epilogue; code = x * e4 * 127 / (6 emax_row), |code| <= 127) and every simdgroup runs `matmul2d` (int8 x int8 -> int32, multiply_accumulate into a persistent
# cooperative accumulator) of its 32 x 32 block with the A rows read from the sorted int8 activations in device memory. Epilogue: acc * (6 / 127 emax[col] gs[expert]).
# DECODE (per item = one 16-wide e4m3 block of one weight row, 8 stored bytes): per byte, ONE constant-table load gives the two signed doubled E2M1 values (+12) in two 16-bit
# lanes, ONE integer multiply-add by Q = round(64 * block factor) puts both on the int8 grid (lane = (v + 12) Q + 63 + 2^15 - 12 Q = v Q + 63 + 2^15, never negative, never above
# 49092), `lane += (lane >> 7) & 1` turns the floor of bits 7..14 into round-half-EVEN (a tie has v Q + 64 = 0 mod 128: the lower candidate is odd exactly when the upper one is even),
# and two shifts / masks pack four codes into one word (order 0, 2, 1, 3: see _GATHER_I8).
# ACTIVATION SCALES: one per (row, K block of QBS steps). The matmul2d of a block runs into the int32 cooperative tensor (mode multiply when QBS = 1, accumulate + zero otherwise), then
# acc[i] += float(cT[i]) * xs[row, block] (xs of the tile's rows staged per block in threadgroup memory, one block ahead); the epilogue only applies the weight row factor.
# DBUF: two weight buffers, ONE barrier per K step, the decode of step kb + 1 follows the mma issue of step kb.
# tile geometry + matmul2d operand tensors shared with foreign_pfi8: nthr = threads of the threadgroup (BM / 32 x 2 simdgroups of 32), wpr = blocks per row per K step
_TILE_HEAD = """\
    const uint sgid = simdgroup_index_in_threadgroup;
    const uint lid = sgid * 32u + thread_index_in_simdgroup;
    const uint nthr = 2u * uint(BM);
    const short tm = short(32 * (sgid / 2u)), tn = short(32 * (sgid % 2u));
    const int rsg = max(0, min(32, rows - int(tm)));
    const uint wpr = uint(BK) / 16u;
    const uint c0 = c * 64u;
    constexpr auto desc = matmul2d_descriptor(32, 32, BK, false, true, false, QBS == 1 ? matmul2d_descriptor::mode::multiply : matmul2d_descriptor::mode::multiply_accumulate);
    matmul2d<desc, execution_simdgroup> op;
    tensor<device int8_t, dextents<int32_t, 2>, tensor_inline> tA((device int8_t*)(x + ulong(rs + uint(tm)) * uint(K)), dextents<int32_t, 2>(K, max(rsg, 1)));
    tensor<threadgroup int8_t, dextents<int32_t, 2>, tensor_inline> tB((threadgroup int8_t*)Ws, dextents<int32_t, 2>(BK, 128));
    auto sA0 = tA.slice(0, 0);
    auto sB0 = tB.slice(0, int(tn));
    auto cT = op.template get_destination_cooperative_tensor<decltype(sA0), decltype(sB0), int32_t>();
"""

_TILE_SRC = r"""
    threadgroup uint4 Wsv[2 * 4 * BK];
    threadgroup int8_t* Ws = (threadgroup int8_t*)Wsv;
    const uint ti = threadgroup_position_in_grid.y, c = threadgroup_position_in_grid.x;
    if (ti >= tb[uint(E)]) return;
    constexpr int QBS = K / BK;                                  // one activation scale per row: the int32 partials of every K step add up
    uint e_lo = 0u, e_hi = uint(E);
    while (e_hi - e_lo > 1u) { const uint e_mid = (e_lo + e_hi) >> 1; if (tb[e_mid] <= ti) e_lo = e_mid; else e_hi = e_mid; }
    const uint ex = e_lo;
    const uint rs = off[ex] + (ti - tb[ex]) * uint(BM);
    const int rows = int(min(uint(BM), off[ex + 1u] - rs));
""" + _TILE_HEAD + r"""    for (uint16_t i = 0; i < cT.get_capacity(); ++i) if (cT.is_valid_element(i)) cT[i] = 0;
    // software-pipelined weight loads: per item (row r, 16-wide block b of the K step) 8 stored bytes + 1 scale byte, fetched one K step AHEAD of their decode; the row factor is loop invariant
    constexpr uint ITEMS = (64u * uint(BK) / 16u + 2u * uint(BM) - 1u) / (2u * uint(BM));
    uint2 wq[ITEMS];
    uint wsb[ITEMS];
    float wfm[ITEMS];
    #define PFQ8_ROW(U) (ulong(ex) * uint(N) + c0 + (lid + (U) * nthr) / wpr)
    #define PFQ8_LD(KB) \
        for (uint u = 0; u < ITEMS; ++u) { \
            const uint it = lid + u * nthr; \
            if (it < 64u * wpr) { \
                const uint b = it % wpr; \
                const ulong wrow = PFQ8_ROW(u); \
                const uint kk = uint(KB) * uint(BK) + b * 16u; \
                wsb[u] = uint(sc[wrow * uint(K / 16) + (kk >> 4)]) & 0x7Fu; \
                const device uint32_t* wp = (const device uint32_t*)((const device uint8_t*)w + wrow * uint(K / 2) + (kk >> 1)); \
                wq[u] = uint2(wp[0], wp[1]); \
            } \
        }
    #define PFQ8_DEC(BUF) \
        for (uint u = 0; u < ITEMS; ++u) { \
            const uint it = lid + u * nthr; \
            if (it < 64u * wpr) { \
                const uint r = it / wpr, b = it % wpr; \
                const uint8_t sb8 = uint8_t(wsb[u]); \
                float fb = float(static_cast<bfloat>(*(thread fp8_e4m3*)(&sb8))) * wfm[u]; \
                fb = wsb[u] == 127u ? 0.0f : fb; \
                const uint Q = uint(fb * 64.0f + 0.5f); \
                const uint R2 = (63u + 32768u - 12u * Q) * 0x00010001u; \
                uint z[8]; \
                for (uint j = 0; j < 4u; ++j) { \
                    z[j] = PFQ8_T[(wq[u].x >> (8u * j)) & 255u] * Q + R2; \
                    z[4u + j] = PFQ8_T[(wq[u].y >> (8u * j)) & 255u] * Q + R2; \
                    z[j] += (z[j] >> 7) & 0x00010001u; z[4u + j] += (z[4u + j] >> 7) & 0x00010001u; \
                } \
                uint4 o0; \
                o0.x = ((z[0] >> 7) & 0x00FF00FFu) | ((z[1] << 1) & 0xFF00FF00u); \
                o0.y = ((z[2] >> 7) & 0x00FF00FFu) | ((z[3] << 1) & 0xFF00FF00u); \
                o0.z = ((z[4] >> 7) & 0x00FF00FFu) | ((z[5] << 1) & 0xFF00FF00u); \
                o0.w = ((z[6] >> 7) & 0x00FF00FFu) | ((z[7] << 1) & 0xFF00FF00u); \
                Wsv[(uint(BUF) * 64u + r) * (uint(BK) / 16u) + b] = o0; \
            } \
        }
    for (uint u = 0; u < ITEMS; ++u) wfm[u] = (lid + u * nthr < 64u * wpr) ? fm[PFQ8_ROW(u)] : 0.0f;
    PFQ8_LD(0)
    PFQ8_DEC(0)
    if (K / BK > 1) { PFQ8_LD(1) }
    for (int kb = 0; kb < K / BK; ++kb) {
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (rsg > 0) {                                      // the product of step kb before the decode of step kb + 1
            auto sA = tA.slice(kb * BK, 0);
            auto sB = tB.slice(0, int(tn) + 64 * (kb & 1));
            op.run(sA, sB, cT);
        }
        if (kb + 1 < K / BK) { PFQ8_DEC((kb + 1) & 1) }
        if (kb + 2 < K / BK) { PFQ8_LD(kb + 2) }
    }
    if (rsg == 0) return;
    const float gsc = gs[ex] * (6.0f / 127.0f);
    for (uint16_t i = 0; i < cT.get_capacity(); ++i) {
        if (!cT.is_valid_element(i)) continue;
        const auto ix = cT.get_multidimensional_index(i);
        const uint col = uint(ix[0]), r = uint(ix[1]);
        if (int(r) >= rsg) continue;
        const uint rr = rs + uint(tm) + r, cc = c0 + uint(tn) + col;
        const float yv = float(cT[i]) * xs[rr] * em[ulong(ex) * uint(N) + cc] * gsc;
        y[ulong(SCAT ? orow[rr] : rr) * uint(N) + cc] = half(clamp(yv, -65504.0f, 65504.0f));
    }
"""


BK = 128
QB = BK          # activation scale block of quant_rows (K elements per scale, a multiple of BK); Q8Grouped takes one scale per row


def gmm_i8_raw(x_i8, x_scale, w, sc, em, fm, gs, tb, off, S: int, *, E: int, N: int, K: int, bm: int, orow=None):
    """Raw NVFP4 int8xint8 NAX grouped GEMM: x_i8 int8 [S, K] (sorted, perm4), x_scale float32 [S, 1], w uint32 [E, N, K/8], sc uint8 [E, N, K/16],
    em/fm float32 [E, N], gs float32 [E]. Returns half [S, N] (sorted, or scattered through `orow`). Entry of `Q8Grouped`."""
    scat = orow is not None
    kern = KN._kern(("pfq8_tile", scat), name=lambda: "kyojin_pfq8_tile" + ("_s" if scat else ""), input_names=["x", "w", "sc", "em", "fm", "xs", "gs", "tb", "off"] + ["orow"] * scat,
                    output_names=["y"], header=_hdr, source=_TILE_SRC if scat else _TILE_SRC.replace("SCAT ? orow[rr] : rr", "rr"))
    return kern(inputs=[x_i8, w, sc, em, fm, x_scale, gs, tb, off] + [orow] * scat, template=[("BM", bm), ("BK", BK), ("N", N), ("K", K), ("E", E), ("SCAT", scat)],
                grid=((N // 64) * 32, GE.tiles_most(S, bm, E) * 2, bm // 32), threadgroup=(32, 2, bm // 32), output_shapes=[(S, N)], output_dtypes=[mx.float16])[0]


_QBLOCK_RED = r"""
    constexpr uint NSG = uint(TGR) / 32u;
    threadgroup float red[NSG * PT];
    const uint sg = t >> 5, lane = t & 31u, SGB = uint(QB) / 32u;
    for (uint j = 0; j < PT; ++j) { const float mm = simd_max(abs(hv[j])); if (lane == 0u) red[sg * PT + j] = mm; }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const uint sg0 = (sg / SGB) * SGB;
    for (uint j = 0; j < PT; ++j) {
        float m = red[sg0 * PT + j];
        for (uint q = 1; q < SGB; ++q) m = max(m, red[(sg0 + q) * PT + j]);
        const float sc = m > 0.0f ? m / 127.0f : 1.0f;
        const uint ci = t + uint(TGR) * j;
        OUT_CODE
        if ((ci & uint(QB - 1)) == 0u) osc[ulong(s) * uint(KIN / QB) + ci / uint(QB)] = sc;
    }
"""

# per-ROW variant (qb == k): one amax over the whole row (NSG simdgroups), ONE scale osc[s]
_ROW_RED = r"""
    constexpr uint NSG = uint(TGR) / 32u;
    threadgroup float red[NSG];
    const uint sg = t >> 5, lane = t & 31u;
    float mm = 0.0f;
    for (uint j = 0; j < PT; ++j) mm = max(mm, abs(hv[j]));
    mm = simd_max(mm);
    if (lane == 0u) red[sg] = mm;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float m = red[0];
    for (uint q = 1; q < NSG; ++q) m = max(m, red[q]);
    const float sc = m > 0.0f ? m / 127.0f : 1.0f;
    for (uint j = 0; j < PT; ++j) {
        const uint ci = t + uint(TGR) * j;
        OUT_CODE
    }
    if (t == 0u) osc[s] = sc;
"""

_SILU_OUT = "o[ulong(s) * uint(KIN) + (ci ^ (3u * ((ci ^ (ci >> 1)) & 1u)))] = char(clamp(rint(hv[j] / sc), -127.0f, 127.0f));"


_GLU_Q8_PRE = r"""
    const uint s = threadgroup_position_in_grid.x, t = thread_position_in_threadgroup.x;
    constexpr uint PT = uint(KIN) / uint(TGR);
    float hv[PT];
    const ulong base = ulong(s) * uint(2 * KIN);
    for (uint j = 0; j < PT; ++j) {
        const uint ci = t + uint(TGR) * j;
        float av = float(gu[INTER ? (base + 2u * ci) : (base + ci)]);
        float bv = float(gu[INTER ? (base + 2u * ci + 1u) : (base + uint(KIN) + ci)]);
        ACT_EXPR
        hv[j] = float(half(val));
    }
"""
_GLU_Q8 = _GLU_Q8_PRE + _ROW_RED.replace("OUT_CODE", _SILU_OUT)


def glu_quant(gu, *, act: str, beta: float, linear_beta: float, clamp: float, interleaved: bool):
    """gu half [S, 2 * F] (stacked gate_up output, sorted order) -> (int8 [S, F], float32 [S, 1]): fused GLU (situ / swiglu / silu) + perm4 + per-row int8 quant."""
    S, k = int(gu.shape[0]), int(gu.shape[1]) // 2
    tgr = 256 if k % 256 == 0 else 128
    if act == "situ":                                              # its own text: fast tanh and reciprocals (metal_src.glu_text rounds differently in the last bit)
        th = lambda v, c: f"({float(c)!r}f * metal::tanh({v} * {1.0 / float(c)!r}f))"
        pre, val = "", f"({th('av', beta)} * (1.0f / (1.0f + metal::precise::exp(-av)))) * ({th('bv', linear_beta) if linear_beta > 0 else 'bv'})"
    else:
        pre, val = glu_text("av", "bv", None, clamp or None)
    kern = KN._kern(("pfq8_glu1", act, float(beta), float(linear_beta), float(clamp)), name="kyojin_pfq8_glu_q8", input_names=["gu"], output_names=["o", "osc"], header="",
                    source=_GLU_Q8.replace("ACT_EXPR", f"{pre}float val = {val};"))
    return kern(inputs=[gu], template=[("KIN", k), ("TGR", tgr), ("INTER", 1 if interleaved else 0)],
                grid=(S * tgr, 1, 1), threadgroup=(tgr, 1, 1), output_shapes=[(S, k), (S, 1)], output_dtypes=[mx.int8, mx.float32])


# per-(row, K block) int8 quantization of the layer input (one launch; the mx-op form was 1.9 ms for 8192 x 4096). One threadgroup of TGR (256 or 128) threads per row; KIN % TGR == 0.
_QROW = r"""
    const uint s = threadgroup_position_in_grid.x, t = thread_position_in_threadgroup.x;
    constexpr uint PT = uint(KIN) / uint(TGR);
    float hv[PT];
    for (uint j = 0; j < PT; ++j) hv[j] = float(x[ulong(s) * uint(KIN) + t + uint(TGR) * j]);
"""
_QROW_OUT = "o[ulong(s) * uint(KIN) + ci] = char(clamp(rint(hv[j] / sc), -127.0f, 127.0f));"
_QROW_ROW = _QROW + _ROW_RED.replace("OUT_CODE", _QROW_OUT)
_QROW = _QROW + _QBLOCK_RED.replace("OUT_CODE", _QROW_OUT)


def _qgrid(k: int, qb: int | None):
    """(qb, threads per row, one-scale-per-row kernel) of a per-(row, K block) quantization."""
    qb = QB if qb is None else qb
    tgr = 256 if k % 256 == 0 else 128
    assert k % tgr == 0 and (qb in (32, 64, 128, 256) or qb == k) and (qb == k or qb <= tgr)    # size-ok: quantization blocks
    return qb, tgr, qb == k and qb not in (32, 64, 128, 256)    # size-ok: quantization blocks


def quant_rows(x2, qb: int | None = None):
    """x2 half [T, k] -> (int8 [T, k], float32 [T, k / qb]) in one launch: scale = amax / 127 per (row, block), round half to even (k % 128 == 0)."""
    T, k = int(x2.shape[0]), int(x2.shape[1])
    qb, tgr, row = _qgrid(k, qb)
    kern = KN._kern(("pfq8_qrow3", row), name="kyojin_pfq8_qrow" + ("_row" if row else ""), input_names=["x"], output_names=["o", "osc"], header="", source=_QROW_ROW if row else _QROW)
    return kern(inputs=[x2], template=[("KIN", k), ("QB", qb), ("TGR", tgr)], grid=(T * tgr, 1, 1), threadgroup=(tgr, 1, 1), output_shapes=[(T, k), (T, k // qb)], output_dtypes=[mx.int8, mx.float32])


def _qexperts_meta(qe, scales, E: int, N: int, K: int):
    """Cached (row_emax, row_fm, gs) on a PackedExperts stack (keyed on resident scales / tiles identity)."""
    key = qe.tiles[0] if qe.tiles is not None else scales
    cache = getattr(qe, "_pfq8_meta", None)
    if cache is not None and cache[0] is key:
        return cache[1], cache[2], cache[3]
    em, fm = _emax(lambda e: scales[e:e + 24], E, N, K)
    gs = qe.factor.astype(mx.float32) if qe.factor is not None else mx.ones((E,), dtype=mx.float32)
    qe._pfq8_meta = (key, em, fm, gs)
    return em, fm, gs


class Q8Grouped(Grouped):
    """NVFP4 PackedExperts prompt chunks on int8 x int8 -> int32 NAX. gu / dn = the stacks in the stored layout (rebuilt ones when only the tiles are resident);
    the row maxima are cached on the call's own stacks. Returns fp32 [T, H]."""
    takes = Takes(("nvfp4",), ("nvfp4",), (128, 128, 64), acts=("situ", "swiglu", "silu"), max_experts=1024, min_pairs=12288)

    def __init__(self, c, gu, dn, tile: int | None = None):
        self.o, self.E, self.S, self.gu, self.dn = get_ops("mlx"), gu.n_expert, c.T * c.k, gu, dn
        self.tile = tile or (128 if self.S >= 96 * self.E else 64)

    def _gmm(self, t, x, scale, held, s, orow=None):
        E, N, K = s.shape
        return gmm_i8_raw(x, scale, s.q, s.scales, *_qexperts_meta(held, s.scales, E, N, K), t.first, t.off, self.S, E=E, N=N, K=K, orow=orow, bm=self.tile)

    def rows(self, c, t):
        x16 = c.x if c.x.dtype == mx.float16 else fp16_rows(self.o, c.x)
        xi8, xsc = quant_rows(x16, x16.shape[1])
        return gather_i8(xi8, t.order, c.k), mx.take(xsc, t.order // c.k, axis=0)

    def gate_up(self, c, t, x):
        return glu_quant(self._gmm(t, *x, c.gate_up, self.gu), act=c.act, beta=c.beta, linear_beta=c.linear_beta, clamp=c.limit, interleaved=c.interleaved)

    def down(self, c, t, h):
        return self._gmm(t, *h, c.down, self.dn, t.order)

    def slots(self, c, t, y):
        from kyojin_core.backends.mlx_moe_experts import weighted_sum_k
        return weighted_sum_k(y.reshape(c.T, c.k, -1), c.w, mx.float32)


_WARMED_QE: set = set()


def warm_qexperts(gate_up, down, **act):
    """Precompute row_emax metadata on resident stacks and compile PFQ8 Metal PSOs once per shape/act so the first long prefill pays zero cold compile."""
    if gate_up.q is None or down.q is None or mx.default_device() != mx.gpu or not MN.nax_available():
        return
    x, sel = mx.zeros((1, gate_up.n_in), dtype=mx.float16), mx.zeros((1, 8), dtype=mx.uint32)
    c = PX.check(x, sel, mx.ones((1, 8), dtype=mx.float32), gate_up=gate_up, down=down, **act)
    key = (*gate_up.shape, gate_up.rows, *sorted(act.items()))
    if key in _WARMED_QE or dataclasses.replace(Q8Grouped.takes, min_pairs=0).why_not(PX.shape(c)):
        return
    _WARMED_QE.add(key)
    for tile in (64, 128):
        mx.eval(run_grouped(Q8Grouped(c, gate_up, down, tile), c))
