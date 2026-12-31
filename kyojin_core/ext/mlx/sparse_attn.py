# SPDX-License-Identifier: MIT
"""The sparse-attention op on MLX, ONE module for every pack that attends over a per-row sparse key set (DS4.1 ring + pool latent decode, GLM-5 per-row key-list prompt flash).

Each query row attends over the keys its ids select, softmax(scale * q . k) @ v, in one of two memory layouts of the key set:
  attend / attend_rows / attend_sessions / attend_pooled    sliding window ring + top-k pooled latent rows, MQA (two MMA passes): one decode row, n verify
                          rows, S sessions with one pool buffer each (read in place), S sessions over one pool slab. fp16 / bf16, or an fp4 pool.
  latent_attention        prompt attention in latent space over per-row key lists (-1 = dead), one fused NAX kernel.

The head counts, head dim, dtypes, key width and pool packing are parameters; every route is the V1 kernel unchanged (bit-identical results).
"""
from __future__ import annotations

from collections import OrderedDict


import mlx.core as mx
import numpy as np

from kyojin_core.engine.exl3_state import lru
from kyojin_core.kv import dense_plan as DP
from . import kernels as KN
from . import msl as MSL



CK = 64
CK_ONE_SMALL = 32                                       # single-row chunk at short top-k lists: 160 threadgroups -> DS=1, no repeated key decode


def ck_for(K: int) -> int:
    """Chunk keys per threadgroup for the one-row step: 32 for top-k lists up to 512 (DS4.1: 512 + window -> 20 chunks, 160 threadgroups, DS=1,
    every packed pool row decoded once), 64 above (hy4: 2048, keeps the grid / softmax epilogue in check). The verify-rows and sessions kernels use the same chunking, so a row stays bit-identical to the one-row step."""
    return CK_ONE_SMALL if K <= 512 else CK
_AHEADER = """
#include <metal_simdgroup_matrix>
using namespace metal;
inline float trunc10(float x) { return as_type<float>(as_type<uint>(x) & 0xFFFFE000u); }
"""

_P1 = r"""
    constexpr uint NTH = 128;
    constexpr uint KPT = uint(CK) / 32;
    const uint HG = uint(H) / 8;
    const uint tg = threadgroup_position_in_grid.x;
    const uint hg = tg % HG, c = tg / HG;
    const uint tid = thread_position_in_threadgroup.x;
    const uint sg = simdgroup_index_in_threadgroup;
    const uint lane = thread_index_in_simdgroup;
    const uint K = idx_shape[0];
    const uint N = pool_shape[0];
    const uint NK = uint(W) + K;
    const int posv = pos[0];
    const float inf = metal::numeric_limits<float>::infinity();
    threadgroup T Qs[8 * D];
    threadgroup uint4 stg[CK * 8];
    threadgroup T* stage = (threadgroup T*)stg;
    threadgroup float Sg[8 * CK];
    threadgroup T Pg[8 * CK];
    threadgroup int rowi[CK];
    threadgroup uchar isr[CK];
    if (tid < CK) {
        const uint j = c * CK + tid;
        int code = -1; uchar ring_row = 0;
        if (j < NK) {
            if (j < uint(W)) { ring_row = 1; code = ((posv >= int(W) - 1) || (int(j) <= posv)) ? int(j) : -1; }
            else { const int ii = idx[j - uint(W)]; code = (ii >= 0 && uint(ii) < N) ? ii : -1; }
        }
        rowi[tid] = code; isr[tid] = ring_row;
    }
    for (uint e = tid; e < 8 * (D / 2); e += NTH) {
        const uint r = e / (D / 2), dp = e % (D / 2);
        const uint h = hg * 8 + r;
        float x1 = float(q[ulong(h) * D + 2 * dp]), x2 = float(q[ulong(h) * D + 2 * dp + 1]);
        if (2 * dp >= uint(D - RD)) {                              // q rope (mx.fast.rope traditional=True), rounded to T like the stock op
            const uint p0 = dp - uint(D - RD) / 2;
            const float cs = rt[2 * p0], sn = rt[2 * p0 + 1];
            const float y1 = float(static_cast<T>(x1 * cs - x2 * sn));
            const float y2 = float(static_cast<T>(x1 * sn + x2 * cs));
            x1 = y1; x2 = y2;
        }
        x1 = x1 * SCALE; x2 = x2 * SCALE;
        if (TRUNC) { x1 = trunc10(x1); x2 = trunc10(x2); }
        Qs[r * D + 2 * dp] = static_cast<T>(x1); Qs[r * D + 2 * dp + 1] = static_cast<T>(x2);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    // S = Q' K^T over the 64-dim slices of the key rows; the rows of slice s + 1 (the first V slice after the last one) are fetched into registers before the products of slice s
    uint4 pre[CK * 8 / NTH];
#define PREFETCH(SL) for (uint u = 0; u < CK * 8 / NTH; ++u) { const uint i = tid + u * NTH; const uint r = i / 8, part = i % 8; const int code = rowi[r]; uint4 v = uint4(0); if (code >= 0) { v = *(const device uint4*)((isr[r] ? (ring + ulong(code) * D) : (pool + ulong(code) * D)) + (SL) * 64 + part * 8); } pre[u] = v; }
    PREFETCH(0u)
    simdgroup_matrix<float, 8, 8> Sm[KPT];
    for (uint kp = 0; kp < KPT; ++kp) { Sm[kp] = simdgroup_matrix<float, 8, 8>(0.0f); }
    for (uint s = 0; s < uint(D) / 64; ++s) {
        for (uint u = 0; u < CK * 8 / NTH; ++u) { stg[tid + u * NTH] = pre[u]; }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        { const uint sn = (s + 1 < uint(D) / 64) ? s + 1 : 0u; PREFETCH(sn) }
        for (uint ks = 0; ks < 8; ++ks) {
            simdgroup_matrix<T, 8, 8> aq;
            simdgroup_load(aq, &Qs[s * 64 + ks * 8], D);
            for (uint kp = 0; kp < KPT; ++kp) {
                simdgroup_matrix<T, 8, 8> bk;
                simdgroup_load(bk, &stage[(sg * KPT + kp) * 8 * 64 + ks * 8], 64, ulong2(0, 0), true);
                simdgroup_multiply_accumulate(Sm[kp], aq, bk, Sm[kp]);
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    for (uint kp = 0; kp < KPT; ++kp) { simdgroup_store(Sm[kp], &Sg[(sg * KPT + kp) * 8], CK); }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    // chunk softmax numerators: head r = tid / 16, keys (CK/16) * (tid % 16) .. +(CK/16 - 1)
    {
        constexpr uint EPT = uint(CK) / 16;
        const uint r = tid / 16, q16 = tid % 16;
        float sv[EPT];
        float m = -inf;
        for (uint i = 0; i < EPT; ++i) {
            const uint k = q16 * EPT + i;
            sv[i] = (rowi[k] >= 0) ? Sg[r * CK + k] : -inf;
            m = metal::max(m, sv[i]);
        }
        m = metal::max(m, simd_shuffle_xor(m, 1u)); m = metal::max(m, simd_shuffle_xor(m, 2u));
        m = metal::max(m, simd_shuffle_xor(m, 4u)); m = metal::max(m, simd_shuffle_xor(m, 8u));
        float l = 0.0f;
        for (uint i = 0; i < EPT; ++i) {
            const float p = (m == -inf) ? 0.0f : metal::exp(sv[i] - m);
            l += p;
            Pg[r * CK + q16 * EPT + i] = static_cast<T>(p);
        }
        l += simd_shuffle_xor(l, 1u); l += simd_shuffle_xor(l, 2u); l += simd_shuffle_xor(l, 4u); l += simd_shuffle_xor(l, 8u);
        if (q16 == 0) { mpart[(c * HG + hg) * 8 + r] = m; lpart[(c * HG + hg) * 8 + r] = l; }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    // O = P V, 64 output dims at a time
    device float* ob = opart + ulong((c * HG + hg) * 8) * D;
    for (uint s = 0; s < uint(D) / 64; ++s) {
        for (uint u = 0; u < CK * 8 / NTH; ++u) { stg[tid + u * NTH] = pre[u]; }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (s + 1 < uint(D) / 64) { const uint sn = s + 1; PREFETCH(sn) }
        simdgroup_matrix<float, 8, 8> O0(0.0f), O1(0.0f);
        for (uint kt = 0; kt < uint(CK) / 8; ++kt) {
            simdgroup_matrix<T, 8, 8> a, b0, b1;
            simdgroup_load(a, &Pg[kt * 8], CK);
            simdgroup_load(b0, &stage[kt * 8 * 64 + (sg * 2) * 8], 64);
            simdgroup_load(b1, &stage[kt * 8 * 64 + (sg * 2 + 1) * 8], 64);
            simdgroup_multiply_accumulate(O0, a, b0, O0);
            simdgroup_multiply_accumulate(O1, a, b1, O1);
        }
        simdgroup_store(O0, ob + s * 64 + (sg * 2) * 8, D);
        simdgroup_store(O1, ob + s * 64 + (sg * 2 + 1) * 8, D);
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
"""


_HEADER_P = _AHEADER + """
constant ushort FP4_SLUTB[16] = {0x0000, 0x3800, 0x3C00, 0x3E00, 0x4000, 0x4200, 0x4400, 0x4600,
                                 0x8000, 0xB800, 0xBC00, 0xBE00, 0xC000, 0xC200, 0xC400, 0xC600};  // signed fp16 bits of E2M1 {-0, ..}
// e4m3 scale byte -> fp16 bits (all cube values are exact in fp16; bit construction, no exp2 / branch on the normal path)
inline ushort e4m3_to_half_bits(uchar b) {
    const uint e = (b >> 3) & 15u, m = b & 7u;
    const ushort sg = (b & 128u) ? 0x8000u : 0u;
    if (e == 0u) {
        const ushort sub[8] = {0x0000, 0x1800, 0x1C00, 0x1E00, 0x2000, 0x2100, 0x2200, 0x2300};
        return sg | sub[m];
    }
    return sg | ushort(((e + 8u) << 10) | (m << 7));
}
// 8 dims [d0, d0 + 8) of a pooled row stored as fp4 codes (2 per byte, vendor block 16 / e4m3 scale) -> 8 halves, bit-identical to the fake-quantized fp16 row
inline uint4 fp4_row8(const device uchar* codes, const device uchar* scales, ulong row, uint d0, uint D) {
    const uint w = *(const device uint*)(codes + row * (D / 2) + d0 / 2);
    const half sc = as_type<half>(e4m3_to_half_bits(scales[row * (D / 16) + d0 / 16]));
    const half2 sc2 = half2(sc, sc);
    const half2 p0 = half2(as_type<half>(FP4_SLUTB[w & 15u]), as_type<half>(FP4_SLUTB[(w >> 4) & 15u])) * sc2;
    const half2 p1 = half2(as_type<half>(FP4_SLUTB[(w >> 8) & 15u]), as_type<half>(FP4_SLUTB[(w >> 12) & 15u])) * sc2;
    const half2 p2 = half2(as_type<half>(FP4_SLUTB[(w >> 16) & 15u]), as_type<half>(FP4_SLUTB[(w >> 20) & 15u])) * sc2;
    const half2 p3 = half2(as_type<half>(FP4_SLUTB[(w >> 24) & 15u]), as_type<half>(FP4_SLUTB[(w >> 28) & 15u])) * sc2;
    return uint4(as_type<uint>(p0), as_type<uint>(p1), as_type<uint>(p2), as_type<uint>(p3));
}
"""
_OLD_LOAD = 'if (code >= 0) { v = *(const device uint4*)((isr[r] ? (ring + ulong(code) * D) : (pool + ulong(code) * D)) + (SL) * 64 + part * 8); }'
_P1P_LOAD = "if (code >= 0) { v = isr[r] ? *(const device uint4*)(ring + ulong(code) * D + (SL) * 64 + part * 8) : fp4_row8(poolc, pools, ulong(code), (SL) * 64 + part * 8, uint(D)); }"
# The one-row step at many heads and few chunks (DS4.1: 64 heads, window 128 + top-k 512 -> 8 x 10 = 80 threadgroups) leaves most of the GPU idle and runs the
# 2 x D / 64 slice passes of a threadgroup back to back. _P1S splits the P V output dims over DS threadgroups per (head group, chunk): each recomputes the same
# chunk scores and probabilities (same operands, same order) and writes D / DS of the partial output, so opart / mpart / lpart and the result are bit-identical
# to _P1; the key rows of a chunk are read DS times (adjacent threadgroups, cache hits).
_P1S = MSL.derive(_P1,
    ("    const uint hg = tg % HG, c = tg / HG;\n",
     "    const uint ds = tg % uint(DS), tgc = tg / uint(DS);\n    const uint hg = tgc % HG, c = tgc / HG;\n    const uint NSL = uint(D) / 64 / uint(DS), s0 = ds * NSL;\n"),
    ("{ const uint sn = (s + 1 < uint(D) / 64) ? s + 1 : 0u; PREFETCH(sn) }", "{ const uint sn = (s + 1 < uint(D) / 64) ? s + 1 : s0; PREFETCH(sn) }"),
    ("if (q16 == 0) { mpart", "if (q16 == 0 && ds == 0) { mpart"),
    ("    for (uint s = 0; s < uint(D) / 64; ++s) {\n        for (uint u = 0; u < CK * 8 / NTH; ++u) { stg[tid + u * NTH] = pre[u]; }\n        threadgroup_barrier(mem_flags::mem_threadgroup);\n"
     "        if (s + 1 < uint(D) / 64) { const uint sn = s + 1; PREFETCH(sn) }",
     "    for (uint s = s0; s < s0 + NSL; ++s) {\n        for (uint u = 0; u < CK * 8 / NTH; ++u) { stg[tid + u * NTH] = pre[u]; }\n        threadgroup_barrier(mem_flags::mem_threadgroup);\n"
     "        if (s + 1 < s0 + NSL) { const uint sn = s + 1; PREFETCH(sn) }"))
_P1SP = _P1S.replace(_OLD_LOAD, _P1P_LOAD).replace("const uint N = pool_shape[0];", "const uint N = poolc_shape[0];")

PV_SPLIT = -1                                                        # P V dims split of the one-row step: -1 = auto (_pv_split), > 0 forced (tests / benches)


def _pv_split(groups: int, D: int) -> int:
    """threadgroups per (head group, chunk) of the one-row step: double while fewer than 128 threadgroups, up to D / 64 (one 64-dim slice each). M5 Ultra,
    DS4.1 step at 80 groups: 1 / 2 / 4 / 8 = 33.7 / 28.3 / 34.8 / 51.9 us (dense), 43.0 / 34.7 / 43.6 / 67.5 (fp4); past ~160 threadgroups the repeated
    score pass costs more than the occupancy gains (the one-row step now picks CK=32 at K <= 512: 8 x 20 = 160 groups, DS=1, keys decoded once)"""
    return PV_SPLIT if PV_SPLIT > 0 else DP.pow2_splits(D // 64, min_keys=1, top=D, programs=groups, fill=128)



_P2 = r"""
    const uint h = threadgroup_position_in_grid.x;
    const uint tid = thread_position_in_threadgroup.x;
    const uint HG = uint(H) / 8;
    const uint hg = h / 8, r = h % 8;
    const float inf = metal::numeric_limits<float>::infinity();
    float m = -inf;
    for (uint c = 0; c < uint(NC); ++c) { m = metal::max(m, mpart[(c * HG + hg) * 8 + r]); }
    float l = 0.0f, a0 = 0.0f, a1 = 0.0f;
    if (m != -inf) {
        for (uint c = 0; c < uint(NC); ++c) {
            const uint ix = (c * HG + hg) * 8 + r;
            const float mc = mpart[ix];
            if (mc == -inf) { continue; }
            const float f = metal::exp(mc - m);
            l += f * lpart[ix];
            a0 += f * opart[ulong(ix) * D + 2 * tid];
            a1 += f * opart[ulong(ix) * D + 2 * tid + 1];
        }
        const float s = sink[h];
        const float den = l + metal::exp(s - m);
        a0 = a0 / den; a1 = a1 / den;
    }
    float x1 = float(static_cast<T>(a0)), x2 = float(static_cast<T>(a1));
    if (tid >= uint(D - RD) / 2) {                                 // inverse rope on the tail (the table holds cos / sin of the negated angles)
        const uint p = tid - uint(D - RD) / 2;
        const float cs = it[2 * p], sn = it[2 * p + 1];
        const float y1 = float(static_cast<T>(x1 * cs - x2 * sn));
        const float y2 = float(static_cast<T>(x1 * sn + x2 * cs));
        x1 = y1; x2 = y2;
    }
    out[ulong(h) * D + 2 * tid] = static_cast<T>(x1);
    out[ulong(h) * D + 2 * tid + 1] = static_cast<T>(x2);
"""



def usable(q: mx.array, ring: mx.array, heads: int) -> bool:
    return q.dtype in (mx.float16, mx.bfloat16) and heads % 8 == 0 and ring.shape[-1] % 64 == 0 and ring.shape[-1] >= 128


def _p1(tag: str, pool_in: str, extra: str, src, sc: float, fp4: bool, inputs: list, template: list, groups: int, size: int, D: int):
    """pass 1 of every form: (opart [size * D], mpart, lpart [size]) over `groups` threadgroups of 128. src: the dense / fp4 body of the form (or a builder of it)."""
    kern = KN._kern((sc,), "kyojin_attn_mma_p1" + tag + ("_fp4" if fp4 else ""), f"q ring {pool_in} {extra}", "opart mpart lpart",
                    lambda: (src() if callable(src) else src).replace("SCALE", f"{sc!r}f"), _HEADER_P if fp4 else _AHEADER)
    return kern(inputs=inputs, template=template, grid=(groups * 128, 1, 1), threadgroup=(128, 1, 1),
                output_shapes=[(size * D,), (size,), (size,)], output_dtypes=[mx.float32] * 3)


def _p2(parts, sink, it, dtype, D: int, rd: int, heads: int, NC: int, n: int = 0):
    """pass 2, the softmax merge over the chunks: n == 0 one step -> [1, heads, 1, D], else n rows / sessions / pooled rows -> [n, heads, D]."""
    kern = KN._kern(None, "kyojin_attn_mma_p2" + ("_rows" if n else ""), "opart mpart lpart sink it", "out", _P2R if n else _P2, _AHEADER)
    return kern(inputs=[*parts, sink, it], template=[("T", dtype), ("D", D), ("RD", rd), ("H", heads), ("NC", NC)],
                grid=((n or 1) * heads * (D // 2), 1, 1), threadgroup=(D // 2, 1, 1), output_shapes=[(n, heads, D) if n else (1, heads, 1, D)], output_dtypes=[dtype])[0]


def _shape(q, W: int, D: int, K: int, heads: int, rd: int, scale: float, trunc: bool):
    """(chunks NC, head groups HG, float32 scale, the template arguments every form shares). rows / sessions use the chunking of `attend` (bit-identical to it)."""
    ck = ck_for(K)
    tmpl = [("T", q.dtype), ("W", W), ("D", D), ("RD", rd), ("H", heads), ("CK", ck), ("TRUNC", trunc)]
    return -(-(W + K) // ck), heads // 8, float(np.float32(scale)), tmpl


def _pool_keys(pool, pools, D: int):
    """(fp4, key buffers) of a dense pool [.., D] or its fp4 codes [.., D / 2] + scales [.., D / 16]"""
    return (False, [pool.reshape(-1, D)]) if pools is None else (True, [pool.reshape(-1, D // 2), pools.reshape(-1, D // 16)])


def _row_passes(tag: str, src, q, rings, fp4: bool, keys: list, rest: list, K: int, sink, it, heads: int, rd: int, scale: float, trunc: bool, *,
                pool_in: str = "", extra: str = "idx rt pos", tmpl: tuple = ()):
    """both passes over n rows, each with its own ring [n, W, D] -> [n, H, D]; the forms differ by their pool buffers and by how a row finds its keys"""
    n, W, D = rings.shape
    NC, HG, sc, shared = _shape(q, W, D, K, heads, rd, scale, trunc)
    parts = _p1(tag, pool_in or ("poolc pools" if fp4 else "pool"), extra, src, sc, fp4, [q, rings.reshape(-1, D), *keys, *rest],
                [*shared, ("NC", NC), *tmpl], n * HG * NC, n * NC * heads, D)
    return _p2(parts, sink, it, q.dtype, D, rd, heads, NC, n)


def attend(q, ring, pool, idx, sink, rt, it, pos, heads: int, rd: int, scale: float, trunc: bool, pools=None) -> mx.array:
    """Same contract as `fuse_attn.attend` (q [1, 1, H * D] fp16, ring [1, W, D], pool [1, N, D], idx int32 [K], sink fp32 [H]) -> [1, H, 1, D].
    pools given: the pool is stored as fp4 codes (`fp4pack.pack(pool, 16, True)`: pool uint8 [N, D / 2], pools uint8 [N, D / 16]), dequantized inside the key / value
    staging copy, bit-identical to attending over the fake-quantized fp16 pool (the vendor already rounded the rows to this grid)."""
    _, W, D = ring.shape
    NC, HG, sc, tmpl = _shape(q, W, D, int(idx.size), heads, rd, scale, trunc)
    DS = _pv_split(HG * NC, D)
    fp4, keys = _pool_keys(pool, pools, D)
    parts = _p1("", "poolc pools" if fp4 else "pool", "idx rt pos", _P1SP if fp4 else _P1S, sc, fp4, [q, ring, *keys, idx.reshape(-1), rt, pos],
                tmpl + [("DS", DS)], HG * NC * DS, NC * heads, D)
    return _p2(parts, sink, it, q.dtype, D, rd, heads, NC)


# --------------------------------------------------------------------------------------------------------------- n rows of a verify pass
# The rows of a chained verify (fuse_attn.attend_rows contract) on the same two passes: the row r of the pass is one more grid dimension, it reads its own ring
# (fuse_attn.kv_apply: the base ring with the slots of rows 0 .. r written), its own top-k list, rope tables and position. Row r is bit-identical to `attend`
# on that row alone, so a verify row and a plain step run the same arithmetic.
_P1R = MSL.derive(_P1,
    ("    const uint tg = threadgroup_position_in_grid.x;\n",
     "    const uint tgr = threadgroup_position_in_grid.x;\n    const uint row = tgr / (HG * uint(NC));\n    const uint tg = tgr % (HG * uint(NC));\n"),
    ("    const uint K = idx_shape[0];\n", "    const uint K = idx_shape[1];\n    const device int* idr = idx + ulong(row) * K;\n"),
    ("const int ii = idx[j - uint(W)];", "const int ii = idr[j - uint(W)];"),
    ("    const int posv = pos[0];\n", "    const int posv = pos[row];\n"),
    ("const float cs = rt[2 * p0], sn = rt[2 * p0 + 1];", "const float cs = rt[row * uint(RD) + 2 * p0], sn = rt[row * uint(RD) + 2 * p0 + 1];"),
    ("q[ulong(h) * D", "q[(ulong(row) * H + h) * D", 2), ("ring + ulong(code) * D", "ring + (ulong(row) * uint(W) + ulong(code)) * D", 1),
                       ("(c * HG + hg)", "((row * uint(NC) + c) * HG + hg)", 3))

_P2R = MSL.derive(_P2,
    ("    const uint h = threadgroup_position_in_grid.x;\n",
     "    const uint hr = threadgroup_position_in_grid.x;\n    const uint row = hr / uint(H);\n    const uint h = hr % uint(H);\n"),
    ("const float cs = it[2 * p], sn = it[2 * p + 1];", "const float cs = it[row * uint(RD) + 2 * p], sn = it[row * uint(RD) + 2 * p + 1];"),
    ("(c * HG + hg)", "((row * uint(NC) + c) * HG + hg)", 2), ("out[ulong(h) * D", "out[(ulong(row) * H + h) * D", 2))

_OLD_LOAD_R = _OLD_LOAD.replace("ring + ulong(code) * D", "ring + (ulong(row) * uint(W) + ulong(code)) * D")
_P1P_LOAD_R = _P1P_LOAD.replace("ring + ulong(code) * D", "ring + (ulong(row) * uint(W) + ulong(code)) * D")
assert _P1R.count(_OLD_LOAD_R) == 1 and _P1R.count("const uint N = pool_shape[0];") == 1
_P1RP = _P1R.replace(_OLD_LOAD_R, _P1P_LOAD_R).replace("const uint N = pool_shape[0];", "const uint N = poolc_shape[0];")


def attend_rows(q, rings, pool, idx, sink, rt_all, it_all, pos, heads: int, rd: int, scale: float, trunc: bool, pools=None) -> mx.array:
    """q [n, H * D] fp16, rings [n, W, D] (fuse_attn.kv_apply), pool [1, N, D], idx int32 [n, K], sink fp32 [H], rope tables [n, rd], pos int32 [n] -> [n, H, D].
    pools given: fp4 pool (pool uint8 [1, N, D / 2], pools uint8 [1, N, D / 16]), each selected row decoded inside the staging copy instead of unpacking the n x K
    rows to a dense slab first."""
    n, _, D = rings.shape
    K = int(idx.shape[-1])
    fp4, keys = _pool_keys(pool, pools, D)
    return _row_passes("_rows", _P1RP if fp4 else _P1R, q, rings, fp4, keys, [idx.reshape(n, K), rt_all, pos], K, sink, it_all, heads, rd, scale, trunc)


SESS_MAX = 11                                                            # Metal 31-buffer cap: p1s = 2*11+8 = 30 <= 31; p1sp (fp4) = 2*11+9 = 31 <= 31 (12 exceeds 31)


# Sessions / pooled bodies: _P1R with the key-list length from the template, and the per-row pool picked among S buffers (sessions) or an offset into one (pooled).
_OLD_K = "    const uint K = idx_shape[1];\n    const device int* idr = idx + ulong(row) * K;\n"
_KI = "    const uint K = uint(KI);\n    const device int* idr = idx + ulong(row) * K;\n"
_POOL_N = "    const uint N = pool_shape[0];\n"
_PICK_LOAD_FP4 = _P1P_LOAD_R.replace("poolc, pools,", "poolcr, poolsr,")


def _p1_multi(*edits) -> str:
    src = MSL.derive(_P1R, *edits)
    assert "_shape" not in src
    return src


def _p1s_source(S: int, fp4: bool = False) -> str:
    """S sessions x NR rows (session major), one pool buffer (pair) and, dense, one [NR, K] key list per session."""
    ses = "    const uint ses = row / uint(NR);\n"
    pick = lambda name: MSL.pick(name, S, cond="ses == {}u")
    if fp4:
        return _p1_multi((_OLD_K, _KI), (_POOL_N, f"{ses}    const uint N = uint(lens[ses]);\n    const device uchar* poolcr = {pick('poolc')};\n    const device uchar* poolsr = {pick('pools')};\n"),
                         (_OLD_LOAD_R, _PICK_LOAD_FP4))
    return _p1_multi((_OLD_K, f"    const uint K = uint(KI);\n{ses}    const device int* idr = {pick('idx')} + ulong(row % uint(NR)) * K;\n"),
                     (_POOL_N, f"    const uint N = uint(lens[ses]);\n    const device T* poolr = {pick('pool')};\n"), ("(pool + ulong(code) * D)", "(poolr + ulong(code) * D)"))


def _p1_pooled_source(fp4: bool = False) -> str:
    """S sessions over ONE contiguous pool (dense [total_p, D] or fp4 poolc [total_p, D/2] + pools [total_p, D/16]) indexed by tbl int32 [S, 4] = [pool_off, pool_len,
    ring_slot, pos]: constant 9 / 10 Metal buffers for ANY S."""
    off = "    const ulong pool_off = ulong(uint(tbl[row * 4 + 0]));\n    const uint N = uint(tbl[row * 4 + 1]);\n"
    pos = ("    const int posv = pos[row];\n", "    const int posv = tbl[row * 4 + 3];\n")
    if fp4:
        return _p1_multi((_OLD_K, _KI), (_POOL_N, off + "    const device uchar* poolcr = poolc + pool_off * (uint(D) / 2);\n    const device uchar* poolsr = pools + pool_off * (uint(D) / 16);\n"),
                         pos, (_OLD_LOAD_R, _PICK_LOAD_FP4))
    return _p1_multi((_OLD_K, _KI), (_POOL_N, off + "    const device T* poolr = pool + pool_off * uint(D);\n"), pos, ("(pool + ulong(code) * D)", "(poolr + ulong(code) * D)"))


_lens: OrderedDict = OrderedDict()


def _lens_array(ns: tuple) -> mx.array:
    return lru(_lens, ns, lambda: mx.array(list(ns), dtype=mx.int32), 256)


def attend_sessions(q, rings, pools, idxs, sink, rt_all, it_all, pos, heads: int, rd: int, scale: float, trunc: bool, rows: int = 1) -> mx.array:
    """S <= SESS_MAX sessions, `rows` rows each (session major, R = S * rows): q [R, H * D] fp16, rings [R, W, D] (the ring each row reads), pools: S arrays
    [1, N_s, D] or PackedViews, idxs: S int32 lists [rows, K] of the same K, sink fp32 [H], rope tables [R, rd], pos int32 [R] -> [R, H, D];
    row r == attend(q[r], rings[r], pools[r // rows], idxs[r // rows][r % rows], ...)."""
    R, _, D = rings.shape
    S = len(pools)
    assert 1 <= S <= SESS_MAX and len(idxs) == S and R == S * rows
    K = int(idxs[0].size) // rows
    assert all(int(i.size) == K * rows for i in idxs)
    codes = [q.dtype == mx.float16 and getattr(p, "block", 0) == 16 and getattr(p, "e4m3", False) and hasattr(p, "codes") for p in pools]    # size-ok: FP4 block
    fp4 = all(codes)
    if not fp4 and any(codes):
        # Sessions store their pools apart (one that left the fp4 grid stays dense): one launch per form, the rows put back in place. Unpacking
        # the packed sessions for the dense kernel instead costs one MLX op chain per session and layer, every step.
        forms = [[i for i in range(S) if codes[i] is f] for f in (True, False)]
        out = []
        span = lambda ss: [s * rows + j for s in ss for j in range(rows)]
        for part in forms:
            at = mx.array(span(part), dtype=mx.int32)
            out.append(attend_sessions(q[at], rings[at], [pools[i] for i in part], [idxs[i] for i in part], sink, rt_all[at], it_all[at], pos[at],
                                       heads, rd, scale, trunc, rows))
        order = span(forms[0] + forms[1])
        return mx.concatenate(out, axis=0)[mx.array([order.index(i) for i in range(R)], dtype=mx.int32)]
    if not fp4 and any(hasattr(p, "codes") for p in pools):
        from . import cdecpack as CD
        pairs = [CD.compact(p, ix) if hasattr(p, "codes") else (p, ix) for p, ix in zip(pools, idxs)]
        pools, idxs = [p for p, _ in pairs], [ix for _, ix in pairs]
    pad = SESS_MAX - S

    def names(stem):
        return " ".join(f"{stem}{i}" for i in range(SESS_MAX))

    def padded(xs):
        return xs + [xs[0]] * pad

    if fp4:
        keys = padded([p.codes.reshape(-1, D // 2) for p in pools]) + padded([p.scales.reshape(-1, D // 16) for p in pools])
        keys.append(mx.concatenate([i.reshape(rows, K).astype(mx.int32) for i in idxs], axis=0))
        pool_in, extra = f"{names('poolc')} {names('pools')}", "idx rt pos lens"
        lens = tuple(int(p.n) for p in pools)
    else:
        pl = [p.reshape(-1, D) for p in pools]
        keys = padded(pl) + padded([i.reshape(-1) for i in idxs])
        pool_in, extra = names("pool"), f"{names('idx')} rt pos lens"
        lens = tuple(int(p.shape[0]) for p in pl)
    return _row_passes("_sessions", lambda: _p1s_source(SESS_MAX, fp4), q, rings, fp4, keys, [rt_all, pos, _lens_array(lens)], K, sink, it_all, heads, rd, scale, trunc,
                       pool_in=pool_in, extra=extra, tmpl=(("KI", K), ("NR", rows)))


def attend_pooled(q: mx.array, rings: mx.array, pool, idx: mx.array, sink: mx.array, rt_all: mx.array, it_all: mx.array, tbl: mx.array,
                  heads: int, rd: int, scale: float, trunc: bool, pools: mx.array | None = None) -> mx.array:
    """S sessions (ANY S >= 1, constant O(1) Metal buffers: 9 dense / 10 fp4), one decode row each:
    q [S, H * D] fp16, rings [S, W, D] (already written), pool: dense [total_p, D] or fp4 (poolc [total_p, D/2], pools [total_p, D/16])
    (or pass pool=poolc, pools=pools), idx int32 [S, K], sink fp32 [H], rt_all / it_all fp32 [S, rd],
    tbl int32 [S, 4] = [pool_off, pool_len, ring_slot, pos] -> [S, H, D]; row r == attend(q[r], rings[r], pool_r, idx[r], ...) bit for bit."""
    S, _, D = rings.shape
    assert S >= 1 and tbl.shape == (S, 4)
    idx = idx.reshape(S, -1)
    if pools is None and isinstance(pool, (tuple, list)):
        pool, pools = pool
    fp4, keys = _pool_keys(pool, pools, D)
    K = int(idx.shape[1])
    return _row_passes("_pooled", lambda: _p1_pooled_source(fp4), q.reshape(S, heads * D), rings, fp4, keys, [idx, rt_all, tbl], K, sink, it_all, heads, rd, scale, trunc,
                       extra="idx rt tbl", tmpl=(("KI", K),))



ENABLED = True


def takes(D: int) -> bool:
    """latent widths of the flash kernel: 32 dims per accumulator, 4 simdgroups x at most 4 accumulators"""
    return D % 128 == 0 and 0 < D <= 512


_HEADER = """#include <MetalPerformancePrimitives/MetalPerformancePrimitives.h>
using namespace mpp::tensor_ops;
"""
# P x V takes the weights rounded once to the type of the store. A second product with what that rounding left (P = hi + lo) cost a fifth to a quarter of the
# kernel and moved the error of the result from 1.15 to 1.00 times what storing it rounds; the one-row route of the same attention is at 1.4-5 times.
_SOURCE = r"""    constexpr int BK = 128;
    constexpr int DO = D / 4, NP = DO / 32;                   // output dims of a simdgroup, its accumulators
    const int L = params[0];
    const int Kn = params[1];
    const int TOPK = params[2];
    const int q_off = params[3];
    const float scale_log2 = scale[0] * 1.44269504088896341f;
    const int qi = int(threadgroup_position_in_grid.x);
    const int hh = int(threadgroup_position_in_grid.y);
    const uint sg = simdgroup_index_in_threadgroup;
    const uint lane = thread_index_in_simdgroup;
    const uint tid = sg * 32 + lane;
    const int hg = int(sg) / 4;
    const int j4 = int(sg) % 4;   // QK + softmax: key quarter; PV: dim quarter
    const int q_abs = q_off + qi;
    const int head0 = (hh * HG + hg) * 16;
#ifdef MSV_DSA_VALUES
    // keys and values of a K / V head that `HK_HEADS` query heads share
    const device T* kv = keys + ulong(head0 / HK_HEADS) * keys_strides[0];
    const device T* vv = vals + ulong(head0 / HK_HEADS) * vals_strides[0];
    const ulong ksn = keys_strides[1], vsn = vals_strides[1];
#else
    const device T* vv = kv;
    const ulong ksn = D, vsn = D;
#endif

    const short qid = short(lane >> 2);
    const short fm = short((qid & 4) | ((lane >> 1) & 3));
    const short fn = short(((qid & 2) | (lane & 1)) * 4);
    // Lanes with fn == 0: one per row (fm) of a fragment after the
    // xor-1 / xor-8 row reductions.
    const bool row_writer = (lane & 9u) == 0u;

    threadgroup int sel[2][BK];
    threadgroup int live[2][BK / 32];
    threadgroup float red_max[HG][4][16];
    threadgroup float red_sum[HG][4][16];
    // P pieces per (head group, 16-key step, lane): the 8 values of the
    // lane's fragment slots (rows fm, fm + 8 x keys fn .. fn + 3).
    threadgroup T p_hi[HG][BK / 16][32 * 8];

    constexpr auto qk_desc = matmul2d_descriptor(
        16, 32, 16, false, true, true,
        matmul2d_descriptor::mode::multiply_accumulate);
    matmul2d<qk_desc, execution_simdgroup> qk_op;
    constexpr auto pv_desc = matmul2d_descriptor(
        16, 32, 16, false, false, true,
        matmul2d_descriptor::mode::multiply_accumulate);
    matmul2d<pv_desc, execution_simdgroup> pv_op;

    auto pa = pv_op.template get_left_input_cooperative_tensor<T, T, float>();
    auto pb = pv_op.template get_right_input_cooperative_tensor<T, T, float>();
    auto o0 = pv_op.template get_destination_cooperative_tensor<
        metal::remove_addrspace_t<decltype(pa)>, metal::remove_addrspace_t<decltype(pb)>, float>();
    auto o1 = pv_op.template get_destination_cooperative_tensor<
        metal::remove_addrspace_t<decltype(pa)>, metal::remove_addrspace_t<decltype(pb)>, float>();
    auto o2 = pv_op.template get_destination_cooperative_tensor<
        metal::remove_addrspace_t<decltype(pa)>, metal::remove_addrspace_t<decltype(pb)>, float>();
    auto o3 = pv_op.template get_destination_cooperative_tensor<
        metal::remove_addrspace_t<decltype(pa)>, metal::remove_addrspace_t<decltype(pb)>, float>();
    for (short e = 0; e < 16; ++e) {
        o0[e] = 0.0f;
        o1[e] = 0.0f;
        o2[e] = 0.0f;
        o3[e] = 0.0f;
    }
    float m_run[2] = {-FLT_MAX, -FLT_MAX};
    float l_run[2] = {0.0f, 0.0f};

    const device T* qr0 = q + (ulong(head0 + fm) * L + qi) * D + fn;
    const device T* qr1 = q + (ulong(head0 + fm + 8) * L + qi) * D + fn;
#ifdef MSV_DSA_ROPE
    const device T* qp0 = qpe + (ulong(head0 + fm) * L + qi) * DR + fn;
    const device T* qp1 = qpe + (ulong(head0 + fm + 8) * L + qi) * DR + fn;
#endif
    // `auto`: an index array of fewer than 8 slots is bound in the constant address space.
    const auto idx_row = idx + ulong(qi) * TOPK;

    auto stage = [&](int t, int b) {
        if (tid < uint(BK)) {
            const int slot = t * BK + int(tid);
            int kp = slot < TOPK ? int(idx_row[slot]) : -1;
            if (kp < 0 || kp >= Kn || kp > q_abs) {
                kp = -1;
            }
            sel[b][tid] = kp;
            const bool any_live = simd_any(kp >= 0);
            if (lane == 0) {
                live[b][sg] = any_live ? 1 : 0;
            }
        }
    };

    const int n_tiles = (TOPK + BK - 1) / BK;
    stage(0, 0);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (int t = 0; t < n_tiles; ++t) {
        const int buf = t & 1;
        const int tile_keys = min(BK, TOPK - t * BK);
        // Unused slots sort last in the indexer's top-k rows: skip tiles
        // with no live key (uniform across the threadgroup).
        if ((live[buf][0] | live[buf][1] | live[buf][2] | live[buf][3]) == 0) {
            threadgroup_barrier(mem_flags::mem_threadgroup);
            if (t + 1 < n_tiles) {
                stage(t + 1, buf ^ 1);
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            continue;
        }

        // ---- S = Q K^T for key quarter j4 (16 heads x 32 keys).
        auto qa = qk_op.template get_left_input_cooperative_tensor<T, T, float>();
        auto kb = qk_op.template get_right_input_cooperative_tensor<T, T, float>();
        auto sc = qk_op.template get_destination_cooperative_tensor<
            metal::remove_addrspace_t<decltype(qa)>, metal::remove_addrspace_t<decltype(kb)>, float>();
        for (short e = 0; e < 16; ++e) {
            sc[e] = 0.0f;
        }
        if (j4 * 32 < tile_keys) {
            const device T* kr[2][2];
            for (short tn = 0; tn < 2; ++tn) {
                for (short i = 0; i < 2; ++i) {
                    const int kp = sel[buf][j4 * 32 + tn * 16 + fm + i * 8];
                    kr[tn][i] = kv + ulong(max(kp, 0)) * ksn + fn;
                }
            }
            _Pragma("clang loop unroll_count(4)")
            for (short kk = 0; kk < D; kk += 16) {
                for (short j = 0; j < 4; ++j) {
                    qa[j] = qr0[kk + j];
                    qa[4 + j] = qr1[kk + j];
                }
                for (short tn = 0; tn < 2; ++tn) {
                    for (short i = 0; i < 2; ++i) {
                        for (short j = 0; j < 4; ++j) {
                            kb[tn * 8 + i * 4 + j] = kr[tn][i][kk + j];
                        }
                    }
                }
                qk_op.run(qa, kb, sc);
            }
#ifdef MSV_DSA_ROPE
            // The roped part: the query's against each selected row's roped key.
            const device T* pr[2][2];
            for (short tn = 0; tn < 2; ++tn) {
                for (short i = 0; i < 2; ++i) {
                    const int kp = sel[buf][j4 * 32 + tn * 16 + fm + i * 8];
                    pr[tn][i] = pe + ulong(max(kp, 0)) * DR + fn;
                }
            }
            for (short kk = 0; kk < DR; kk += 16) {
                for (short j = 0; j < 4; ++j) {
                    qa[j] = qp0[kk + j];
                    qa[4 + j] = qp1[kk + j];
                }
                for (short tn = 0; tn < 2; ++tn) {
                    for (short i = 0; i < 2; ++i) {
                        for (short j = 0; j < 4; ++j) {
                            kb[tn * 8 + i * 4 + j] = pr[tn][i][kk + j];
                        }
                    }
                }
                qk_op.run(qa, kb, sc);
            }
#endif
        }
        bool ok[2][4];
        for (short tn = 0; tn < 2; ++tn) {
            for (short j = 0; j < 4; ++j) {
                ok[tn][j] = sel[buf][j4 * 32 + tn * 16 + fn + j] >= 0;
            }
        }
        // Partial row max of the raw scores over the quarter (scale > 0 and
        // rounding is monotonic: max(s) * c == max(s * c) bitwise).
        float pmx[2];
        for (short i = 0; i < 2; ++i) {
            float m = -FLT_MAX;
            for (short tn = 0; tn < 2; ++tn) {
                for (short j = 0; j < 4; ++j) {
                    m = ok[tn][j] ? max(m, float(sc[tn * 8 + i * 4 + j])) : m;
                }
            }
            m = max(m, simd_shuffle_xor(m, ushort(1)));
            m = max(m, simd_shuffle_xor(m, ushort(8)));
            pmx[i] = m;
        }
        if (row_writer) {
            red_max[hg][j4][fm] = pmx[0];
            red_max[hg][j4][fm + 8] = pmx[1];
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (t + 1 < n_tiles) {
            stage(t + 1, buf ^ 1);
        }

        // ---- Tile row max (the same value in the 4 simdgroups of the group).
        float factor[2];
        float mnew[2];
        for (short i = 0; i < 2; ++i) {
            const int r = fm + i * 8;
            const float m = max(max(red_max[hg][0][r], red_max[hg][1][r]),
                                max(red_max[hg][2][r], red_max[hg][3][r]));
            // no usable key in the tile: keep the running max
            const float cand = m == -FLT_MAX ? -FLT_MAX : m * scale_log2;
            mnew[i] = max(m_run[i], cand);
            factor[i] = fast::exp2(m_run[i] - mnew[i]);
            m_run[i] = mnew[i];
        }
        // ---- P of this quarter, once: exp2, rounded to T, row sums.
        float rs[2] = {0.0f, 0.0f};
        for (short tn = 0; tn < 2; ++tn) {
            vec<T, 8> h;
            for (short i = 0; i < 2; ++i) {
                for (short j = 0; j < 4; ++j) {
                    const float e = ok[tn][j]
                        ? fast::exp2(float(sc[tn * 8 + i * 4 + j]) * scale_log2 - mnew[i])
                        : 0.0f;
                    const T hi = T(e);
                    h[i * 4 + j] = hi;
                    rs[i] += e;
                }
            }
            const int ks = j4 * 2 + tn;
            *(threadgroup vec<T, 8>*)(&p_hi[hg][ks][lane * 8]) = h;
        }
        for (short i = 0; i < 2; ++i) {
            rs[i] += simd_shuffle_xor(rs[i], ushort(1));
            rs[i] += simd_shuffle_xor(rs[i], ushort(8));
        }
        if (row_writer) {
            red_sum[hg][j4][fm] = rs[0];
            red_sum[hg][j4][fm + 8] = rs[1];
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        // ---- O = O * factor + P V for dim quarter j4 over the whole tile.
        // (factor == 1 exactly for every row of the simdgroup: O * 1 == O.)
        if (!simd_all(factor[0] == 1.0f && factor[1] == 1.0f)) {
            for (short e = 0; e < 16; ++e) {
                const float f = factor[(e >> 2) & 1];
                o0[e] *= f;
                o1[e] *= f;
                o2[e] *= f;
                o3[e] *= f;
            }
        }
        for (short i = 0; i < 2; ++i) {
            const int r = fm + i * 8;
            const float tsum = ((red_sum[hg][0][r] + red_sum[hg][1][r]) + red_sum[hg][2][r]) + red_sum[hg][3][r];
            l_run[i] = l_run[i] * factor[i] + tsum;
        }
        const int n_ks = (tile_keys + 15) / 16;
        for (short ks = 0; ks < n_ks; ++ks) {
            const vec<T, 8> h = *(const threadgroup vec<T, 8>*)(&p_hi[hg][ks][lane * 8]);
            for (short e = 0; e < 8; ++e) {
                pa[e] = h[e];
            }
            const int kp0 = sel[buf][ks * 16 + fm];
            const int kp1 = sel[buf][ks * 16 + fm + 8];
            const device T* v0 = vv + ulong(max(kp0, 0)) * vsn + j4 * DO + fn;
            const device T* v1 = vv + ulong(max(kp1, 0)) * vsn + j4 * DO + fn;
            for (short np = 0; np < NP; ++np) {
                for (short tn = 0; tn < 2; ++tn) {
                    for (short j = 0; j < 4; ++j) {
                        pb[tn * 8 + j] = v0[np * 32 + tn * 16 + j];
                        pb[tn * 8 + 4 + j] = v1[np * 32 + tn * 16 + j];
                    }
                }
                if (np == 0) {
                    pv_op.run(pa, pb, o0);
                } else if (np == 1) {
                    pv_op.run(pa, pb, o1);
                } else if (np == 2) {
                    pv_op.run(pa, pb, o2);
                } else {
                    pv_op.run(pa, pb, o3);
                }
            }
        }
    }

    for (short i = 0; i < 2; ++i) {
        device T* orow = out + (ulong(head0 + fm + i * 8) * L + qi) * D + j4 * DO + fn;
        const float denom = l_run[i] > 0.0f ? l_run[i] : 1.0f;
        for (short tn = 0; tn < 2; ++tn) {
            for (short j = 0; j < 4; ++j) {
                const short e = tn * 8 + i * 4 + j;
                orow[tn * 16 + j] = T(o0[e] / denom);
                if (NP > 1) orow[32 + tn * 16 + j] = T(o1[e] / denom);
                if (NP > 2) orow[64 + tn * 16 + j] = T(o2[e] / denom);
                if (NP > 3) orow[96 + tn * 16 + j] = T(o3[e] / denom);
            }
        }
    }"""
def latent_attention(q_lat, latent, ids, scale: float):
    """softmax(scale * q_lat . latent[ids]) @ latent[ids] -> [1, H, T, D] fp16."""
    _, H, T, D = q_lat.shape
    N, W = latent.shape[2], ids.shape[2]
    qv, kv, iv = mx.contiguous(q_lat.squeeze(0)), latent.squeeze((0, 1)), ids.squeeze(0)
    kern = KN._kern(None, "kyojin_glm_dsa_fused", "q kv idx params scale", "out", _SOURCE, _HEADER)
    out = kern(inputs=[qv, kv, iv, mx.array([T, N, W, N - T], dtype=mx.int32), mx.array([scale], dtype=mx.float32)],
                template=[("T", mx.float16), ("D", D), ("HG", 2)], grid=(T * 256, H // 32, 1), threadgroup=(256, 1, 1), output_shapes=[(H, T, D)], output_dtypes=[mx.float16])[0]
    return out[None]


SLICE_MIN = 32          # rows from which the slice kernel is the faster (2048 keys, 16 heads x 256: 9 rows 0.54 ms against 0.43, 16 rows 0.57 / 0.53, 64 rows 0.46 / 1.17; bf16 store, 32 rows 0.37 / 0.43, 8192 rows 7.2 / 62.8)


def _nax() -> bool:
    from .idx_score import _nax as on
    return on()


def slice_takes(q, k, v, K: int) -> bool:
    """q [T, Hq, D] over k / v [N, Hkv, D], K keys a row: whole groups of 16 query heads on a K / V head, fp16 or bf16 stores"""
    T, H, D = q.shape
    return ENABLED and T >= SLICE_MIN and _nax() and takes(D) and H % (16 * k.shape[1]) == 0 and k.dtype == v.dtype and k.dtype in (mx.float16, mx.bfloat16)


def slice_attention(q, k, v, idx, valid, scale: float):
    """softmax(scale * q . k[idx]) @ v[idx], each row over its own keys (valid: bool) -> [T, Hq, D] in q's dtype: the matrix kernel of `latent_attention`
    with values of their own. fp32 scores and sums, weights rounded to the type of the store"""
    T, H, D = q.shape
    N, Hkv, W = k.shape[0], k.shape[1], idx.shape[1]
    hg = 2 if H // Hkv % 32 == 0 else 1
    ids = mx.where(valid, idx.astype(mx.int32), -1)
    kern = KN._kern(None, "kyojin_slice_keys", "q keys vals idx params scale", "out", "#define MSV_DSA_VALUES\n" + _SOURCE, _HEADER, ensure_row_contiguous=False)
    out = kern(inputs=[mx.contiguous(q.astype(k.dtype).transpose(1, 0, 2)), k.transpose(1, 0, 2), v.transpose(1, 0, 2), mx.contiguous(ids),
                       mx.array([T, N, W, N], dtype=mx.int32), mx.array([scale], dtype=mx.float32)],
               template=[("T", k.dtype), ("D", D), ("HG", hg), ("HK_HEADS", H // Hkv)], grid=(T * 128 * hg, H // (16 * hg), 1), threadgroup=(128 * hg, 1, 1),
               output_shapes=[(H, T, D)], output_dtypes=[k.dtype])[0]
    return out.transpose(1, 0, 2).astype(q.dtype)
