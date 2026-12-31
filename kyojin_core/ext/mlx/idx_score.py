# SPDX-License-Identifier: MIT
"""The DSA indexer score op on MLX, ONE module for every pack that carries an indexer (Nano H=4 fp32 contract, DS4.1 / GLM 32 x 128 half contract).

score_rows is the entry:  out[r, t] = sum_h relu(q[r, h] . keys[r, t]) * w[r, h]  (-inf where t >= lens[r] or the candidate mask drops the key)
  parameters: shapes (rows, heads, dims), keys (dense fp16 / bf16, fp4 (codes, scales), or transposed [D, C]), visible mask (lens per row / cand bool mask),
              candidate blocks (blocks int32 [m]: score only those 8-key blocks); the dtype of w is the head contract (half: each head term rounded to the
              key dtype, fp32 sum in the kernel's 4-group tree = the DS4.1 rt contract; fp32: fp32 head terms summed in head order = the Nano / GLM fp32
              contract, matmul product + the shared score_post epilogue).
The named entries below (scores, scores_rows, scores_blocks, scores_sessions, scores_pooled) are the batchings of that one op, each over dense keys or a
(codes, scales) pair.
"""
from __future__ import annotations

import mlx.core as mx
from . import kernels as KN
from . import msl as MSL

NSG = 4          # simdgroups per scoring threadgroup
TPT = 16         # 8-key tiles per simdgroup
GT = 4           # tiles per pass over the query matrix (dense path)

_HEADER = """
#include <metal_simdgroup_matrix>
using namespace metal;
template <typename T> inline uint skey(T v) {
    ushort u = as_type<ushort>(v);
    if (u == 0x8000u || u == 0u) { return 0x8000u; }
    return (u & 0x8000u) ? uint((~u) & 0xFFFFu) : uint(u | 0x8000u);
}
inline uint skey(float v) {
    uint u = as_type<uint>(v);
    if (u == 0x80000000u) { u = 0u; }
    return (u & 0x80000000u) ? ~u : (u | 0x80000000u);
}
// skey, and 0 for a score no key may be selected with (-inf, +inf, nan)
template <typename T> inline uint fkey(T v) { const uint k = skey(v); return (k > skey(T(-INFINITY)) && k < skey(T(INFINITY))) ? k : 0u; }
template <typename P> inline float blockmax(P sc, uint nn, uint i) {
    float m = -INFINITY;
    uint e = metal::min(i * 8 + 8, nn);
    for (uint j = i * 8; j < e; ++j) { m = metal::max(m, float(sc[j])); }
    return m;
}
inline uint tg_excl_scan(uint v, threadgroup uint* red, uint sg, uint lane, uint nsg, thread uint& total) {
    uint p = simd_prefix_exclusive_sum(v);
    if (lane == 31) { red[sg] = p + v; }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    uint base = 0; uint tot = 0;
    for (uint s = 0; s < nsg; ++s) { uint r = red[s]; if (s < sg) { base += r; } tot += r; }
    total = tot;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    return base + p;
}
"""

_HEADER_P = _HEADER + """
constant float FP4_LUT[8] = {0.0f, 0.5f, 1.0f, 1.5f, 2.0f, 3.0f, 4.0f, 6.0f};
constant float FP4_SLUT[16] = {0.0f, 0.5f, 1.0f, 1.5f, 2.0f, 3.0f, 4.0f, 6.0f,
                               -0.0f, -0.5f, -1.0f, -1.5f, -2.0f, -3.0f, -4.0f, -6.0f};
// the value of dim d of key row k stored as fp4 codes (2 per byte, vendor block 32 / power-of-two scale) -> T, bit-identical to fp4pack.unpack of the row
// C / S: MLX binds an input under 8 elements as `constant` (one key: 4 scale bytes), larger ones as `device`
template <typename T, typename C, typename S> inline T fp4_key(C cod, S sca, uint k, uint d, uint DI) {
    const uint b = uint(cod[ulong(k) * (DI / 2) + (d >> 1)]);
    const uint c = (d & 1u) ? (b >> 4) : (b & 15u);
    const float mag = FP4_SLUT[c];
    const float sv = as_type<float>(uint(sca[ulong(k) * (DI / 32) + (d >> 5)]) << 23);
    return static_cast<T>(mag * sv);
}
"""

_HEADER_NAX = _HEADER + """
#include <metal_stdlib>
#include <metal_tensor>
#include <MetalPerformancePrimitives/MetalPerformancePrimitives.h>
using namespace mpp::tensor_ops;
"""

_HEADER_P_NAX = _HEADER_P + """
#include <metal_stdlib>
#include <metal_tensor>
#include <MetalPerformancePrimitives/MetalPerformancePrimitives.h>
using namespace mpp::tensor_ops;
"""

def _row_axis(per: str) -> str:
    """the row axis of a batched pass: row u = tg / nt, one row per threadgroup block of nt = ceil(Tm / keys per threadgroup)."""
    return """    const uint Tm = ip[0];
    const uint Ck = ip[1];
    const uint Tc = ip[2];
    const uint nt = (Tm + NSG * TPT * PER - 1) / (NSG * TPT * PER);
    const uint u = tg / nt;
    const uint gt = tg % nt;
""".replace("PER", per)


_IDS = """    const uint tg = threadgroup_position_in_grid.x;
    const uint sg = simdgroup_index_in_threadgroup;
    const uint lane = thread_index_in_simdgroup;
    const uint tid = sg * 32 + lane;
"""
_NN_ROW = "    const uint nn = metal::min(uint(lens[u]), Tm);\n"
_BAR = "    threadgroup_barrier(mem_flags::mem_threadgroup);\n"


def _load_qw(rows: bool) -> str:
    q, w = ("ulong(u) * 32 * 128 + i", "wts[u * 32 + tid]") if rows else ("i", "w[tid]")
    return f"    for (uint i = tid; i < 32 * 128; i += NSG * 32) {{ Qs[i] = q[{q}]; }}\n    if (tid < 32) {{ Wh[tid] = float({w}); }}\n"


def _head_term(rows: bool, T: str, wh: str) -> str:
    """s += one head of one key: rounded to the key dtype (the only form of the rows kernels) or, one-row with F32, the fp32 product."""
    round_ = (f"{T} c = static_cast<{T}>(cf); c = c > static_cast<{T}>(0) ? c : static_cast<{T}>(0); "
              f"s += float(static_cast<{T}>(c * static_cast<{T}>({wh})));")
    return round_ if rows else f"if (F32) {{ s += metal::max(cf, 0.0f) * {wh}; }}\n else {{ {round_} }}"


def _reduce(rows: bool) -> str:
    """one query row's head-weighted reduction of the 32 x 32 (head, key) products in scr[sg]"""
    return """        float s = 0.0f;
        for (uint h = qt * 8; h < qt * 8 + 8; ++h) {
            const float cf = scr[sg][key * 32 + h];
            TERM
        }
        s += simd_shuffle_xor(s, 8u);
        s += simd_shuffle_xor(s, 16u);
""".replace("TERM", _head_term(rows, "T", "Wh[h]"))


def _heads(rows: bool) -> str:
    """the four 8-head MMAs of one key tile, the closing brace of the `ks` loop, the store and the reduction"""
    return """            for (uint hb = 0; hb < 4; ++hb) {
                simdgroup_matrix<T, 8, 8> b;
                simdgroup_load(b, &Qs[hb * 8 * 128 + ks * 8], 128, ulong2(0, 0), true);
                simdgroup_multiply_accumulate(acc[hb], a, b, acc[hb]);
            }
        }
        for (uint hb = 0; hb < 4; ++hb) { simdgroup_store(acc[hb], &scr[sg][hb * 8], 32); }
        simdgroup_barrier(mem_flags::mem_threadgroup);
""" + _reduce(rows)


_ACC = """        simdgroup_matrix<float, 8, 8> acc[4];
        for (uint hb = 0; hb < 4; ++hb) { acc[hb] = simdgroup_matrix<float, 8, 8>(0.0f); }
        for (uint ks = 0; ks < 16; ++ks) {
            simdgroup_matrix<T, 8, 8> a;
"""
# one 8-key block of dense rows: tail keys staged and zero-filled, then the 16 x 8 channel slices the head step reads
_DENSE_KEYS = """        const bool tail = kt + 8u > nn;
        const device T* kp = km + ulong(kt) * 128;
        if (tail) {
            for (uint i = lane; i < 8 * 128; i += 32) { stage[sg][i] = (kt + i / 128 < nn) ? kp[i] : static_cast<T>(0); }
            simdgroup_barrier(mem_flags::mem_threadgroup);
        }
""" + _ACC + """            if (tail) { simdgroup_load(a, &stage[sg][ks * 8], 128); } else { simdgroup_load(a, kp + ks * 8, 128); }
"""


def _codes_keys(rows: bool) -> str:
    """one 8-key block of fp4 (codes, scales) rows, unpacked into the same threadgroup tile the dense tail uses."""
    return """        for (uint i = lane; i < 8 * 64; i += 32) {
            const uint r = i >> 6, bi = i & 63u, kk = kt + r;
            T v0 = static_cast<T>(0), v1 = static_cast<T>(0);
            if (kk < nn) {
ROWDECL                const uint b = uint(cod[ROW * 64 + bi]);
                const float sv = as_type<float>(uint(sca[ROW * 4 + (bi >> 4)]) << 23);
                const uint c0 = b & 15u, c1 = b >> 4;
                const float m0 = FP4_SLUT[c0], m1 = FP4_SLUT[c1];
                v0 = static_cast<T>(m0 * sv);
                v1 = static_cast<T>(m1 * sv);
            }
            stage[sg][r * 128 + 2 * bi] = v0;
            stage[sg][r * 128 + 2 * bi + 1] = v1;
        }
        simdgroup_barrier(mem_flags::mem_threadgroup);
""".replace("ROWDECL", "                const ulong row = kbase + kk;\n" if rows else "").replace("ROW", "row" if rows else "kk") + _ACC + """            simdgroup_load(a, &stage[sg][ks * 8], 128);
"""


def _score_src(rows: bool = False, packed: bool = False, blocks: bool = False) -> str:
    """THE simdgroup-matrix index score row loop. rows: one query row per threadgroup block of a batched pass (own query, weights, valid count, key buffer
    sess[u], mask); packed: fp4 (codes, scales) keys; blocks: only the listed 8-key blocks, compact output. Row u of the rows form holds the values of the
    one-row form on its own inputs (same tiles, matrix arithmetic, rounding points). A masked 8-key block is skipped before its keys are touched."""
    o, own = ("ulong(u) * Tm + ", "gt") if rows else ("", "tg")
    cm, lim = ("cm", "Tm") if rows else ("cand", "nn")
    head = _IDS + (_row_axis("8") if rows else "") + """    threadgroup T Qs[32 * 128];
    threadgroup float Wh[32];
    threadgroup float scr[NSG][8 * 32];
    threadgroup T stage[NSG][8 * 128];
""" + _load_qw(rows) + _BAR
    if rows:
        head += _NN_ROW + ("    const ulong kbase = ulong(sess[u]) * Ck;\n" if packed else "    const device T* km = keys + ulong(sess[u]) * Ck * 128;\n")
        head += "    auto cm = CAND ? (cand + ulong(u) * Tc) : cand;\n"
    else:
        head += "    const uint nn = n[0];\n"
    head += "    const uint key = lane & 7, qt = lane >> 3;\n"
    keys = _codes_keys(rows) if packed else _DENSE_KEYS
    skip = (f"        if (HASMASK && !{cm}[kt]) {{ if (lane < 8 && kt + lane < {lim}) {{ out[{o}kt + lane] = static_cast<OT>(-INFINITY); }} continue; }}\n")
    end = "        simdgroup_barrier(mem_flags::mem_threadgroup);\n    }\n"
    if blocks:
        return head + """    for (uint j = 0; j < uint(TPTB); ++j) {
        const uint bi = (tg * uint(NSG) + sg) * uint(TPTB) + j;
        if (bi >= uint(MBLK)) { break; }
        const int blk = cids[bi];
        if (blk < 0 || uint(blk) * 8u >= nn) {
            if (lane < 8) { out[bi * 8u + lane] = static_cast<OT>(-INFINITY); }
            continue;
        }
        const uint kt = uint(blk) * 8u;
""" + keys + _heads(rows) + "        if (lane < 8) { out[bi * 8u + lane] = (kt + lane < nn) ? static_cast<OT>(s) : static_cast<OT>(-INFINITY); }\n" + end
    store = f"        if (lane < 8 && kt + lane < nn) {{ out[{o}kt + lane] = static_cast<OT>(s); }}\n"
    if packed:
        return head + f"""    for (uint j = 0; j < TPT; ++j) {{
        const uint kt = (({own} * NSG + sg) * TPT + j) * 8;
        if (kt >= nn) {{ break; }}
""" + skip + keys + _heads(rows) + store + end
    # dense: simdgroup sg of threadgroup tg owns TPT tiles of 8 keys, taken GT at a time (one pass over the query matrix per GT tiles)
    return head + f"""    for (uint j0 = 0; j0 < TPT; j0 += GT) {{
        const uint k0 = (({own} * NSG + sg) * TPT + j0) * 8;
        if (k0 >= nn) {{ break; }}
""" + """        if (!HASMASK && k0 + 8 * GT <= nn) {
            const device T* kp = km + ulong(k0) * 128;
            simdgroup_matrix<float, 8, 8> acc[GT][4];
            for (uint t = 0; t < GT; ++t) { for (uint hb = 0; hb < 4; ++hb) { acc[t][hb] = simdgroup_matrix<float, 8, 8>(0.0f); } }
            for (uint ks = 0; ks < 16; ++ks) {
                simdgroup_matrix<T, 8, 8> a[GT];
                for (uint t = 0; t < GT; ++t) { simdgroup_load(a[t], kp + ulong(t) * 8 * 128 + ks * 8, 128); }
                for (uint hb = 0; hb < 4; ++hb) {
                    simdgroup_matrix<T, 8, 8> b;
                    simdgroup_load(b, &Qs[hb * 8 * 128 + ks * 8], 128, ulong2(0, 0), true);
                    for (uint t = 0; t < GT; ++t) { simdgroup_multiply_accumulate(acc[t][hb], a[t], b, acc[t][hb]); }
                }
            }
            for (uint t = 0; t < GT; ++t) {
                for (uint hb = 0; hb < 4; ++hb) { simdgroup_store(acc[t][hb], &scr[sg][hb * 8], 32); }
                simdgroup_barrier(mem_flags::mem_threadgroup);
""" + _reduce(rows) + f"""                if (lane < 8) {{ out[{o}k0 + t * 8 + lane] = static_cast<OT>(s); }}
                simdgroup_barrier(mem_flags::mem_threadgroup);
            }}
            continue;
        }}
        for (uint t = 0; t < GT; ++t) {{
            const uint kt = k0 + 8 * t;
            if (kt >= nn) {{ break; }}
""" + skip + keys + _heads(rows) + store + "        simdgroup_barrier(mem_flags::mem_threadgroup);\n        }\n    }\n"


_SCORE, _SCORE_P = _score_src(), _score_src(packed=True)
_SCORE_ROWS, _SCORE_ROWS_P = _score_src(rows=True), _score_src(rows=True, packed=True)
_SCORE_BLOCKS, _SCORE_BLOCKS_P = _score_src(blocks=True), _score_src(packed=True, blocks=True)


def _nax_dense_src(rows: bool) -> str:
    """Dense scoring on the M5 neural accelerators: one `matmul2d` (MM keys x 32 heads x 128) per task, results through threadgroup memory, one lane per key
    for the head reduction. rows: the row axis of `_score_src`, the kernel the solo decode step serves."""
    o, own = ("ulong(u) * Tm + ", "gt") if rows else ("", "tg")
    head = _IDS + (_row_axis("MM") if rows else "") + """    threadgroup half Qs[32 * 128];
    threadgroup float Wh[32];
    threadgroup float scr[NSG][MM * 33];
""" + _load_qw(rows) + _BAR
    head += (_NN_ROW + "    const device half* km = keys + ulong(sess[u]) * Ck * 128;\n") if rows else "    const uint nn = n[0];\n"
    return head + """    constexpr auto desc = matmul2d_descriptor(MM, 32, 128, false, true, false, matmul2d_descriptor::mode::multiply);
    matmul2d<desc, execution_simdgroup> op;
    tensor<threadgroup half, dextents<int32_t, 2>, tensor_inline> tQ((threadgroup half*)Qs, dextents<int32_t, 2>(128, 32));
    for (uint j = 0; j < TPT; ++j) {
""" + f"        const uint k0 = (({own} * NSG + sg) * TPT + j) * MM;\n" + """        if (k0 >= nn) { break; }
        const int rem = int(metal::min(uint(MM), nn - k0));
        tensor<device half, dextents<int32_t, 2>, tensor_inline> tK((device half*)(km + ulong(k0) * 128), dextents<int32_t, 2>(128, rem));
        auto cT = op.template get_destination_cooperative_tensor<decltype(tK), decltype(tQ), float>();
        op.run(tK, tQ, cT);
        for (uint16_t i = 0; i < cT.get_capacity(); ++i) {
            if (cT.is_valid_element(i)) {
                const auto ix = cT.get_multidimensional_index(i);
                scr[sg][uint(ix[1]) * 33 + uint(ix[0])] = cT[i];
            }
        }
        simdgroup_barrier(mem_flags::mem_threadgroup);
        if (lane < uint(rem)) {
            float s = 0.0f;
            for (uint h = 0; h < 32; ++h) {
                const float cf = scr[sg][lane * 33 + h];
                TERM
            }
""".replace("TERM", _head_term(rows, "half", "Wh[h]")) + f"""            out[{o}k0 + lane] = static_cast<OT>(s);
        }}
        simdgroup_barrier(mem_flags::mem_threadgroup);
    }}
"""


def _nax_codes_src(rows: bool) -> str:
    """fp4 (codes, scales) keys on the neural accelerators: each simdgroup unpacks 32 keys (68 B each) into a [32, 128] half threadgroup tile and runs the
    32 keys x 32 heads matmul2d of `_nax_dense_src`; half rounding / head sum. ~2x faster than the simdgroup form on verify rows (420 -> 242 us, 16K keys)."""
    o, own, row = ("ulong(u) * Tm + ", "gt", "row") if rows else ("", "tg", "ulong(kk)")
    head = _IDS + (_row_axis("32") if rows else "") + "    threadgroup half stage[NSG][32 * 128];\n"
    if rows:
        head += _NN_ROW + "    const ulong kbase = ulong(sess[u]) * Ck;\n    auto cm = HASMASK ? (cand + ulong(u) * Tc) : cand;\n"
    else:   # MLX binds a tiny (no-mask) input in the constant address space: keep whatever space it has
        head += "    const uint nn = n[0];\n    auto cm = cand;\n"
    return head + """    constexpr auto desc = matmul2d_descriptor(32, 32, 128, false, true, false, matmul2d_descriptor::mode::multiply);
    matmul2d<desc, execution_simdgroup> op;
""" + f"    tensor<device half, dextents<int32_t, 2>, tensor_inline> tQ((device half*){'(q + u * 32 * 128)' if rows else 'q'}, dextents<int32_t, 2>(128, 32));\n" + """    threadgroup half* stg = stage[sg];
    tensor<threadgroup half, dextents<int32_t, 2>, tensor_inline> tK((threadgroup half*)stg, dextents<int32_t, 2>(128, 32));
    threadgroup float* scr = (threadgroup float*)stg;
    for (uint j = 0; j < TPT; ++j) {
""" + f"        const uint k0 = (({own} * NSG + sg) * TPT + j) * 32;\n" + """        if (k0 >= nn) { break; }
        const uint kk = k0 + lane;
        const bool ok = (kk < nn) && (!HASMASK || cm[kk]);
        threadgroup half* dst = stg + lane * 128;
        if (ok) {
""" + ("            const ulong row = kbase + kk;\n" if rows else "") + f"            const device uint4* cp = (const device uint4*)(cod + {row} * 64);\n" + """            uint idx = 0;
            for (uint b = 0; b < 4; ++b) {
                const uint4 w4 = cp[b];
""" + f"                const float sv = as_type<float>(uint(sca[{row} * 4 + b]) << 23);\n" + """                const uint words[4] = {w4.x, w4.y, w4.z, w4.w};
                for (uint wi = 0; wi < 4; ++wi) {
                    const uint wv = words[wi];
                    for (uint bi = 0; bi < 4; ++bi) {
                        const uint bv = (wv >> (8u * bi)) & 255u;
                        const uint c0 = bv & 15u, c1 = bv >> 4;
                        const float m0 = FP4_SLUT[c0], m1 = FP4_SLUT[c1];
                        dst[idx++] = static_cast<half>(m0 * sv);
                        dst[idx++] = static_cast<half>(m1 * sv);
                    }
                }
            }
        } else {
            threadgroup uint4* d4 = (threadgroup uint4*)dst;
            for (uint z = 0; z < 16; ++z) { d4[z] = uint4(0); }
        }
        simdgroup_barrier(mem_flags::mem_threadgroup);
        auto cT = op.template get_destination_cooperative_tensor<decltype(tK), decltype(tQ), float>();
        op.run(tK, tQ, cT);
        simdgroup_barrier(mem_flags::mem_threadgroup);
        for (uint16_t i = 0; i < cT.get_capacity(); ++i) {
            if (cT.is_valid_element(i)) {
                const auto ix = cT.get_multidimensional_index(i);
                scr[uint(ix[1]) * 33 + uint(ix[0])] = cT[i];
            }
        }
        simdgroup_barrier(mem_flags::mem_threadgroup);
        const uint col = k0 + lane;
""" + f"        if ({'col < Tm' if rows else 'col < nn || (HASMASK && ((kk & ~7u) < nn))'}) {{\n" + """            if (ok) {
                float s = 0.0f;
                for (uint h = 0; h < 32; ++h) {
                    const float cf = scr[lane * 33 + h];
                    TERM
                }
""".replace("TERM", _head_term(True, "half", "wts[u * 32 + h]" if rows else "w[h]")) + f"""                out[{o}col] = static_cast<OT>(s);
            }} else if (HASMASK && !cm[kk] && ((kk & ~7u) < nn)) {{
                out[{o}col] = static_cast<OT>(-INFINITY);   // the dense kernel writes -inf for a dropped 8-key block that starts before nn
            }}
        }}
        simdgroup_barrier(mem_flags::mem_threadgroup);
    }}
"""


_SCORE_NAX, _SCORE_ROWS_NAX = _nax_dense_src(False), _nax_dense_src(True)
_SCORE_P_NAX, _SCORE_ROWS_P_NAX = _nax_codes_src(False), _nax_codes_src(True)

_k: dict = {}
NAX_NSG, NAX_MM = 4, 32
# 32-key tiles per simdgroup of the NAX forms (many rows, one row). One decode row: 128 keys per threadgroup (16 of ~80 cores at 8K context instead of 4: every
# key's score is independent of the split, bitwise equal)
NAX_TPT, NAX_TPT_ONE = 4, 1
PACKED_TPT_ONE = 4     # one packed row: more threadgroups than the dense tile (the packed tile decodes keys)
_FORMS = {(False, False, False): ("score", _SCORE), (False, False, True): ("score_nax", _SCORE_NAX), (False, True, False): ("score_p", _SCORE_P),
          (False, True, True): ("score_p_nax", _SCORE_P_NAX), (True, False, False): ("score_rows", _SCORE_ROWS), (True, False, True): ("score_rows_nax", _SCORE_ROWS_NAX),
          (True, True, False): ("score_rows_p", _SCORE_ROWS_P), (True, True, True): ("score_rows_p_nax", _SCORE_ROWS_P_NAX)}      # (many rows, packed keys, NAX)
_HEADERS = {(False, False): _HEADER, (False, True): _HEADER_NAX, (True, False): _HEADER_P, (True, True): _HEADER_P_NAX}


def _nax() -> bool:
    if "nax" not in _k:
        from .metal_nax import nax_available
        _k["nax"] = bool(nax_available())
    return _k["nax"]


def _nomask() -> mx.array:
    if "nomask" not in _k:
        _k["nomask"] = mx.zeros((8,), dtype=mx.bool_)
    return _k["nomask"]


def _packed(keys) -> bool:
    """keys as fp4 codes: a (codes uint8 [..., 64], scales uint8 [..., 4]) pair (fp4pool.KeySlots: BLOCK 32, power-of-two scale) instead of a dense array."""
    return isinstance(keys, (tuple, list))


def _run(k, inputs, template, groups: int, nsg: int, shape: tuple, dt) -> mx.array:
    """every launch of this module: `groups` threadgroups of `nsg` simdgroups, one output."""
    return k(inputs=inputs, template=template, grid=(groups * nsg * 32, 1, 1), threadgroup=(nsg * 32, 1, 1), output_shapes=[shape], output_dtypes=[dt])[0]


def _plan(rows: bool, packed: bool, has: bool, nax: bool, dt, f32: bool = False, tpt: int = TPT):
    """the launch of one score form -> (tag, source, header, simdgroups, keys per threadgroup, template)"""
    tag, src = _FORMS[rows, packed, nax]
    tail = [("CAND", has)] if rows and not nax else [] if rows else [("F32", f32)]
    if nax:
        tpt = NAX_TPT if rows else NAX_TPT_ONE
        return tag, src, _HEADERS[packed, nax], NAX_NSG, NAX_NSG * tpt * NAX_MM, [("NSG", NAX_NSG), ("TPT", tpt), ("HASMASK", has) if packed else ("MM", NAX_MM), *tail]
    gt = [] if packed else [("GT", 1 if has else GT)]
    return tag, src, _HEADERS[packed, nax], NSG, NSG * tpt * 8, [("T", dt), ("NSG", NSG), ("TPT", tpt), *gt, ("HASMASK", has), *tail]


def _keys(packed: bool, keys) -> tuple:
    """the key operand of a launch -> (buffer names, buffers)"""
    return (["cod", "sca"], [*keys]) if packed else (["km"], [keys])


def scores(q: mx.array, w: mx.array, keys, n: mx.array, n_host: int, cand: mx.array | None = None, f32: bool = False) -> mx.array:
    """q [32, 128] (rotated, fp4 round trip), w [32], keys [cap, 128] (the whole key buffer) or its (codes, scales), n int32 [1] -> scores [n_pad] in q.dtype
    (-inf on masked blocks). f32=True (dense keys): no fp16 rounding of the product, fp32 output (GLM indexer: relu(q.k) * w summed in fp32).
    Packed keys give the values of the fp16 / bf16 rows `fp4pack.unpack(codes, scales, 32, False, dtype)` returns, which is what the cache holds."""
    dt, packed, has = q.dtype, _packed(keys), cand is not None
    assert not packed or (dt in (mx.float16, mx.bfloat16) and not f32), "packed key scores are fp16 / bf16 only"
    nax = dt == mx.float16 and (w.dtype == mx.float16 if packed else not has) and _nax()
    tag, src, hdr, nsg, per, tmpl = _plan(False, packed, has, nax, dt, f32, PACKED_TPT_ONE if packed else TPT)
    names, bufs = _keys(packed, keys)
    mask = [] if nax and not packed else [cand if has else _nomask()]
    k = KN._kern(None, "kyojin_dsa_" + tag, ["q", "w", *names, "n", *(["cand"] if mask else [])], ["out"], src, hdr)
    odt = mx.float32 if f32 else dt
    ntg = -(-n_host // per)
    return _run(k, [q, w, *bufs, n, *mask], tmpl + [("OT", odt)], ntg, nsg, (ntg * per,), odt)


def scores_rows(q: mx.array, w: mx.array, keys, lens: mx.array, t_max: int, cand: mx.array | None = None,
                sess: mx.array | None = None, nax: bool = True) -> mx.array:
    """`scores` for every row of a pass in one launch: q [N, 32, 128] (rotated, fp4 round trip), w [N, 32], keys [S, C, 128] or (codes [S, C, 64],
    scales [S, C, 4]), lens int32 [N] (valid keys per row), sess int32 [N] (which key buffer the row reads) -> scores [N, t_max] in q's dtype, -inf where the
    candidate mask drops the key; columns >= lens[u] are not written. Row u holds exactly the values `scores(q[u], w[u], keys[sess[u]], lens[u])` holds (same
    simdgroup matrix arithmetic, same rounding points, same head reduction). The neural accelerators serve fp16 rows (dense keys: without a mask) where the
    device has them; nax=False keeps the simdgroup form, which holds the masked path's values bit for bit. Packed keys read 68 B per key instead of a 256 B
    dense row written and read back."""
    N, NH, DI = q.shape
    dt, packed, has = q.dtype, _packed(keys), cand is not None
    names, bufs = _keys(packed, keys)
    C = bufs[0].shape[1]
    assert NH == 32 and DI == 128 and dt in (mx.float16, mx.bfloat16) and w.shape == (N, NH) and lens.shape == (N,) and t_max <= C
    if packed:
        assert all(b.dtype == mx.uint8 and b.shape[1:] == (C, d) for b, d in zip(bufs, (DI // 2, DI // 32))) and bufs[0].shape[0] == bufs[1].shape[0]
    tc = cand.shape[-1] if has else 1
    assert not has or tc >= t_max
    nax = nax and dt == mx.float16 and (w.dtype == mx.float16 if packed else not has) and _nax()
    tag, src, hdr, nsg, per, tmpl = _plan(True, packed, has, nax, dt)
    k = KN._kern(None, "kyojin_dsa_" + tag, ["q", "wts", *(names if packed else ["keys"]), "lens", "cand", "sess", "ip"], ["out"], src, hdr)
    inputs = [q, w, *bufs, lens, cand if has else _nomask(), mx.arange(N, dtype=mx.int32) if sess is None else sess, mx.array([t_max, C, tc], dtype=mx.uint32)]
    return _run(k, inputs, tmpl + [("OT", dt)], N * -(-t_max // per), nsg, (N, t_max), dt)


def scores_blocks(q: mx.array, w: mx.array, keys, cand_ids: mx.array, n: mx.array, m_blk: int, f32: bool = False) -> mx.array:
    """Score only the `m_blk` 8-key blocks listed in `cand_ids` (int32 [m_blk]) of the dense keys or their (codes, scales); returns compact [m_blk * 8] scores."""
    tptb, packed = 4, _packed(keys)
    names, bufs = _keys(packed, keys)
    k = KN._kern(None, "kyojin_dsa_scores_blk" + ("_p" if packed else ""), ["q", "w", *names, "cids", "n"], ["out"],
                 _SCORE_BLOCKS_P if packed else _SCORE_BLOCKS, _HEADERS[packed, False])
    ot = mx.float32 if f32 else q.dtype
    return _run(k, [q, w, *bufs, cand_ids, n], [("T", q.dtype), ("OT", ot), ("NSG", NSG), ("TPTB", tptb), ("MBLK", m_blk), ("F32", f32)],
                -(-m_blk // (NSG * tptb)), NSG, (m_blk * 8,), ot)


# --------------------------------------------------------------------------------------------------------------- S sessions of a batched decode step
# The decode indexer of S sessions (one row each, mlx_mla_dsa batched decode) in ONE launch per kernel: the one-row kernels (scores: NAX / masked, select,
# candidate_mask) with the session r = threadgroup / NTR (scores) or = threadgroup (select) one more grid dimension. A session's key buffer and candidate mask
# are its own arrays, so each one is its own buffer input (km0 .. km7, cand0 .. cand7) and the kernel picks the row's pointer (no copy, no layout change; ONE
# compiled variant of SESS_MAX slots, unused slots bind the first session's buffers, the grid covers the S rows). Row r runs the one-row kernel's
# arithmetic on its own inputs (same tiles per thread, same rounding points), so it is bit-identical to that kernel on session r alone.
SESS_MAX = 9                                                             # Metal 31-buffer cap: score_p_s = 3*9+4 = 31 <= 31 (10 exceeds 31); dense score_s = 2*9+4 = 22


def _batched_src(src: str, pool: str) -> str:
    """One-row score body -> row r = threadgroup / NTR of a batched launch; `pool` binds the row's key (and mask) pointers, n[0] becomes its key count."""
    assert src.count("n[0]") == 1
    old = "    const uint tg = threadgroup_position_in_grid.x;\n"
    new = ("    const uint row = threadgroup_position_in_grid.x / uint(NTR);\n    const uint tg = threadgroup_position_in_grid.x % uint(NTR);\n"
           "    const device auto* q = qa + ulong(row) * 32 * 128;\n    const device auto* w = wa + ulong(row) * 32;\n"
           + pool + "    device auto* out = outa + ulong(row) * uint(TM);\n")
    out = MSL.derive(src, (old, new)).replace("n[0]", "key_len" if "key_len" in pool else "uint(lens[row])")
    assert "_shape" not in out
    return out


def _batched(kind: str, qs, ws, packed: bool, has: bool, S: int, n_max: int, bind) -> tuple[mx.array, int]:
    """S one-row `scores` in one launch, row r = threadgroups r * NTR .. -> (scores [S * TM], TM). bind(masked) -> (buffer names after qa / wa, buffers, the source
    that points km / cod / sca / cand at a row); masked: the wrapped form reads a candidate mask (the dense NAX form has none)"""
    assert S >= 1 and qs.dtype == mx.float16 and qs.shape == (S, 32, 128) and ws.shape == (S, 32)
    nax = not packed and not has and _nax()
    tag, src, hdr, nsg, per, tmpl = _plan(False, packed, has, nax, mx.float16)
    names, bufs, pool = bind(not nax)
    ntr = max(1, -(-n_max // per))
    TM = ntr * per
    k = KN._kern((kind, tag, has), f"kyojin_dsa_{tag}_{kind}", ["qa", "wa", *names], ["outa"], lambda: _batched_src(src, pool), hdr)
    return _run(k, [qs, ws, *bufs], tmpl + [("OT", mx.float16), ("NTR", ntr), ("TM", TM)], S * ntr, nsg, (S * TM,), mx.float16), TM


def scores_sessions(qs: mx.array, ws: mx.array, keys: list, lens: mx.array, ns: tuple, cands: list | None = None) -> tuple[mx.array, int]:
    """S <= SESS_MAX one-row `scores` in one launch: qs [S, 32, 128], ws [S, 32] (the query dtype), keys: S arrays [>= n_s, 128] or S (codes [cap_s, 64],
    scales [cap_s, 4]) pairs, lens int32 [S] (= ns), cands: None or S bool masks. -> (scores [S * TM], TM): row r at r * TM ==
    scores(qs[r], ws[r], keys[r], ns[r], cands[r]) on its first ns[r] entries. Unused slots bind the first session's buffers."""
    S, packed, has = len(keys), _packed(keys[0]), cands is not None
    assert S <= SESS_MAX

    def bind(masked):
        stems = [("cod", [c for c, _ in keys]), ("sca", [x for _, x in keys])] if packed else [("km", keys)]
        stems.append(("cand", list(cands) if has else [_nomask()] * S))
        slots = [([f"{stem}{i}" for i in range(SESS_MAX)], list(xs) + [xs[0]] * (SESS_MAX - S)) for stem, xs in stems]
        at = slots[:-1] + [(["lens"], [lens])] + slots[-1:]
        return [n for names, _ in at for n in names], [x for _, xs in at for x in xs], "".join(
            f"    const device auto* {stem} = {MSL.pick(stem, SESS_MAX)};\n" for stem, _ in stems)
    return _batched("s", qs, ws, packed, has, S, max(ns), bind)


def scores_pooled(qs: mx.array, ws: mx.array, keys, tbl: mx.array, max_n: int,
                  cand_pool: mx.array | None = None) -> tuple[mx.array, int]:
    """S sessions (ANY S >= 1, constant O(1) Metal buffers: 5 dense NAX / 6 dense / 7 packed fp4), one-row indexer scores in ONE launch:
    qs [S, 32, 128] fp16, ws [S, 32] fp16, keys: dense [total_k, 128] or fp4 (cod_pool [total_k, 64], sca_pool [total_k, 4]),
    tbl int32 [S, 4] = [key_off, key_len, cand_off, _], max_n >= max(key_len),
    optional cand_pool [total_k] bool. -> (scores [S * TM], TM): row r at r * TM == scores_sessions on its first key_len entries."""
    S, packed, has = int(tbl.shape[0]), _packed(keys), cand_pool is not None
    assert tbl.shape == (S, 4)

    def bind(masked):
        names, bufs = _keys(packed, keys)
        pool = "    const ulong key_off = ulong(uint(tbl[row * 4 + 0]));\n    const uint key_len = uint(tbl[row * 4 + 1]);\n" + "".join(
            f"    const device auto* {n} = {n}_pool + key_off * {d};\n" for n, d in zip(names, (64, 4) if packed else (128,)))
        if masked:
            pool += "    const ulong cand_off = ulong(uint(tbl[row * 4 + 2]));\n    const device auto* cand = HASMASK ? (cand_pool + cand_off) : cand_pool;\n"
        mask = [cand_pool if has else _nomask()] if masked else []
        return [f"{n}_pool" for n in names] + ["cand_pool"] * len(mask) + ["tbl"], [*bufs, *mask, tbl], pool
    return _batched("pooled", qs, ws, packed, has, S, int(max_n), bind)


def score_post(mm, w, lim, n0: int, H: int, W: int, zinit: bool = False):
    """mm [rows * H, W] half product, w [rows, H], lim [rows] int32 -> [rows, W] float32: the ONE epilogue source (csrc/portable_glue.h portable_idx_score_post_core)"""
    from kyojin_core.ext.mlx import gpu_port_glue as _G
    return _G.idx_score_post(mm, w, lim, n0, zinit)


def causal_lim(start: int, ratio: int, t0: int, n: int):
    """visible key counts of rows t0 .. t0 + n - 1 of a chunk starting at absolute position `start`: (start + t + 1) // ratio"""
    return ((start + t0 + 1 + mx.arange(n, dtype=mx.int32)) // ratio).astype(mx.int32)


def block_elems() -> int:
    """[rows * H, W] elements of the half product one indexer block may hold: 2^29 = 1 GB. Scores are bit-identical at any block size >= 4 rows;
    the larger block keeps the matmul and the per-row top-k launches wide (123K keys: 340 -> 154 ms per 8192 rows from 136 to 1024 rows per block)."""
    return 1 << 29


# One threadgroup: 32 query heads (32 / H rows) over TPT x 256 keys, a 32-head x 32-key matrix tile per simdgroup. The product stays in the threadgroup, in
# half as the matmul writes it, then the arithmetic of score_post (csrc/portable_glue.h portable_idx_score_post_core): fp32 head terms summed in head order.
_SLICE = """
    const uint sg = simdgroup_index_in_threadgroup, lane = thread_index_in_simdgroup, tid = thread_index_in_threadgroup;
    constexpr uint QR = 32u / uint(H);
    const uint Tc = prm[0], T = prm[1], t0 = threadgroup_position_in_grid.x * QR, rows = metal::min(QR, T - t0);
    threadgroup half Qs[32 * D];
    threadgroup float Wh[32];
    threadgroup int Ln[32];
    threadgroup half scr[8][32 * 33];
    for (uint i = tid; i < 32u * uint(D); i += 256u) { Qs[i] = i < rows * uint(H) * uint(D) ? half(Q[ulong(t0) * H * D + i]) : 0.0h; }
    if (tid < rows * uint(H)) { Wh[tid] = w[ulong(t0) * H + tid]; }
    if (tid < rows) { Ln[tid] = lim[t0 + tid]; }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    constexpr auto desc = matmul2d_descriptor(32, 32, D, TR != 0, true, false, matmul2d_descriptor::mode::multiply);
    matmul2d<desc, execution_simdgroup> op;
    tensor<threadgroup half, dextents<int32_t, 2>, tensor_inline> tQ((threadgroup half*)Qs, dextents<int32_t, 2>(D, 32));
    for (uint j = 0; j < uint(TPT); ++j) {
        const uint k0 = (threadgroup_position_in_grid.y * uint(TPT) + j) * 256u + sg * 32u;
        if (k0 >= Tc) { break; }
        const uint ks = metal::min(k0, Tc - 32u), rem = metal::min(32u, Tc - k0);       // a tail tile reads the last 32 keys
        tensor<device half, dextents<int32_t, 2>, tensor_inline> tK((device half*)(K + ulong(ks) * (TR ? 1u : uint(D))), TR ? dextents<int32_t, 2>(prm[2], D) : dextents<int32_t, 2>(D, 32));
        auto cT = op.template get_destination_cooperative_tensor<decltype(tK), decltype(tQ), float>();
        op.run(tK, tQ, cT);
        for (uint16_t i = 0; i < cT.get_capacity(); ++i) {
            if (cT.is_valid_element(i)) {
                const auto ix = cT.get_multidimensional_index(i);
                scr[sg][uint(ix[1]) * 33 + uint(ix[0])] = half(cT[i]);
            }
        }
        simdgroup_barrier(mem_flags::mem_threadgroup);
        if (lane < rem) {
            const uint n = k0 + lane;
            threadgroup const half* p = scr[sg] + (n - ks) * 33;
            for (uint r = 0; r < rows; ++r) {
                float s = metal::max(float(p[r * H]), 0.0f) * Wh[r * H];
                for (uint h = 1; h < uint(H); ++h) { const float x = metal::max(float(p[r * H + h]), 0.0f) * Wh[r * H + h]; s = s + x; }
                S[ulong(t0 + r) * Tc + n] = int(n) < Ln[r] ? s : -INFINITY;
            }
        }
        simdgroup_barrier(mem_flags::mem_threadgroup);
    }
"""
SLICE_KEYS = 256                                       # keys of a tile
SLICE_TPT, SLICE_TPT_LONG, SLICE_LONG = 4, 16, 65536   # tiles of a threadgroup; from SLICE_LONG keys on (1024 rows x 128K: 4.9 -> 4.6 ms; 512 x 4K: 0.28 -> 0.43)
SLICE_ROWS, SLICE_QUERIES = 32, 128                    # a prompt's rows; rows x heads: between the two forms the matmul takes a route whose products differ in a last bit
# a step or a verify pass: one short row of threadgroups, so two tiles each, on keys of either layout (us, product + epilogue -> this, 1 | 8 rows of 4 heads: 16K keys
# 85 -> 64 | 107 -> 87, 131K 143 -> 101 | 155 -> 122, 512K 247 -> 185 | 343 -> 222; 131K, 32 heads, 1 | 4 rows: 140 -> 111 | 345 -> 236)
SLICE_FEW, SLICE_TPT_FEW = 8, 2                         # rows, tiles
SLICE_TILES = 8 * 32 * 33 * 2 + 32 * 8                 # threadgroup bytes of the kernel beside its 32 queries


def _slice_takes(q, w, keys, layout: str, W: int) -> bool:
    N, H, D = q.shape
    many = layout == "dense" and N >= SLICE_ROWS and N * H >= SLICE_QUERIES
    return ((many or N <= SLICE_FEW) and 32 % H == 0 and D % 32 == 0 and 64 * D + SLICE_TILES <= 1 << 15 and W >= SLICE_QUERIES and keys.dtype == mx.float16 and w.dtype == mx.float32
            and mx.default_device() == mx.gpu and _nax())


def slice_scores(q: mx.array, w: mx.array, keys: mx.array, lens: mx.array, W: int, trans: bool = False) -> mx.array:
    """the scores of `_fp32_rows` in one launch, without its [N * H, W] half product in memory. q [N, H, D], keys [C, D] fp16, or [D, C] (trans) -> fp32 [N, W]"""
    N, H, D = q.shape
    tpt = SLICE_TPT_FEW if N <= SLICE_FEW else SLICE_TPT if W < SLICE_LONG else SLICE_TPT_LONG
    k = KN._kern(None, "kyojin_idx_slice_scores", "Q K w lim prm", "S", _SLICE, _HEADER_NAX)
    return k(inputs=[q.astype(mx.float16), keys, w, mx.contiguous(mx.broadcast_to(lens.astype(mx.int32), (N,))), mx.array([W, N, keys.shape[1]] + [0] * 5, dtype=mx.uint32)],
             template=[("H", H), ("D", D), ("TPT", tpt), ("TR", int(trans))], grid=(-(-N * H // 32) * SLICE_KEYS, -(-W // (SLICE_KEYS * tpt)), 1), threadgroup=(SLICE_KEYS, 1, 1),
             output_shapes=[(N, W)], output_dtypes=[mx.float32])[0]


def _fp32_rows(q: mx.array, w: mx.array, keys, lens: mx.array, t_max: int, layout: str) -> mx.array:
    """the matmul product (keys dtype) + the shared score_post epilogue, fp32 head terms summed in head order"""
    N, H, D = q.shape
    trans = layout == "trans"
    W = min(int(keys.shape[1 if trans else 0]), t_max)
    if _slice_takes(q, w, keys, layout, W):
        return slice_scores(q, w, keys, lens, W, trans)
    kt = keys if trans else keys.T
    mm = q.reshape(N * H, D).astype(kt.dtype) @ kt
    return score_post(mm[:, :W] if W < mm.shape[1] else mm, w, mx.broadcast_to(lens.astype(mx.int32), (N,)), 0, H, W)


def score_rows_sessions(q: mx.array, w: mx.array, keys: list, lens, t_max: int) -> mx.array:
    """score_rows of the fp32 head contract for S sessions of T rows, each over its own keys [D, C_s]: one product per key buffer (its rounding is the
    selection's), one epilogue launch over all rows. q [S * T, H, D], w [S * T, H], lens int32 [S * T] <= C_s -> fp32 [S * T, t_max], -inf from lens on."""
    S, (M, H, D) = len(keys), q.shape
    qr = q.reshape(S, M // S * H, D)
    mm = [qr[s].astype(k.dtype) @ k for s, k in enumerate(keys)]
    mm = [m if m.shape[1] == t_max else mx.pad(m, [(0, 0), (0, t_max - m.shape[1])]) for m in mm]
    return score_post(mx.concatenate(mm, 0), w, lens.astype(mx.int32), 0, H, t_max)


def score_rows(q: mx.array, w: mx.array, keys, lens, t_max: int, *, cand=None, sess=None, blocks=None, layout: str = "dense"):
    """THE DSA indexer score op: the dtype of w picks the head contract.

    fp32 w: q [N, H, D], keys [C, D] (layout "dense") or [D, C] ("trans"), lens int32 [N] -> fp32 [N, t_max], head terms in head order (matmul + score_post).
    fp16 | bf16 w, 32 x 128 heads, keys dense or (codes, scales): each head term rounded to the key dtype, 4-group tree sum.
      one row    q [H, D], w [H], keys [C, D], lens an int; cand bool [C] -> [1, t_max]; blocks int32 [m] of 8-key block ids -> their scores [m * 8]
      N rows     q [N, H, D], w [N, H], keys [S, C, D], lens int32 [N], sess int32 [N] the key buffer of each row; cand bool [N, C] -> [N, t_max]"""
    if w.dtype == mx.float32:
        return _fp32_rows(q, w, keys, lens, t_max, layout)
    if q.ndim == 3:
        return scores_rows(q, w, keys, lens, t_max, cand, sess)
    n = mx.array([lens], dtype=mx.int32)
    if blocks is not None:
        return scores_blocks(q, w, keys, blocks, n, int(blocks.shape[0]))
    return scores(q, w, keys, n, lens, cand)[None, :t_max]
