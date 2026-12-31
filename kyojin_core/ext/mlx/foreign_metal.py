# SPDX-License-Identifier: MIT
"""Metal sources for the foreign 4-bit linears (foreign_pack.py layouts). Pure strings: nothing here imports mlx; foreign_linear.py compiles them
through kernels._kern (the repo's launch path). NOT compiled or timed where this was written (no Metal device): tools/fmt_gate_mac.py --native
checks every kernel against the float64 reference on the Mac and times it against EXL3.

Two kernels per format, the same A-element decode in both:
  gemv   rows <= 4 (any R <= 16 works): the float-FMA kernel of tools/fmt_gate_metal.py (the fastest of the gate), i.e. 16 B units, a simdgroup owns
         2 * NBR output rows, the R x 512 activation chunk sits in threadgroup memory, next chunk's words are prefetched. Needs k % 512 == 0 and
         n % (8 * NBR) == 0. `gather=True`: one routed-expert slot per grid.y (expert id, x row index), the weights of all experts in one array.
  mma    rows 1..16, k % 32 == 0: C^T = W x^T on simdgroup_matrix 8x8 fp32 fragments (the layout used by mma_gemv.py). A lane decodes its own
         fragment elements straight from one 32-bit word of the unit (4 lanes of a row cover the 16 bytes; no shuffle), the matrix is read ONCE for all
         rows (<= 16 = two 8-row B blocks), the activation is pre-permuted on the host (x_perm) so a lane's B elements of a unit are one half4 per row.
         No threadgroup memory, no barrier, a simdgroup owns NTN * 8 output rows and walks the whole k (no k split).
  dequant  w half [n, k] with the same decode (prefill with many rows: one fp16 matmul)."""
from __future__ import annotations
import functools
from dataclasses import dataclass
import re

from .foreign_pack import unit_base
from .metal_src import glu_text
from kyojin_core.weights.ggml_dequant import F8_E4M3_TAB0
from kyojin_core.weights.formats import BYTE_FORMATS, K_FORMATS, LANE_ORDER, NIBBLE_FORMATS  # the one stored-format table

UNR = "#define UNR _Pragma(\"clang loop unroll(full)\")\n"

HDR = UNR + r"""
inline float fp4v(uint c) {                                   // E2M1 code -> float: 0,.5,1,1.5,2,3,4,6 and the sign bit
  uint v = c & 7u; float f = as_type<float>((v << 22) + 0x3F000000u);
  f = (v < 2u) ? 0.5f * float(v) : f;
  return as_type<float>(as_type<uint>(f) | ((c & 8u) << 28));
}
inline float e4m3f(uint b) {                                  // unsigned E4M3 scale (sign bit ignored); 0x7F (NaN code) -> 0
  b &= 127u; float n = as_type<float>((b << 20) + (120u << 23));
  float s = float(b & 7u) * 0.001953125f;
  return b == 127u ? 0.0f : ((b >> 3) == 0u ? s : n);
}
inline float e8m0f(uint b) { return b == 0u ? 5.8774717541114375e-39f : as_type<float>(b << 23); }
constant float KVC[16] = {-127.f, -104.f, -83.f, -65.f, -49.f, -35.f, -22.f, -10.f, 1.f, 13.f, 25.f, 38.f, 53.f, 69.f, 89.f, 113.f};
inline uint k4b(uint4 m, uint k) { uint wd = k < 4u ? m.x : (k < 8u ? m.y : m.z); return (wd >> ((k & 3u) * 8u)) & 255u; }
inline void q4k_sm(uint4 m, uint j, thread float& sc, thread float& mn) {
  if (j < 4u) { sc = float(k4b(m, j) & 63u); mn = float(k4b(m, j + 4u) & 63u); }
  else { sc = float((k4b(m, j + 4u) & 15u) | ((k4b(m, j - 4u) >> 6) << 4)); mn = float((k4b(m, j + 4u) >> 4) | ((k4b(m, j) >> 6) << 4)); }
}
inline void q4k_scales(uint4 m, uint i, thread float& Ad, thread float& Am, thread float& Bd, thread float& Bm) {
  half2 dd = as_type<half2>(m.w); float d = float(dd.x), dm = float(dd.y);
  uint ja = (i >> 1) * 2u; float sa, ma, sb, mb;
  q4k_sm(m, ja, sa, ma); q4k_sm(m, ja + 1u, sb, mb);
  Ad = d * sa; Am = dm * ma; Bd = d * sb; Bm = dm * mb;
}
inline void dec_hl(uint4 q, float Ad, float Am, float Bd, float Bm, thread float* w) {
  UNR for (uint i = 0; i < 4; ++i) { uint wd = q[i];
    UNR for (uint b = 0; b < 4; ++b) { uint by = (wd >> (8u * b)) & 255u;
      w[i * 4u + b] = float(by & 15u) * Ad - Am; w[16u + i * 4u + b] = float(by >> 4) * Bd - Bm; } }
}
inline float dot_hl(uint4 q, float Ad, float Am, float Bd, float Bm, const thread float* xv, float sx0, float sx1) {
  float a0 = 0.0f, a1 = 0.0f, b0 = 0.0f, b1 = 0.0f;
  UNR for (uint i = 0; i < 4; ++i) { uint wd = q[i];
    half2 l02 = as_type<half2>((wd & 0x000F000Fu) | 0x64006400u) - half2(1024.0h);
    half2 l13 = as_type<half2>(((wd >> 8) & 0x000F000Fu) | 0x64006400u) - half2(1024.0h);
    half2 h02 = as_type<half2>(((wd >> 4) & 0x000F000Fu) | 0x64006400u) - half2(1024.0h);
    half2 h13 = as_type<half2>(((wd >> 12) & 0x000F000Fu) | 0x64006400u) - half2(1024.0h);
    a0 = fma(float(l02.x), xv[4u * i + 0u], a0); a1 = fma(float(l13.x), xv[4u * i + 1u], a1);
    a0 = fma(float(l02.y), xv[4u * i + 2u], a0); a1 = fma(float(l13.y), xv[4u * i + 3u], a1);
    b0 = fma(float(h02.x), xv[16u + 4u * i + 0u], b0); b1 = fma(float(h13.x), xv[16u + 4u * i + 1u], b1);
    b0 = fma(float(h02.y), xv[16u + 4u * i + 2u], b0); b1 = fma(float(h13.y), xv[16u + 4u * i + 3u], b1);
  }
  return fma(Ad, a0 + a1, -Am * sx0) + fma(Bd, b0 + b1, -Bm * sx1);
}
"""
FP4V_BITS = r"""inline float fp4v(uint c) {                                   // E2M1 code -> float: 0,.5,1,1.5,2,3,4,6 and the sign bit
  uint v = c & 7u; float f = as_type<float>((v << 22) + 0x3F000000u);
  f = (v < 2u) ? 0.5f * float(v) : f;
  return as_type<float>(as_type<uint>(f) | ((c & 8u) << 28));
}
"""
FP4V_LUT = r"""constant float E2M1T[16] = {0.0f, 0.5f, 1.0f, 1.5f, 2.0f, 3.0f, 4.0f, 6.0f, -0.0f, -0.5f, -1.0f, -1.5f, -2.0f, -3.0f, -4.0f, -6.0f};
inline float fp4v(uint c) { return E2M1T[c & 15u]; }                // flag cfmtspeed: one table read, the same 16 floats as the bit trick (tests/test_cfmtspeed.py)
"""
assert FP4V_BITS in HDR
HDR_LUT = HDR.replace(FP4V_BITS, FP4V_LUT)
MMA_HDR = HDR + r"""
inline uint cqH(uint wq, uint t, uint e) { return (wq >> (8u * ((t & 1u) * 2u + e) + 4u * (t >> 1))) & 15u; }
inline uint cqN(uint wq, uint t, uint e) { return (wq >> (8u * t + 4u * e)) & 15u; }
inline uint kUnitH(uint u) { return 32u * u; }
inline uint kUnitQ(uint u) { uint u8 = u & 7u; return 256u * (u >> 3) + 64u * (u8 >> 1) + 16u * (u8 & 1u); }
inline uint kOffN(uint t, uint s) { return 8u * (s >> 1) + 2u * t + (s & 1u); }
inline uint kOffH(uint t, uint s) { return 16u * (t >> 1) + 4u * (s >> 1) + 2u * (t & 1u) + (s & 1u); }
inline uint kOffQ(uint t, uint s) { return 32u * (t >> 1) + 4u * (s >> 1) + 2u * (t & 1u) + (s & 1u); }
"""
MMA_HDR_LUT = MMA_HDR.replace(FP4V_BITS, FP4V_LUT)

_DEC_Q4K = "float Ad_, Am_, Bd_, Bm_; q4k_scales(mc[j], ul & 7u, Ad_, Am_, Bd_, Bm_); "
_A_FP4 = "fp4v(q) * sc_"


def _fp4_gemv(scales: str) -> str:
    """E2M1 code (sign s, magnitude v) -> half bits (s << 15) | (v << 9) = value / 2^14, exact; nibbles k and k + 4 decode together as one half2, the 2^14 rides in the scale."""
    return ("{ " + scales + " s0 *= 16384.0f; s1 *= 16384.0f; UNR for (uint i = 0; i < 4; ++i) { uint wd = qc[j][i]; const float sx = i < 2u ? s0 : s1;"
            " UNR for (uint k = 0; k < 4; ++k) { uint m = wd << (12u - 4u * k); float2 f = float2(as_type<half2>((m & 0x80008000u) | ((m & 0x70007000u) >> 3))) * sx;"
            " w[j * 32u + i * 8u + k] = f.x; w[j * 32u + i * 8u + 4u + k] = f.y; } } }")


# THE 4-bit table, one entry per format. mt: meta element type; meta: load of unit u of row n (MTP: the possibly expert-offset meta pointer); gemv: unit j (qc[j], mc[j], ul) ->
# w[j * 32 .. +31] (element order of tools/fmt_gate_metal.py); dot: fused decode + dot of the dense GEMV (None = decode, then _w_rows); a: (declarations, per-weight value) of
# the mma / dequant decode; pair / sel / scales: decode, scale index and S / Z fill of the few-row MMA (scales None = the Q4_K block decode).
_NIB = {
    "q4_0": dict(
        mt="float", meta="float(MTP[{n} * UPR + {u}])", gemv="dec_hl(qc[j], mc[j], 8.0f * mc[j], mc[j], 8.0f * mc[j], &w[j * 32u]);",
        dot="acc[j * R + r] += dot_hl(qc[j], mc[j], 8.0f * mc[j], mc[j], 8.0f * mc[j], xv, sx0, sx1);",
        a=("const float d_ = {ml};", "(float(q) - 8.0f) * d_"), pair="nib", scales="const half d_ = half({ml}); S[j][0] = half2(d_); Z[j][0] = half2(-8.0h * d_);"),
    "iq4_nl": dict(
        mt="float", meta="float(MTP[{n} * UPR + {u}])",
        gemv=("{ float d_ = mc[j]; UNR for (uint i = 0; i < 4; ++i) { uint wd = qc[j][i]; UNR for (uint b = 0; b < 4; ++b) { uint by = (wd >> (8u * b)) & 255u;"
              " w[j * 32u + i * 4u + b] = KVC[by & 15u] * d_; w[j * 32u + 16u + i * 4u + b] = KVC[by >> 4] * d_; } } }"),
        a=("const float d_ = {ml};", "KVC[q] * d_"), scales="S[j][0] = half2(half({ml}));"),      # the unit's fp16 d; the pair table holds the codebook values
    "nvfp4": dict(
        mt="uint", meta="uint(MTP[{n} * UPR + {u}])", gemv=_fp4_gemv("float s0 = e4m3f(mc[j] & 255u), s1 = e4m3f((mc[j] >> 8) & 255u);"),
        a=("const uint m_ = {ml}; const float sc_ = e4m3f((m_ >> (8u * (c >> 1))) & 255u);", _A_FP4), pair="fp4", sel="(q >> 1)",
        scales="const uint m_ = {ml}; S[j][0] = half2(half(e4m3f(m_ & 255u))); S[j][1] = half2(half(e4m3f((m_ >> 8u) & 255u)));"),
    "mxfp4": dict(
        mt="uint", meta="uint(MTP[{n} * UPR + {u}])", gemv=_fp4_gemv("float s0 = e8m0f(mc[j]), s1 = s0;"),
        a=("const float sc_ = e8m0f({ml});", _A_FP4), pair="fp4", scales="S[j][0] = half2(half(e8m0f({ml})));"),
    "q4_k": dict(
        mt="uint4", meta="((device const uint4*)MTP)[{n} * (UPR / 8u) + ({u} >> 3)]", gemv=_DEC_Q4K + "dec_hl(qc[j], Ad_, Am_, Bd_, Bm_, &w[j * 32u]);",
        dot=_DEC_Q4K + "acc[j * R + r] += dot_hl(qc[j], Ad_, Am_, Bd_, Bm_, xv, sx0, sx1);",
        a=("const uint4 m_ = {ml}; float Ad_, Am_, Bd_, Bm_; q4k_scales(m_, u & 7u, Ad_, Am_, Bd_, Bm_);", "(t < 2u) ? (float(q) * Ad_ - Am_) : (float(q) * Bd_ - Bm_)"),
        pair="nib", sel="(t & 1u)", mt_per="(ulong(N) * (uint(KIN) / 256u) * 4u)", xmap=("((ul >> 3) * 256u + ((ul & 7u) >> 1) * 64u + (ul & 1u) * 16u)", 32)),
}
_LAYOUT = {f: LANE_ORDER[f] for f in NIBBLE_FORMATS}
FORMATS = tuple(_NIB)
# a unit's two 16-runs inside the 512-element chunk (xa expr, xb offset) and the meta elements per expert (N rows, KIN columns) of a stacked pack
_XMAP, _MT_PER = ("(ul * 32u)", 16), "(ulong(N) * (uint(KIN) / 32u))"


def _mload(fmt, nvar="n", uvar="u"):
    return _NIB[fmt]["meta"].format(n=nvar, u=uvar)


# ----------------------------------------------------------------------------------------------------------------------------------- GEMV
_XD_STAGE = """      for (uint i = tid; i < uint(R) * 64u; i += 128u) { uint r = i >> 6, j = i & 63u;
        uint4 v = *(device const uint4*)(XP + r * uint(KIN) + c * 512u + j * 8u);
        *(threadgroup uint4*)(xs + r * 640u + j * 8u + (j >> 2) * 8u) = v; }
      threadgroup_barrier(mem_flags::mem_threadgroup);
"""


def x_direct(src: str) -> str:
    """Routed-expert gather of the one-row GEMVs (gemv_source, 4-bit and K, gather, not glu / partial): every lane reads its x values straight from device memory
    (the slot's row, the same for all the threadgroups of a slot: cache-resident) instead of the per-512-chunk threadgroup staging with its two barriers. A gather
    threadgroup does one 32-weight unit per lane and row between those barriers: they, not the bytes, bounded it (IQ2_S / IQ3_S / Q3_K at 42-54 % of the byte roof,
    60-72 % with the bytes SLC-resident). Same values, same products in the same order: bit-identical output."""
    assert src.count(_XD_STAGE) == 1
    src = src.replace(_XD_STAGE, "")
    i = src.index("      threadgroup_barrier(mem_flags::mem_threadgroup);\n      UNR for (uint j = 0; j < NBR; ++j) ")
    src = src[:i] + src[i + len("      threadgroup_barrier(mem_flags::mem_threadgroup);\n"):]
    for old, new in (("threadgroup const half* xr = xs + r * 640u;", "device const half* xr = XP + r * uint(KIN) + c * 512u;"),
                     ("const uint pa = xa + (xa >> 5) * 8u, pb = xb + (xb >> 5) * 8u;", "const uint pa = xa, pb = xb;"),
                     ("float4(*(threadgroup const half4*)(xr + pa + 4u * t))", "float4(*(device const half4*)(xr + pa + 4u * t))"),
                     ("float4(*(threadgroup const half4*)(xr + pb + 4u * t))", "float4(*(device const half4*)(xr + pb + 4u * t))")):
        assert src.count(old) == 1, old
        src = src.replace(old, new)
    assert "threadgroup_barrier(mem_flags::mem_threadgroup);\n      UNR for (uint j = 0; j < NBR; ++j) cu" not in src
    return src


_TG4 = r"""
    const uint tid = thread_position_in_threadgroup.x;
    const uint lane = thread_index_in_simdgroup;
    const uint sg = simdgroup_index_in_threadgroup;
    const uint tgi = threadgroup_position_in_grid.x;"""
_GPRO = _TG4 + r"""
    const uint hh = lane >> 4, ul = lane & 15u;
    const uint rbase = (tgi * 4u + sg) * (2u * NBR) + hh * NBR;"""     # prologue of the gemv frames: a simdgroup owns 2 NBR rows, a half-simdgroup NBR
_XV_LOAD = r"""        threadgroup const half* xr = xs + r * 640u;
        float xv[32];
        UNR for (uint t = 0; t < 4; ++t) { float4 va = float4(*(threadgroup const half4*)(xr + pa + 4u * t)); float4 vb = float4(*(threadgroup const half4*)(xr + pb + 4u * t));
          UNR for (uint k = 0; k < 4; ++k) { xv[4u * t + k] = va[k]; xv[16u + 4u * t + k] = vb[k]; } }"""        # the x chunk of one row as float (a lane's two 16-value halves)
_MMA_A = r"""
    const uint lane = thread_index_in_simdgroup;
    const uint sg = simdgroup_index_in_threadgroup;
    const uint n0 = ((threadgroup_position_in_grid.x * 4u + sg) * uint(NTN)) * 8u;
    if (n0 >= uint(N)) return;
    constexpr uint RB = (uint(R) + 7u) / 8u;
    const uint fm = ((lane >> 4) & 1u) * 4u + ((lane >> 1) & 3u);
    const uint c = ((lane >> 3) & 1u) * 2u + (lane & 1u);
    const uint fn = c * 2u;
    const uint UPR = uint(KIN) / 32u;"""
_MMA_B = r"""    uint rows_n[NTN];
    UNR for (uint j = 0; j < uint(NTN); ++j) rows_n[j] = min(n0 + 8u * j + fm, uint(N) - 1u);
    simdgroup_matrix<float, 8, 8> acc[NTN][RB];
    UNR for (uint j = 0; j < uint(NTN); ++j) UNR for (uint rb = 0; rb < RB; ++rb) acc[j][rb] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);"""
_MMA_BLOAD = r"""        const uint r0 = min(8u * rb + fn, uint(R) - 1u), r1 = min(8u * rb + fn + 1u, uint(R) - 1u);
        const half4 b0 = *(device const half4*)(xp + r0 * uint(KIN) + u * 32u + fm * 4u);
        const half4 b1 = *(device const half4*)(xp + r1 * uint(KIN) + u * 32u + fm * 4u);"""       # the B fragments (activation rows r0, r1) of a unit; the caller converts into Bm / Bx


def _xor_epi(y: str) -> str:
    """Reduce acc over the 16 lanes of a half-simdgroup (xor shuffles) and store lane 0's row: y[r, rbase + j] = half(<y>)."""
    return f"""    UNR for (uint j = 0; j < NBR; ++j) {{
      UNR for (uint r = 0; r < R; ++r) {{
        float v = acc[j * R + r];
        v += simd_shuffle_xor(v, 8u); v += simd_shuffle_xor(v, 4u); v += simd_shuffle_xor(v, 2u); v += simd_shuffle_xor(v, 1u);
        if (ul == 0u) YP[r * uint(N) + rbase + j] = half({y});
      }}
    }}"""


_STAGE = "uint4 v = *(device const uint4*)(XP + r * uint(KIN) + c * 512u + j * 8u);"          # one 16-byte unit of x, staged per 512-chunk
_ZERO_PAST = "if (c * 512u + j * 8u >= uint(KIN)) { *(threadgroup uint4*)(xs + r * 640u + j * 8u + (j >> 2) * 8u) = uint4(0u); continue; }"
_XS = "threadgroup uint4 xs_v[R * 80]; threadgroup half* xs = (threadgroup half*)xs_v;"
_PA = "      const uint pa = xa + (xa >> 5) * 8u, pb = xb + (xb >> 5) * 8u;"


def _w_rows(fin: str) -> str:
    """Per activation row: load xv, dot it with the decoded weights w of the NBR units, `fin` adds the sum s to the accumulator."""
    return ("      UNR for (uint r = 0; r < R; ++r) {\n" + _XV_LOAD + "\n        UNR for (uint j = 0; j < NBR; ++j) { float s = 0.0f;\n"
            "          UNR for (uint e = 0; e < 32; ++e) s += w[j * 32u + e] * xv[e];\n          " + fin + " }\n      }")


def _gemv_frame(head: str, first: str, prefetch: str, body: str, swap: str, value: str, guard: str = "") -> str:
    """THE one-row-unit GEMV body of every stored format: a format gives its declarations (head), how a unit is loaded (first / prefetch / swap), how it is
    decoded and multiplied (body) and the stored result (value)."""
    return f"""{_GPRO}
{head}    UNR for (uint i = 0; i < NBR * R; ++i) acc[i] = 0.0f;
{first}
    for (uint c = 0; c < NC; ++c) {{
      for (uint i = tid; i < uint(R) * 64u; i += 128u) {{ uint r = i >> 6, j = i & 63u;
{guard}        {_STAGE}
        *(threadgroup uint4*)(xs + r * 640u + j * 8u + (j >> 2) * 8u) = v; }}
      threadgroup_barrier(mem_flags::mem_threadgroup);
      if (c + 1u < NC) {{
        {prefetch}
      }}
{body}
      threadgroup_barrier(mem_flags::mem_threadgroup);
      {swap}
    }}
{_xor_epi(value)}
"""


def _partial_rows(src: str, cur: str, nxt: str) -> str:
    """Partial last chunk (KIN % 512 != 0): zeros staged past KIN, the unit index of every load clamped to the row."""
    for old, new in (("NC = uint(KIN) / 512u;", "NC = (uint(KIN) + 511u) / 512u;"), (f"u = ul; {cur}[j]", f"u = min(ul, UPR - 1u); {cur}[j]"),
                     (f"u = (c + 1u) * 16u + ul; {nxt}[j]", f"u = min((c + 1u) * 16u + ul, UPR - 1u); {nxt}[j]"), (_STAGE, _ZERO_PAST + "\n        " + _STAGE)):
        assert src.count(old) == 1, old
        src = src.replace(old, new)
    return src


def _glu_staged(src: str, gather: bool) -> str:
    """Down projection of a gated MLP: the staged input is silu(x) * x2 (dense: GLU_STAGE; routed-expert gather: the slot's rows of x and x2)."""
    assert src.count(_STAGE) == 1
    if not gather:
        return src.replace(_STAGE, GLU_STAGE)
    old = "device const half* XP = (device const half*)(x + ulong(xrows[slot]) * uint(KIN));"
    assert old in src
    src = src.replace(old, old + "\n    device const half* XP2 = (device const half*)(x2 + ulong(xrows[slot]) * uint(KIN));")
    return src.replace(_STAGE, "uint4 v = glu8(*(device const uint4*)(XP + r * uint(KIN) + c * 512u + j * 8u), *(device const uint4*)(XP2 + r * uint(KIN) + c * 512u + j * 8u));")


def _mma_frame(pre: str, qdecl: str, etype: str, bname: str, b0: str, b1: str, body: str, out: str) -> str:
    """THE simdgroup-matrix body of the few-row kernels (stored weights A, x_perm rows B): a format gives its word pointer (qdecl), the B element type,
    the statements that decode and accumulate the unit of row rn (body) and the stored result (out)."""
    return f"""{_MMA_A}
{pre}{_MMA_B}
{qdecl}    for (uint u = 0; u < UPR; ++u) {{
      simdgroup_matrix<{etype}, 8, 8> {bname}[4][RB];
      UNR for (uint rb = 0; rb < RB; ++rb) {{
{_MMA_BLOAD}
        UNR for (uint t = 0; t < 4; ++t) {{ {bname}[t][rb].thread_elements()[0] = {b0}; {bname}[t][rb].thread_elements()[1] = {b1}; }}
      }}
      UNR for (uint j = 0; j < uint(NTN); ++j) {{
        const uint rn = rows_n[j];
{body}
      }}
    }}
    UNR for (uint j = 0; j < uint(NTN); ++j) {{
      const uint nn = n0 + 8u * j + fm;
      UNR for (uint rb = 0; rb < RB; ++rb) UNR for (uint el = 0; el < 2; ++el) {{
        const uint row = 8u * rb + fn + el;
        if (row < uint(R) && nn < uint(N)) y[row * uint(N) + nn] = half({out});
      }}
    }}
"""


def _gemv_nib(fmt: str, nbr: int, gather: bool) -> str:
    e, mt, mload = _NIB[fmt], _NIB[fmt]["mt"], _mload(fmt)
    xa, xboff = e.get("xmap", _XMAP)
    if gather:
        setup = r"""
    const uint slot = threadgroup_position_in_grid.y;
    const uint ex = eids[slot];
    device const half* XP = (device const half*)(x + ulong(xrows[slot]) * uint(KIN));
    device half* YP = y + ulong(slot) * uint(N);
    device const uint* QSP = qs + ulong(ex) * (ulong(N) * uint(KIN) / 8u);
    auto MTP = mt + ulong(ex) * MT_PER_EXPERT;
    const float GS = gs[ex];
"""
    else:
        setup = r"""
    device const half* XP = (device const half*)x;
    device half* YP = y;
    device const uint* QSP = qs;
    auto MTP = mt;
    const float GS = gs[0];
"""
    setup = setup.replace("MT_PER_EXPERT", e.get("mt_per", _MT_PER))
    dot_fast = "dot" in e and not gather
    if dot_fast:
        dot_stmt = e["dot"]
        w_decl = ""
        dec_loop = ""
        dot_loop = f"""      UNR for (uint r = 0; r < R; ++r) {{
        threadgroup const half* xr = xs + r * 640u;
        float xv[32];
        float4 s0 = float4(0.0f), s1 = float4(0.0f);
        UNR for (uint t = 0; t < 4; ++t) {{ float4 va = float4(*(threadgroup const half4*)(xr + pa + 4u * t)); float4 vb = float4(*(threadgroup const half4*)(xr + pb + 4u * t));
          s0 += va; s1 += vb;
          UNR for (uint k = 0; k < 4; ++k) {{ xv[4u * t + k] = va[k]; xv[16u + 4u * t + k] = vb[k]; }} }}
        const float sx0 = (s0.x + s0.y) + (s0.z + s0.w), sx1 = (s1.x + s1.y) + (s1.z + s1.w);
        UNR for (uint j = 0; j < NBR; ++j) {{ {dot_stmt} }}
      }}"""
    else:
        w_decl = "    float w[NBR * 32];\n"
        dec_loop = f"      UNR for (uint j = 0; j < NBR; ++j) {{ {e['gemv']} }}\n"
        dot_loop = _w_rows("acc[j * R + r] += s;")
    return _gemv_frame(
        f"""    const uint UPR = uint(KIN) / 32u, NC = uint(KIN) / 512u;
{setup}
    device const uint4* q4 = (device const uint4*)QSP;
    {_XS}
{w_decl}    float acc[NBR * R];
""",
        f"""    uint4 qc[NBR], qn[NBR]; {mt} mc[NBR], mn_[NBR];
    UNR for (uint j = 0; j < NBR; ++j) {{ const uint n = rbase + j, u = ul; qc[j] = q4[n * UPR + u]; mc[j] = {mload}; }}""",
        f"UNR for (uint j = 0; j < NBR; ++j) {{ const uint n = rbase + j, u = (c + 1u) * 16u + ul; qn[j] = q4[n * UPR + u]; mn_[j] = {mload}; }}",
        f"      const uint xa = {xa}, xb = xa + {xboff}u;\n{dec_loop}{_PA}\n{dot_loop}",
        "UNR for (uint j = 0; j < NBR; ++j) { qc[j] = qn[j]; mc[j] = mn_[j]; }", "v * GS")


def _row_gs(src: str, old: str, new: str) -> str:
    assert src.count(old) == 1, f"template changed, {old!r} found {src.count(old)} times"
    return src.replace(old, new)


# ----------------------------------------------------------------------------------------------------------------------------------- A-element decode (mma, dequant)
def _a_decode(fmt):
    """Declares float a[4][2] = this lane's weights of unit u of row rn (wq: its 32-bit word, c: lane column, UPR, MTP in scope)."""
    L = _LAYOUT[fmt]
    cq = "cqN" if L == "N" else "cqH"
    pre, expr = _NIB[fmt]["a"]
    pre = pre.format(ml=_mload(fmt, "rn"))
    return (f"{pre}\n      float a[4][2];\n      UNR for (uint t = 0; t < 4; ++t) UNR for (uint e = 0; e < 2; ++e) {{ const uint q = {cq}(wq, t, e); a[t][e] = {expr}; }}")


def _mma_nib(fmt: str, ntn: int, rowgs: bool) -> str:
    dec = _a_decode(fmt)
    setup = "    auto MTP = mt;\n    const float GS = gs[0];\n"
    src = _mma_frame(setup + "\n", "    device const uint* q32 = (device const uint*)qs;\n", "float", "Bm", "float(b0[t])", "float(b1[t])", f"""        const uint wq = q32[rn * (uint(KIN) / 8u) + u * 4u + c];
        {dec}
        UNR for (uint t = 0; t < 4; ++t) {{
          simdgroup_matrix<float, 8, 8> A;
          A.thread_elements()[0] = a[t][0]; A.thread_elements()[1] = a[t][1];
          UNR for (uint rb = 0; rb < RB; ++rb) simdgroup_multiply_accumulate(acc[j][rb], A, Bm[t][rb], acc[j][rb]);
        }}""", "acc[j][rb].thread_elements()[el] * GS")
    return _row_gs(src, "thread_elements()[el] * GS)", "thread_elements()[el] * gs[nn])") if rowgs else src


def _deq_nib(fmt: str, rowgs: bool) -> str:
    dec = _a_decode(fmt)
    L = _LAYOUT[fmt]
    ku = "kUnitQ(u)" if L == "Q" else "kUnitH(u)"
    ko = {"N": "kOffN", "H": "kOffH", "Q": "kOffQ"}[L]
    src = f"""
    const uint tid = thread_position_in_grid.x;
    const uint c = tid & 3u;
    const uint UPR = uint(KIN) / 32u;
    const uint u = (tid >> 2) % UPR;
    const uint rn = (tid >> 2) / UPR;
    if (rn >= uint(N)) return;
    auto MTP = mt;
    const float GS = gs[0];
    device const uint* q32 = (device const uint*)qs;
    const uint wq = q32[rn * (uint(KIN) / 8u) + u * 4u + c];
    {dec}
    UNR for (uint t = 0; t < 4; ++t) UNR for (uint e = 0; e < 2; ++e)
      w[rn * uint(KIN) + {ku} + {ko}(t, 2u * c + e)] = half(a[t][e] * GS);
"""
    return _row_gs(src, "half(a[t][e] * GS)", "half(a[t][e] * gs[rn])") if rowgs else src


def deq_nib_i8_source(fmt: str, rowgs: bool = False) -> str:
    """Stored 4-bit matrix -> (o int8 [N, KIN] natural order, osc float [N, KIN / 128]) in one launch: the values of `_deq_nib` (half) re-gridded per
    (row, 128-weight block) as foreign_pfq8.quant_rows does (amax / 127, round half even), with no fp16 matrix in between.
    A lane owns one stored word (8 weights), 16 lanes one block, so a simdgroup owns two blocks and reduces each maximum among its 16 lanes.
    Grid (KIN / 8, N), threadgroup 32: KIN % 256 == 0."""
    L = _LAYOUT[fmt]
    ku = "kUnitQ(u)" if L == "Q" else "kUnitH(u)"
    ko = {"N": "kOffN", "H": "kOffH", "Q": "kOffQ"}[L]
    at = f"{ku} + {ko}(t, 2u * c + e)"
    gs = "gs[rn]" if rowgs else "gs[0]"
    return f"""
    const uint lane = thread_index_in_simdgroup;
    const uint tid = threadgroup_position_in_grid.x * 32u + lane, rn = threadgroup_position_in_grid.y;
    const uint c = tid & 3u, u = tid >> 2;
    const uint UPR = uint(KIN) / 32u;
    auto MTP = mt;
    const float GS = {gs};
    const uint wq = ((device const uint*)qs)[rn * (uint(KIN) / 8u) + u * 4u + c];
    {_a_decode(fmt)}
    float m = 0.0f;
    UNR for (uint t = 0; t < 4; ++t) UNR for (uint e = 0; e < 2; ++e) {{ a[t][e] = float(half(a[t][e] * GS)); m = max(m, abs(a[t][e])); }}
    UNR for (ushort s = 1; s < 16; s <<= 1) m = max(m, simd_shuffle_xor(m, s));
    const float sc = m > 0.0f ? m / 127.0f : 1.0f;
    UNR for (uint t = 0; t < 4; ++t) UNR for (uint e = 0; e < 2; ++e)
      o[rn * uint(KIN) + {at}] = char(clamp(rint(a[t][e] / sc), -127.0f, 127.0f));
    if ((lane & 15u) == 0u) osc[rn * (uint(KIN) / 128u) + (tid >> 4)] = sc;
"""


# ----------------------------------------------------------------------------------------------------------------------------------- 8-bit formats (flag fp8stored)
# fp8  : one E4M3 byte per weight, natural order, no per-unit scale; the per-tensor / per-row scale is gs float [N] (one per output row), applied to the row sum.
# q8_0 : GGUF Q8_0 as stored: int8 per weight, natural order, one float16 scale per 32 weights (mt half [N, K/32]); applied to each 32-block sum. gs float [N] (ones).
# Not part of FORMATS: the 4-bit kernels above are untouched. Both write half(clamp(v, -65504, 65504)): an overflowing row saturates, never inf (fuse.sat).
# fp8b : block-scaled FP8 (weight_scale_inv grid, e.g. 128x128): fp8 bytes + the q8_0 scale scheme (mt half [N, K/32], the block scale of each 32-weight unit;
#        32 divides the block, so a unit never straddles two blocks). gs float [N] (ones).
FORMATS8 = BYTE_FORMATS
META8 = ("q8_0", "fp8b")                            # 8-bit formats with a per-unit scale (mt)


E4M3_TABLE = F8_E4M3_TAB0.tolist()                                         # 0x7F / 0xFF (the NaN codes) decode to 0 like the 4-bit UE4M3 scales
HDR8 = UNR + "constant float E4M3T[256] = {" + ",".join(f"{x:.10e}f" for x in E4M3_TABLE) + "};\n"
SAT16 = "clamp({v}, -65504.0f, 65504.0f)"


# per 8-bit format: header, GEMV element decode (wa / wb words -> w[]), dequant body (wd -> d_), mma A decode (T = element type; wv word -> a_[4])
_B8 = {
    "q8_0": dict(
        hdr=UNR,
        gemv=("float4 d0 = float4(as_type<char4>(wa[i])), d1 = float4(as_type<char4>(wb[i]));"
              " w[j * 32u + i * 4u + 0u] = d0.x; w[j * 32u + i * 4u + 1u] = d0.y; w[j * 32u + i * 4u + 2u] = d0.z; w[j * 32u + i * 4u + 3u] = d0.w;"
              " w[j * 32u + 16u + i * 4u + 0u] = d1.x; w[j * 32u + 16u + i * 4u + 1u] = d1.y; w[j * 32u + 16u + i * 4u + 2u] = d1.z; w[j * 32u + 16u + i * 4u + 3u] = d1.w;"),
        deq="float4 d_ = float4(as_type<char4>(wd));",
        mma="{T}(char((wv >> sh) & 255u)), {T}(char((wv >> (sh + 8u)) & 255u))"),
    "fp8b": dict(
        hdr=HDR8,
        gemv=("UNR for (uint b = 0; b < 4; ++b) { w[j * 32u + i * 4u + b] = E4M3T[(wa[i] >> (8u * b)) & 255u];"
              " w[j * 32u + 16u + i * 4u + b] = E4M3T[(wb[i] >> (8u * b)) & 255u]; }"),
        deq="float4 d_ = float4(E4M3T[wd & 255u], E4M3T[(wd >> 8) & 255u], E4M3T[(wd >> 16) & 255u], E4M3T[wd >> 24]);",
        mma="{T}(E4M3T[(wv >> sh) & 255u]), {T}(E4M3T[(wv >> (sh + 8u)) & 255u])"),
}
_B8["fp8"] = _B8["fp8b"]


GEMV8_XIO_HELPER = r"""
inline uint4 g8_pack_f(float4 a, float4 b) { return uint4(as_type<uint>(half2(a.xy)), as_type<uint>(half2(a.zw)), as_type<uint>(half2(b.xy)), as_type<uint>(half2(b.zw))); }
inline uint g8_bf2h(uint w) { return as_type<uint>(half2(as_type<float>(w << 16), as_type<float>(w & 0xFFFF0000u))); }
inline uint4 g8_pack_b(uint4 v) { return uint4(g8_bf2h(v.x), g8_bf2h(v.y), g8_bf2h(v.z), g8_bf2h(v.w)); }
"""
# Cast-free variant of the dense GEMV (flag foreign_castfree, _castfree): xin "f" / "b" stages a float32 / bfloat16 x as half while it is copied to threadgroup memory
# (the cast the caller would have launched: round to nearest even, same as MLX astype), yout "f" writes the fp16-rounded result widened to float32
# (= the half output followed by astype(float32)). Same products, same order, same roundings: bit-identical to the stock cast + GEMV + cast chain.
GEMV8_XIN = ("h", "f", "b")
GEMV8_YOUT = ("h", "f")


def _gemv_byte(fmt: str, nbr: int, gather: bool) -> str:
    q8 = fmt in META8
    dec = _B8[fmt]["gemv"]
    ml0 = "mc[j] = float(mt[n * UPR + min(ul, UPR - 1u)]);" if q8 else ""
    mln = "mn_[j] = float(mt[n * UPR + min((c + 1u) * 16u + ul, UPR - 1u)]);" if q8 else ""
    mcd = "float mc[NBR], mn_[NBR];" if q8 else ""
    mcs = "mc[j] = mn_[j];" if q8 else ""
    fin = "acc[j * R + r] += s * mc[j];" if q8 else "acc[j * R + r] += s;"
    pre = "const uint4 wa_ = qa[j], wb_ = qb[j]; uint wa[4] = {wa_.x, wa_.y, wa_.z, wa_.w}; uint wb[4] = {wb_.x, wb_.y, wb_.z, wb_.w};"     # q8_0 decodes from wa[i] / wb[i]
    src = _gemv_frame(
        f"""    const uint RWD = uint(KIN) / 16u, NC = (uint(KIN) + 511u) / 512u, UPR = uint(KIN) / 32u;
    device const half* XP = (device const half*)x;
    device half* YP = y;
    device const uint4* q4 = (device const uint4*)qs;
    {_XS}
    float w[NBR * 32];
    float acc[NBR * R];
""",
        f"""    uint4 qa[NBR], qb[NBR], na[NBR], nb[NBR];
    {mcd}
    UNR for (uint j = 0; j < NBR; ++j) {{ const uint n = rbase + j; const uint u0 = min(ul * 2u, RWD - 2u); qa[j] = q4[n * RWD + u0]; qb[j] = q4[n * RWD + u0 + 1u]; {ml0} }}""",
        f"UNR for (uint j = 0; j < NBR; ++j) {{ const uint n = rbase + j, u = min((c + 1u) * 32u + ul * 2u, RWD - 2u); na[j] = q4[n * RWD + u]; nb[j] = q4[n * RWD + u + 1u]; {mln} }}",
        f"""      const uint xa = ul * 32u, xb = xa + 16u;
      UNR for (uint j = 0; j < NBR; ++j) {{
        {pre} UNR for (uint i = 0; i < 4; ++i) {{ {dec} }}
      }}
{_PA}
{_w_rows(fin)}""",
        f"UNR for (uint j = 0; j < NBR; ++j) {{ qa[j] = na[j]; qb[j] = nb[j]; {mcs} }}", SAT16.format(v="v * gs[rbase + j]"), f"        {_ZERO_PAST}\n")
    if gather:
        for old, new in (("device const half* XP = (device const half*)x;", "const uint slot = threadgroup_position_in_grid.y; const uint ex = eids[slot];\n"
                          "    device const half* XP = (device const half*)(x + ulong(xrows[slot]) * uint(KIN)); const uint EXO = ex * uint(N);"),
                         ("device half* YP = y;", "device half* YP = y + ulong(slot) * uint(N);"),
                         ("const uint n = rbase + j", "const uint n = EXO + rbase + j"), ("gs[rbase + j]", "gs[EXO + rbase + j]")):
            assert old in src, old
            src = src.replace(old, new)
    return src


def _deq_byte(fmt: str) -> str:

    sc = "float(mt[row * (uint(KIN) / 32u) + (col4 >> 3)]) * gs[row]" if fmt in META8 else "gs[row]"
    body = _B8[fmt]["deq"]
    return f"""
    const ulong tid = thread_position_in_grid.x;
    if (tid >= ulong(N) * (uint(KIN) / 4u)) return;
    const uint row = uint(tid / (uint(KIN) / 4u)), col4 = uint(tid % (uint(KIN) / 4u));
    const uint wd = ((device const uint*)qs)[tid];
    {body}
    const float s_ = {sc};
    UNR for (uint b = 0; b < 4; ++b) w[tid * 4u + b] = half({SAT16.format(v="d_[b] * s_")});
"""


def _mma_byte(fmt: str, ntn: int, half_a: bool) -> str:

    q8 = fmt in META8
    T = "half" if half_a else "float"
    dec = (f"{T}2 a_[4]; UNR for (uint t = 0; t < 4; ++t) {{ const uint wv = (t < 2u) ? w2.x : w2.y; const uint sh = 16u * (t & 1u);"
           f" a_[t] = {T}2(" + _B8[fmt]["mma"].replace("{T}", T) + "); }")
    scale_a = "" if (q8 and half_a) or not q8 else "const float d_ = float(mt[rn * UPR + u]);"
    if q8 and not half_a:
        dec += " UNR for (uint t = 0; t < 4; ++t) a_[t] *= d_;"
    mma = f"""
        UNR for (uint t = 0; t < 4; ++t) {{
          simdgroup_matrix<{T}, 8, 8> A;
          A.thread_elements()[0] = a_[t].x; A.thread_elements()[1] = a_[t].y;
          UNR for (uint rb = 0; rb < RB; ++rb) simdgroup_multiply_accumulate({'tmp[rb]' if (q8 and half_a) else 'acc[j][rb]'}, A, Bm[t][rb], {'tmp[rb]' if (q8 and half_a) else 'acc[j][rb]'});
        }}"""
    if q8 and half_a:
        mma = ("        simdgroup_matrix<float, 8, 8> tmp[RB];\n        UNR for (uint rb = 0; rb < RB; ++rb) tmp[rb] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);"
               + mma + "\n        const float d_ = float(mt[rn * UPR + u]);\n        UNR for (uint rb = 0; rb < RB; ++rb) { acc[j][rb].thread_elements()[0] += d_ * tmp[rb].thread_elements()[0]; acc[j][rb].thread_elements()[1] += d_ * tmp[rb].thread_elements()[1]; }")
    return _mma_frame("", "    device const uint2* q2 = (device const uint2*)qs;\n", T, "Bm", f"{T}(b0[t])", f"{T}(b1[t])", f"""        const uint2 w2 = q2[rn * (uint(KIN) / 8u) + u * 4u + c];
        {scale_a}
        {dec}
{mma}""", SAT16.format(v='acc[j][rb].thread_elements()[el] * gs[nn]'))


# ----------------------------------------------------------------------------------------------------------------------------------- K formats (flag kstored)
# q5_k, q6_k, iq4_xs: GGUF blocks as stored (foreign_gguf._to_pack_k: same bytes, bit fields split per 32-unit). A unit = 32 weights = one 16-byte nibble word (qs), plus
#   q5_k  : 1 word of high bits (hi, bit e = element e of the unit's decode order), Q4_K scale block (meta uint4 per 256), qs in Q4_K order
#   q6_k  : 2 words of high 2-bit pairs (hi), meta = 5 words per 256 (16 int8 scales, d as half in the low bits of word 4), qs in H order (byte j = element j | j+16 << 4)
#   iq4_xs: no hi, meta = 2 words per 256 (d | scales_h << 16, scales_l), qs in H order, codebook KVC
# The GEMV is the gemv_source frame (a simdgroup owns 2 NBR rows, a lane one 32-unit per 512-chunk); the unit state is the KU struct so the frame is shared.
FORMATSK = K_FORMATS
from kyojin_core.weights.formats import FORMATSK_MMA
_LAYOUTK = {f: LANE_ORDER[f] for f in K_FORMATS}
_K2 = ("q2_k", "iq2_xxs", "iq2_xs", "iq2_s", "iq1_s", "iq1_m")      # 2-bit class: qs = 4 or 8 bytes per 32-unit (see foreign_gguf._to_pack_k2)


_L5 = ("q4_1", "q5_0", "q5_1")      # legacy 32-blocks (GGUF Q4_1 / Q5_0 / Q5_1) as stored: qs in H order, hi = the block's qh word (q5), meta = d (| m << 16) words, see foreign_gguf._to_pack_l5
_K3 = ("q3_k", "iq3_s", "iq3_xxs")      # 3-bit class: qs = 2 words per 32-unit, hi = 1 word per unit (see foreign_gguf._to_pack_k3)
HDRK = HDR + r"""
struct KU { uint4 q; uint4 m; uint2 h; uint d; };
inline uint kuq(uint u) { uint u8 = u & 7u; return 256u * (u >> 3) + 64u * (u8 >> 1) + 16u * (u8 & 1u); }
inline KU ld_q5k(device const uint4* q4, device const uint4* m4, device const uint* hi, uint n, uint u, uint UPR) {
  KU c; c.q = q4[n * UPR + u]; c.m = m4[n * (UPR / 8u) + (u >> 3)]; c.h = uint2(hi[n * UPR + u], 0u); c.d = 0u; return c; }
inline KU ld_q6k(device const uint4* q4, device const uint* mt, device const uint2* h2, uint n, uint u, uint UPR) {
  KU c; c.q = q4[n * UPR + u]; device const uint* mp = mt + (n * (UPR / 8u) + (u >> 3)) * 5u; c.m = uint4(mp[0], mp[1], mp[2], mp[3]); c.d = mp[4]; c.h = h2[n * UPR + u]; return c; }
inline KU ld_iqxs(device const uint4* q4, device const uint2* m2, uint n, uint u, uint UPR) {
  KU c; c.q = q4[n * UPR + u]; uint2 m = m2[n * (UPR / 8u) + (u >> 3)]; c.m = uint4(m.x, m.y, 0u, 0u); c.h = uint2(0u); c.d = 0u; return c; }
inline void dec_q5k(KU c, uint u, thread float* w) {
  float Ad, Am, Bd, Bm; q4k_scales(c.m, u & 7u, Ad, Am, Bd, Bm);
  UNR for (uint i = 0; i < 4; ++i) { uint wd = c.q[i];
    UNR for (uint b = 0; b < 4; ++b) { uint by = (wd >> (8u * b)) & 255u, e = i * 4u + b;
      w[e] = float((by & 15u) | (((c.h.x >> e) & 1u) << 4)) * Ad - Am;
      w[16u + e] = float((by >> 4) | (((c.h.x >> (16u + e)) & 1u) << 4)) * Bd - Bm; } }
}
inline float q6sc(uint4 m, uint k) { uint wd = k < 4u ? m.x : (k < 8u ? m.y : (k < 12u ? m.z : m.w)); return float(char((wd >> ((k & 3u) * 8u)) & 255u)); }
inline void dec_q6k(KU c, uint u, thread float* w) {
  float d = float(as_type<half2>(c.d).x); uint ib = (u & 7u) * 2u;
  float s0 = d * q6sc(c.m, ib), s1 = d * q6sc(c.m, ib + 1u);
  UNR for (uint i = 0; i < 4; ++i) { uint wd = c.q[i];
    UNR for (uint b = 0; b < 4; ++b) { uint by = (wd >> (8u * b)) & 255u, e = i * 4u + b;
      w[e] = s0 * (float((by & 15u) | (((c.h.x >> (2u * e)) & 3u) << 4)) - 32.0f);
      w[16u + e] = s1 * (float((by >> 4) | (((c.h.y >> (2u * e)) & 3u) << 4)) - 32.0f); } }
}
inline void dec_iqxs(KU c, uint u, thread float* w) {
  uint ib = u & 7u; uint sl = c.m.y, sh = c.m.x >> 16;
  uint ls = ((sl >> (8u * (ib >> 1) + 4u * (ib & 1u))) & 15u) | (((sh >> (2u * ib)) & 3u) << 4);
  float dl = float(as_type<half2>(c.m.x).x) * float(int(ls) - 32);
  UNR for (uint i = 0; i < 4; ++i) { uint wd = c.q[i];
    UNR for (uint b = 0; b < 4; ++b) { uint by = (wd >> (8u * b)) & 255u;
      w[i * 4u + b] = KVC[by & 15u] * dl; w[16u + i * 4u + b] = KVC[by >> 4] * dl; } }
}
"""
HDRK3 = r"""
inline float q3sc(uint b) { return float(char(b)); }
inline KU ld_q3k(device const uint* qs, device const uint* mt, device const uint* hi, uint n, uint u, uint UPR) {
  KU c; uint2 q = ((device const uint2*)qs)[n * UPR + u]; c.q = uint4(q.x, q.y, 0u, 0u); device const uint* mp = mt + (n * (UPR / 8u) + (u >> 3)) * 5u;
  c.m = uint4(uint(((device const ushort*)mp)[u & 7u]), 0u, 0u, 0u); c.d = mp[4]; c.h = uint2(hi[n * UPR + u], 0u); return c; }
inline void dec_q3k(KU c, uint u, thread float* w) {
  float d = float(as_type<half2>(c.d).x); 
  float s0 = d * q3sc(c.m.x & 255u), s1 = d * q3sc(c.m.x >> 8);
  UNR for (uint e = 0; e < 16; ++e) {
    w[e] = s0 * float(int((c.q.x >> (2u * e)) & 3u) + int(((c.h.x >> e) & 1u) << 2) - 4);
    w[16u + e] = s1 * float(int((c.q.y >> (2u * e)) & 3u) + int(((c.h.x >> (16u + e)) & 1u) << 2) - 4); }
}
// Flag qdec_fast: the product of one unit with its 32 activations WITHOUT decoding the weights to floats (used by gemvk_source fast=True; sx0 / sx1 = sums of xv[0..15] / xv[16..31]).
// w = s * (code - 4), code = 2-bit + 4 * high bit (0..7): dot = s0 * (sum code x - 4 sx0) + s1 * (sum code x - 4 sx1), one fma per 16 weights for scale and offset.
// The codes of weights e and e + 8 are built together as one half2 (one integer op chain for two weights): 1024 + code exact in half (magic 0x6400), - 1024 exact; the products
// and the sums stay float (4 accumulators: the order of the adds differs from dec_q3k + the 32-term sum, float rounding only).
inline float dot_q3k(KU c, uint u, const thread float* xv, float sx0, float sx1) {
  float d = float(as_type<half2>(c.d).x); 
  float a = d * q3sc(c.m.x & 255u), b = d * q3sc(c.m.x >> 8);
  uint ha = ((c.h.x & 0xFFu) | ((c.h.x & 0xFF00u) << 8)) << 2, hb = (((c.h.x >> 16) & 0xFFu) | ((c.h.x >> 8) & 0x00FF0000u)) << 2;   // hi bits of e / e + 8 on bits 2 / 18
  float a0 = 0.0f, a1 = 0.0f, b0 = 0.0f, b1 = 0.0f;
  UNR for (uint e = 0; e < 8; ++e) {
    half2 x0 = as_type<half2>(((c.q.x >> (2u * e)) & 0x00030003u) | ((ha >> e) & 0x00040004u) | 0x64006400u) - half2(1024.0h);
    half2 x1 = as_type<half2>(((c.q.y >> (2u * e)) & 0x00030003u) | ((hb >> e) & 0x00040004u) | 0x64006400u) - half2(1024.0h);
    a0 = fma(float(x0.x), xv[e], a0); a1 = fma(float(x0.y), xv[8u + e], a1);
    b0 = fma(float(x1.x), xv[16u + e], b0); b1 = fma(float(x1.y), xv[24u + e], b1); }
  return a * ((a0 + a1) - 4.0f * sx0) + b * ((b0 + b1) - 4.0f * sx1);
}
"""
HDRK3I = r"""
inline KU ld_iq3x(device const uint* qs, device const uint* mt, device const uint* hi, uint n, uint u, uint UPR) {
  KU c; uint2 q = ((device const uint2*)qs)[n * UPR + u]; c.q = uint4(q.x, q.y, 0u, 0u); c.m = uint4(0u); c.d = mt[n * (UPR / 8u) + (u >> 3)]; c.h = uint2(hi[n * UPR + u], 0u); return c; }
inline KU ld_iq3s(device const uint* qs, device const uint* mt, device const uint* hi, uint n, uint u, uint UPR) {
  KU c; uint2 q = ((device const uint2*)qs)[n * UPR + u]; c.q = uint4(q.x, q.y, 0u, 0u); c.m = ((device const uint4*)mt)[n * (UPR / 8u) + (u >> 3)]; c.d = c.m.x; c.h = uint2(hi[n * UPR + u], 0u); return c; }
inline uint ksg(uint s) { return s | ((popcount(s) & 1u) << 7); }
inline void dec_iq3x(KU c, uint u, thread float* w) {
  float db = float(as_type<half2>(c.d).x) * (0.5f + float(c.h.x >> 28)) * 0.5f;
  UNR for (uint l = 0; l < 4; ++l) {
    uint g1 = IQ3_G[(c.q[l >> 1] >> (16u * (l & 1u))) & 255u], g2 = IQ3_G[(c.q[l >> 1] >> (16u * (l & 1u) + 8u)) & 255u];
    uint sg = ksg((c.h.x >> (7u * l)) & 127u);
    UNR for (uint i = 0; i < 4; ++i) {
      w[8u * l + i] = ((sg >> i) & 1u ? -db : db) * float((g1 >> (8u * i)) & 255u);
      w[8u * l + 4u + i] = ((sg >> (4u + i)) & 1u ? -db : db) * float((g2 >> (8u * i)) & 255u); } }
}
inline void dec_iq3s(KU c, uint u, thread float* w) {
  uint ib = u & 7u; uint qh = ((ib < 4u ? c.m.y : c.m.z) >> (8u * (ib & 3u))) & 255u;
  float db = float(as_type<half2>(c.d).x) * (1.0f + 2.0f * float((c.m.w >> (4u * ib)) & 15u));
  UNR for (uint l = 0; l < 4; ++l) {
    uint a = (c.q[l >> 1] >> (16u * (l & 1u))) & 255u, b = (c.q[l >> 1] >> (16u * (l & 1u) + 8u)) & 255u;
    uint g1 = IQ3_G[a | ((qh << (8u - 2u * l)) & 256u)], g2 = IQ3_G[b | ((qh << (7u - 2u * l)) & 256u)];
    uint sg = (c.h.x >> (8u * l)) & 255u;
    UNR for (uint i = 0; i < 4; ++i) {
      w[8u * l + i] = ((sg >> i) & 1u ? -db : db) * float((g1 >> (8u * i)) & 255u);
      w[8u * l + 4u + i] = ((sg >> (4u + i)) & 1u ? -db : db) * float((g2 >> (8u * i)) & 255u); } }
}
"""

HDRK2 = r"""
inline KU ld_q2k(device const uint* qs, device const uint* mt, uint n, uint u, uint UPR) {
  KU c; uint2 q = ((device const uint2*)qs)[n * UPR + u]; c.q = uint4(q.x, q.y, 0u, 0u); device const uint* mp = mt + (n * (UPR / 8u) + (u >> 3)) * 5u;
  c.m = uint4(uint(((device const ushort*)mp)[u & 7u]), 0u, 0u, 0u); c.d = mp[4]; c.h = uint2(0u); return c; }
inline void dec_q2k(KU c, uint u, thread float* w) {
  half2 dd = as_type<half2>(c.d); uint a = c.m.x & 255u, b = c.m.x >> 8;
  float d0 = float(dd.x) * float(a & 15u), m0 = float(dd.y) * float(a >> 4), d1 = float(dd.x) * float(b & 15u), m1 = float(dd.y) * float(b >> 4);
  UNR for (uint e = 0; e < 16; ++e) {
    w[e] = d0 * float((c.q.x >> (2u * e)) & 3u) - m0;
    w[16u + e] = d1 * float((c.q.y >> (2u * e)) & 3u) - m1; }
}
inline KU ld_iq2xxs(device const uint* qs, device const uint* mt, device const uint* hi, uint n, uint u, uint UPR) {
  KU c; c.q = uint4(qs[n * UPR + u], 0u, 0u, 0u); c.m = uint4(0u); c.d = mt[n * (UPR / 8u) + (u >> 3)]; c.h = uint2(hi[n * UPR + u], 0u); return c; }
inline KU ld_iq2xs(device const uint* qs, device const uint* mt, uint n, uint u, uint UPR) {
  KU c; uint2 q = ((device const uint2*)qs)[n * UPR + u]; c.q = uint4(q.x, q.y, 0u, 0u); device const uint* mp = mt + (n * (UPR / 8u) + (u >> 3)) * 3u;
  c.m = uint4(uint(((device const uchar*)(mp + 1))[u & 7u]), 0u, 0u, 0u); c.d = mp[0]; c.h = uint2(0u); return c; }
inline KU ld_iq2s(device const uint* qs, device const uint* mt, device const uint* hi, uint n, uint u, uint UPR) {
  KU c; c.q = uint4(qs[n * UPR + u], 0u, 0u, 0u); device const uint* mp = mt + (n * (UPR / 8u) + (u >> 3)) * 5u;
  device const uchar* mb = (device const uchar*)(mp + 1) + (u & 7u); c.m = uint4(uint(mb[0]), uint(mb[8]), 0u, 0u); c.d = mp[0]; c.h = uint2(hi[n * UPR + u], 0u); return c; }
inline KU ld_iq1s(device const uint* qs, device const uint* mt, uint n, uint u, uint UPR) {
  KU c; c.q = uint4(qs[n * UPR + u], 0u, 0u, 0u); device const uint* mp = mt + (n * (UPR / 8u) + (u >> 3)) * 5u;
  c.m = uint4(uint(((device const ushort*)(mp + 1))[u & 7u]), 0u, 0u, 0u); c.d = mp[0]; c.h = uint2(0u); return c; }
inline KU ld_iq1m(device const uint* qs, device const uint* mt, uint n, uint u, uint UPR) {
  KU c; c.q = uint4(qs[n * UPR + u], 0u, 0u, 0u); device const uint* mp = mt + (n * (UPR / 8u) + (u >> 3)) * 7u;
  c.m = uint4(uint(((device const ushort*)(mp + 3))[u & 7u]), 0u, 0u, 0u); c.d = mp[0]; c.h = uint2(uint(((device const ushort*)(mp + 1))[(u & 7u) >> 1]), 0u); return c; }
inline void iq2_group(uint g0, uint g1, uint sg, float db, thread float* w) {
  UNR for (uint i = 0; i < 4; ++i) {
    w[i] = ((sg >> i) & 1u ? -db : db) * float((g0 >> (8u * i)) & 255u);
    w[4u + i] = ((sg >> (4u + i)) & 1u ? -db : db) * float((g1 >> (8u * i)) & 255u); }
}
template <typename TP> inline void dec_iq2xxs(KU c, uint u, thread float* w, TP T) {
  float db = float(as_type<half2>(c.d).x) * (0.5f + float(c.h.x >> 28)) * 0.25f;
  UNR for (uint l = 0; l < 4; ++l) { uint g = (c.q.x >> (8u * l)) & 255u;
    iq2_group(T[2u * g], T[2u * g + 1u], ksg((c.h.x >> (7u * l)) & 127u), db, &w[8u * l]); }
}
template <typename TP> inline void dec_iq2xs(KU c, uint u, thread float* w, TP T) {
  uint sb = c.m.x; float d = float(as_type<half2>(c.d).x);
  UNR for (uint l = 0; l < 4; ++l) { uint v = (c.q[l >> 1] >> (16u * (l & 1u))) & 0xFFFFu, g = v & 511u;
    float db = d * (0.5f + float(l < 2u ? (sb & 15u) : (sb >> 4))) * 0.25f;
    iq2_group(T[2u * g], T[2u * g + 1u], ksg(v >> 9), db, &w[8u * l]); }
}
template <typename TP> inline void dec_iq2s(KU c, uint u, thread float* w, TP T) {
  uint qh = c.m.x, sb = c.m.y; float d = float(as_type<half2>(c.d).x);
  UNR for (uint l = 0; l < 4; ++l) { uint g = ((c.q.x >> (8u * l)) & 255u) | ((qh << (8u - 2u * l)) & 0x300u);
    float db = d * (0.5f + float(l < 2u ? (sb & 15u) : (sb >> 4))) * 0.25f;
    iq2_group(T[2u * g], T[2u * g + 1u], (c.h.x >> (8u * l)) & 255u, db, &w[8u * l]); }
}
inline uint2 s2g(uint s) {                     // ggml seed word (8 x 2-bit digits) -> the two iq2s_grid words (bytes 8 / 25 / 43)
  uint2 r = uint2(0u);
  UNR for (uint i = 0; i < 4; ++i) { uint d0 = (s >> (2u * i)) & 3u, d1 = (s >> (2u * i + 8u)) & 3u;
    r.x |= (8u + 17u * d0 + (d0 >> 1)) << (8u * i); r.y |= (8u + 17u * d1 + (d1 >> 1)) << (8u * i); }
  return r;
}
template <typename TP> inline void dec_iq2s_sd(KU c, uint u, thread float* w, TP T) {
  uint qh = c.m.x, sb = c.m.y; float d = float(as_type<half2>(c.d).x);
  UNR for (uint l = 0; l < 4; ++l) { uint g = ((c.q.x >> (8u * l)) & 255u) | ((qh << (8u - 2u * l)) & 0x300u);
    float db = d * (0.5f + float(l < 2u ? (sb & 15u) : (sb >> 4))) * 0.25f; uint2 gg = s2g(uint(T[g]));
    iq2_group(gg.x, gg.y, (c.h.x >> (8u * l)) & 255u, db, &w[8u * l]); }
}
template <typename TP> inline void iq1_group(uint g, float dl, float delta, thread float* w, TP T) {
  const uint s = T[g];
  UNR for (uint i = 0; i < 8; ++i) w[i] = dl * (float((s >> (2u * i)) & 3u) - 1.0f + delta);
}
template <typename TP> inline void dec_iq1s(KU c, uint u, thread float* w, TP T) {
  uint qh = c.m.x;
  float dl = float(as_type<half2>(c.d).x) * float(2u * ((qh >> 12) & 7u) + 1u), delta = (qh & 0x8000u) ? -0.125f : 0.125f;
  UNR for (uint l = 0; l < 4; ++l) iq1_group(((c.q.x >> (8u * l)) & 255u) | (((qh >> (3u * l)) & 7u) << 8), dl, delta, &w[8u * l], T);
}
template <typename TP> inline void dec_iq1m(KU c, uint u, thread float* w, TP T) {
  uint scb = c.h.x, lsh = 6u * (u & 1u);
  float dm = float(as_type<half2>(c.d).x);
  float dl0 = dm * float(2u * ((scb >> lsh) & 7u) + 1u), dl1 = dm * float(2u * ((scb >> (lsh + 3u)) & 7u) + 1u);
  uint h0 = c.m.x & 255u, h1 = c.m.x >> 8;
  uint gi[4] = { ((c.q.x) & 255u) | ((h0 << 8) & 0x700u), ((c.q.x >> 8) & 255u) | ((h0 << 4) & 0x700u), ((c.q.x >> 16) & 255u) | ((h1 << 8) & 0x700u), ((c.q.x >> 24) & 255u) | ((h1 << 4) & 0x700u) };
  UNR for (uint l = 0; l < 4; ++l) { uint hh = l < 2u ? h0 : h1; iq1_group(gi[l], l < 2u ? dl0 : dl1, (hh & ((l & 1u) ? 0x80u : 0x08u)) ? -0.125f : 0.125f, &w[8u * l], T); }
}
"""

# Four packed bytes -> four halves in one conversion, exact: the pair readers and the 5- / 6-bit pairs decode four weights per integer chain.
HDRB4 = r"""
inline half4 bu4(uint v) { return half4(as_type<uchar4>(v)); }
inline half4 bi4(uint v) { return half4(as_type<char4>(v)); }
"""
HDRKP = HDRB4 + r"""
// The scales saturate so that no weight leaves the fp16 range: no clamp per weight.
inline half hsat(float v, float m) { return half(clamp(v, -m, m)); }
inline uint sg4(uint g, uint s) { const uint b = ((s & 15u) * 0x00204081u) & 0x01010101u; return (g ^ (b * 255u)) + b; }   // the bytes of g (never 0) negated where s has its bit
inline uint2 tab2(constant uint* T, uint g) { return ((constant uint2*)T)[g]; }
inline uint2 tab2(threadgroup uint* T, uint g) { return uint2(T[2u * g], T[2u * g + 1u]); }
inline void gp8(uint g0, uint g1, uint sg, half db, thread half2* w) {     // db at most 65504 / 62, the largest grid byte
  const half4 a = bi4(sg4(g0, sg)) * db, b = bi4(sg4(g1, sg >> 4)) * db;
  w[0] = a.xz; w[1] = a.yw; w[2] = b.xz; w[3] = b.yw;
}
"""
HDRKP3 = r"""
inline void dp_iq3x(KU c, uint u, thread half2* w, int) {
  half db = hsat(float(as_type<half2>(c.d).x) * (0.5f + float(c.h.x >> 28)) * 0.5f, 1056.0f);
  UNR for (uint l = 0; l < 4; ++l) {
    gp8(IQ3_G[(c.q[l >> 1] >> (16u * (l & 1u))) & 255u], IQ3_G[(c.q[l >> 1] >> (16u * (l & 1u) + 8u)) & 255u], ksg((c.h.x >> (7u * l)) & 127u), db, &w[4u * l]); }
}
inline void dp_iq3s(KU c, uint u, thread half2* w, int) {
  uint ib = u & 7u; uint qh = ((ib < 4u ? c.m.y : c.m.z) >> (8u * (ib & 3u))) & 255u;
  half db = hsat(float(as_type<half2>(c.d).x) * (1.0f + 2.0f * float((c.m.w >> (4u * ib)) & 15u)), 1056.0f);
  UNR for (uint l = 0; l < 4; ++l) {
    uint a = (c.q[l >> 1] >> (16u * (l & 1u))) & 255u, b = (c.q[l >> 1] >> (16u * (l & 1u) + 8u)) & 255u;
    gp8(IQ3_G[a | ((qh << (8u - 2u * l)) & 256u)], IQ3_G[b | ((qh << (7u - 2u * l)) & 256u)], (c.h.x >> (8u * l)) & 255u, db, &w[4u * l]); }
}
"""
HDRKPQ3 = r"""
inline uint hb4(uint h) { return ((h & 0xFu) | ((h & 0xF0u) << 4) | ((h & 0xF00u) << 8) | ((h & 0xF000u) << 12)) << 2; }      // hi bits of codes e, e + 4, e + 8, e + 12 on bit 2 of the four bytes
inline uint sm4(uint v) { return ((v | 0x80808080u) - 0x04040404u) ^ 0x80808080u; }                                       // bytes 0..7 -> signed code - 4
inline void dp_q3k(KU c, uint u, thread half2* w, int) {
  const float d = float(as_type<half2>(c.d).x); const half S0 = hsat(d * q3sc(c.m.x & 255u), 16376.0f), S1 = hsat(d * q3sc(c.m.x >> 8), 16376.0f);
  const uint ha = hb4(c.h.x & 0xFFFFu), hb = hb4(c.h.x >> 16);
  UNR for (uint e = 0; e < 4; ++e) {
    const half4 x = bi4(sm4(((c.q.x >> (2u * e)) & 0x03030303u) | ((ha >> e) & 0x04040404u))) * S0, y = bi4(sm4(((c.q.y >> (2u * e)) & 0x03030303u) | ((hb >> e) & 0x04040404u))) * S1;
    w[e] = x.xz; w[e + 4u] = x.yw; w[8u + e] = y.xz; w[12u + e] = y.yw; }
}
"""
HDRKP2 = r"""
template <typename TP> inline void dp_iq2xxs(KU c, uint u, thread half2* w, TP T) {
  half db = hsat(float(as_type<half2>(c.d).x) * (0.5f + float(c.h.x >> 28)) * 0.25f, 1056.0f);
  UNR for (uint l = 0; l < 4; ++l) { uint g = (c.q.x >> (8u * l)) & 255u;
    const uint2 gg = tab2(T, g); gp8(gg.x, gg.y, ksg((c.h.x >> (7u * l)) & 127u), db, &w[4u * l]); }
}
template <typename TP> inline void dp_iq2xs(KU c, uint u, thread half2* w, TP T) {
  uint sb = c.m.x; float d = float(as_type<half2>(c.d).x);
  UNR for (uint l = 0; l < 4; ++l) { uint v = (c.q[l >> 1] >> (16u * (l & 1u))) & 0xFFFFu, g = v & 511u;
    half db = hsat(d * (0.5f + float(l < 2u ? (sb & 15u) : (sb >> 4))) * 0.25f, 1056.0f);
    const uint2 gg = tab2(T, g); gp8(gg.x, gg.y, ksg(v >> 9), db, &w[4u * l]); }
}
template <typename TP> inline void dp_iq2s(KU c, uint u, thread half2* w, TP T) {
  uint qh = c.m.x, sb = c.m.y; float d = float(as_type<half2>(c.d).x);
  UNR for (uint l = 0; l < 4; ++l) { uint g = ((c.q.x >> (8u * l)) & 255u) | ((qh << (8u - 2u * l)) & 0x300u);
    half db = hsat(d * (0.5f + float(l < 2u ? (sb & 15u) : (sb >> 4))) * 0.25f, 1056.0f);
    const uint2 gg = tab2(T, g); gp8(gg.x, gg.y, (c.h.x >> (8u * l)) & 255u, db, &w[4u * l]); }
}
template <typename TP> inline void dp_iq2s_sd(KU c, uint u, thread half2* w, TP T) {
  uint qh = c.m.x, sb = c.m.y; float d = float(as_type<half2>(c.d).x);
  UNR for (uint l = 0; l < 4; ++l) { uint g = ((c.q.x >> (8u * l)) & 255u) | ((qh << (8u - 2u * l)) & 0x300u);
    half db = hsat(d * (0.5f + float(l < 2u ? (sb & 15u) : (sb >> 4))) * 0.25f, 1056.0f); uint2 gg = s2g(uint(T[g]));
    gp8(gg.x, gg.y, (c.h.x >> (8u * l)) & 255u, db, &w[4u * l]); }
}
inline void dp_q2k(KU c, uint u, thread half2* w, int) {
  half2 dd = as_type<half2>(c.d); uint a = c.m.x & 255u, b = c.m.x >> 8;
  const half S0 = hsat(float(dd.x) * float(a & 15u), 10900.0f), Z0 = hsat(-float(dd.y) * float(a >> 4), 32700.0f), S1 = hsat(float(dd.x) * float(b & 15u), 10900.0f), Z1 = hsat(-float(dd.y) * float(b >> 4), 32700.0f);
  UNR for (uint e = 0; e < 4; ++e) {
    const half4 x = fma(bu4((c.q.x >> (2u * e)) & 0x03030303u), half4(S0), half4(Z0)), y = fma(bu4((c.q.y >> (2u * e)) & 0x03030303u), half4(S1), half4(Z1));
    w[e] = x.xz; w[e + 4u] = x.yw; w[8u + e] = y.xz; w[12u + e] = y.yw; }
}
template <typename TP> inline void iq1_pairs(uint g, float dl, float delta, thread half2* w, TP T) {
  const uint s = T[g], v = (s & 0xFu) | ((s & 0xF0u) << 4) | ((s & 0xF00u) << 8) | ((s & 0xF000u) << 12); const half S = hsat(dl, 10900.0f), Z = hsat(dl * (delta - 1.0f), 32700.0f);
  UNR for (uint i = 0; i < 2; ++i) { const half4 h = fma(bu4((v >> (2u * i)) & 0x03030303u), half4(S), half4(Z)); w[i] = h.xz; w[i + 2u] = h.yw; }
}
template <typename TP> inline void dp_iq1s(KU c, uint u, thread half2* w, TP T) {
  uint qh = c.m.x;
  float dl = float(as_type<half2>(c.d).x) * float(2u * ((qh >> 12) & 7u) + 1u), delta = (qh & 0x8000u) ? -0.125f : 0.125f;
  UNR for (uint l = 0; l < 4; ++l) iq1_pairs(((c.q.x >> (8u * l)) & 255u) | (((qh >> (3u * l)) & 7u) << 8), dl, delta, &w[4u * l], T);
}
template <typename TP> inline void dp_iq1m(KU c, uint u, thread half2* w, TP T) {
  uint scb = c.h.x, lsh = 6u * (u & 1u);
  float dm = float(as_type<half2>(c.d).x);
  float dl0 = dm * float(2u * ((scb >> lsh) & 7u) + 1u), dl1 = dm * float(2u * ((scb >> (lsh + 3u)) & 7u) + 1u);
  uint h0 = c.m.x & 255u, h1 = c.m.x >> 8;
  uint gi[4] = { ((c.q.x) & 255u) | ((h0 << 8) & 0x700u), ((c.q.x >> 8) & 255u) | ((h0 << 4) & 0x700u), ((c.q.x >> 16) & 255u) | ((h1 << 8) & 0x700u), ((c.q.x >> 24) & 255u) | ((h1 << 4) & 0x700u) };
  UNR for (uint l = 0; l < 4; ++l) { uint hh = l < 2u ? h0 : h1; iq1_pairs(gi[l], l < 2u ? dl0 : dl1, (hh & ((l & 1u) ? 0x80u : 0x08u)) ? -0.125f : 0.125f, &w[4u * l], T); }
}
"""


def _tab(name, vals, ctype="uint"):
    return f"constant {ctype} {name}[{len(vals)}] = {{" + ",".join(str(int(v)) + "u" for v in vals) + "};\n"


HDRK5 = r"""
inline KU ld_q41(device const uint4* q4, device const uint* mt, uint n, uint u, uint UPR) {
  KU c; c.q = q4[n * UPR + u]; c.m = uint4(mt[n * UPR + u], 0u, 0u, 0u); c.h = uint2(0u); c.d = 0u; return c; }
inline KU ld_q51(device const uint4* q4, device const uint* mt, device const uint* hi, uint n, uint u, uint UPR) {
  KU c; c.q = q4[n * UPR + u]; c.m = uint4(mt[n * UPR + u], 0u, 0u, 0u); c.h = uint2(hi[n * UPR + u], 0u); c.d = 0u; return c; }
inline KU ld_q50(device const uint4* q4, device const uint* mt, device const uint* hi, uint n, uint u, uint UPR) {
  KU c; c.q = q4[n * UPR + u]; c.m = uint4(uint(((device const ushort*)mt)[n * (2u * ((UPR + 1u) / 2u)) + u]), 0u, 0u, 0u); c.h = uint2(hi[n * UPR + u], 0u); c.d = 0u; return c; }
inline void dec_q41(KU c, uint u, thread float* w) {
  const float2 dm = float2(as_type<half2>(c.m.x));
  UNR for (uint i = 0; i < 4; ++i) { uint wd = c.q[i];
    UNR for (uint b = 0; b < 4; ++b) { uint by = (wd >> (8u * b)) & 255u, e = i * 4u + b;
      w[e] = float(by & 15u) * dm.x + dm.y;
      w[16u + e] = float(by >> 4) * dm.x + dm.y; } }
}
inline void dec_q50(KU c, uint u, thread float* w) {
  const float d = float(as_type<half2>(c.m.x).x);
  UNR for (uint i = 0; i < 4; ++i) { uint wd = c.q[i];
    UNR for (uint b = 0; b < 4; ++b) { uint by = (wd >> (8u * b)) & 255u, e = i * 4u + b;
      w[e] = (float((by & 15u) | (((c.h.x >> e) & 1u) << 4)) - 16.0f) * d;
      w[16u + e] = (float((by >> 4) | (((c.h.x >> (16u + e)) & 1u) << 4)) - 16.0f) * d; } }
}
inline void dec_q51(KU c, uint u, thread float* w) {
  const float2 dm = float2(as_type<half2>(c.m.x));
  UNR for (uint i = 0; i < 4; ++i) { uint wd = c.q[i];
    UNR for (uint b = 0; b < 4; ++b) { uint by = (wd >> (8u * b)) & 255u, e = i * 4u + b;
      w[e] = float((by & 15u) | (((c.h.x >> e) & 1u) << 4)) * dm.x + dm.y;
      w[16u + e] = float((by >> 4) | (((c.h.x >> (16u + e)) & 1u) << 4)) * dm.x + dm.y; } }
}
"""


# The grouped-expert kernel (foreign_kqgmm) reads iq4_nl (flag moe_partialk) through the iq4_xs table pair ("lut", layout B) with the unit's fp16 d.
def pair_of(fmt, grouped: bool = False):
    return "lut" if grouped and fmt == "iq4_nl" else _FMMA_PAIR[fmt]


def hdrkp(fmt):
    """_k_header plus the half2 decoders (dp_*), for the few-row MMA."""
    return _k_header(fmt) + HDRKP + (HDRKP3 if fmt in ("iq3_s", "iq3_xxs") else HDRKPQ3 if fmt == "q3_k" else HDRKP2 if fmt in _K2 else "")


def _k_header(fmt):
    """Metal header of a K format: the shared one, plus for the 2- and 3-bit classes their decoders and the grid tables (constant memory)."""
    if fmt in _K2:
        from kyojin_core.weights import ggml_grids as G, ggml_grids_gen as GG, ggml_seeds as S
        h = HDRK + "inline uint ksg(uint s) { return s | ((popcount(s) & 1u) << 7); }\n"
        h += "" if fmt in ("iq2_xxs", "iq2_xs", "iq2_s") else _tab("IQ2_G", [0, 0])         # decoders of the other types stay compiled, their tables are stubs
        h += "" if fmt in ("iq1_s", "iq1_m") else _tab("IQ1_G", [0], "ushort")
        if fmt in ("iq2_xxs", "iq2_xs", "iq2_s"):
            g = GG.iq2_grid({"iq2_xxs": "xxs", "iq2_xs": "xs", "iq2_s": "s"}[fmt]).astype("<u1").reshape(-1, 4).view("<u4").reshape(-1)
            h += _tab("IQ2_G", g)
        if fmt in ("iq1_s", "iq1_m"):
            h += _tab("IQ1_G", S.KGRID_1BIT_2048, "ushort")
        return h + HDRK2
    if fmt in _L5:
        return HDRK + HDRK5
    if fmt not in _K3:
        return HDRK
    if fmt == "q3_k":
        return HDRK + HDRK3
    from kyojin_core.weights import ggml_grids as G
    g = G.IQ3XXS_GRID if fmt == "iq3_xxs" else G.IQ3S_GRID
    return HDRK + f"constant uint IQ3_G[{len(g)}] = {{" + ",".join(f"0x{v:08x}u" for v in g) + "};\n" + HDRK3I


# THE K table, one entry per format: loader, its buffer arguments ("hi" among them = the format has a high-bits array), float decoder (dec_*), half2 decoder
# (dp_*, None = none) and the pair order of the few-row MMA lane (see _pair_elements; None = the nibble formats, whose pair order is LANE_ORDER).
_KFMT = {
    "q5_k":    ("ld_q5k", "q4, (device const uint4*)mt, hi", "dec_q5k", None, None),
    "q6_k":    ("ld_q6k", "q4, mt, (device const uint2*)hi", "dec_q6k", None, None),
    "iq4_xs":  ("ld_iqxs", "q4, (device const uint2*)mt", "dec_iqxs", None, None),
    "q3_k":    ("ld_q3k", "qs, mt, hi", "dec_q3k", "dp_q3k", "K2"),
    "iq3_xxs": ("ld_iq3x", "qs, mt, hi", "dec_iq3x", "dp_iq3x", "KG"),
    "iq3_s":   ("ld_iq3s", "qs, mt, hi", "dec_iq3s", "dp_iq3s", "KG"),
    "q2_k":    ("ld_q2k", "qs, mt", "dec_q2k", "dp_q2k", "K2"),
    "iq2_xxs": ("ld_iq2xxs", "qs, mt, hi", "dec_iq2xxs", "dp_iq2xxs", "KG"),
    "iq2_xs":  ("ld_iq2xs", "qs, mt", "dec_iq2xs", "dp_iq2xs", "KG"),
    "iq2_s":   ("ld_iq2s", "qs, mt, hi", "dec_iq2s", "dp_iq2s", "KG"),
    "iq1_s":   ("ld_iq1s", "qs, mt", "dec_iq1s", "dp_iq1s", "K1"),
    "iq1_m":   ("ld_iq1m", "qs, mt", "dec_iq1m", "dp_iq1m", "K1"),
    "q4_1":    ("ld_q41", "q4, mt", "dec_q41", None, None),
    "q5_0":    ("ld_q50", "q4, mt, hi", "dec_q50", None, None),
    "q5_1":    ("ld_q51", "q4, mt, hi", "dec_q51", None, None),
}
_KLD = {f: f"{ld}({args}, {{n}}, {{u}}, UPR)" for f, (ld, args, *_) in _KFMT.items()}
_NOHI = tuple(f for f, row in _KFMT.items() if "hi" not in row[1])
_KDEC = {f: row[2] for f, row in _KFMT.items()}
_DECP = {f: row[3] for f, row in _KFMT.items() if row[3]}
_KTAB = {"iq2_xxs": ("IQ2_G", "uint", 512), "iq2_xs": ("IQ2_G", "uint", 1024), "iq2_s": ("IQ2_G", "uint", 2048),
         "iq1_s": ("IQ1_G", "ushort", 2048), "iq1_m": ("IQ1_G", "ushort", 2048)}


def ktab_decl(fmt):
    """Kernel-body line defining TABP, the constant grid table the decoders of fmt read. '' for the other formats."""
    if fmt not in _KTAB:
        return ""
    nm, ct, _ = _KTAB[fmt]
    return f"constant {ct}* TABP = {nm};"


def ktab_arg(fmt):
    return ", TABP" if fmt in _KTAB else ""


QDEC_FAST_FMTS = ("q3_k",)       # K formats with a fused decode + dot text (dot_q3k); the others keep decode-to-float
PATHS = {"qdec_fast": 0}                  # fires check: K-class kernels built / dispatched with the fused decode + dot (flag qdec_fast)


def qdec_fast(fmt) -> bool:
    """Flag qdec_fast (KYOJIN_QDEC_FAST, default 0, read per call): the K-class GEMV / gather / glu kernels of a format in QDEC_FAST_FMTS use the fused decode + dot (no float weights, scale and offset folded)."""
    return fmt in QDEC_FAST_FMTS


def _gemv_k(fmt: str, nbr: int, gather: bool, glu: bool, fast: bool) -> str:
    if gather:
        xrow = "ulong(x_strides[0])" if not glu else "uint(KIN)"          # plain gather: x may be a row-strided view (a column slice of a merged sibling output), no copy
        setup = """const uint slot = threadgroup_position_in_grid.y; const uint ex = eids[slot];
    device const half* XP = (device const half*)(x + ulong(xrows[slot]) * %s);
    device half* YP = y + ulong(slot) * uint(N);
    const uint EXO = ex * uint(N);""" % xrow
    else:
        setup = """device const half* XP = (device const half*)x;
    device half* YP = y;
    const uint EXO = 0u;"""
    xa, xboff = _NIB["q4_k"]["xmap"] if _LAYOUTK[fmt] == "Q" else _XMAP
    ld = _KLD[fmt]
    assert not fast or fmt in QDEC_FAST_FMTS
    if fast:
        dotblk = ("float sx0 = 0.0f, sx1 = 0.0f; UNR for (uint e = 0; e < 16; ++e) { sx0 += xv[e]; sx1 += xv[16u + e]; }\n"
                  "        UNR for (uint j = 0; j < NBR; ++j) acc[j * R + r] += dot_" + fmt.replace("_", "") + "(cu[j], ul, xv, sx0, sx1);")
    else:
        dotblk = None
    rows = _w_rows("acc[j * R + r] += s;") if dotblk is None else f"      UNR for (uint r = 0; r < R; ++r) {{\n{_XV_LOAD}\n        {dotblk}\n      }}"
    decode = "" if fast else f"UNR for (uint j = 0; j < NBR; ++j) {_KDEC[fmt]}(cu[j], ul, &w[j * 32u]{ktab_arg(fmt)});"
    return _gemv_frame(
        f"""    const uint UPR = uint(KIN) / 32u, NC = uint(KIN) / 512u;
    {setup}
    device const uint4* q4 = (device const uint4*)qs;
    {_XS}
    {ktab_decl(fmt)}
    {"" if fast else "float w[NBR * 32];"}
    float acc[NBR * R];
""",
        f"""    KU cu[NBR], nu[NBR];
    UNR for (uint j = 0; j < NBR; ++j) {{ const uint n = rbase + j + EXO, u = ul; cu[j] = {ld.format(n='n', u='u')}; }}""",
        f"UNR for (uint j = 0; j < NBR; ++j) {{ const uint n = rbase + j + EXO, u = (c + 1u) * 16u + ul; nu[j] = {ld.format(n='n', u='u')}; }}",
        f"""      const uint xa = {xa}, xb = xa + {xboff}u;
      {decode}
{_PA}
{rows}""",
        "UNR for (uint j = 0; j < NBR; ++j) cu[j] = nu[j];", SAT16.format(v='v'))


# Dense (non-gather) glu staging: the input of the down projection is silu(a) * b. a = x rows of stride AST, b = x2 rows of stride BST starting BOFF halves in
# (gate | up of one grouped product: x = x2 = the [R, 2 KIN] output, AST = BST = 2 KIN, BOFF = KIN; two separate products: AST = BST = KIN, BOFF = 0).
GLU_STAGE = ("uint4 v = glu8(*(device const uint4*)((device const half*)x + r * uint(AST) + c * 512u + j * 8u), "
             "*(device const uint4*)((device const half*)x2 + uint(BOFF) + r * uint(BST) + c * 512u + j * 8u));")

GLU_HELPER = r"""
inline uint4 glu8(uint4 a, uint4 b) {
  half h[8]; const thread half* pa = (const thread half*)&a; const thread half* pb = (const thread half*)&b;
  for (uint i = 0; i < 8; ++i) { const float av = float(pa[i]); h[i] = half(GLU); }
  return *(thread uint4*)h;
}
"""


def glu_helper(act=None) -> str:
    """The glu8 header function (staged input of a gated down projection): kernels.glu_text, rounded to half per element."""
    return GLU_HELPER.replace("GLU", glu_text("av", "float(pb[i])", act)[1])


def _deq_k(fmt: str) -> str:

    Q = _LAYOUTK[fmt] == "Q"
    ld = _KLD[fmt]
    return f"""
    const uint tid = thread_position_in_grid.x;
    const uint UPR = uint(KIN) / 32u;
    if (tid >= uint(N) * UPR) return;
    const uint n = tid / UPR, u = tid % UPR;
    device const uint4* q4 = (device const uint4*)qs;
    KU c = {ld.format(n='n', u='u')};
    float v[32];
    {ktab_decl(fmt)}
    {_KDEC[fmt]}(c, u, v{ktab_arg(fmt)});
    const uint base = n * uint(KIN) + {'kuq(u)' if Q else '32u * u'};
    UNR for (uint e = 0; e < 16; ++e) {{ w[base + e] = half({SAT16.format(v='v[e]')}); w[base + {'32u' if Q else '16u'} + e] = half({SAT16.format(v='v[16u + e]')}); }}
"""


_KMMA_DEC = {
    "q5_k": ("""const uint4 m_ = ((device const uint4*)mt)[rn * (UPR / 8u) + (u >> 3)];
        const uint hb_ = hi[rn * UPR + u];
        float Ad, Am, Bd, Bm; q4k_scales(m_, u & 7u, Ad, Am, Bd, Bm);
        UNR for (uint b = 0; b < 4; ++b) { const uint by = (wd >> (8u * b)) & 255u, e = c * 4u + b;
          wv[b] = float((by & 15u) | (((hb_ >> e) & 1u) << 4)) * Ad - Am;
          wv[4u + b] = float((by >> 4) | (((hb_ >> (16u + e)) & 1u) << 4)) * Bd - Bm; }"""),
    "q6_k": ("""device const uint* mp_ = mt + (rn * (UPR / 8u) + (u >> 3)) * 5u;
        const uint4 m_ = uint4(mp_[0], mp_[1], mp_[2], mp_[3]);
        const float d_ = float(as_type<half2>(mp_[4]).x); const uint ib_ = (u & 7u) * 2u;
        const float s0 = d_ * q6sc(m_, ib_), s1 = d_ * q6sc(m_, ib_ + 1u);
        const uint2 h_ = ((device const uint2*)hi)[rn * UPR + u];
        UNR for (uint b = 0; b < 4; ++b) { const uint by = (wd >> (8u * b)) & 255u, e = c * 4u + b;
          wv[b] = s0 * (float((by & 15u) | (((h_.x >> (2u * e)) & 3u) << 4)) - 32.0f);
          wv[4u + b] = s1 * (float((by >> 4) | (((h_.y >> (2u * e)) & 3u) << 4)) - 32.0f); }"""),
    "iq4_xs": ("""const uint2 m_ = ((device const uint2*)mt)[rn * (UPR / 8u) + (u >> 3)];
        const uint ib_ = u & 7u; const uint sl_ = m_.y, sh_ = m_.x >> 16;
        const uint ls_ = ((sl_ >> (8u * (ib_ >> 1) + 4u * (ib_ & 1u))) & 15u) | (((sh_ >> (2u * ib_)) & 3u) << 4);
        const float dl_ = float(as_type<half2>(m_.x).x) * float(int(ls_) - 32);
        UNR for (uint b = 0; b < 4; ++b) { const uint by = (wd >> (8u * b)) & 255u;
          wv[b] = KVC[by & 15u] * dl_; wv[4u + b] = KVC[by >> 4] * dl_; }"""),
}


def _mma_k(fmt: str, ntn: int) -> str:

    return _mma_frame("", "", "half", "Bx", "b0[t]", "b1[t]", f"""        const uint wd = qs[(rn * UPR + u) * 4u + c];
        float wv[8];
        {_KMMA_DEC[fmt]}
        UNR for (uint t = 0; t < 4; ++t) {{
          simdgroup_matrix<half, 8, 8> A;
          A.thread_elements()[0] = half({SAT16.format(v='wv[2u * t]')}); A.thread_elements()[1] = half({SAT16.format(v='wv[2u * t + 1u]')});
          UNR for (uint rb = 0; rb < RB; ++rb) simdgroup_multiply_accumulate(acc[j][rb], A, Bx[t][rb], acc[j][rb]);
        }}""", SAT16.format(v='acc[j][rb].thread_elements()[el]'))


# ----------------------------------------------------------------------------------------------------------------------------------- one entry per role, the format is data
@dataclass(frozen=True)
class FmtClass:
    """What one weight layout gives the shared bodies: a format = its decode snippets (_NIB / _B8 / _KFMT) + the entry of its class here."""
    fam: str                      # kernel name family
    hdr: object                   # (fmt, kind, lut) -> Metal header
    mats: object                  # fmt -> matrix buffer names
    gemv: object                  # (fmt, nbr, gather, glu, fast) -> source
    mma: object                   # (fmt, ntn, rowgs, half_a) -> source
    deq: object                   # (fmt, rowgs) -> source
    deq_grid: object              # (n, k) -> (threads, threadgroup) of the dequant kernel
    units: tuple | None           # (chunk, unit) names of the partial-chunk rewrite; None: the text always serves any k
    rowgs: bool = False           # has a per-row scale variant
    gather_glu: bool = True       # the gather takes x2 and folds the gate in
    lut: bool = False             # flag cfmtspeed picks a table decode
    fast: bool = False            # flag qdec_fast applies


NIB = FmtClass("gemv", lambda fmt, kind, lut: (HDR_LUT if lut else HDR) if kind == "gemv" else (MMA_HDR_LUT if lut else MMA_HDR), lambda fmt: ["qs", "mt", "gs"],
               lambda fmt, nbr, gather, glu, fast: _gemv_nib(fmt, nbr, gather), lambda fmt, ntn, rowgs, half_a: _mma_nib(fmt, ntn, rowgs), lambda fmt, rowgs: _deq_nib(fmt, rowgs),
               lambda n, k: (n * (k // 32) * 4, 128), ("qc", "qn"), rowgs=True, lut=True)
BYTE = FmtClass("gemv8", lambda fmt, kind, lut: _B8[fmt]["hdr"], lambda fmt: ["qs"] + (["mt"] if fmt in META8 else []) + ["gs"],
                lambda fmt, nbr, gather, glu, fast: _gemv_byte(fmt, nbr, gather), lambda fmt, ntn, rowgs, half_a: _mma_byte(fmt, ntn, half_a), lambda fmt, rowgs: _deq_byte(fmt),
                lambda n, k: (n * k // 4, 256), None, gather_glu=False)
KQ = FmtClass("gemvk", lambda fmt, kind, lut: _k_header(fmt), lambda fmt: ["qs", "mt"] + ([] if fmt in _NOHI else ["hi"]),
              lambda fmt, nbr, gather, glu, fast: _gemv_k(fmt, nbr, gather, glu, fast), lambda fmt, ntn, rowgs, half_a: _mma_k(fmt, ntn), lambda fmt, rowgs: _deq_k(fmt),
              lambda n, k: (-(-n * (k // 32) // 128) * 128, 128), ("cu", "nu"), fast=True)


def fclass(fmt: str) -> FmtClass:
    return KQ if fmt in FORMATSK else BYTE if fmt in FORMATS8 else NIB


def header(fmt: str, kind: str = "gemv", lut: bool = False) -> str:
    """Metal header of the kernels of fmt. kind "gemv" / "mma" and lut (flag cfmtspeed: the E2M1 decode is a table read) only matter for the 4-bit formats."""
    return fclass(fmt).hdr(fmt, kind, lut)


def inputs(fmt: str, gather: bool = False, glu: bool = False) -> list:
    """Buffer names of gemv_source: x [x2] [xrows eids] then the matrix arrays of fmt (which are also those of mma_source after xp and of dequant_source)."""
    c = fclass(fmt)
    x2 = ["x2"] if glu and (c.gather_glu or not gather) else []
    return ["x"] + x2 + (["xrows", "eids"] if gather else []) + c.mats(fmt)


def gemv_source(fmt: str, nbr: int = 2, gather: bool = False, glu: bool = False, partial: bool = False, rowgs: bool = False, xin: str = "h", yout: str = "h") -> str:
    """THE one-row-unit GEMV of every stored format. Template ints: R (rows, 1 when gather), KIN, N, NBR (= nbr). Inputs: see inputs(); output y half [R, N] (8-bit and K
    formats saturate to +-65504). The 4-bit formats need KIN % 512 == 0, all need N % (8 NBR) == 0.
    gather (routed experts, one slot per grid.y: expert eids[slot], x row xrows[slot]; y [S, N]): the arrays hold E stacked matrices as E * N rows.
    glu (down projection of a gated MLP): the staged input is silu(x) * x2, rounded to half per element (GLU_HELPER). The 8-bit gather ignores it.
    partial (flags moe_partialk / gemvk_partial; 4-bit and K formats, any KIN % 32 == 0): NC = ceil(KIN / 512), zeros staged past KIN, the unit index of every load clamped
    to the row, so an idle lane multiplies real weights by 0. The 8-bit text always does this.
    rowgs (flag cfmtspeed, 4-bit same-input groups): gs is float [N], one scale per output row, read as gs[row] where the plain kernel reads gs[0].
    xin / yout (flag foreign_castfree, dense non-partial only): see _castfree.
    The flag qdec_fast picks the fused decode + dot text of the K formats in QDEC_FAST_FMTS, resolved per call (the cached text is keyed by it)."""
    c = fclass(fmt)
    return _gemv_text(fmt, nbr, gather, glu, partial and c.units is not None, rowgs and c.rowgs, xin, yout, qdec_fast(fmt))


@functools.lru_cache(maxsize=None)     # the launch wrappers rebuild the source on every call: 18 us of Python per linear without the cache
def _gemv_text(fmt, nbr, gather, glu, partial, rowgs, xin, yout, fast) -> str:
    assert not (rowgs and gather)
    c = fclass(fmt)
    src = c.gemv(fmt, nbr, gather, glu, fast)
    if partial:
        src = _partial_rows(src, *c.units)
    if glu and (c.gather_glu or not gather):
        src = _glu_staged(src, gather)
    if rowgs:
        src = _row_gs(src, "half(v * GS)", "half(v * gs[rbase + j])")
    if xin != "h" or yout != "h":
        assert xin in GEMV8_XIN and yout in GEMV8_YOUT and not (gather or glu or partial), (xin, yout, gather, glu, partial)
        src = _castfree(src, xin, yout)
    return src


def _castfree(src: str, xin: str, yout: str) -> str:
    """Cast-free variant of a dense GEMV (flag foreign_castfree): xin "f" / "b" stages a float32 / bfloat16 x as half while it is copied to threadgroup memory (round to
    nearest even = astype(float16)), yout "f" writes the fp16-rounded result widened to float32 (= half output then astype(float32)). Same products, order and roundings:
    bit-identical to the stock cast + GEMV + cast chain, in one launch."""
    xp = "device const half* XP = (device const half*)x;"
    if xin != "h":
        ct, stage = {"f": ("float", "device const float4* xf_ = (device const float4*)(XP + r * uint(KIN) + c * 512u + j * 8u); uint4 v = g8_pack_f(xf_[0], xf_[1]);"),
                     "b": ("ushort", "uint4 v = g8_pack_b(*(device const uint4*)(XP + r * uint(KIN) + c * 512u + j * 8u));")}[xin]
        for old, new in ((xp, f"device const {ct}* XP = (device const {ct}*)x;"), (_STAGE, stage)):
            assert src.count(old) == 1, old
            src = src.replace(old, new)
    if yout == "f":
        assert src.count("device half* YP = y;") == 1
        src = src.replace("device half* YP = y;", "device float* YP = y;")        # bit-cast: the fp16 rounding cannot be folded away by fast math
        src, n = re.subn(r"(YP\[r \* uint\(N\) \+ rbase \+ j\] = )(half\(.*\));", r"\1float(as_type<half>(as_type<ushort>(\2)));", src)
        assert n == 1
    return src


@functools.lru_cache(maxsize=None)
def mma_source(fmt: str, ntn: int = 1, rowgs: bool = False, half_a: bool = False) -> str:
    """THE simdgroup-matrix kernel of every format, weights read as stored. Template ints: R (1..16; 8-bit and K 1..32), KIN, N, NTN (= ntn). Inputs xp (half [R, KIN],
    x gathered by the host permutation foreign_pack.xperm_index) then the matrix arrays; output y half [R, N] (8-bit and K saturated).
    Grid: ceil(N / (8 NTN * 4)) threadgroups of 128 threads.
    4-bit: rowgs as in gemv_source (gs[nn]). 8-bit: A = 8 weight rows x 8 k; lane (fm, c) holds the 8 bytes c*8..c*8+7 of row fm (tile t, element e is byte 2t+e);
    half_a: A and B are half (exact for E4M3 and int8), the float accumulator is scaled once per unit for q8_0. K: lane (fm, c) decodes only its nibble word c of the
    unit (8 weights of row fm) so no decode is shared across lanes; A and B are half (the rounding of the fp16 copy), float accumulator."""
    return fclass(fmt).mma(fmt, ntn, rowgs, half_a)


@functools.lru_cache(maxsize=None)
def dequant_source(fmt: str, rowgs: bool = False) -> str:
    """Stored matrix -> w half [N, KIN] in natural order. Template ints: KIN, N. Inputs: the matrix arrays. Grid: N * KIN / 32 * 4 threads (4-bit: lane word c fastest),
    N * KIN / 4 (8-bit, one thread per 4 weights), N * KIN / 32 (K, one thread per unit). rowgs: 4-bit only."""
    return fclass(fmt).deq(fmt, rowgs)


# ----------------------------------------------------------------------------------------------------------------------------------- few-row MMA (flag foreign_fmma)
# The design of q4mma.q4mma3 on the foreign layouts: half A (decoded in packed half2), half B from a shared transposed x (xt half [K, XW], XW 8 or 16 batch rows),
# float accumulators, a simdgroup owns NT tiles of 8 output rows, WS simdgroups split K in blocks of 128 weights and meet in threadgroup memory.
# A lane (fm, c) loads the 16 bytes of unit 4 kb + c of its rows (one uint4) and walks its 4 words; the weight pair (e = 0, 1) of tile t is nibbles t and t + 4 of
# the word (bits 4t and 4t + 16), so one mask feeds a half2 decode with no repack. k-slot s = 2c + e of the 8x8 tile is any fixed weight as long as x_perm follows
# (fmma_xperm_index). Not iq4_nl: its 16 values need a table (constant, threadgroup or simd_shuffle lookup: 444 / 444 / 204 GB/s at R8, the MMA of `mma_source` 530).
_FMMA_PAIR = {**{f: e["pair"] for f, e in _NIB.items() if "pair" in e}, "q5_k": "nib", "q6_k": "nib", "iq4_xs": "lut", "q4_1": "nib", "q5_0": "nib", "q5_1": "nib"}
# K formats: q5_k = the q4_k nibbles + one high bit per weight (hi, one word per unit); q6_k = nibbles + two high bits (hi, two words per unit); iq4_xs pairs the two
# nibbles of one byte (weights e and e + 16 share the unit scale) and decodes the pair with a 256-entry half2 table in threadgroup memory.
_FMMA_LAYOUT = {**_LAYOUT, "q5_k": "Q", "q6_k": "H", "iq4_xs": "B", "q4_1": "H", "q5_0": "H", "q5_1": "H"}
_FMMA_HI = {"q5_k": "uint", "q6_k": "uint2", "q5_0": "uint", "q5_1": "uint"}                                     # K formats with a hi array: its element type
_FMMA_KDEC = tuple(f for f in FORMATSK if f not in _FMMA_PAIR)   # the 3- and 2-bit classes: the lane decodes its whole unit with the GEMV decoder (dec_*), any weight pairing works
_FMMA_K = tuple(FORMATSK)                              # no global scale input
_FMMA_PAIR.update({f: "kdec" for f in _FMMA_KDEC})
_FMMA_LAYOUT["iq4_nl"] = "B"                  # same weight order as iq4_xs (H storage: byte = weight b | weight 16 + b); read only through xperm
# half2 decoders (dp_*) fill 16 pairs per unit; pair m = 4 q + t holds the weights below (the lane lays the unit out by what is cheap to unpack, xperm follows)
_FMMA_LAYOUT.update({f: _KFMT[f][4] for f in _FMMA_KDEC})


def _pair_elements(L, m):
    """(first, second) weight of pair m of a unit for the half2 decoders: KG 8-weight groups (g0 bytes 0,2 / 1,3, g1 bytes 0,2 / 1,3), K2 (e, e + 8) of each 16 codes, K1 (i, i + 4) of each 8 digits."""
    import numpy as np
    m = np.asarray(m)
    if L == "KG":
        l, p = m // 4, m % 4
        a = np.array([0, 1, 4, 5])[p]
        return 8 * l + a, 8 * l + a + 2
    if L == "K2":
        return 16 * (m // 8) + m % 8, 16 * (m // 8) + m % 8 + 8
    return 8 * (m // 4) + m % 4, 8 * (m // 4) + m % 4 + 4


def fmma_header(fmt: str) -> str:
    return hdrkp(fmt) if fmt in _FMMA_KDEC else MMA_HDR + (HDRB4 if fmt in _FMMA_HI else "")


def fmma_inputs(fmt: str):
    return ["xt", "qs", "mt"] + (["hi"] if fmt in _FMMA_HI or (fmt in _FMMA_KDEC and fmt not in _NOHI) else []) + ([] if fmt in _FMMA_K else ["gs"])


def unit_weight(fmt: str, u, q, t, e):
    """Natural position in the row of element e of pair t of word q of unit u, in the order the few-row MMA / wide decoders of fmt produce them (numpy arrays)."""
    import numpy as np
    L = _FMMA_LAYOUT[fmt]
    if L in ("KG", "K2", "K1"):                     # kdec: pair (q, t) of the unit is pair 4 q + t of the lane's decoder
        first, second = _pair_elements(L, 4 * q + t)
        return (32 * u + np.where(e == 0, first, second)).astype(np.int32)
    nj = t + 4 * e
    if L == "B":
        off = 4 * q + t + 16 * e
    else:
        off = 8 * q + nj if L == "N" else 4 * q + (nj >> 1) + (16 if L == "H" else 32) * (nj & 1)
    return (unit_base(L, u) + off).astype(np.int32)


def fmma_xperm_index(fmt: str, k: int):
    """int32 [k]: position p = (kb * 16 + q * 4 + t) * 8 + s of the transposed x holds natural input idx[p] (k % 128 == 0): weight pair t of word q, k-slot s = 2c + e of unit 4 kb + c."""
    import numpy as np
    assert k % 128 == 0
    p = np.arange(k)
    s, t, q, kb = p % 8, (p // 8) % 4, (p // 32) % 4, p // 128
    return unit_weight(fmt, 4 * kb + (s >> 1), q, t, s & 1)


_FMMA_PREP = r"""
    const uint p = thread_position_in_grid.x;
    if (p >= uint(KIN)) return;
    const uint src = idx[p];
    device half4* o = (device half4*)(xt + ulong(p) * XW);
    for (uint r4 = 0; r4 < XW / 4; ++r4) {
        half v[4];
        for (uint i = 0; i < 4; ++i) { const uint r = 4 * r4 + i; v[i] = r < uint(R) ? x[ulong(r) * KIN + src] : half(0.0f); }
        o[r4] = half4(v[0], v[1], v[2], v[3]);
    }
"""


def fmma_prep_source() -> str:
    """Body. Template ints: R, KIN, XW. Inputs x half [R, KIN], idx int32 [KIN] (fmma_xperm_index); output xt half [KIN, XW], zero padded rows. Grid KIN threads."""
    return _FMMA_PREP


_DM5 = "const half2 dm_ = as_type<half2>(((device const uint*)MTP)[ulong(rn) * UPR + uu]); S[j][0] = half2(dm_.x); Z[j][0] = half2(dm_.y);"
_KSCALES = {     # K formats of the nibble decode whose scales are not the Q4_K block: the S fill of tile j, unit uu of row rn
    # one scale per unit: d * (6-bit ls - 32); meta = 2 words per 8 units (d | scales_h << 16, scales_l)
    "iq4_xs": ("const uint2 m_ = ((device const uint2*)MTP)[ulong(rn) * (UPR / 8u) + (uu >> 3)]; const uint ib_ = uu & 7u;"
               " const uint ls_ = ((m_.y >> (8u * (ib_ >> 1) + 4u * (ib_ & 1u))) & 15u) | ((((m_.x >> 16) >> (2u * ib_)) & 3u) << 4);"
               " S[j][0] = half2(half(float(as_type<half2>(m_.x).x) * float(int(ls_) - 32)));"),
    # legacy 32-blocks: one d (| m << 16) per unit
    "q4_1": _DM5, "q5_1": _DM5,
    "q5_0": "const half d_ = as_type<half>(((device const ushort*)MTP)[ulong(rn) * (2u * ((UPR + 1u) / 2u)) + uu]); S[j][0] = half2(d_); Z[j][0] = half2(-16.0h * d_);",
    # meta = 5 words per 8 units: 16 int8 scales, d (half); units 2 ib and 2 ib + 1 of the low / high nibble weights
    "q6_k": ("device const uint* mp_ = MTP + (ulong(rn) * (UPR / 8u) + (uu >> 3)) * 5u; const float d_ = float(as_type<half2>(mp_[4]).x);"
             " const uint ib_ = (uu & 7u) * 2u; S[j][0] = half2(half(d_ * float(((device const char*)mp_)[ib_]))); S[j][1] = half2(half(d_ * float(((device const char*)mp_)[ib_ + 1u])));"),
}


def _fmma_scales(fmt: str) -> str:
    """Fills S[j][i] (half2 scale) and Z[j][i] (half2 bias) of tile j for unit uu of row rn."""
    if fmt in _KSCALES:
        return _KSCALES[fmt]
    src = "q4_k" if fmt == "q5_k" else fmt
    ml = _mload(src, "rn", "uu")
    if "scales" in _NIB[src]:
        return _NIB[src]["scales"].format(ml=ml)
    return (f"const uint4 m_ = {ml}; float Ad_, Am_, Bd_, Bm_; q4k_scales(m_, uu & 7u, Ad_, Am_, Bd_, Bm_);"
            " S[j][0] = half2(half(Ad_)); Z[j][0] = half2(half(-Am_)); S[j][1] = half2(half(Bd_)); Z[j][1] = half2(half(-Bm_));")


def _fmma_blk_dec(fmt: str, grouped: bool = False, by_pair: bool = False):
    """(kd, blk, dec): the statements of fmma_source that load the unit words / scales of NT row tiles (blk) and decode pair (q, t) into half2 w2 (dec).
    by_pair: the 6-bit code as two weights per chain, for the few-row MMA (5120x17408 R8, us: 100 against 103 by four; the wide product is the other way, 263 -> 251 at R64)."""
    pair = pair_of(fmt, grouped)
    kd = pair == "kdec"
    decp = _DECP[fmt] if kd else None
    sel = "(t & 1u)" if fmt in ("q5_k", "q6_k") else _NIB.get(fmt, {}).get("sel", "0u")
    if decp:
        dec = "const half2 w2 = wp[j][q * 4u + t];"
    elif fmt in _FMMA_HI:     # high bits of the pair (weights t, t + 4 of word q: hi bit of byte (t >> 1) and (t >> 1) + 2 of nibble t & 1) land on bits 4.. of each half
        # four weights per chain: t and t + 2 share the word, bytes 0, 2 = pair t < 2, bytes 1, 3 = pair t >= 2
        lo = "((wv[j][q] >> (4u * (t & 1u))) & 0x0F0F0F0Fu) | hb_"
        if _FMMA_HI[fmt] == "uint":
            dec = (f"const uint hb_ = ((((hv[j] >> (4u * q + 16u * (t & 1u))) & 15u) * 0x00204081u) & 0x01010101u) << 4; const half4 h4_ = bu4({lo});"
                   f" const half2 w2 = fma(S[j][{sel}], (t & 2u) ? h4_.yw : h4_.xz, Z[j][{sel}]);")
        elif by_pair:
            dec = ("const uint xs_ = wv[j][q] >> (4u * t), hs_ = ((t & 1u) ? hv[j].y : hv[j].x) >> (8u * q + 2u * (t >> 1)), hb_ = ((hs_ & 3u) << 4) | ((hs_ & 0x30u) << 16);"
                   f" const half2 w2 = (as_type<half2>((xs_ & 0x000F000Fu) | hb_ | 0x64006400u) - half2(1056.0h)) * S[j][{sel}];")
        else:
            dec = (f"const uint hs_ = (((t & 1u) ? hv[j].y : hv[j].x) >> (8u * q)) & 255u, hn_ = (hs_ | (hs_ << 12)) & 0x000F000Fu, hb_ = ((hn_ | (hn_ << 6)) & 0x03030303u) << 4;"
                   f" const half4 h4_ = bi4((({lo} | 0x80808080u) - 0x20202020u) ^ 0x80808080u); const half2 w2 = ((t & 2u) ? h4_.yw : h4_.xz) * S[j][{sel}];")
    elif pair == "lut":
        dec = "const half2 w2 = lut[(wv[j][q] >> (8u * t)) & 255u] * S[j][0];"
    elif pair == "nib":
        dec = (f"const uint xs_ = wv[j][q] >> (4u * t); const half2 hh_ = as_type<half2>((xs_ & 0x000F000Fu) | 0x64006400u) - half2(1024.0h);"
               f" const half2 w2 = fma(S[j][{sel}], hh_, Z[j][{sel}]);")
    else:                    # fp4: E2M1 code (sign s, magnitude bits v) -> half bits (s << 15) | (v << 9) = value / 2^14, exact; the 2^14 comes back in one multiply
        dec = (f"const uint xs_ = wv[j][q] << (12u - 4u * t); const half2 w2 = as_type<half2>((xs_ & 0x80008000u) | ((xs_ & 0x70007000u) >> 3u))"
               f" * 16384.0h * S[j][{sel}];")
    hload = f"hv[j] = ((device const {_FMMA_HI[fmt]}*)hi)[ulong(rn) * UPR + uu];" if fmt in _FMMA_HI else ""
    hdecl = f"{_FMMA_HI[fmt]} hv[NT];" if fmt in _FMMA_HI else ""
    if decp:
        blk = (f"half2 wp[NT][16];\n      const uint uu = kb * 4u + c;\n      UNR for (uint j = 0; j < uint(NT); ++j) {{ const uint rn = rowt[j];"
               f" KU cu_ = {_KLD[fmt].format(n='rn', u='uu')}; {decp}(cu_, uu, wp[j]{ktab_arg(fmt) or ', 0'}); }}")
    else:
        blk = f"""uint4 wv[NT]; half2 S[NT][2], Z[NT][2]; {hdecl}
      const uint uu = kb * 4u + c;
      UNR for (uint j = 0; j < uint(NT); ++j) {{
        const uint rn = rowt[j];
        wv[j] = q4[ulong(rn) * UPR + uu];
        {hload}
        S[j][1] = half2(0.0h); Z[j][0] = Z[j][1] = half2(0.0h);
        {_fmma_scales(fmt)}
      }}"""
    return kd, blk, dec


LUT_INIT = ("threadgroup half2 lut[256];\n    for (uint i = tid; i < 256u; i += 32u * uint(WS)) lut[i] = half2(half(KVC[i & 15u]), half(KVC[i >> 4]));\n"
            "    threadgroup_barrier(mem_flags::mem_threadgroup);")     # the iq4 codebook pair table of the "lut" formats


def fmma_source(fmt: str, rowgs: bool = False) -> str:
    """Body. Template ints: R (1..16), KIN (% 128), N, NT, WS, XW (8 if R <= 8 else 16). Inputs xt (fmma_prep_source), qs, mt, gs; output y half [R, N]. Grid ceil(N / (8 NT)) * 32 WS threads, groups of 32 WS."""
    pair = _FMMA_PAIR[fmt]
    kd, blk, dec = _fmma_blk_dec(fmt, by_pair=True)
    lutinit = LUT_INIT if pair == "lut" else ""
    gsx = "1.0f" if fmt in _FMMA_K else "gs[0]"
    src = f"""
    const uint tid = thread_position_in_threadgroup.x;
    const uint lane = thread_index_in_simdgroup;
    {ktab_decl(fmt) if kd else ''}
    const uint warp = simdgroup_index_in_threadgroup;
    {lutinit}
    const uint fm = ((lane >> 4) & 1u) * 4u + ((lane >> 1) & 3u);
    const uint c = ((lane >> 3) & 1u) * 2u + (lane & 1u);
    const uint fn = c * 2u;
    const uint n0 = threadgroup_position_in_grid.x * (8u * uint(NT));
    constexpr uint RB = uint(XW) / 8u;
    const uint UPR = uint(KIN) / 32u, KB = uint(KIN) / 128u;
    auto MTP = mt;
    const float GS = {gsx};
    device const uint4* q4 = (device const uint4*)qs;
    simdgroup_matrix<float, 8, 8> acc[NT][RB];
    uint rowt[NT];
    UNR for (uint j = 0; j < uint(NT); ++j) {{
      UNR for (uint rb = 0; rb < RB; ++rb) acc[j][rb] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
      rowt[j] = min(n0 + 8u * j + fm, uint(N) - 1u);
    }}
    for (uint kb = warp; kb < KB; kb += uint(WS)) {{
      {blk}
      const device half* xb = xt + ulong(kb * 128u + fm) * uint(XW) + fn;
      UNR for (uint q = 0; q < 4; ++q) {{
        UNR for (uint t = 0; t < 4; ++t) {{
          simdgroup_matrix<half, 8, 8> B[RB];
          UNR for (uint rb = 0; rb < RB; ++rb) {{
            const half2 bv = *((const device half2*)(xb + ulong(q * 4u + t) * 8u * uint(XW) + 8u * rb));
            B[rb].thread_elements()[0] = bv.x; B[rb].thread_elements()[1] = bv.y;
          }}
          UNR for (uint j = 0; j < uint(NT); ++j) {{
            {dec}
            simdgroup_matrix<half, 8, 8> A;
            A.thread_elements()[0] = w2.x; A.thread_elements()[1] = w2.y;
            UNR for (uint rb = 0; rb < RB; ++rb) simdgroup_multiply_accumulate(acc[j][rb], A, B[rb], acc[j][rb]);
          }}
        }}
      }}
    }}
    threadgroup float red[WS][8 * NT][XW];
    UNR for (uint j = 0; j < uint(NT); ++j) UNR for (uint rb = 0; rb < RB; ++rb) {{
      red[warp][8u * j + fm][8u * rb + fn] = acc[j][rb].thread_elements()[0];
      red[warp][8u * j + fm][8u * rb + fn + 1u] = acc[j][rb].thread_elements()[1];
    }}
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint idx = tid; idx < 8u * uint(NT) * uint(XW); idx += 32u * uint(WS)) {{
      const uint nl = idx / uint(XW), r = idx % uint(XW);
      if (r < uint(R) && n0 + nl < uint(N)) {{
        float v = 0.0f;
        UNR for (uint s = 0; s < uint(WS); ++s) v += red[s][nl][r];
        y[ulong(r) * uint(N) + n0 + nl] = half(clamp(v * GS, -65504.0f, 65504.0f));
      }}
    }}
"""
    return _row_gs(src, "half(clamp(v * GS, -65504.0f, 65504.0f))", "half(clamp(v * gs[n0 + nl], -65504.0f, 65504.0f))") if rowgs else src


# ----------------------------------------------------------------------------------------------------------------------------------- gate | up in one launch
def pair_gather(src: str, rest: list[str]):
    """A gather kernel (routed experts, any format family) as a PAIR: grid y covers 2 S rows, rows [0, S) read the A matrices, rows [S, 2 S) the B matrices (same
    format, shape and dtypes), and the output y is half [2 S, N] (A rows first). Template int SP = S. Returns (source, input names after x / xrows / eids): every
    per-matrix input `n` of `rest` becomes nA, nB and is selected per threadgroup, so the stored arrays are bound as they are (no joint copy)."""
    a = "const uint slot = threadgroup_position_in_grid.y;"
    b = "y + ulong(slot) * uint(N)"
    assert src.count(a) == 1 and src.count(b) == 1, "pair_gather: unexpected gather setup"
    sel = "".join(f" auto {n} = sec_ ? {n}B : {n}A;" for n in rest)
    src = src.replace(a, "const uint s2_ = threadgroup_position_in_grid.y; const bool sec_ = s2_ >= uint(SP); const uint slot = sec_ ? s2_ - uint(SP) : s2_;" + sel)
    return src.replace(b, "y + ulong(s2_) * uint(N)"), [n + "A" for n in rest] + [n + "B" for n in rest]


# ----------------------------------------------------------------------------------------------------------------------------------- NVFP4 routed-expert gather, register-fed (flag g2a)
def gemv_g2_source(partial: bool = False) -> str:
    """NVFP4 one-row routed-expert gather GEMV (slot = grid.y: expert id, x row), same inputs / output / launch names as gemv_source(nvfp4, gather=True) so pair_gather
    applies. Template ints: KIN (% 1024), N, NBR (output rows per simdgroup), SGN (simdgroups per threadgroup = the threadgroup is 32 * SGN threads, rows per
    threadgroup SGN * NBR, grid.x = N / (SGN * NBR) * 32 * SGN). A simdgroup owns NBR whole rows; lane l reads units l, l + 32, ... of each (16 B per unit, a row's units
    of one load are 512 contiguous bytes), ALL the weight loads of the simdgroup are issued before the x staging barrier (bytes in flight = 4 KB * NBR per simdgroup instead of
    one chunk ahead), no further barrier. The E2M1 pair decode is 5 integer ops per half2 (the 2^-14 rides in the scale), the e4m3 scales go to half by one shift each
    (value * 2^-8, subnormals included; the NaN code 0x7F is not special-cased: encoders never write it), the block scale multiplies the 16-weight dot product (not each weight).
    The sum order differs from gemv_source (float rounding only). partial (flag KYOJIN_MOE_PARTIALK_FP4, k % 32 == 0, k % 1024 != 0): NU = ceil(UPR / 32) and the units
    past the row (lane + 32 i >= UPR) load nothing and add nothing; the default text is untouched."""
    src = _TG4 + r"""
    const uint slot = threadgroup_position_in_grid.y;
    const uint ex = eids[slot];
    device const half* XP = (device const half*)(x + ulong(xrows[slot]) * uint(KIN));
    device half* YP = y + ulong(slot) * uint(N);
    device const uint4* q4 = (device const uint4*)(qs + ulong(ex) * (ulong(N) * uint(KIN) / 8u));
    device const ushort* MTP = (device const ushort*)(mt + ulong(ex) * (ulong(N) * (uint(KIN) / 32u)));
    const float GS = gs[ex];
    constexpr uint UPR = uint(KIN) / 32u, NU = uint(KIN) / 1024u, NT = 32u * uint(SGN);
    const uint rbase = (tgi * uint(SGN) + sg) * uint(NBR);
    uint4 qv[NBR][NU]; ushort mv[NBR][NU];
    UNR for (uint j = 0; j < uint(NBR); ++j) UNR for (uint i = 0; i < NU; ++i) {
      const ulong o = ulong(rbase + j) * UPR + lane + 32u * i;
      qv[j][i] = q4[o]; mv[j][i] = MTP[o];
    }
    threadgroup half xs[(uint(KIN) / 32u) * 40u];
    for (uint j = tid; j < uint(KIN) / 8u; j += NT) *(threadgroup uint4*)(xs + j * 8u + (j >> 2) * 8u) = *(device const uint4*)(XP + j * 8u);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float acc[NBR];
    UNR for (uint j = 0; j < uint(NBR); ++j) acc[j] = 0.0f;
    UNR for (uint i = 0; i < NU; ++i) {
      threadgroup const half4* xp = (threadgroup const half4*)(xs + (lane + 32u * i) * 40u);
      float4 xf[8];
      UNR for (uint t = 0; t < 8; ++t) xf[t] = float4(xp[t]);
      UNR for (uint j = 0; j < uint(NBR); ++j) {
        const uint m = mv[j][i];
        const half2 sh = as_type<half2>(((m & 0x7Fu) << 7) | ((m & 0x7F00u) << 15));
        const float2 sc = float2(sh) * 4194304.0f;                       // 2^22 = 2^8 (e4m3 -> half shift) * 2^14 (e2m1 -> half)
        float pb[2] = {0.0f, 0.0f};
        UNR for (uint wi = 0; wi < 4; ++wi) {
          const uint wd = qv[j][i][wi];
          float p = pb[wi >> 1];
          UNR for (uint t = 0; t < 4; ++t) {
            const uint mg = (t < 3u ? (wd << (9u - 4u * t)) : (wd >> 3)) & 0x0E000E00u;
            const uint sn = (wd << (12u - 4u * t)) & 0x80008000u;
            const float2 f = float2(as_type<half2>(mg | sn));
            p = fma(f.x, xf[2u * wi][t], p);
            p = fma(f.y, xf[2u * wi + 1u][t], p);
          }
          pb[wi >> 1] = p;
        }
        acc[j] = fma(pb[0], sc.x, fma(pb[1], sc.y, acc[j]));
      }
    }
    UNR for (uint j = 0; j < uint(NBR); ++j) {
      const float v = simd_sum(acc[j]);
      if (lane == 0u) YP[rbase + j] = half(v * GS);
    }
"""
    if partial:
        reps = (("NU = uint(KIN) / 1024u", "NU = (UPR + 31u) / 32u"),
                ("      qv[j][i] = q4[o]; mv[j][i] = MTP[o];", "      const bool on = lane + 32u * i < UPR;\n      qv[j][i] = on ? q4[o] : uint4(0u); mv[j][i] = on ? MTP[o] : ushort(0);"),
                ("      threadgroup const half4* xp = (threadgroup const half4*)(xs + (lane + 32u * i) * 40u);\n      float4 xf[8];\n      UNR for (uint t = 0; t < 8; ++t) xf[t] = float4(xp[t]);",
                 "      const bool on = lane + 32u * i < UPR;\n      threadgroup const half4* xp = (threadgroup const half4*)(xs + (on ? lane + 32u * i : 0u) * 40u);\n      float4 xf[8];\n      UNR for (uint t = 0; t < 8; ++t) xf[t] = on ? float4(xp[t]) : float4(0.0f);"))
        for x, y in reps:
            assert src.count(x) == 1, x[:50]
            src = src.replace(x, y)
    return src
