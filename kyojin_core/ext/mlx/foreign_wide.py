# SPDX-License-Identifier: MIT
"""Wide-row products on stored weights (9..64 activation rows): one NAX kernel family for every foreign block format with a few-row MMA decoder.

A simdgroup owns 32 or 16 output columns (`tiling`) and asks for the words of the next 128-k chunk before the products of the one it has decoded. A lane owns 4 or 2 weight rows (n0 + nb + 8 j) and unit G of every 128-k chunk; the half2 decoders of the few-row MMA (foreign_metal.fmma_source)
write straight into the right-input cooperative tensor of a `matmul2d` (layout of q4mma.q4nax), the activation rows (permuted to the decoder's pair order, wide_xperm_index_reg)
are the left input read in place. The stored bytes are read once for all rows, the decode ALU runs once per weight, the MMA runs on the neural accelerator with fp32 accumulation.
The simdgroups of a threadgroup split k and reduce through threadgroup memory. No resident copy, no persistent buffer."""
from __future__ import annotations

from . import foreign_metal as FM
from .tuning import gpu_cores, split_ways
from kyojin_core.weights.formats import FP8_FMT, FP8B_FMT, MXFP4_FMT, NVFP4_FMT, Q8_0_FMT

BK = 128            # k per chunk (4 units)

NAX_HDR = r"""
#include <metal_stdlib>
#include <metal_tensor>
#include <MetalPerformancePrimitives/MetalPerformancePrimitives.h>
using namespace metal;
using namespace mpp::tensor_ops;
#define RA mpp::tensor_ops::__tensor_ops_detail::__remove_addrspace_t
"""


NIBBLE = frozenset({"q4_k", "q4_0", "iq4_xs", NVFP4_FMT, MXFP4_FMT})          # one word, one scale: the shortest decode
LOOKUP = frozenset({"q2_k", "q3_k", "iq1_s", "iq1_m", "iq2_xxs", "iq2_xs", "iq2_s", "iq3_xxs", "iq3_s"})      # grids and split planes


def tiling(fmt: str, rows: int, n: int, k: int) -> tuple:
    """(MT, NC, WS) of `rows` activation rows: the M tile of the matmul2d (padded up to it), the output columns of a simdgroup, the simdgroups of a threadgroup
    that split k.

    16 columns halve the weight registers, so one decode serves 48 or 64 rows (32 columns run 64 rows at 0.55 of their 48-row rate). us, 64 cores, 32 -> 16
    columns: q4_k 5120x17408 R64 195 -> 166, R48 162 -> 127; 17408x5120 R48 204 -> 147; 5120x5120 R48 77 -> 51, R32 50 -> 39, R16 44 -> 32; q6_k 85 -> 59, 54 -> 49, 51 -> 41.
    The lookup formats keep 32 columns where that is faster: 33 .. 64 rows in one 64-row tile (iq2_xxs 17408x5120 R64 191 against 205) and 32 rows on wide
    outputs (5120x17408 97 against 109).
    WS: the smallest power of two that gives every core 16 simdgroups (40 of the small tiles, 8 of the longest), never more than k has blocks; the longer decodes always split one tile of rows.
    A 16-row tile is split at least 4 ways (nvfp4, M5 Ultra, us at 16 rows, WS 2 or 1 -> 4: 6656x39936 182 -> 164, 6656x202048 1014 -> 866): its products are short, so the loads set the time."""
    g = -(-rows // 64)
    mt = 16 * -(-rows // (16 * g))
    tiles, cores = -(-n // 16) * g, gpu_cores()
    if fmt in LOOKUP and (rows <= 64 and mt == 64 or mt == 32 and tiles >= 16 * cores):
        return 32, 32, split_ways(-(-n // 32), 8 * cores, min(16, max(k // 128, 4)), 4)
    light = fmt in NIBBLE or fmt in LOOKUP and mt == 32
    least = 4 if mt == 16 and k >= 512 else 1 if light or g > 1 or k < 256 else 2
    return mt, 16, split_ways(tiles, cores * (40 if mt == 16 or mt == 32 and not light else 8 if mt == 64 and k >= 16384 else 16), min(16, max(k // 128, 1)), least)


def wide_header(fmt: str) -> str:
    return NAX_HDR + (FM.UNR if fmt in FM.FORMATS8 else FM.fmma_header(fmt))


def wide_inputs(fmt: str):
    if fmt in FM.FORMATS8:
        return FM.inputs(fmt)
    return ["x"] + FM.fmma_inputs(fmt)[1:]


def wide_layout(fmt: str) -> str:
    """Key of the activation permutation: formats with the same letter share one index."""
    return "8" if fmt in FM.FORMATS8 else FM._FMMA_LAYOUT[fmt]


def wide_xperm_index(fmt: str, k: int):
    """int32 [k]: position p = kb * 128 + ur * 32 + 8 q + 2 t + e of the permuted activation holds natural input idx[p]. The tile holds the weights in the order the half2
    decoders of the few-row MMA produce them (unit ur of the block, word q, pair t = nibbles t and t + 4, element e); the k sum does not care, the activations follow."""
    import numpy as np
    assert k % BK == 0
    p = np.arange(k)
    e, t, q, ur, kb = p & 1, (p >> 1) & 3, (p >> 3) & 3, (p >> 5) & 3, p >> 7
    u = 4 * kb + ur
    if fmt in FM.FORMATS8:       # one byte per weight: pair (q, t) = bytes (t & 1) and (t & 1) + 2 of word 2 q + (t >> 1) of the 32-byte unit, element e picks one of the two
        return (32 * u + 8 * q + 4 * (t >> 1) + (t & 1) + 2 * e).astype(np.int32)
    return FM.unit_weight(fmt, u, q, t, e)


def _blk_dec8(fmt: str):
    """(scale, kd, blk, dec, lutinit) of the 8-bit formats. A lane loads the 32 bytes of its unit per row as 8 words; pair (q, t) is bytes (t & 1) and (t & 1) + 2 of word 2 q + (t >> 1).
    fp8 (E4M3): half bits = sign | magnitude << 7 is value / 256 exactly (subnormals included), the 256 and the row scale gs[n] come back on the fp32 sum.
    q8_0: the byte xor 0x80 or-ed under 0x6400 is 1024 + 128 + v; minus 1152 is v, times the block scale d (half [N, K/32], one per unit)."""
    if fmt == FP8_FMT:
        dec = ("const uint y_ = wd[j][2u * q + (t >> 1)] >> (8u * (t & 1u)); const half2 w2 = as_type<half2>(((y_ << 7) & 0x3F803F80u) | ((y_ << 8) & 0x80008000u));")
        extra, scale = "", "gs[n0 + nl] * 256.0f"
    elif fmt == FP8B_FMT:       # the fp8 bit trick (value / 256), times 256 x the unit's block scale: the weight itself in half, as the dense fp16 path holds it
        dec = ("const uint y_ = wd[j][2u * q + (t >> 1)] >> (8u * (t & 1u));"
               " const half2 w2 = as_type<half2>(((y_ << 7) & 0x3F803F80u) | ((y_ << 8) & 0x80008000u)) * S[j];")
        extra, scale = "S[j] = half2(half(float(((device const half*)MTP)[ulong(rn) * UPR + uu]) * 256.0f));", "gs[n0 + nl]"
    else:
        dec = ("const uint y_ = wd[j][2u * q + (t >> 1)] >> (8u * (t & 1u));"
               " const half2 w2 = (as_type<half2>((y_ & 0x00FF00FFu) | 0x64006400u) - half2(1152.0h)) * S[j];")
        extra, scale = "S[j] = half2(((device const half*)MTP)[ulong(rn) * UPR + uu]);", "gs[n0 + nl]"
    xr = " ^ 0x80808080u" if fmt == Q8_0_FMT else ""
    blk = f"""uint wd[NT][8]; half2 S[NT];
      const uint uu = kb * 4u + c;
      UNR for (uint j = 0; j < uint(NT); ++j) {{
        const uint rn = rowt[j];
        const uint4 a_ = q4[ulong(rn) * (uint(KIN) / 16u) + 2u * uu], b_ = q4[ulong(rn) * (uint(KIN) / 16u) + 2u * uu + 1u];
        wd[j][0] = a_.x{xr}; wd[j][1] = a_.y{xr}; wd[j][2] = a_.z{xr}; wd[j][3] = a_.w{xr}; wd[j][4] = b_.x{xr}; wd[j][5] = b_.y{xr}; wd[j][6] = b_.z{xr}; wd[j][7] = b_.w{xr};
        S[j] = half2(0.0h); {extra}
      }}"""
    return scale, False, blk, dec, ""


def reader(fmt: str, rowgs: bool = False, grouped: bool = False) -> tuple:
    """(kd, blk, dec, lutinit, scale) of a stored block format: blk loads unit 4 kb + c of the rows rowt[0 .. NT) into registers, dec makes the half2 `w2` of pair (q, t) of
    row j, in the order of wide_xperm_index; lutinit fills the threadgroup table some formats read; scale = the factor of output column n0 + nl; kd: needs ktab_decl."""
    if fmt in FM.FORMATS8:
        scale, kd, blk, dec, lutinit = _blk_dec8(fmt)
        return kd, blk, dec, lutinit, scale
    kd, blk, dec = FM._fmma_blk_dec(fmt, grouped)
    return kd, blk, dec, FM.LUT_INIT if FM.pair_of(fmt, grouped) == "lut" else "", "1.0f" if fmt in FM._FMMA_K else "gs[n0 + nl]" if rowgs else "gs[0]"


def wide_source_reg(fmt: str, rowgs: bool = False, grouped: bool = False) -> str:
    """Register-fed variant: no threadgroup tile. A simdgroup owns NC output columns (32 or 16), a lane NT = NC / 8 weight rows (n0 + nb + 8 j) and unit G of every 128-k chunk; the half2 decoders of the few-row
    MMA write straight into the right-input cooperative tensor of the matmul2d (layout of q4mma.q4nax: element 4 NT s + 4 j + 2 cp + e holds k' = 16 s + 4 G + 2 cp + e of a 64-k step, row nb + 8 j).
    Step = q >> 1 of the unit's word, s = pair t, cp = q & 1; wide_xperm_index_reg puts x in that order. The grid is (column tiles x WS simdgroups, row tiles of MT): a threadgroup
    owns x rows mb .. mb + R (R = x_shape[0] is not a template: no recompile per row count). The WS simdgroups split k and reduce RC rows at a time through threadgroup memory.
    Template ints: MT, NC, KIN (% 128), N, WS, RC."""
    kd, blk, dec, lutinit, scale = reader(fmt, rowgs, grouped)
    at = blk.index("const uint uu = kb * 4u + c;")            # every reader: its register declarations, then the loads of the unit of chunk kb
    decl, load = blk[:at], blk[at:]
    load_next = load.replace("kb * 4u", "kbn * 4u")
    one = "" if grouped else f"""if (WS == 1) {{                      // no split: no partial sum, no barrier
      for (uint16_t i = 0; i < cT.get_capacity(); ++i) if (cT.is_valid_element(i)) {{
        const auto ix = cT.get_multidimensional_index(i);
        const uint m = uint(ix[1]), nl = uint(ix[0]);
        if (m < R && n0 + nl < uint(N)) y[ulong(mb + m) * uint(N) + n0 + nl] = half(clamp(cT[i] * {scale}, -65504.0f, 65504.0f));
      }}
    }} else """              # the expert kernel always splits k
    return f"""
    constexpr uint NT = NC / 8u;
    const uint mb = threadgroup_position_in_grid.y * uint(MT);
    const uint R = min(uint(MT), uint(x_shape[0]) - mb);
    const uint lane = thread_index_in_simdgroup;
    const uint warp = simdgroup_index_in_threadgroup;
    const uint tid = thread_position_in_threadgroup.x;
    const uint n0 = threadgroup_position_in_grid.x * uint(NC);
    const uint KB = uint(KIN) / 128u;
    const uint UPR = uint(KIN) / 32u;
    {'auto MTP = mt;' if fmt != FP8_FMT else ''}
    {FM.ktab_decl(fmt) if kd else ''}
    {lutinit}
    device const uint4* q4 = (device const uint4*)qs;
    constexpr auto desc = matmul2d_descriptor(MT, NC, 64, false, true, false, matmul2d_descriptor::mode::multiply_accumulate);
    matmul2d<desc, execution_simdgroup> op;
    tensor<device half, dextents<int32_t, 2>, tensor_inline> tA((device half*)x + ulong(mb) * uint(KIN), dextents<int32_t, 2>(int(KIN), int(R)));
    auto rB0 = op.template get_right_input_cooperative_tensor<half, half, float>();
    auto rB1 = op.template get_right_input_cooperative_tensor<half, half, float>();
    auto cT = op.template get_destination_cooperative_tensor<RA<decltype(tA)>, RA<decltype(rB0)>, float>();
    for (uint16_t i = 0; i < cT.get_capacity(); ++i) if (cT.is_valid_element(i)) cT[i] = 0.0f;
    const ushort i0 = 0;
    const auto ix0 = rB0.get_multidimensional_index(i0);
    const uint c = uint(ix0[0]) >> 2, nb = uint(ix0[1]);
    uint rowt[NT];
    UNR for (uint j = 0; j < NT; ++j) rowt[j] = min(n0 + nb + 8u * j, uint(N) - 1u);
    {decl}
    // the loads stay with their chunk on 48 and 64 rows (bound by their products) and on 32 columns, where a chunk ahead is 2 to 8 % slower at 32 rows (nvfp4, us:
    // 6656x8704 69.7 -> 75.5, 19968x6656 137 -> 145): the tile of the grouped experts
    constexpr bool AHEAD = MT <= 32 && NC <= 16;
    if (AHEAD) {{
      const uint kb = min(warp, KB - 1u);
      {load}
    }}
    for (uint kb = warp; kb < KB; kb += uint(WS)) {{
      if (!AHEAD) {{
        {load}
      }}
      UNR for (uint step = 0; step < 2; ++step) {{
        UNR for (uint t = 0; t < 4; ++t) UNR for (uint cp = 0; cp < 2; ++cp) {{
          const uint q = 2u * step + cp;
          UNR for (uint j = 0; j < NT; ++j) {{
            {dec}
            if (step == 0) {{ rB0[4 * NT * t + 4 * j + 2 * cp] = w2.x; rB0[4 * NT * t + 4 * j + 2 * cp + 1] = w2.y; }}
            else {{ rB1[4 * NT * t + 4 * j + 2 * cp] = w2.x; rB1[4 * NT * t + 4 * j + 2 * cp + 1] = w2.y; }}
          }}
        }}
      }}
      if (AHEAD) {{                                  // the next chunk's words are asked for before this one's products: the load runs beside them
        const uint kbn = min(kb + uint(WS), KB - 1u);
        {load_next}
      }}
      {{ auto sA = tA.slice(int(kb * 128u), 0); op.run(sA, rB0, cT); }}
      {{ auto sA = tA.slice(int(kb * 128u + 64u), 0); op.run(sA, rB1, cT); }}
    }}
    threadgroup float red[WS][{"RC * NC" if grouped else "WS > 1 ? RC * NC : 1"}];
    {one}for (uint m0 = 0; m0 < R; m0 += uint(RC)) {{
      for (uint16_t i = 0; i < cT.get_capacity(); ++i) if (cT.is_valid_element(i)) {{
        const auto ix = cT.get_multidimensional_index(i);
        const uint m = uint(ix[1]);
        if (m >= m0 && m < m0 + uint(RC)) red[warp][(m - m0) * uint(NC) + uint(ix[0])] = cT[i];
      }}
      threadgroup_barrier(mem_flags::mem_threadgroup);
      for (uint idx = tid; idx < uint(RC * NC); idx += 32u * uint(WS)) {{
        const uint m = m0 + idx / uint(NC), nl = idx % uint(NC);
        if (m < R && n0 + nl < uint(N)) {{
          float v = 0.0f;
          UNR for (uint s = 0; s < uint(WS); ++s) v += red[s][idx];
          y[ulong(mb + m) * uint(N) + n0 + nl] = half(clamp(v * {scale}, -65504.0f, 65504.0f));
        }}
      }}
      threadgroup_barrier(mem_flags::mem_threadgroup);
    }}
"""


def wide_xperm_index_reg(fmt: str, k: int):
    """int32 [k] for wide_source_reg: position kb * 128 + 64 (q >> 1) + 16 t + 4 ur + 2 (q & 1) + e holds the natural input of unit 4 kb + ur, word q, pair t, element e."""
    import numpy as np
    nat = wide_xperm_index(fmt, k)                   # natural input at p = kb * 128 + 32 ur + 8 q + 2 t + e
    p = np.arange(k)
    e, t, q, ur, kb = p & 1, (p >> 1) & 3, (p >> 3) & 3, (p >> 5) & 3, p >> 7
    dst = kb * 128 + 64 * (q >> 1) + 16 * t + 4 * ur + 2 * (q & 1) + e
    out = np.empty(k, np.int32)
    out[dst] = nat
    return out
