# SPDX-License-Identifier: MIT
"""Decode-friendly "tile" layout of NVFP4 routed experts (default off) and its gathered GEMV.

Stored layout (foreign_pack): qs uint32 [E, N, K/8] (8 e2m1 nibbles per word, element t = nibble t), meta uint16 [E, N, K/32] (two e4m3 scales per 32-value unit).
Tile layout, ONE array per projection (qs and scales share it; the stored arrays are dropped): for expert e, row group g (32 rows), chunk c (UB units = 32 UB
values of every row of the group) one contiguous block of 576 UB bytes:
    [UB * 32 uint4 : qs   unit u, lane l (= row 32 g + l) at (u * 32 + l)    ]  a simdgroup load instruction reads 512 contiguous bytes, lane = row
    [32 * 2 UB bytes: scale codes of lane l: UB units x (first 16 values, last 16 values)]  one 64 / 128 B contiguous read per chunk
Per word the 8 nibbles are bit-sliced so that a half2 of two e2m1 values costs 3-5 integer ops, no table, no float conversion of the scale:
    pair p (values 2p, 2p + 1 of the word, low / high half): magnitude (3 bits) at [11 - 3p : 9 - 3p], sign at bit 12 + p, of each 16-bit half
    half2 bits = ((w << 3p) & 0x0E000E00) | ((w << (3 - p)) & 0x80008000)  ==  (+-code) * 2^-14 as two exact fp16 values
Scale codes: the e4m3 scale (non-negative; 0x7F -> 0) re-coded as an unsigned E5M3 byte c = (e + 10) << 3 | m3 of 2^e (1 + m3 / 8) (exact, subnormals included), so
    as_type<float>(c << 20) = scale * 2^-117 with no branch; code 0 = scale 0. The three power-of-two factors (2^-14 fp16 codes, 2^-117 scales, 2^100 on x) are one
    final multiply by 2^31.
"""
from __future__ import annotations

import functools

import mlx.core as mx

from kyojin_core.weights import fp4tile as W
from kyojin_core.weights.fp4tile import FINAL_LOG2, ROWS, XSCALE_LOG2, needs_tail, tile_ok   # noqa: F401  (the layout this kernel reads)

from . import kernels as KN
from .metal_src import glu_text

to_tile = functools.partial(W.to_tile, ops="mlx")
from_tile = functools.partial(W.from_tile, ops="mlx")


# ------------------------------------------------------------------------------------------------------------------ kernels
def _sat(e: str) -> str:
    """fp16 hidden streams keep the saturating clamp (a float past it would store inf)."""
    return f"clamp({e}, -65504.0f, 65504.0f)"


def gather_source(ub: int = 2, nsg: int = 4, nmat: int = 1, limit=None, act=None, tail: bool = False):
    """Gathered GEMV on tile-layout experts (one routed-expert slot per grid.y, R = 1). Template ints KIN, N. Inputs x half [T, K], xrows, eids uint32 [S], tl uint32,
    gs float [E] (nmat 2: tl, tl2, gs, gs2); output y half [S, N].
    A threadgroup = nsg simdgroups on ONE row group of 32 rows; the simdgroups of a matrix split its chunks (c = sgm, sgm + nsm, ...) and add up at the end.
    The next chunk's loads are issued BEFORE the current chunk is decoded (the current words are copied to registers first): the load latency overlaps the
    decode + FMA instead of adding to it.
    nmat 2 = gate | up of one expert in one launch: the first nsg / 2 simdgroups stream the gate matrix, the others the up matrix, and the epilogue writes
    h = glu(gate, up) (fp16-rounded gate and up, then the float32 GLU of ForeignSwitchGLU._glu): no silu * up launch.
    tail (anyk shapes, set when CH % nsm != 0): ragged schedule, ceil(CH / nsm) trips with c < CH guards on the first load and on the decode."""
    assert ub in (2, 4) and nmat in (1, 2) and nsg % nmat == 0
    nsm = nsg // nmat
    inner = """const float2 f = float2(as_type<half2>(hb));
              const float2 xv = *(threadgroup const float2*)(xw + 2u * p);
              b0 = fma(f.x, xv.x, b0); b1 = fma(f.y, xv.y, b1);"""
    sw_t = "uint" if ub == 2 else "uint2"
    cb = 36 * ub
    ld = lambda sl, cexpr: (f"{{ device const uint4* cp = base + ulong({cexpr}) * {cb}u;\n"
                           f"      UNR for (uint u = 0; u < {ub}u; ++u) q{sl}[u] = cp[u * 32u + lane];\n"
                           f"      sw{sl} = ((device const {sw_t}*)(cp + {ub * 32}u))[lane]; }}")
    decls = f"uint4 q0[{ub}]; {sw_t} sw0;"
    pre = ("if (sgm + 0u < CH) " if tail else "") + ld(0, "sgm + 0u")
    comp = f"""{"if (c < CH) {" if tail else ""}
        threadgroup const float* xc = xs + c * {32 * ub}u;
        UNR for (uint u = 0; u < {ub}u; ++u) {{
          UNR for (uint blk = 0; blk < 2u; ++blk) {{
            {f"const uint swd = csw0;" if ub == 2 else f"const uint swd = csw0[u >> 1];"}
            const uint sb = ({"u" if ub == 2 else "(u & 1u)"} * 2u + blk) * 8u;
            const float sc = as_type<float>(((swd >> sb) & 255u) << 20);
            float b0 = 0.0f, b1 = 0.0f; uint dacc = 0u;
            UNR for (uint jj = 0; jj < 2u; ++jj) {{
              const uint w = cq0[u][blk * 2u + jj];
              threadgroup const float* xw = xc + u * 32u + (blk * 2u + jj) * 8u;
              UNR for (uint p = 0; p < 4u; ++p) {{
                const uint hb = ((w << (3u * p)) & 0x0E000E00u) | ((w << (3u - p)) & 0x80008000u);
                {inner}
              }}
            }}
            acc = fma(b0 + b1 + as_type<float>(dacc & 0x007FFFFFu), sc, acc);
          }}
        }}{"}" if tail else ""}"""

    step = f"""{{ const uint c = sgm + (it + 0u) * {nsm}u;
        uint4 cq0[{ub}]; UNR for (uint u = 0; u < {ub}u; ++u) cq0[u] = q0[u]; const {sw_t} csw0 = sw0;
        if (c + {nsm}u < CH) {ld(0, f"c + {nsm}u")}
        {comp}
      }}"""
    if nmat == 1:
        outs = f"""
      float t = 0.0f;
      UNR for (uint i = 0; i < {nsm}u; ++i) t += red[i * 32u + lane];
      y[ulong(slot) * uint(N) + g * 32u + lane] = half({_sat("t * FIN * gs[ex]")});"""
        base_sel = "device const uint* tb = tl;"
    else:
        clamp, glu = glu_text("a", "b", act, limit)
        outs = f"""
      float ta = 0.0f, tb2 = 0.0f;
      UNR for (uint i = 0; i < {nsm}u; ++i) {{ ta += red[i * 32u + lane]; tb2 += red[({nsm}u + i) * 32u + lane]; }}
      float a = float(half({_sat("ta * FIN * gs[ex]")})), b = float(half({_sat("tb2 * FIN * gs2[ex]")}));
      {clamp}const float gl = {glu};
      y[ulong(slot) * uint(N) + g * 32u + lane] = half({_sat("gl")});"""
        base_sel = "device const uint* tb = (sg < " + str(nsm) + "u) ? tl : tl2;"
    return f"""
    const uint tid = thread_position_in_threadgroup.x;
    const uint lane = thread_index_in_simdgroup;
    const uint sg = simdgroup_index_in_threadgroup;
    const uint sgm = sg % {nsm}u;
    const uint g = threadgroup_position_in_grid.x;
    const uint slot = threadgroup_position_in_grid.y;
    const uint ex = eids[slot];
    const uint NG = uint(N) / 32u, CH = uint(KIN) / {32 * ub}u;
    device const half* XP = (device const half*)(x + ulong(xrows[slot]) * uint(KIN));
    {base_sel}
    device const uint4* base = (device const uint4*)(tb + (ulong(ex) * NG + g) * CH * {144 * ub}u);
    {decls}
    {pre}
    threadgroup float xs[KIN];
    for (uint i = tid; i < uint(KIN) / 8u; i += {32 * nsg}u) {{
      half4 a = *(device const half4*)(XP + i * 8u), b = *(device const half4*)(XP + i * 8u + 4u);
      *(threadgroup float4*)(xs + i * 8u) = float4(a) * XS; *(threadgroup float4*)(xs + i * 8u + 4u) = float4(b) * XS;
    }}
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float acc = 0.0f;
    for (uint it = 0; it < {"(CH + " + str(nsm - 1) + "u) / " + str(nsm) + "u" if tail else "CH / " + str(nsm) + "u"}; it += 1u) {{
      {step}
    }}
    threadgroup float red[{32 * nsg}];
    red[sg * 32u + lane] = acc;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (sg == 0u) {{{outs}
    }}
"""


HEADER = "#define UNR _Pragma(\"clang loop unroll(full)\")\nconstant constexpr float XS = " + repr(float(2.0 ** XSCALE_LOG2)) + "f;\nconstant constexpr float FIN = " + repr(float(2.0 ** FINAL_LOG2)) + "f;\n"


@functools.lru_cache(maxsize=None)
def _gather_kern(ub, nsg, nmat=1, limit=None, act=None, tail=False):
    names = ["x", "xrows", "eids", "tl", "gs"] if nmat == 1 else ["x", "xrows", "eids", "tl", "tl2", "gs", "gs2"]
    return KN._kern(("fp4tile_g", ub, nsg, nmat, limit) + ((act,) if act else ()) + ((tail,) if tail else ()),
                    name=f"kyojin_fp4tile_g{nmat}_u{ub}s{nsg}" + ("_situ" if act else "") + ("_tail" if tail else ""),
                    input_names=names, output_names=["y"], header=HEADER, source=gather_source(ub, nsg, nmat, limit, act, tail))


def gather(x, xrows, eids, tl, gs, n: int, k: int, ub: int = 2, nsg: int = 4):
    """y half [S, n]: slot s = expert eids[s] applied to row xrows[s] of x (half [T, k])."""
    S = int(eids.shape[0])
    return _gather_kern(ub, nsg, 1, None, None, needs_tail(k, ub, nsg, 1))(inputs=[x, xrows, eids, tl, gs], template=[("KIN", k), ("N", n)], grid=(n // ROWS * 32 * nsg, S, 1),
                                                                           threadgroup=(32 * nsg, 1, 1), output_shapes=[(S, n)], output_dtypes=[mx.float16])[0]


def gather_glu(x, xrows, eids, tl_g, tl_u, gs_g, gs_u, n: int, k: int, limit=None, ub: int = 2, nsg: int = 8, act=None):
    """h half [S, n] = glu(gate(x), up(x)) for each slot, gate and up in one launch (see gather_source nmat 2)."""
    S = int(eids.shape[0])
    return _gather_kern(ub, nsg, 2, None if limit is None else float(limit), act, needs_tail(k, ub, nsg, 2))(
        inputs=[x, xrows, eids, tl_g, tl_u, gs_g, gs_u], template=[("KIN", k), ("N", n)], grid=(n // ROWS * 32 * nsg, S, 1), threadgroup=(32 * nsg, 1, 1),
        output_shapes=[(S, n)], output_dtypes=[mx.float16])[0]
