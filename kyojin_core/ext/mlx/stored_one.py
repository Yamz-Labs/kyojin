# SPDX-License-Identifier: MIT
"""Few rows by a dense matrix of any stored block format: y [R, N] = x [R, K] @ w [N, K]^T, fp32 sums, fp16 values. The form of gemv_one.py (the 4-bit floats) with
the format's reader as a parameter: KS simdgroups share ONE output row, a run of its 32-weight units each; lane l reads the units l, l + 32, ... of the run, PF units
in flight, x straight from device memory, no staging. The sums of a row do not depend on R.
A reader = how a unit is loaded, decoded and scaled, from the decoders of foreign_metal.
Which format, k and row count take it: graph/stored_route.one_rows.
M5 Ultra, one row, chain of distinct matrices, us (stock kernel -> this): 17408x5120 q4_k 57.9 -> 51.1, q6_k 82.5 -> 75.6, q3_k 52.0 -> 41.8, q8_0 102.6 -> 87.0;
2048x8192 q4_k 22.2 -> 18.4, q6_k 28.7 -> 21.6, q2_k 25.3 -> 18.5; 248320x2048 q6_k 407 -> 372."""
from __future__ import annotations

import functools

import mlx.core as mx

from . import foreign_metal as FM
from . import kernels as KN
from .gemv_one import _GLU as GLU
from kyojin_core.graph.stored_route import one_row_shape

SGN = 4                             # simdgroups per threadgroup


_NU = "struct NU_ { uint4 q; %s m; };\n"
_BU = "struct BU { uint4 a, b; float d; };\n"


def reader(fmt: str) -> dict:
    """hdr: declarations after the format's Metal header, unit: type of a loaded unit, load: unit u of row n, dec: unit qu -> float w[32] (None: dot has it),
    dot: (w or qu, xv) -> float s, out: the row's value of its sum v, xmap: (xa, xb - xa), where the two 16-runs of unit u start in x"""
    q = FM.LANE_ORDER.get(fmt) == "Q"
    r = dict(hdr="", pre="device const uint4* q4 = (device const uint4*)qs;", out="v", dot="float s = 0.0f; UNR for (uint e = 0; e < 32; ++e) s = fma(w[e], xv[e], s);",
             xmap=("(256u * (u >> 3) + 64u * ((u & 7u) >> 1) + 16u * (u & 1u))", 32) if q else ("(32u * u)", 16))
    if fmt in FM.FORMATSK:
        r.update(unit="KU", pre=r["pre"] + " " + FM.ktab_decl(fmt), load=FM._KLD[fmt].format(n="n", u="u"), dec=f"{FM._KDEC[fmt]}(qu, u, w{FM.ktab_arg(fmt)});")
        if FM.qdec_fast(fmt):
            r.update(dec=None, dot="float sx0 = 0.0f, sx1 = 0.0f; UNR for (uint e = 0; e < 16; ++e) { sx0 += xv[e]; sx1 += xv[16u + e]; }"
                                   f" const float s = dot_{fmt.replace('_', '')}(qu, u, xv, sx0, sx1);")
    elif fmt in FM.FORMATS8:
        q8 = fmt in FM.META8
        r.update(hdr=_BU, unit="BU", load="BU{q4[n * 2u * UPR + 2u * u], q4[n * 2u * UPR + 2u * u + 1u], " + ("float(mt[n * UPR + u])" if q8 else "1.0f") + "}", out="v * gs[n]",
                 dec="const uint4 wa = qu.a, wb = qu.b; const uint j = 0u; UNR for (uint i = 0; i < 4; ++i) { " + FM._B8[fmt]["gemv"] + " }", dot=r["dot"] + (" s *= qu.d;" if q8 else ""))
    else:
        e = FM._NIB[fmt]
        r.update(hdr=_NU % e["mt"], unit="NU_", load="NU_{q4[n * UPR + u], " + e["meta"].replace("MTP", "mt").format(n="n", u="u") + "}", out="v * gs[ROWGS ? n : 0u]",
                 dec=f"const uint4 qc[1] = {{qu.q}}; const {e['mt']} mc[1] = {{qu.m}}; const uint j = 0u, ul = u; {e['gemv']}")
    return r


_SRC = r"""
    const uint lane = thread_index_in_simdgroup;
    @ROW@
    constexpr uint UPR = uint(K) / 32u, RUN = (UPR + uint(KS) - 1u) / uint(KS), NU = (RUN + 31u) / 32u;
    const uint at0 = piece * RUN, end = min(UPR, at0 + RUN);
    @PRE@
    float acc[R];
    UNR for (uint r = 0; r < uint(R); ++r) acc[r] = 0.0f;
    for (uint i = 0; i < NU; i += uint(PF)) {
      @UNIT@ q[PF];
      UNR for (uint p = 0; p < uint(PF); ++p) { const uint u = min(at0 + lane + 32u * (i + p), UPR - 1u); q[p] = @LOAD@; }
      UNR for (uint p = 0; p < uint(PF); ++p) {
        const uint l = lane + 32u * (i + p), u = min(at0 + l, UPR - 1u);
        const bool on = l < RUN && at0 + l < end;
        const uint xa = @XA@, xb = xa + @XB@u;
        const @UNIT@ qu = q[p];
        @DEC@
        UNR for (uint r = 0; r < uint(R); ++r) {
          device const vec<XT, 4>* X = (device const vec<XT, 4>*)(x + r * uint(K));
          float xv[32];
          UNR for (uint t = 0; t < 4; ++t) { const float4 a = float4(so_half(X[(xa >> 2) + t])), b = float4(so_half(X[(xb >> 2) + t]));
            UNR for (uint c = 0; c < 4; ++c) { xv[4u * t + c] = a[c]; xv[16u + 4u * t + c] = b[c]; } }
          @DOT@
          acc[r] += on ? s : 0.0f;
        }
      }
    }
    @OUT@
"""
# the cast to half of the caller, bit-cast so that the rounding cannot be folded away
_HDR = """inline half4 so_half(half4 v) { return v; }
template <typename V> inline half4 so_half(V v) { return as_type<half4>(as_type<ushort4>(half4(v))); }
"""
_ROW = """const uint sg = simdgroup_index_in_threadgroup, piece = sg % uint(KS), row = threadgroup_position_in_grid.x * uint(SGN / KS) + sg / uint(KS);
    const uint n = min(row, uint(N) - 1u);
    threadgroup float part[SGN][R];"""
_OUT = """UNR for (uint r = 0; r < uint(R); ++r) { acc[r] = simd_sum(acc[r]); if (lane == 0u) part[sg][r] = acc[r]; }
    if (KS > 1) threadgroup_barrier(mem_flags::mem_threadgroup);
    if (lane == 0u && piece == 0u && row < uint(N)) UNR for (uint r = 0; r < uint(R); ++r) {
      float v = acc[r];
      UNR for (uint j = 1; j < uint(KS); ++j) v += part[sg + j][r];
      y[r * uint(N) + n] = YT(as_type<half>(as_type<ushort>(half(clamp(@VAL@, -65504.0f, 65504.0f)))));
    }"""

# routed experts: slot = grid.y reads the row xrows[slot] of x and the expert eids[slot] of a stack; the setup text foreign_metal.pair_gather splits in two stacks
_SLOT = """const uint slot = threadgroup_position_in_grid.y;
    device half* YP = y + ulong(slot) * uint(N);
    """ + _ROW.replace("const uint n = min(", "const uint n = eids[slot] * uint(N) + min(")


@functools.lru_cache(maxsize=None)
def _kernel(fmt: str, glu: bool = False):
    r = reader(fmt)
    row, out = (GLU[0], "float v[R];\n    UNR for (uint r = 0; r < uint(R); ++r) { const float v0 = simd_sum(acc[r]); v[r] = " + r["out"].replace("v", "v0", 1) + "; }\n    " + GLU[1]) if glu else (_ROW, _OUT.replace("@VAL@", r["out"]))
    return KN._kern(("stored_one", fmt, glu), name=f"kyojin_stored_one_{fmt}" + ("_glu" if glu else ""), input_names=FM.inputs(fmt), output_names=["y"],
                    header=FM.header(fmt) + _HDR + r["hdr"], source=_text(r, row, out))


def _text(r: dict, row: str, out: str) -> str:
    src = _SRC
    for a, b in (("@ROW@", row), ("@OUT@", out), ("@PRE@", r["pre"]), ("@UNIT@", r["unit"]), ("@LOAD@", r["load"]), ("@XA@", r["xmap"][0]), ("@XB@", str(r["xmap"][1])),
                 ("@DEC@", "float w[32]; " + r["dec"] if r["dec"] else ""), ("@DOT@", r["dot"])):
        src = src.replace(a, b)
    return src


# the gate and the up of one slot in a threadgroup: KS simdgroups on the gate row, KS on the up row. Each side rounds as the plain launch does, then the gate's
# first simdgroup writes the gated activation of the two halves (foreign_linear.glu_element)
_SLOT_GLU = """const uint slot = threadgroup_position_in_grid.y, sgi = simdgroup_index_in_threadgroup, piece = sgi % uint(KS);
    const bool sec_ = ((sgi / uint(KS)) & 1u) != 0u;@SEL@
    const uint row = threadgroup_position_in_grid.x * uint(SGN / (2 * KS)) + sgi / uint(2 * KS), n = eids[slot] * uint(N) + min(row, uint(N) - 1u);
    threadgroup float part[SGN], side[SGN];"""
_OUT_GLU = """float v = simd_sum(acc[0]);
    if (KS > 1) {
      if (lane == 0u) part[sgi] = v;
      threadgroup_barrier(mem_flags::mem_threadgroup);
      if (piece == 0u) UNR for (uint j = 1; j < uint(KS); ++j) v += part[sgi + j];
    }
    if (lane == 0u && piece == 0u) side[sgi] = float(as_type<half>(as_type<ushort>(half(clamp(@VAL@, -65504.0f, 65504.0f)))));
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (lane == 0u && piece == 0u && !sec_ && row < uint(N)) {
      float a = side[sgi], b = side[sgi + uint(KS)];
      @GLU@
      y[ulong(slot) * uint(N) + row] = h_;
    }"""


@functools.lru_cache(maxsize=None)
def _pair_kernel(fmt: str, glu: str = ""):
    """glu: the text of the gated activation, h_ of the f32 values a and b"""
    r = reader(fmt)
    own = lambda t: t.replace("(x + r * uint(K))", "(x + ulong(xrows[slot]) * uint(K))").replace("gs[ROWGS ? n : 0u]", "gs[eids[slot]]")
    mats = FM.inputs(fmt)[1:]
    if glu:
        names = [n + s for s in "AB" for n in mats]
        src = own(_text(r, _SLOT_GLU.replace("@SEL@", "".join(f" auto {n} = sec_ ? {n}B : {n}A;" for n in mats)), _OUT_GLU.replace("@VAL@", r["out"]).replace("@GLU@", glu)))
    else:
        src, names = FM.pair_gather(own(_text(r, _SLOT, _OUT.replace("@VAL@", r["out"]).replace("y[r * uint(N) + n]", "YP[row]"))), mats)
    return KN._kern(("stored_one_pair", fmt, glu), name=f"kyojin_stored_one_pair_{fmt}" + ("_glu" if glu else ""), input_names=["x", "xrows", "eids"] + names, output_names=["y"],
                    header=FM.header(fmt) + _HDR + r["hdr"], source=src)


def gather_pair(a, b, x, xrows, eids, glu: str = ""):
    """two stacks of experts of one format and shape (the gate and the up of a gated MLP), one row a slot: x fp16 [T, k], slot s = row xrows[s] by expert eids[s]
    -> fp16 [2 S, n], a's slots then b's, in one launch; glu (its text): [S, n], the gated activation of the two, the bits of the launch behind it. Not for a stack
    whose x is narrow against its height (the down): there x staged once a threadgroup leads."""
    S, (ks, pf, _) = int(eids.shape[0]), one_row_shape(a.fmt, a.k)
    sgn, rows, slots = (max(SGN, 2 * ks), 2 * a.n, S) if glu else (SGN, a.n, 2 * S)
    return _pair_kernel(a.fmt, glu)(inputs=[x, xrows, eids] + a.mats() + b.mats(),
                                    template=[("R", 1), ("K", a.k), ("N", a.n), ("SGN", sgn), ("KS", ks), ("PF", pf), ("ROWGS", 0), ("XT", mx.float16), ("YT", mx.float16), ("SP", S)],
                                    grid=(-(-rows * ks // sgn) * 32 * sgn, slots, 1), threadgroup=(32 * sgn, 1, 1), output_shapes=[(S if glu else 2 * S, a.n)], output_dtypes=[mx.float16])[0]


def gemv(d, x2, glu: bool = False, out_dtype=mx.float16):
    """x2 [R, k] fp16 / bf16 / fp32 (rounded to fp16) -> [R, n] of fp16 values in out_dtype. glu (one row): the matrix is the gate rows then the up rows of a gated
    MLP, y [1, n / 2] = silu(gate) * up."""
    R, (ks, pf, _) = x2.shape[0], one_row_shape(d.fmt, d.k)
    sgn = max(SGN, 2 * ks) if glu else SGN
    return _kernel(d.fmt, glu)(inputs=[mx.contiguous(x2)] + d.mats(),
                               template=[("R", R), ("K", d.k), ("N", d.n), ("SGN", sgn), ("KS", ks), ("PF", pf), ("ROWGS", int(bool(d.rowgs))), ("XT", x2.dtype), ("YT", out_dtype)],
                               grid=(-(-d.n * ks // sgn) * 32 * sgn, 1, 1), threadgroup=(32 * sgn, 1, 1), output_shapes=[(R, d.n >> glu)], output_dtypes=[out_dtype])[0]
