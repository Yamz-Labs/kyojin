# SPDX-License-Identifier: MIT
"""Prompt-row glue of the DS4.1 attention block, one pass each (fp16 activations, bit-identical to the stock op chains).

The stock block moves the [T, H, D] activations through separate copy passes between the GEMMs (T = 4096: 537 MB per pass, 3.5 ms at the memory floor):
  q_rope      wq_b out [T, H * D] -> rope tail -> q [H, T, D]     stock: rope reading a transposed view (strided, general rope path)
  o_rope_inv  attention out [H, T, D] -> inverse rope tail -> wo_a input [G, T, (H / G) * D]     stock: inverse rope, then a transpose copy
  (the wo_a out -> fp8 round trip -> wo_b input regroup is the tail of `wo_a_prompt`'s finalize kernel)
cos / sin are the factors of `mx.fast.rope` itself (fuse_attn.rope_range); the rotation is rounded to the activation dtype like the stock op."""
from __future__ import annotations

import functools

import mlx.core as mx
from .modeldesc import KERNEL as KG

from . import fuse_attn as FA
from . import kernels as KN

NH = 2                  # heads per threadgroup
_ROPE_ROW = r"""
    // threadgroup = 64 threads = one row of D = 512 dims, thread t = dims 8 t .. 8 t + 7; rope tail = the last RD dims: interleaved pairs (mx.fast.rope traditional=True)
    float v[8];
    {
        const uint4 u = *(const device uint4*)(SRC);
        const thread T* e = (const thread T*)&u;
        for (uint i = 0; i < 8; ++i) { v[i] = float(e[i]); }
    }
    if (t * 8 >= uint(D - RD)) {
        const uint p0 = (t * 8 - uint(D - RD)) / 2;
        for (uint j = 0; j < 4; ++j) {
            const float c = rt[ulong(srow) * RD + 2 * (p0 + j)], s = rt[ulong(srow) * RD + 2 * (p0 + j) + 1];
            const float x1 = v[2 * j], x2 = v[2 * j + 1];
            v[2 * j] = float(static_cast<T>(x1 * c - x2 * s));
            v[2 * j + 1] = float(static_cast<T>(x1 * s + x2 * c));
        }
    }
    uint4 w;
    thread T* o = (thread T*)&w;
    for (uint i = 0; i < 8; ++i) { o[i] = static_cast<T>(v[i]); }
    *(device uint4*)(DST) = w;
"""
_Q_ROPE = r"""
    const uint t = thread_position_in_threadgroup.x;
    const uint h = threadgroup_position_in_grid.x * NH + thread_position_in_threadgroup.y, srow = threadgroup_position_in_grid.y;
""" + _ROPE_ROW.replace("SRC", "q + (ulong(srow) * H + h) * D + t * 8").replace("DST", "out + (ulong(h) * S + srow) * D + t * 8")
_O_ROPE = r"""
    const uint t = thread_position_in_threadgroup.x;
    const uint h = threadgroup_position_in_grid.x * NH + thread_position_in_threadgroup.y, srow = threadgroup_position_in_grid.y;
    const uint hg = H / G;
""" + _ROPE_ROW.replace("SRC", "ao + (ulong(h) * S + srow) * D + t * 8").replace("DST", "out + ((ulong(h / hg) * S + srow) * hg + (h % hg)) * D + t * 8")
def supported(x: mx.array, D: int, RD: int) -> bool:
    return x.dtype in (mx.float16, mx.bfloat16) and D == KG.HEAD_DIM and RD % 8 == 0 and RD <= D


def q_rope(qb: mx.array, rope, start: int, H: int, D: int) -> mx.array:
    """qb [1, S, H * D] (wq_b out) -> [1, H, S, D] = rope(qb.reshape(1, S, H, D).transpose(0, 2, 1, 3), start)."""
    S = qb.shape[1]
    rt, _ = FA.rope_range(rope, start, S)
    return KN._kern(None, "kyojin_pf_q", "q rt", "out", _Q_ROPE, "")(inputs=[qb, rt], template=[("T", qb.dtype), ("H", H), ("S", S), ("D", D), ("RD", rope.dims), ("NH", NH)], grid=(64 * H // NH, S * NH, 1), threadgroup=(64, NH, 1),
                   output_shapes=[(1, H, S, D)], output_dtypes=[qb.dtype])[0]


def o_rope_inv(o: mx.array, rope, start: int, G: int) -> mx.array:
    """o [1, H, S, D] (attention out) -> [1, G, S, (H / G) * D] = rope(o, start, inverse=True).reshape(1, G, H / G, S, D).transpose(0, 1, 3, 2, 4).flatten(-2)."""
    _, H, S, D = o.shape
    _, it = FA.rope_range(rope, start, S)
    return KN._kern(None, "kyojin_pf_o", "ao rt", "out", _O_ROPE, "")(inputs=[o, it], template=[("T", o.dtype), ("H", H), ("S", S), ("D", D), ("RD", rope.dims), ("G", G), ("NH", NH)], grid=(64 * H // NH, S * NH, 1), threadgroup=(64, NH, 1),
                   output_shapes=[(1, G, S, H // G * D)], output_dtypes=[o.dtype])[0]


# ---------------------------------------------------------------------------------------------------------- wo_a on prompt rows: inverse rope + fp8 round trip + rot in one kernel
_FQ8 = r"""
    {
        float am = metal::max(metal::max(metal::abs(XV.x), metal::abs(XV.y)), metal::max(metal::abs(XV.z), metal::abs(XV.w)));
        am = metal::max(am, simd_shuffle_xor(am, 1));
        am = metal::max(am, simd_shuffle_xor(am, 2));
        am = metal::max(am, simd_shuffle_xor(am, 4));
        am = metal::max(am, 1e-4f);
        const uint amb = as_type<uint>(am * (1.0f / 448.0f));
        const float fq_scale = as_type<float>(((amb >> 23) + ((amb & 0x7fffff) != 0 ? 1u : 0u)) << 23);
FQ8_ELEMS
    }
"""
_FQ8_ELEM = r"""        { const float q = metal::clamp(XV.C / fq_scale, -448.0f, 448.0f);
          const uint qb = as_type<uint>(metal::abs(q));
          const float step = as_type<float>(uint(metal::max(int(qb >> 23) - 3, 118)) << 23);
          XV.C = float(half((metal::rint(q / step) * step) * fq_scale)); }
"""


def _fq8(var: str) -> str:
    return _FQ8.replace("FQ8_ELEMS", "".join(_FQ8_ELEM.replace(".C", f".{c}") for c in "xyzw")).replace("XV", var)


def _rope4(table: str) -> str:
    """The rope tail of 4 lanes' dims d .. d + 3 of row s, rounded to fp16 (xv, in place)."""
    return f"""    if (d >= D - RD) {{
        const uint p0 = (d - (D - RD)) / 2;
        const float c0 = {table}[ulong(s) * RD + 2 * p0], s0 = {table}[ulong(s) * RD + 2 * p0 + 1], c1 = {table}[ulong(s) * RD + 2 * p0 + 2], s1 = {table}[ulong(s) * RD + 2 * p0 + 3];
        const float a = xv.x, b = xv.y, c = xv.z, e = xv.w;
        xv = float4(float(half(a * c0 - b * s0)), float(half(a * s0 + b * c0)), float(half(c * c1 - e * s1)), float(half(c * s1 + e * c1)));
    }}
"""


def _fin4(width: str, svh: str) -> str:
    """One 128-column block of a dense EXL3 finalize (one fp16 partial per row of `width` columns): H128 / sqrt(128) * svh -> xv, rounded to fp16."""
    return f"""    float4 acc = float4(0.0f);
    acc += float4(*((const device half4*)(part + ulong(s) * {width} + blk * 128 + lane * 4)));
    float v0 = acc.x, v1 = acc.y, v2 = acc.z, v3 = acc.w;
BUTTERFLY
    const float4 sv = float4(*((const device half4*)({svh} + blk * 128 + lane * 4)));
    const float4 o4 = float4(v0, v1, v2, v3) * RSQRT * sv;
    float4 xv = float4(half4(o4));
"""


_ROT_ATT = r"""
    // xh[g, s] = H128(fq(rope_inv(o[g * HG + hl, s, :])) * suh_g) / sqrt(128) for the 8 heads hl of group g, row s: one simdgroup per 128-block (4 lanes-worth of 4 dims), the
    // attention output read in place ([H, S, D]); the stock chain is inverse rope -> reshape / transpose -> fp8 round trip -> rot (kernels._ROT_V1) per group.
    const uint lane = thread_index_in_simdgroup;
    const uint blk = threadgroup_position_in_grid.x * 4 + simdgroup_index_in_threadgroup;
    const uint s = threadgroup_position_in_grid.y, g = threadgroup_position_in_grid.z;
    const uint S = params[0], tc = params[1];
    if (blk >= IN / 128) return;
    const uint hl = blk / (D / 128), d = (blk % (D / 128)) * 128 + lane * 4;
    const uint c = s / tc, ls = s - c * tc;                                  // launch group of the row and its row in the group
    const uint rows = (c + 1) * tc <= S ? tc : S - c * tc;
    const device half* oc = (c == 0 ? o0 : c == 1 ? o1 : c == 2 ? o2 : c == 3 ? o3 : c == 4 ? o4 : c == 5 ? o5 : c == 6 ? o6 : o7);
    float4 xv = float4(*((const device half4*)(oc + ((ulong(g * HG + hl)) * rows + ls) * D + d)));
""" + _rope4("it") + r"""FQ8_XV
    const float4 sv = float4(*((const device half4*)(suh + g * IN + blk * 128 + lane * 4)));
    float v0 = xv.x * sv.x, v1 = xv.y * sv.y, v2 = xv.z * sv.z, v3 = xv.w * sv.w;
BUTTERFLY
    *((device half4*)(xh + (ulong(g) * S + s) * IN + blk * 128 + lane * 4)) = half4(float4(v0, v1, v2, v3) * RSQRT);
"""
_FIN_ATT = r"""
    // out[s, g * R + c] = fq(H128(inner_g[s]) / sqrt(128) * svh_g): the group axis folded into the columns, the fp8 round trip of the wo_b input in the same pass
    const uint lane = thread_index_in_simdgroup;
    const uint blk = threadgroup_position_in_grid.x * 4 + simdgroup_index_in_threadgroup;
    const uint s = threadgroup_position_in_grid.y, g = threadgroup_position_in_grid.z;
    if (blk >= R / 128) return;
    const device half* part = PICK;
""" + _fin4("R", "svh + g * R") + r"""FQ8_XV
    *((device half4*)(out + ulong(s) * G * R + g * R + blk * 128 + lane * 4)) = half4(xv);
"""


@functools.lru_cache(maxsize=None)
def _k4(name: str):
    from . import metal_src as S
    if name == "rot":
        src = _ROT_ATT.replace("FQ8_XV", _fq8("xv")).replace("BUTTERFLY", S._BUTTERFLY).replace("RSQRT", S.RSQRT_HAD)
        return KN._kern(None, "kyojin_pf_rot_att", [f"o{i}" for i in range(8)] + ["it", "suh", "params"], "xh", src, S.HEADER)
    pick = "(g == 0 ? p0 : g == 1 ? p1 : g == 2 ? p2 : g == 3 ? p3 : g == 4 ? p4 : g == 5 ? p5 : g == 6 ? p6 : p7)"
    src = _FIN_ATT.replace("PICK", pick).replace("FQ8_XV", _fq8("xv")).replace("BUTTERFLY", S._BUTTERFLY).replace("RSQRT", S.RSQRT_HAD)
    return KN._kern(None, "kyojin_pf_fin_att", [f"p{i}" for i in range(8)] + ["svh"], "out", src, S.HEADER)


def _o_shape(o):
    """(1, H, S, D) of the attention output, an array [1, H, S, D] or the list of launch-group outputs [H, rows, D]."""
    if isinstance(o, list):
        return (1, o[0].shape[0], sum(c.shape[1] for c in o), o[0].shape[2])
    return o.shape


def _inner_lin(g):
    return g.inner if hasattr(g, "inner") else g


def _partials(lin, xh):
    """the products of rotated rows, before the output transform the kernels below fold their own work into"""
    return lin.products(xh, lin.recon(xh.shape[0], False))[0]


def wo_a_ok(ml, o) -> bool:
    """`ml` an Exl3MultiLinear / MlxExl3MultiLinear with 8 groups, o [1, H, S, D] fp16 attention output (D = 512): rows above the fused-dense crossover."""
    from . import exl3_linear as EL
    shp = _o_shape(o)
    g0 = _inner_lin(ml.groups[0]) if getattr(ml, "groups", None) else None
    return (g0 is not None and isinstance(g0, EL.Exl3Linear) and getattr(ml, "fq_in", False)
            and getattr(ml, "num_groups", 0) == KG.O_GROUPS
            and (o[0] if isinstance(o, list) else o).dtype == mx.float16 and len(shp) == 4 and shp[0] == 1 and shp[-1] == KG.HEAD_DIM
            and shp[1] % KG.O_GROUPS == 0 and shp[1] // KG.O_GROUPS * KG.HEAD_DIM == ml.in_features
            and ml.in_features % 128 == 0 and ml.out_features % 128 == 0 and g0.prompt_decodes(shp[2]))


def wo_a_prompt(ml, o: mx.array, rope, start: int) -> mx.array:
    """fq(wo_a(fq(rope_inv(o) regrouped)) regrouped) for the prompt rows of `o` [1, H, S, D]: [1, S, G * R], the wo_b input. Bit-identical to the stock chain
    (inverse rope, regroup, fp8 round trip, per-group dense EXL3 linear, stack, regroup, fp8 round trip)."""
    _, H, S, D = _o_shape(o)
    G, IN, R = ml.num_groups, ml.in_features, ml.out_features
    parts = o if isinstance(o, list) else [o.squeeze(0)]
    tc = parts[0].shape[1]
    assert len(parts) <= 8 and all(c.shape[1] == tc for c in parts[:-1])
    parts = parts + [parts[0]] * (8 - len(parts))
    lins = [_inner_lin(g) for g in ml.groups]
    st = ml.__dict__.get("_pf_stack")
    if st is None:
        st = ml.__dict__["_pf_stack"] = (mx.stack([g._suh.astype(mx.float16) for g in lins]), mx.stack([g._svh.astype(mx.float16) for g in lins]))
    suh, svh = st
    _, it = FA.rope_range(rope, start, S)
    params = mx.array([S, tc], dtype=mx.uint32)
    xh = _k4("rot")(inputs=parts + [it, suh, params], template=[("IN", IN), ("D", D), ("RD", rope.dims), ("HG", H // G)], grid=(-(-(IN // 128) // 4) * 128, S, G), threadgroup=(128, 1, 1),
                    output_shapes=[(G, S, IN)], output_dtypes=[mx.float16])[0]
    inner = [_partials(lin, xh[g:g + 1].squeeze(0)) for g, lin in enumerate(lins)]          # a slice is a view, an integer index copies the rows
    return _k4("fin")(inputs=inner + [svh], template=[("R", R), ("G", G)], grid=(-(-(R // 128) // 4) * 128, S, G), threadgroup=(128, 1, 1),
                      output_shapes=[(1, S, G * R)], output_dtypes=[mx.float16])[0]


# ---------------------------------------------------------------------------------------------------------- wq_b on prompt rows: finalize with the rope tail, written as [H, S, D]
_FIN_Q = r"""
    // q[h, s, :] = rope(H128(inner[s, 128-blocks of head h]) / sqrt(128) * svh): the finalize of the dense EXL3 linear (kernels._FINAL_V1, one k-block, fp16 partials) with the rope tail
    // of the head applied to its fp16 result and the output laid out [H, S, D] (the stock chain: finalize, reshape / transpose, rope)
    const uint lane = thread_index_in_simdgroup;
    const uint blk = threadgroup_position_in_grid.x * 4 + simdgroup_index_in_threadgroup;
    const uint s = threadgroup_position_in_grid.y;
    const uint N = H * D;
    if (blk * 128 >= N) return;
""" + _fin4("N", "svh") + r"""    const uint h = blk / (D / 128), d = (blk % (D / 128)) * 128 + lane * 4;
""" + _rope4("rt") + r"""    *((device half4*)(q + (ulong(h) * S + s) * D + d)) = half4(xv);
"""


@functools.lru_cache(maxsize=None)
def _k5():
    from . import metal_src as S
    src = _FIN_Q.replace("BUTTERFLY", S._BUTTERFLY).replace("RSQRT", S.RSQRT_HAD)
    return KN._kern(None, "kyojin_pf_fin_q", "part svh rt", "q", src, S.HEADER)


def wq_b_ok(lin, x: mx.array, H: int, D: int) -> bool:
    """`lin` a plain Exl3Linear (or an Exl3MlxLinear wrapper around one) whose prompt rows run the dense decode + fp16 matmul + finalize path of Exl3Linear._dense (fq8 folded in the rot)."""
    from . import exl3_linear as EL
    lin = _inner_lin(lin)
    S = x.shape[1] if x.ndim == 3 and x.shape[0] == 1 else 0
    return (type(lin) is EL.Exl3Linear and x.dtype == mx.float16 and x.ndim == 3 and x.shape[0] == 1 and D == KG.HEAD_DIM
            and lin.out_features == H * D and lin.in_features % 128 == 0 and lin._bias is None and lin.out_dtype == mx.float16
            and lin.prompt_decodes(S))


def wq_b_rope(lin, x: mx.array, rope, start: int, H: int, D: int) -> mx.array:
    """x [1, S, in] (fp16 q latent) -> [1, H, S, D] = rope(lin(x, fq8=True).reshape(1, S, H, D).transpose(0, 2, 1, 3), start), bit for bit."""
    lin = _inner_lin(lin)
    S = x.shape[1]
    inner = _partials(lin, lin._rotate(x.reshape(S, -1), True))
    rt, _ = FA.rope_range(rope, start, S)
    return _k5()(inputs=[inner, lin._svh if lin._svh.dtype == mx.float16 else lin._svh.astype(mx.float16), rt], template=[("H", H), ("D", D), ("RD", rope.dims), ("S", S)],
                 grid=(-(-(H * D // 128) // 4) * 128, S, 1), threadgroup=(128, 1, 1), output_shapes=[(1, H, S, D)], output_dtypes=[mx.float16])[0]
