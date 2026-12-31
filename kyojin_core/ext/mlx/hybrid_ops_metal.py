# SPDX-License-Identifier: MIT
"""Generic fused Metal kernels for looped-hybrid / MoE / RelBias-GQA ops on MLX GPU:
- `relbias_mask_metal`: single-launch transposed `[1, nh, qt, S+1]` additive SDPA mask + sink
- `rms_cat_metal` + `loop_gate_metal`: fused loop-control norm+concat and gated tanh blend
- `moe_glu_metal`: single-launch factor + interleaved/concat split + SiTU / SwiGLU + cast
All kernels work for T=1..4096 and inside `mx.compile`."""
from __future__ import annotations

import mlx.core as mx

from . import kernels as KN

_DT = {mx.float32: "f", mx.float16: "h", mx.bfloat16: "b"}
_OUT_CTYPE = {mx.float32: "float", mx.float16: "half", mx.bfloat16: "bfloat16_t"}


def enabled() -> bool:
    """Tests switch the fused kernels off here to run the array-op reference."""
    return True


def _types(ins) -> str:
    return "".join([_DT.get(a.dtype, "i") for a in ins])


_KERNS: dict = {}


def _launch(key: tuple, build, ins: list, grid: tuple, tgx: int, shapes: list, dtypes: list):
    """One kernel of this module (no header). `build` -> (name, inputs, outputs, template, substitutions) runs on a miss only: a launch formats no string."""
    kern = _KERNS.get(key)
    if kern is None:
        name, names, outs, text, subs = build()
        for _ in range(2):                                          # a filled-in line may hold placeholders of its own
            for k, v in subs.items():
                text = text.replace(f"__{k}__", str(v))
        kern = _KERNS[key] = KN._kern(key, name, names, outs, text, "")
    return kern(inputs=ins, grid=grid, threadgroup=(tgx, 1, 1), output_shapes=shapes, output_dtypes=dtypes)


def _wide(n: int) -> int:
    """Threadgroup width of a 1-D sweep over n elements: n rounded up to 32, between 32 and 256, at most n."""
    return min(256, max(32, ((n + 31) // 32) * 32), n)


_TOT = r"""    const float s = simd_sum(acc);
    if (ln == 0) tg[sg] = s;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float tot = 0.0f;
    for (uint g = 0; g < __NSG__; ++g) tot += tg[g];
"""
_LANES = r"""    const uint sg = simdgroup_index_in_threadgroup;
    const uint ln = thread_index_in_simdgroup;
"""


# ------------------------------------------------------------------ 3. relbias_mask_metal (SDPA additive mask + sink)
_RELBIAS_MASK_SRC = r"""
    const uint j = thread_position_in_grid.x;
    const uint qh = thread_position_in_grid.y;
    const uint S = kpos_shape[0];
    const uint QT = posf_shape[0];
    const uint S1 = S + 1;
    if (j >= S1 || qh >= QT * uint(__NH__)) return;
    const uint h = qh / QT;
    const uint q = qh - h * QT;
    const ulong out_idx = (ulong(h) * QT + q) * S1 + j;
    if (j == S) {
        mask[out_idx] = static_cast<__OUT_T__>(float(sinks[ulong(q) * uint(__NH__) + h]));
        return;
    }
    const float dist = float(posf[q]) - float(kpos[j]);
    if (dist < 0.0f || (!__GLOB__ && __WIN__ > 0 && dist >= float(__WIN__))) {
        mask[out_idx] = static_cast<__OUT_T__>(-INFINITY);
        return;
    }
    float val = 0.0f;
    if (dist < float(__EXT__)) {
        const uint di = uint(dist);
        val = float(tab[(ulong(q) * uint(__NH__) + h) * uint(__EXT__) + di]);
    }
    mask[out_idx] = static_cast<__OUT_T__>(val);
"""


def relbias_mask_metal(tab: mx.array, sinks: mx.array, posf: mx.array, kpos: mx.array, *, n_head: int, ext: int, glob: bool, window: int, out_dtype) -> mx.array:
    """Single-launch fused SDPA additive mask + dummy-sink entry in `[1, n_head, qt_len, S + 1]` layout."""
    qt, S = int(posf.shape[0]), int(kpos.shape[0])
    ins = [tab, sinks, posf, kpos]
    nh, ext, glob, win, dts = int(n_head), int(ext), bool(glob), int(window or 0), _types(ins)

    def build():
        out_t = _OUT_CTYPE[out_dtype]
        return (f"kyojin_relbias_h{nh}_e{ext}_g{int(glob)}_w{win}_{out_t}_{dts}", "tab sinks posf kpos", "mask", _RELBIAS_MASK_SRC,
                dict(OUT_T=out_t, NH=nh, EXT=ext, GLOB=int(glob), WIN=win))

    return _launch(("relbias_mask", nh, ext, glob, win, out_dtype, dts), build, ins, (S + 1, qt * nh, 1), _wide(S + 1), [(1, nh, qt, S + 1)], [out_dtype])[0]


# ------------------------------------------------------------------ 4. loop_control (rms_cat + loop_gate)
_RMS_CAT_SRC = r"""
    const uint row = threadgroup_position_in_grid.x;
    const uint lid = thread_position_in_threadgroup.x;
""" + _LANES + r"""    const uint T = cur_shape[0];
    const uint D = cur_shape[1];
    const uint side = row / T;
    const uint t = row - side * T;
    threadgroup float tg[8];
    float acc = 0.0f;
    for (uint d = lid; d < D; d += 256) {
        const float v = (side == 0) ? float(cur[ulong(t) * D + d]) : float(msg[ulong(t) * D + d]);
        acc += v * v;
    }
""" + _TOT + r"""    const float inv = 1.0f / metal::precise::sqrt(tot / float(D) + float(__EPS__));
    const ulong obase = ulong(t) * (2 * D) + ulong(side) * D;
    for (uint d = lid; d < D; d += 256) {
        const float v = (side == 0) ? float(cur[ulong(t) * D + d]) : float(msg[ulong(t) * D + d]);
        out[obase + d] = static_cast<__OUT_T__>(v * inv);
    }
"""

_LOOP_GATE_SRC = r"""
    const uint d = thread_position_in_grid.x;
    const uint t = thread_position_in_grid.y;
    const uint T = cur_shape[0];
    const uint D = cur_shape[1];
    if (d >= D || t >= T) return;
    const ulong idx = ulong(t) * D + d;
    const ulong gf_base = ulong(t) * (2 * D);
    const float c = float(cur[idx]);
    const float m = float(msg[idx]);
    const float g = metal::tanh(float(gf[gf_base + d]));
    const float f = metal::tanh(float(gf[gf_base + D + d]));
    out[idx] = static_cast<__OUT_T__>((1.0f - f) * c + g * m);
"""


def rms_cat_metal(cur: mx.array, msg: mx.array, eps: float, out_dtype) -> mx.array:
    """Single-launch unweighted RMSNorm(cur) || RMSNorm(msg) -> [T, 2*D] in out_dtype."""
    T, D = int(cur.shape[0]), int(cur.shape[1])
    dts = _types([cur, msg])

    def build():
        out_t = _OUT_CTYPE[out_dtype]
        return f"kyojin_rms_cat_{out_t}_{dts}", "cur msg", "out", _RMS_CAT_SRC, dict(EPS=repr(float(eps)), OUT_T=out_t, NSG="8")

    return _launch(("rms_cat", float(eps), out_dtype, dts), build, [cur, msg], (256 * 2 * T, 1, 1), 256, [(T, 2 * D)], [out_dtype])[0]


def loop_gate_metal(cur: mx.array, msg: mx.array, gf: mx.array) -> mx.array:
    """Single-launch ((1 - tanh(f)) * cur + tanh(g) * msg) from merged gf=[g, f] [T, 2*D] -> [T, D]."""
    T, D = int(cur.shape[0]), int(cur.shape[1])
    dts = _types([cur, msg, gf])

    def build():
        out_t = _OUT_CTYPE[cur.dtype]
        return f"kyojin_loop_gate_{out_t}_{dts}", "cur msg gf", "out", _LOOP_GATE_SRC, dict(OUT_T=out_t)

    return _launch(("loop_gate", cur.dtype, dts), build, [cur, msg, gf], (D, T, 1), _wide(D), [(T, D)], [cur.dtype])[0]


_LOOP_GATE_RMS_SRC = r"""
    const uint t = threadgroup_position_in_grid.x;
    const uint lid = thread_position_in_threadgroup.x;
""" + _LANES + r"""    const ulong base = ulong(t) * uint(__D__);
    const ulong gf_base = ulong(t) * (2u * uint(__D__));
    threadgroup float tg[8];
    float vals[__R__];
    float acc = 0.0f;
    for (uint rr = 0; rr < uint(__R__); ++rr) {
        const uint d = lid + rr * 256u;
        if (d < uint(__D__)) {
            const float c = float(cur[base + d]);
            const float m = float(msg[base + d]);
            const float g = metal::tanh(float(gf[gf_base + d]));
            const float f = metal::tanh(float(gf[gf_base + uint(__D__) + d]));
            const float v = float(static_cast<__CUR_T__>((1.0f - f) * c + g * m));
            vals[rr] = v;
            acc += v * v;
        }
    }
""" + _TOT + r"""    const float inv = 1.0f / metal::precise::sqrt(tot * __INV_D__ + float(__EPS__));
    for (uint rr = 0; rr < uint(__R__); ++rr) {
        const uint d = lid + rr * 256u;
        if (d < uint(__D__)) {
            out[base + d] = static_cast<__OUT_T__>(vals[rr] * inv * float(nw[d]));
        }
    }
"""


def loop_gate_rmsnorm_metal(cur: mx.array, msg: mx.array, gf: mx.array, norm_w: mx.array, eps: float, out_dtype=None) -> mx.array:
    """Single-launch loop_gate + RMSNorm * norm_w -> [T, D] (D <= 4096)."""
    T, D = int(cur.shape[0]), int(cur.shape[1])
    odt = out_dtype or cur.dtype
    ins = [cur, msg, gf, norm_w]
    dts = _types(ins)

    def build():
        cur_t, out_t = _OUT_CTYPE[cur.dtype], _OUT_CTYPE[odt]
        etag = f"{float(eps):.6g}".replace("-", "m").replace("+", "p").replace(".", "d")
        return (f"kyojin_lgr_d{D}_e{etag}_{cur_t}_{out_t}_{dts}", "cur msg gf nw", "out", _LOOP_GATE_RMS_SRC,
                dict(D=D, R=(D + 255) // 256, INV_D=f"{1.0 / D!r}f", EPS=repr(float(eps)), CUR_T=cur_t, OUT_T=out_t, NSG="8u"))

    return _launch(("loop_gate_rms", D, float(eps), cur.dtype, odt, dts), build, ins, (256 * T, 1, 1), 256, [(T, D)], [odt])[0]


# ------------------------------------------------------------------ 5. moe_glu_metal (MoE prefill activation)
_MOE_GLU_SRC = r"""
    const uint j = thread_position_in_grid.x;
    const uint n = thread_position_in_grid.y;
    const uint N = gu_shape[0];
    const uint FF = gu_shape[1] >> 1;
    if (j >= FF || n >= N) return;
    const ulong base = ulong(n) * (2 * FF);
    float g = __LOAD_G__;
    float u = __LOAD_U__;
    __APPLY_FAC__
    float h;
    __ACT_EXPR__
    out[ulong(n) * FF + j] = static_cast<__OUT_T__>(h);
"""


def moe_glu_metal(gu: mx.array, idx: mx.array, factor: mx.array | None, *, act: str, interleaved: bool, beta: float, lbeta: float, clamp: float, out_dtype) -> mx.array:
    """Single-launch MoE GLU (factor + interleaved/concat split + SiTU/SwiGLU + cast) -> [N, 1, ff]."""
    N = int(gu.shape[0])
    gu2 = gu.reshape(N, -1)
    ff = int(gu2.shape[1]) // 2
    has_fac = factor is not None
    ins = [gu2, idx.astype(mx.uint32), factor.astype(mx.float32)] if has_fac else [gu2]
    dts = _DT[gu2.dtype] + ("u" if has_fac else "")

    def build():
        out_t = _OUT_CTYPE[out_dtype]
        if act == "situ":
            g_part = f"({float(beta)!r}f * metal::tanh(g * {1.0 / float(beta)!r}f)) * (1.0f / (1.0f + metal::exp(-g)))"
            u_part = f"({float(lbeta)!r}f * metal::tanh(u * {1.0 / float(lbeta)!r}f))" if lbeta > 0 else "u"
            act_expr = f"h = ({g_part}) * ({u_part});"
        else:
            cl = f"g = metal::min(g, {float(clamp)!r}f); u = metal::clamp(u, {-float(clamp)!r}f, {float(clamp)!r}f);" if clamp > 0 else ""
            act_expr = f"{cl} h = (g / (1.0f + metal::exp(-g))) * u;"
        subs = dict(LOAD_G="float(gu[base + 2 * j])" if interleaved else "float(gu[base + j])",
                    LOAD_U="float(gu[base + 2 * j + 1])" if interleaved else "float(gu[base + FF + j])",
                    APPLY_FAC="const float fac = float(factor[uint(idx[n])]); g *= fac; u *= fac;" if has_fac else "",
                    ACT_EXPR=act_expr, OUT_T=out_t)
        return (f"kyojin_moeglu_{act}_{'i' if interleaved else 'c'}_{'f' if has_fac else 'n'}_{out_t}_{dts}", "gu idx factor" if has_fac else "gu", "out",
                _MOE_GLU_SRC, subs)

    out = _launch(("moe_glu", act, bool(interleaved), has_fac, float(beta), float(lbeta), float(clamp), out_dtype, dts), build,
                  ins, (ff, N, 1), _wide(ff), [(N, ff)], [out_dtype])[0]
    return out[:, None, :]
