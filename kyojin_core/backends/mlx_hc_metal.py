"""Fused Metal kernels (mx.fast.metal_kernel) for gated hyper-connection ops on MLX:
- hc_gated_mix: grouped (1 + w) RMSNorm + low-rank SiLU down / sigmoid up stream mix (+ optional 2 * sigmoid inject)
"""
from __future__ import annotations

from kyojin_core.ext.mlx import kernels as KN
from kyojin_core.ext.mlx import metal_nax as NX
from kyojin_core.ext.mlx import gpu_port_glue as _GG       # the grouped norm is `portable_hc_norm_core`, the one the cuda / hip ext runs


def _mx():
    import mlx.core as mx
    return mx


from kyojin_core.backends.common import make_metal_gpu_flag

enabled = make_metal_gpu_flag(_mx)


# ---------------------------------------------------------------------------
# hc_gated_mix kernels:
#    (a) gpu_port_glue.hc_norm (portable_hc_norm_core): grouped (1 + w) RMSNorm -> (n32 [T, hc, D] f32 | rms factors [T*hc], nf [T, hc*D] X)
#    (b) _DOWN_INJ_SRC:  fused down + optional inject GEMV + /hc + SiLU / 2*sigmoid (T <= 8, dense)
#    (c) _UP_COMB_SRC:   fused up GEMV + sigmoid * n32 + mean_h -> mixed [T, D] (T <= 8, dense)
#    (d) _SILU_DIV_SRC / _COMB_EPI_SRC / _INJ_ACT_SRC: hybrid epilogues (prefill T > 8 or quantized weights)
# ---------------------------------------------------------------------------
_SIMD_HDR = "#include <metal_simdgroup>\n"

# down-GEMV preamble (row block / lane ids, early-out) and per-row weight pointers: shared by both down kernels
_DI_PRE = """
    const uint row0 = threadgroup_position_in_grid.x * NR;
    const uint lid = thread_position_in_threadgroup.x;
    const uint sg = lid >> 5;
    const uint lane = lid & 31;
    const uint total_rows = R + (HAS_INJ ? HC : 0);
    if (row0 >= total_rows) return;
"""
_DI_WP = """
    const device W* wp[NR];
    for (uint r = 0; r < NR; ++r) {
        uint row = row0 + r;
        if (row >= total_rows) row = total_rows - 1;
        wp[r] = (HAS_INJ && row >= R) ? (inj_w + (ulong)(row - R) * K) : (down_w + (ulong)row * K);
    }
"""
# the number of rows is read from the operand's shape, never a template: a template would build a new pipeline inside the request for every new prompt length
# elementwise epilogue head: flat index, bounds guard, z = inp / hc
_ACT_PRE = """
    const uint i = thread_position_in_grid.x;
    if (i >= uint(inp_shape[0])) return;
    const float z = float(inp[i]) * (1.0f / float(HC));
"""
# vectorised comb epilogue: (t, 4-wide d) from the flat id + zeroed accumulator, and the store of acc / hc
_CE_PRE = """
    const uint D4 = D / 4;
    const uint gid = thread_position_in_grid.x;
    const uint t = gid / D4;
    const uint d4 = (gid - t * D4) * 4;
    if (t >= uint(up_g_shape[0])) return;
    float4 acc = 0.0f;
"""
_CE_POST = """
    *(device vec<X, 4>*)(mixed + (ulong)t * D + d4) = vec<X, 4>(acc * (1.0f / float(HC)));
"""

_DOWN_INJ_SRC = _DI_PRE + _DI_WP + """
    float acc[NR][TT];
    for (uint r = 0; r < NR; ++r)
        for (uint t = 0; t < TT; ++t) acc[r][t] = 0.0f;

    if (K % 4 == 0) {
        const uint step = (TG_SG * 32) * 8;
        const uint K8 = (K / 8) * 8;
        for (uint k = lid * 8; k < K8; k += step) {
            float4 w0[NR], w1[NR];
            for (uint r = 0; r < NR; ++r) {
                w0[r] = float4(*(const device vec<W, 4>*)(wp[r] + k));
                w1[r] = float4(*(const device vec<W, 4>*)(wp[r] + k + 4));
            }
            for (uint t = 0; t < TT; ++t) {
                const ulong xb = (ulong)t * K + k;
                float4 x0 = float4(*(const device vec<X, 4>*)(nf + xb));
                float4 x1 = float4(*(const device vec<X, 4>*)(nf + xb + 4));
                for (uint r = 0; r < NR; ++r) acc[r][t] += dot(x0, w0[r]) + dot(x1, w1[r]);
            }
        }
        for (uint k = K8 + lid; k < K; k += TG_SG * 32) {
            float wv[NR];
            for (uint r = 0; r < NR; ++r) wv[r] = float(wp[r][k]);
            for (uint t = 0; t < TT; ++t) {
                float xv = float(nf[(ulong)t * K + k]);
                for (uint r = 0; r < NR; ++r) acc[r][t] += xv * wv[r];
            }
        }
    } else {
        for (uint k = lid; k < K; k += TG_SG * 32) {
            float wv[NR];
            for (uint r = 0; r < NR; ++r) wv[r] = float(wp[r][k]);
            for (uint t = 0; t < TT; ++t) {
                float xv = float(nf[(ulong)t * K + k]);
                for (uint r = 0; r < NR; ++r) acc[r][t] += xv * wv[r];
            }
        }
    }

    threadgroup float red[TG_SG * NR * TT];
    for (uint r = 0; r < NR; ++r) {
        for (uint t = 0; t < TT; ++t) {
            float s = simd_sum(acc[r][t]);
            if (lane == 0) red[(sg * NR + r) * TT + t] = s;
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (lid < NR * TT) {
        const uint r = lid / TT;
        const uint t = lid - r * TT;
        const uint row = row0 + r;
        if (row < total_rows) {
            float tot = 0.0f;
            for (uint q = 0; q < TG_SG; ++q) tot += red[(q * NR + r) * TT + t];
            const float z = tot * (1.0f / float(HC));
            const float sig = 1.0f / (1.0f + exp(-z));
            if (HAS_INJ && row >= R) {
                inj_out[(ulong)t * HC + (row - R)] = static_cast<X>(2.0f * sig);
            } else {
                mix_out[(ulong)t * R + row] = static_cast<X>(z * sig);
            }
        }
    }
"""

# how the one-row launch below reads value d of stream h, 4 at once or one: as stored, or the residual x + post * out of the block before (portable_hc_residual_core's
# fma and saturating cast), which group 0 then stores to xs
_STREAM_READ = """
#define S4(h, d) (*(const device vec<X, 4>*)(x + (ulong)(h) * D + (d)))
#define S1(h, d) (x[(ulong)(h) * D + (d)])
#define STORE(i, v)
"""
_STREAM_RES = """
#define SAT(v) (is_same_v<X, half> ? clamp(v, -65504.0f, 65504.0f) : (v))
#define S4(h, d) vec<X, 4>(SAT(fma(float4(float(post[h])), float4(*(const device vec<O, 4>*)(out_ + (d))), float4(*(const device vec<X, 4>*)(x + (ulong)(h) * D + (d))))))
#define S1(h, d) static_cast<X>(SAT(fma(float(post[h]), float(out_[d]), float(x[(ulong)(h) * D + (d)]))))
#define STORE(i, v) xs[i] = v
"""
_DOWN_INJ_NORM_SRC = _DI_PRE + """
    // T == 1: streamwise RMSNorm on the fly; every thread accumulates all HC streams in registers in one pass,
    // then one warp reduction + one barrier (2 barriers total instead of per-stream barriers);
    // group 0 also writes n32 [1, HC, D] fp32 for the up+combine kernel.
    threadgroup float inv_sh[HC];
    threadgroup float red_all[HC * TG_SG];
    float s_h[HC];
    for (uint h = 0; h < HC; ++h) s_h[h] = 0.0f;
    if (D % 4 == 0) {
        for (uint d = lid * 4; d < D; d += TG_SG * 32 * 4) {
            for (uint h = 0; h < HC; ++h) {
                float4 xv = float4(S4(h, d));
                s_h[h] += dot(xv, xv);
            }
        }
    } else {
        for (uint d = lid; d < D; d += TG_SG * 32) {
            for (uint h = 0; h < HC; ++h) {
                float xv = float(S1(h, d));
                s_h[h] += xv * xv;
            }
        }
    }
    for (uint h = 0; h < HC; ++h) {
        float s = simd_sum(s_h[h]);
        if (lane == 0) red_all[sg * HC + h] = s;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (lid < HC) {
        float tot = 0.0f;
        for (uint q = 0; q < TG_SG; ++q) tot += red_all[q * HC + lid];
        inv_sh[lid] = rsqrt(tot / float(D) + eps_[0]);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
""" + _DI_WP + """
    float acc[NR];
    for (uint r = 0; r < NR; ++r) acc[r] = 0.0f;

    if (D % 8 == 0) {
        const uint step = (TG_SG * 32) * 8;
        for (uint k = lid * 8; k < K; k += step) {
            const uint h = k / D;
            const uint d = k - h * D;
            const float inv = inv_sh[h];
            float4 x0 = float4(S4(h, d));
            float4 x1 = float4(S4(h, d + 4));
            float4 n0 = float4(*(const device vec<N, 4>*)(norm_ + k));
            float4 n1 = float4(*(const device vec<N, 4>*)(norm_ + k + 4));
            vec<X, 4> q0 = vec<X, 4>(x0 * inv * (1.0f + n0));
            vec<X, 4> q1 = vec<X, 4>(x1 * inv * (1.0f + n1));
            float4 y0 = float4(q0);
            float4 y1 = float4(q1);
            for (uint r = 0; r < NR; ++r) {
                float4 w0 = float4(*(const device vec<W, 4>*)(wp[r] + k));
                float4 w1 = float4(*(const device vec<W, 4>*)(wp[r] + k + 4));
                acc[r] += dot(y0, w0) + dot(y1, w1);
            }
        }
    } else {
        for (uint k = lid; k < K; k += TG_SG * 32) {
            const uint h = k / D;
            const float y = float(static_cast<X>(float(S1(h, k - h * D)) * inv_sh[h] * (1.0f + float(norm_[k]))));
            for (uint r = 0; r < NR; ++r) acc[r] += y * float(wp[r][k]);
        }
    }

    threadgroup float red2[TG_SG * NR];
    for (uint r = 0; r < NR; ++r) {
        float s = simd_sum(acc[r]);
        if (lane == 0) red2[sg * NR + r] = s;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (lid < NR) {
        const uint r = lid;
        const uint row = row0 + r;
        if (row < total_rows) {
            float tot = 0.0f;
            for (uint q = 0; q < TG_SG; ++q) tot += red2[q * NR + r];
            const float z = tot * (1.0f / float(HC));
            const float sig = 1.0f / (1.0f + exp(-z));
            if (HAS_INJ && row >= R) {
                inj_out[row - R] = static_cast<X>(2.0f * sig);
            } else {
                mix_out[row] = static_cast<X>(z * sig);
            }
        }
    }
    if (threadgroup_position_in_grid.x == 0) {
        for (uint h = 0; h < HC; ++h) {
            const ulong xb = (ulong)h * D;
            for (uint d = lid; d < D; d += TG_SG * 32) {
                const X v = S1(h, d);
                STORE(xb + d, v);
                n32[xb + d] = float(v) * inv_sh[h] * (1.0f + float(norm_[xb + d]));
            }
        }
    }
"""

_UP_COMB_SRC = """
    const uint d = thread_position_in_grid.x >> 5;
    const uint lane = thread_position_in_grid.x & 31;
    if (d >= D) return;

    // One warp per output d: stream the mix row once and accumulate every stream's
    // up row in registers (the per-stream loop read mix HC times before).
    float dot_t[HC][TT];
    for (uint h = 0; h < HC; ++h)
        for (uint t = 0; t < TT; ++t) dot_t[h][t] = 0.0f;

    if (R % 4 == 0) {
        const uint R8 = (R / 8) * 8;
        for (uint r = lane * 8; r < R8; r += 256) {
            float4 m0[TT], m1[TT];
            for (uint t = 0; t < TT; ++t) {
                const ulong mb = (ulong)t * R + r;
                m0[t] = float4(*(const device vec<X, 4>*)(mix + mb));
                m1[t] = float4(*(const device vec<X, 4>*)(mix + mb + 4));
            }
            for (uint h = 0; h < HC; ++h) {
                const device W* urow = up_w + (ulong)(h * D + d) * R;
                float4 w0 = float4(*(const device vec<W, 4>*)(urow + r));
                float4 w1 = float4(*(const device vec<W, 4>*)(urow + r + 4));
                for (uint t = 0; t < TT; ++t) dot_t[h][t] += dot(m0[t], w0) + dot(m1[t], w1);
            }
        }
        for (uint r = R8 + lane; r < R; r += 32) {
            float m_t[TT];
            for (uint t = 0; t < TT; ++t) m_t[t] = float(mix[(ulong)t * R + r]);
            for (uint h = 0; h < HC; ++h) {
                float wv = float(up_w[(ulong)(h * D + d) * R + r]);
                for (uint t = 0; t < TT; ++t) dot_t[h][t] += m_t[t] * wv;
            }
        }
    } else {
        for (uint r = lane; r < R; r += 32) {
            float m_t[TT];
            for (uint t = 0; t < TT; ++t) m_t[t] = float(mix[(ulong)t * R + r]);
            for (uint h = 0; h < HC; ++h) {
                float wv = float(up_w[(ulong)(h * D + d) * R + r]);
                for (uint t = 0; t < TT; ++t) dot_t[h][t] += m_t[t] * wv;
            }
        }
    }

    float out_acc[TT];
    for (uint t = 0; t < TT; ++t) out_acc[t] = 0.0f;
    for (uint h = 0; h < HC; ++h) {
        for (uint t = 0; t < TT; ++t) {
            float s = simd_sum(dot_t[h][t]);
            if (lane == 0) {
                float sig = 1.0f / (1.0f + exp(-s));
                out_acc[t] += sig * n32[((ulong)t * HC + h) * D + d];
            }
        }
    }
    if (lane == 0) {
        const float inv_hc = 1.0f / float(HC);
        for (uint t = 0; t < TT; ++t) {
            mixed[(ulong)t * D + d] = static_cast<X>(out_acc[t] * inv_hc);
        }
    }
"""

_SILU_DIV_SRC = _ACT_PRE + """    out_[i] = static_cast<X>(z / (1.0f + exp(-z)));
"""

_INJ_ACT_SRC = _ACT_PRE + """    out_[i] = static_cast<X>(2.0f / (1.0f + exp(-z)));
"""

_SILU_INJ_SPLIT_SRC = """
    const uint gid = thread_position_in_grid.x;
    const uint W = R + HC;
    if (gid >= uint(inp_shape[0]) * W) return;
    const uint t = gid / W;
    const uint c = gid - t * W;
    const float z = float(inp[gid]) * (1.0f / float(HC));
    const float sig = 1.0f / (1.0f + exp(-z));
    if (c < R) {
        mix_out[(ulong)t * R + c] = static_cast<X>(z * sig);
    } else {
        inj_out[(ulong)t * HC + (c - R)] = static_cast<X>(2.0f * sig);
    }
"""

# comb epilogue that recomputes the normed stream from x + per-row inv instead of reading an f32 [T, hc, D] copy
_COMB_EPI_RS_SRC = _CE_PRE + """    for (uint h = 0; h < HC; ++h) {
        const ulong row = (ulong)t * HC + h;
        const ulong off = row * D + d4;
        float4 ug = float4(*(const device vec<U, 4>*)(up_g + off));
        float4 xv = float4(*(const device vec<X, 4>*)(x + off));
        float4 nw = 1.0f + float4(*(const device vec<N, 4>*)(norm_ + (ulong)h * D + d4));
        float4 nv = xv * inv_[row] * nw;
        acc += (1.0f / (1.0f + exp(-ug))) * nv;
    }
""" + _CE_POST
_COMB_EPI_V4_SRC = _CE_PRE + """    for (uint h = 0; h < HC; ++h) {
        const ulong off = ((ulong)t * HC + h) * D + d4;
        float4 ug = float4(*(const device vec<U, 4>*)(up_g + off));
        float4 nv = *(const device float4*)(n32 + off);
        acc += (1.0f / (1.0f + exp(-ug))) * nv;
    }
""" + _CE_POST

_COMB_EPI_SC_SRC = """
    const uint gid = thread_position_in_grid.x;
    const uint t = gid / D;
    const uint d = gid - t * D;
    if (t >= uint(up_g_shape[0])) return;
    float acc = 0.0f;
    for (uint h = 0; h < HC; ++h) {
        const ulong off = ((ulong)t * HC + h) * D + d;
        float ug = float(up_g[off]);
        acc += (1.0f / (1.0f + exp(-ug))) * n32[off];
    }
    mixed[(ulong)t * D + d] = static_cast<X>(acc * (1.0f / float(HC)));
"""


def _hc_launch(name: str, names: str, outs: str, source: str, ins: list, tmpl: list, shapes: list, dtypes: list, gx: int, tg: int, header: str = ""):
    return KN._kern(name, name, names, outs, source, header)(inputs=ins, template=tmpl, output_shapes=shapes, output_dtypes=dtypes,
                                                             grid=(gx, 1, 1), threadgroup=(tg, 1, 1))


UP_GEMM_CELLS = 24      # M5 Ultra, chains of sites by turns: from 24 cells the product wins (R 128..512, 4 and 8 streams), at 16 and under the fused launch holds


def _up(n: int, tg: int) -> int:
    return ((n + tg - 1) // tg) * tg


def _comb(name: str, names: str, source: str, ins: list, tmpl: list, n: int, shape: tuple, out_dtype):
    """one comb epilogue sweep over n items -> mixed"""
    tg = 256 if n >= 256 else (64 if n >= 64 else 32)
    return _hc_launch(name, names, "mixed", source, ins, tmpl, [shape], [out_dtype], _up(n, tg), tg)[0]


def _comb_rs(up_g, x, norm, inv, hc: int, out_dtype):
    T, _, D = x.shape
    return _comb("hc_comb_epi_rs", "up_g x norm_ inv_", _COMB_EPI_RS_SRC, [up_g.reshape(T, hc, D), x, norm.reshape(hc, D), inv],
                 [("X", x.dtype), ("U", up_g.dtype), ("N", norm.dtype), ("HC", hc), ("D", D)], T * (D // 4), (T, D), out_dtype)


def _act(name: str, source: str, z, hc: int, out_dtype):
    """elementwise epilogue of z / hc"""
    N = z.size
    tg = 256 if N >= 256 else 32
    return _hc_launch(name, "inp", "out_", source, [z.reshape(-1)], [("X", out_dtype), ("HC", hc)], [z.shape], [out_dtype], _up(N, tg), tg)[0]


def _comb_epilogue(up_g, n32, hc: int, out_dtype):
    T, _, D = n32.shape
    up3 = up_g.reshape(T, hc, D)
    tmpl = [("X", out_dtype), ("HC", hc), ("D", D)]
    if D % 4 == 0:
        return _comb("hc_comb_epi_v4", "up_g n32", _COMB_EPI_V4_SRC, [up3, n32], tmpl + [("U", up3.dtype)], T * (D // 4), (T, D), out_dtype)
    return _comb("hc_comb_epi_sc", "up_g n32", _COMB_EPI_SC_SRC, [up3, n32], tmpl, T * D, (T, D), out_dtype)


class MixKit:
    """graph/hc_mix kit over the kernels above; `be` runs the projections (any stored format)"""
    any_format, lanes, min_gates = True, 4, 8
    g = _GG.LAUNCH

    def __init__(self, be):
        self.be, self.weights = be, be.__dict__.setdefault("_hc_di", {})

    def plan(self, s, x):
        s.few = s.T <= 8 and s.dense

    def stream(self, xp, dtype):
        """what the folded residual is computed from: launches return new arrays, so no buffer. None (the two blocks): an fp32 or widened stream; under 8 gates MLX
        binds them in constant memory, which the core of several rows does not read (one row: norm_down)"""
        return xp if (xp.shape[0] == 1 or xp.shape[0] * xp.shape[1] >= 8) and dtype == xp.dtype != _mx().float32 and self.g.picks("hc_residual", xp) else None

    def linear(self, s, v, w):
        return self.be.linear(v, weight=w)

    def _down_launch(self, s, name, names, outs, source, ins, x, sg, nr, inj, extra_t, extra_o):
        """a down (+ inject) GEMV launch: nr rows per threadgroup of sg simdgroups"""
        tg = sg * 32
        return _hc_launch(name, names, outs, source, ins + [s.down, s.inject if inj else s.down],
                          [("X", x.dtype), *extra_t, ("W", s.down.dtype), ("K", s.K), ("R", s.R), ("HC", s.hc), ("TG_SG", sg), ("NR", nr), ("HAS_INJ", int(inj))],
                          [(s.T, s.R), (s.T, s.hc) if inj else (1,)] + [o[0] for o in extra_o], [x.dtype, x.dtype] + [o[1] for o in extra_o],
                          -(-(s.R + (s.hc if inj else 0)) // nr) * tg, tg, _SIMD_HDR)

    def _nr(self, s, inj):
        return 2 if s.T <= 4 and s.R + (s.hc if inj else 0) >= 64 else 1

    def norm_down(self, s, x, eps, res=None):
        if s.T != 1 or not s.few or s.inj != s.joint:
            return None
        ins, outs = [x, s.norm.reshape(s.hc, s.D), _GG._const("float32", float(eps))], [((1, s.hc, s.D), _mx().float32)]
        name, extra, new, head = "hc_down_inj_norm", "", "", _STREAM_READ
        tmpl = [("N", s.norm.dtype), ("D", s.D)]
        if res is not None:                              # x = the stream before the residual
            _, post, out = res
            tmpl.append(("O", out.dtype))
            name, extra, new, head = "hc_res_down_inj_norm", " post out_", " xs", _STREAM_RES
            ins, outs = ins + [post.reshape(-1), out.reshape(-1)], outs + [(x.shape, x.dtype)]
        return self._down_launch(s, name, f"x norm_ eps_{extra} down_w inj_w", "mix_out inj_out n32" + new, head + _DOWN_INJ_NORM_SRC, ins,
                                 x, 16, self._nr(s, s.inj), s.inj, tmpl, outs)

    def read(self, s, x, eps, res):
        return None

    def whole(self, s, x, n, nf):
        return None

    def down(self, s, x, n, nf):
        if not s.few:
            return None
        mix, inj = self._down_launch(s, "hc_down_inj", "nf down_w inj_w", "mix_out inj_out", _DOWN_INJ_SRC, [nf], x, 4, self._nr(s, s.joint), s.joint, [("TT", s.T)], [])
        return mix, inj if s.joint else None

    def split(self, s, raw):
        tot, dt = s.T * (s.R + s.hc), s.dtype
        tg = 256 if tot >= 256 else (64 if tot >= 64 else 32)
        return _hc_launch("hc_silu_inj_split", "inp", "mix_out inj_out", _SILU_INJ_SPLIT_SRC, [raw.reshape(s.T, -1)], [("X", dt), ("R", s.R), ("HC", s.hc)],
                          [(s.T, s.R), (s.T, s.hc)], [dt, dt], _up(tot, tg), tg)

    def silu(self, s, raw):
        return _act("hc_silu_div", _SILU_DIV_SRC, raw, s.hc, s.dtype)

    def gate(self, s, raw):
        return _act("hc_inj_act", _INJ_ACT_SRC, raw, s.hc, s.dtype)

    def up(self, s, mix, x, n):
        # past UP_GEMM_CELLS rows x streams the warp per output of the fused launch (rows x streams reductions) loses to the matrix units: product, then the epilogue
        if not s.few or (s.T * s.hc >= UP_GEMM_CELLS and NX.nax_available()):
            return None
        return _hc_launch("hc_up_comb", "mix up_w n32", "mixed", _UP_COMB_SRC, [mix, s.up, n], [("X", x.dtype), ("W", s.up.dtype), ("TT", s.T), ("D", s.D), ("R", s.R), ("HC", s.hc)],
                          [(s.T, s.D)], [x.dtype], _up(s.D * 32, 128), 128, _SIMD_HDR)[0]

    def combine(self, s, up_g, x, n):
        return _comb_rs(up_g, x, s.norm, n, s.hc, x.dtype) if s.rs_only else _comb_epilogue(up_g, n, s.hc, x.dtype)
