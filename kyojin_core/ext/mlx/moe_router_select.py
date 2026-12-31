# SPDX-License-Identifier: MIT
"""Router top-K in one launch: the fused multi-router sigmoid GEMV + select (decode rows) and the select over stored logits (any router mode)."""
from __future__ import annotations

from textwrap import indent as _indent

import mlx.core as mx

from . import kernels as KN
from . import rowinv as RI


def _topk(pre: str, den: str) -> str:
    """Top-K by (score + bias, lowest index on ties) over `ch` (scores in `sc`), normalise by `den`, scale per expert: the select of both router kernels."""
    return r"""    float top_s[TOPK]; uint top_i[TOPK];
    for (uint k = 0; k < uint(TOPK); ++k) {
        float bv = -INFINITY; uint bi = 0u;
        for (uint j = 0; j < uint(EL); ++j) if (ch[j] > bv) { bv = ch[j]; bi = lane + 32u * j; }
        const float gv = simd_max(bv);
        const uint gi = simd_min(bv == gv ? bi : 0xFFFFFFFFu);
        float s = 0.0f;
        for (uint j = 0; j < uint(EL); ++j) if (lane + 32u * j == gi) { s = sc[j]; ch[j] = -INFINITY; }
        top_s[k] = simd_sum(s); top_i[k] = gi;
    }
    float tot = 0.0f;
    for (uint k = 0; k < uint(TOPK); ++k) tot += top_s[k];
    if (lane == 0u) {
""" + pre + r"""        for (uint k = 0; k < uint(TOPK); ++k) {
            const float wt = NORM ? (top_s[k] / DEN) : top_s[k];
            inds[t * uint(TOPK) + k] = top_i[k];
            wts[t * uint(TOPK) + k] = wt * scale_v[top_i[k]];
        }
    }
""".replace("DEN", den)


ONE_LAUNCH_ROWS = 8          # multi-router rows one launch scores and selects; past it the scores are tiled by this many rows and the select has its own launch

# one expert, MR rows from row T0: the routers' sigmoids summed (a row keeps its bits whatever MR and T0: its own accumulators, the same fma order)
_MULTI_SCORE = r"""
    const uint o = threadgroup_position_in_grid.x;
    const uint t0 = threadgroup_position_in_grid.y * uint(MR);
    const uint lane = thread_index_in_simdgroup;
    const uint K_in = params[0];
    const uint E = uint(NE);
    const uint ROWS = params[2];
    float acc[NR * MR];
    for (uint i = 0; i < uint(NR * MR); ++i) acc[i] = 0.0f;
    for (uint kk = lane * 8u; kk < K_in; kk += 256u) {
        float xv[MR][8];
        for (uint r = 0; r < uint(MR); ++r) {
            ld8(x + ulong(min(t0 + r, ROWS - 1u)) * K_in + kk, xv[r]);
        }
        for (uint ri = 0; ri < uint(NR); ++ri) {
            float wv[8];
            ld8(w + ulong(ri * E + o) * K_in + kk, wv);
            for (uint r = 0; r < uint(MR); ++r) {
                float a = acc[ri * uint(MR) + r];
                for (uint j = 0; j < 8u; ++j) a = fma(wv[j], xv[r][j], a);
                acc[ri * uint(MR) + r] = a;
            }
        }
    }
    for (uint r = 0; r < uint(MR); ++r) {
        float s_sum = 0.0f;
        for (uint ri = 0; ri < uint(NR); ++ri) {
            const float z = simd_sum(acc[ri * uint(MR) + r]);
            const float sy = 1.0f / (1.0f + exp(-abs(z)));
            s_sum += (z < 0.0f ? 1.0f - sy : sy);
        }
        if (lane == 0u && t0 + r < ROWS) {
            atomic_store_explicit(((device atomic_uint*)y) + ulong(t0 + r) * E + o, as_type<uint>(s_sum), memory_order_relaxed);
        }
    }
"""

# the select of one token `t` over its stored scores
_MULTI_PICK = r"""        const device atomic_uint* L = ((const device atomic_uint*)y) + t * E;
        float sc[EL], ch[EL];
        for (uint j = 0; j < uint(EL); ++j) {
            const uint i = lane + 32u * j;
            if (i < E) {
                const float s = as_type<float>(atomic_load_explicit(L + i, memory_order_relaxed));
                sc[j] = s;
                ch[j] = s + bias[i];
            } else { sc[j] = 0.0f; ch[j] = -INFINITY; }
        }
""" + _indent(_topk("        const float den = (tot != 0.0f) ? tot : 1.0f;\n", "den"), "    ")

# one launch: the last expert's threadgroup selects every row
_MULTI_ROWSEL_SRC = _MULTI_SCORE + r"""    threadgroup_barrier(mem_flags::mem_device);
    threadgroup uint is_last;
    if (lane == 0u) {
        atomic_thread_fence(mem_flags::mem_device, memory_order_seq_cst, thread_scope_device);
        const uint prev = atomic_fetch_add_explicit((device atomic_uint*)cnt, 1u, memory_order_relaxed);
        is_last = (prev == E - 1u) ? 1u : 0u;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (is_last == 0u) return;
    atomic_thread_fence(mem_flags::mem_device, memory_order_seq_cst, thread_scope_device);
    for (uint t = 0; t < uint(MR); ++t) {
        if (t >= ROWS) break;
""" + _MULTI_PICK + r"""    }
"""

# the select launch of the tiled form: one threadgroup a token
_MULTI_SELECT_SRC = r"""
    const uint t = threadgroup_position_in_grid.x;
    const uint lane = thread_index_in_simdgroup;
    const uint E = uint(NE);
""" + _MULTI_PICK


def _kern_multi(E: int, K: int, NR: int, norm: bool):
    return KN._kern(None, f"kyojin_rowsel_multi_{E}_{K}_r{NR}_{int(norm)}", "x w params bias scale_v", "y inds wts cnt", _MULTI_ROWSEL_SRC, RI._LD8)


def rowsel_multi(x2, w, bias, scale_v, n_routers: int, top_k: int, norm: bool):
    """multi-router sigmoid GEMV + top-k + norm + per-expert scale (H % 8 == 0, E <= 1024, K <= 16). T <= ONE_LAUNCH_ROWS: one launch; more rows (the
    verify rows of several sessions): the scores in tiles of that many rows, then the select, with the bits each row has alone."""
    T, H = int(x2.shape[0]), int(x2.shape[1])
    E = int(w.shape[0]) // int(n_routers)
    p = RI._params.get((H, E, T))
    if p is None:
        p = RI._params[(H, E, T)] = mx.array([H, E, T], dtype=mx.uint32)
    tmpl = [("MR", min(T, ONE_LAUNCH_ROWS)), ("NR", int(n_routers)), ("NE", E)]
    pick = [("TOPK", int(top_k)), ("EL", -(-E // 32)), ("NORM", bool(norm))]
    if T <= ONE_LAUNCH_ROWS:
        _, inds, wts, _ = _kern_multi(E, int(top_k), int(n_routers), bool(norm))(
            inputs=[x2, w, p, bias, scale_v],
            template=tmpl + pick,
            grid=(E * 32, 1, 1),
            threadgroup=(32, 1, 1),
            output_shapes=[(T, E), (T * top_k,), (T * top_k,), (16,)],
            output_dtypes=[mx.float32, mx.uint32, mx.float32, mx.uint32],
            init_value=0,
        )
    else:
        y = KN._kern(None, "kyojin_rowsel_multi_score", "x w params", "y", _MULTI_SCORE, RI._LD8)(
            inputs=[x2, w, p], template=tmpl, grid=(E * 32, -(-T // ONE_LAUNCH_ROWS), 1), threadgroup=(32, 1, 1),
            output_shapes=[(T, E)], output_dtypes=[mx.float32])[0]
        inds, wts = KN._kern(None, "kyojin_rowsel_multi_select", "y bias scale_v", "inds wts", _MULTI_SELECT_SRC, "")(
            inputs=[y, bias, scale_v], template=[("NE", E)] + pick, grid=(T * 32, 1, 1), threadgroup=(32, 1, 1),
            output_shapes=[(T * top_k,), (T * top_k,)], output_dtypes=[mx.uint32, mx.float32])
    return inds.reshape(T, top_k), wts.reshape(T, top_k)


_SELECT_LOGITS_SRC = r"""
    const uint t = threadgroup_position_in_grid.x;
    const uint lane = thread_index_in_simdgroup;
    const uint E = uint(NE);
    const device float* L = lg + ulong(t) * E;
    float sc[EL], ch[EL];
    if (MODE == 1) {                                    // softmax over full logits (exact fp32 max-shift)
        float lmax = -INFINITY;
        for (uint j = 0; j < uint(EL); ++j) {
            const uint i = lane + 32u * j;
            if (i < E) { const float z = L[i]; sc[j] = z; lmax = max(lmax, z); }
            else { sc[j] = -INFINITY; }
        }
        lmax = simd_max(lmax);
        float lsum = 0.0f;
        for (uint j = 0; j < uint(EL); ++j) {
            const uint i = lane + 32u * j;
            if (i < E) { const float ex = exp(sc[j] - lmax); sc[j] = ex; lsum += ex; }
            else { sc[j] = 0.0f; }
        }
        const float inv = 1.0f / simd_sum(lsum);
        for (uint j = 0; j < uint(EL); ++j) {
            const uint i = lane + 32u * j;
            if (i < E) { const float s = sc[j] * inv; sc[j] = s; ch[j] = s + bias[i]; }
            else { sc[j] = 0.0f; ch[j] = -INFINITY; }
        }
    } else {
        for (uint j = 0; j < uint(EL); ++j) {
            const uint i = lane + 32u * j;
            if (i < E) {
                const float z = L[i];
                float s;
                if (MODE == 2) {                        // sqrtsoftplus
                    const float sp = z > 20.0f ? z : log(1.0f + exp(z));
                    s = sqrt(sp);
                } else {                                // sigmoid
                    const float sy = 1.0f / (1.0f + exp(-abs(z)));
                    s = z < 0.0f ? 1.0f - sy : sy;
                }
                sc[j] = s;
                ch[j] = (MODE == 3 ? z : s) + bias[i];  // 3: sigmoid, the bias on the logits
            } else { sc[j] = 0.0f; ch[j] = -INFINITY; }
        }
    }
""" + _topk("", "(tot + EPS)")


# the logits of a router and, as logit E, of the shared-expert gate: TB tokens share each weight-row read
_LOGITS_GATE = r"""
    const uint sg = simdgroup_index_in_threadgroup, lane = thread_index_in_simdgroup;
    const uint r = threadgroup_position_in_grid.x * 8u + sg;
    const uint t0 = threadgroup_position_in_grid.y * uint(TB);
    if (r >= uint(E) + uint(HAS_S)) return;
    device const float4* wp = (device const float4*)((r < uint(E)) ? (gw + r * uint(H)) : sgw);
    float4 s0[TB], s1[TB];
    for (uint j = 0; j < uint(TB); ++j) { s0[j] = 0.0f; s1[j] = 0.0f; }
    for (uint i = lane; i < uint(H) / 4u; i += 64u) {
      const float4 w0 = wp[i], w1 = wp[i + 32u];
      for (uint j = 0; j < uint(TB); ++j) {
        const uint t = min(t0 + j, x_shape[0] - 1u);
        device const vec<XT, 4>* xp = (device const vec<XT, 4>*)(x + t * uint(H));
        s0[j] += w0 * float4(xp[i]);
        s1[j] += w1 * float4(xp[i + 32u]);
      }
    }
    for (uint j = 0; j < uint(TB); ++j) {
      float4 s4 = s0[j] + s1[j];
      float s = simd_sum(s4[0] + s4[1] + s4[2] + s4[3]);
      if (lane == 0u && t0 + j < x_shape[0]) lg[(t0 + j) * (uint(E) + 1u) + r] = s;
    }
"""

# the select on those rows (stride E + 1, precise exp), plus the sigmoid of the shared gate
_SELECT_GATE_SRC = (_SELECT_LOGITS_SRC.replace("ulong(t) * E", "ulong(t) * (E + 1u)").replace("exp(", "metal::precise::exp(").replace("(tot + EPS)", "tot")
                    + "    if (lane == 0u) sgs[t] = 1.0f / (1.0f + metal::precise::exp(-L[E]));\n")


def route_gate(x, gw, sgw, K: int):
    """x [T, H] (H % 256 == 0), router rows gw f32 [E, H], shared-gate row sgw f32 [H] -> (ids uint32 [T * K], softmax weights renormalised over the top-k f32 [T * K],
    sigmoid of the shared gate f32 [T]): two launches."""
    (T, H), E = x.shape, int(gw.shape[0])
    tb = 4 if T >= 64 else 1
    lg = KN._kern(("route_gate_logits",), name="kyojin_route_gate_logits", input_names="x gw sgw", output_names="lg", header="", source=_LOGITS_GATE)(
        inputs=[x, gw, sgw], template=[("H", H), ("E", E), ("HAS_S", 1), ("XT", x.dtype), ("TB", tb)], grid=(((E + 1 + 7) // 8) * 256, (T + tb - 1) // tb, 1),
        threadgroup=(256, 1, 1), output_shapes=[(T, E + 1)], output_dtypes=[mx.float32])[0]
    fill = lambda v: KN.const(("fill", E, v), lambda: mx.full((E,), v, dtype=mx.float32))
    return KN._kern(("route_gate_select",), name="kyojin_route_gate_select", input_names="lg bias scale_v", output_names="inds wts sgs", header="", source=_SELECT_GATE_SRC)(
        inputs=[lg, fill(0.0), fill(1.0)], template=[("NE", E), ("TOPK", K), ("EL", -(-E // 32)), ("MODE", 1), ("NORM", True)], grid=(T * 32, 1, 1), threadgroup=(32, 1, 1),
        output_shapes=[(T * K,), (T * K,), (T,)], output_dtypes=[mx.uint32, mx.float32, mx.float32])


def _kern_select_logits(E: int, K: int, mode: int, norm: bool, eps: float):
    etag = f"{eps:.0e}".replace("+", "p").replace("-", "m").replace(".", "_")
    return KN._kern(None, f"kyojin_select_logits_{E}_{K}_m{mode}_{int(norm)}_{etag}", "lg bias scale_v", "inds wts", _SELECT_LOGITS_SRC.replace("EPS", repr(float(eps)) + "f"), "")
