# SPDX-License-Identifier: MIT
"""Neutral gated-delta-net / delta-attention composition over an OpTable `o` (mlx / torch), written once: the stage order of a mixer layer (`mix`),
the gates, the conv front ends, the fp32 reference step and the captured-row rewind. graph/rec_rows holds the layers and
their kernel sets, graph/gdn_serve the layers on arena state buffers (CUDA), graph/gdn_layer the `gdn` / `gdn_batch` blocks over both. The
delta-rule kernels stay with the backends."""
from __future__ import annotations

import functools
from contextlib import nullcontext

from kyojin_core.graph import block_math as _BM
from kyojin_core.graph import gdn_ops as _G


def mix(o, project, recur, finish, n=1, rows=0, axis=0, each=None):
    """one mixer layer over n sessions x `rows` rows (session-major; a list: the rows of each session): p = project() ONCE over all rows, recur(p, i, row slice) on session i's own state,
    finish(p, cores) ONCE over all rows. each(n, fn): the backend's way to run the sessions (threads); default in order."""
    p = project()
    at = [sum(rows[:i]) for i in range(n + 1)] if isinstance(rows, (list, tuple)) else [i * rows for i in range(n + 1)]
    run = lambda i: recur(p, i, slice(at[i], at[i + 1]))
    cores = each(n, run) if each else [run(i) for i in range(n)]
    return finish(p, cores[0] if n == 1 else o.concat(cores, axis))


def gates(o, b, a, a_log, dt_bias, lower_bound=None):
    """gdn gates from the b / a projections -> (beta, log gamma), fp32: sigmoid(b), -exp(a_log) * softplus(a + dt_bias), not below lower_bound"""
    f = lambda t: o.cast(t, "float32")
    g = -o.exp(f(a_log)) * o.softplus(f(a) + f(dt_bias))
    return o.sigmoid(f(b)), g if lower_bound is None else o.clamp_min(g, float(lower_bound))


def kda_gates(o, f, dt_bias, a_log, lower_bound, heads, dk):
    """per-channel kda decay log: lower_bound * sigmoid(exp(a_log) * (f + dt_bias)), f [..., heads * dk] -> [..., heads, dk] fp32"""
    c = lambda t: o.cast(t, "float32")
    x = (c(f) + c(dt_bias).reshape(-1)).reshape(*f.shape[:-1], heads, dk)
    return lower_bound * o.sigmoid(o.exp(c(a_log)).reshape(heads, 1) * x)


def split_qk_norm(o, y, lead, n_k, n_v, dk, dv, dt):
    """conv output rows y -> q, k (fp32 L2 norm, cast to dt), v (dt), shaped lead + (heads, d): the input form of the fused delta-rule kernels"""
    f = lambda t: o.cast(t, "float32")
    q, k = _BM.qk_l2norm(o, f(y[:, :n_k * dk].reshape(*lead, n_k, dk)), f(y[:, n_k * dk:2 * n_k * dk].reshape(*lead, n_k, dk)), dk)
    return o.cast(q, dt), o.cast(k, dt), o.cast(y[:, 2 * n_k * dk:].reshape(*lead, n_v, dv), dt)


def front(o, ext, conv, T, conv_k, n_k, n_v, dk, dv, dt):
    """fused-kernel front end of the last T rows of ext [.., conv_k - 1 + T, C]: conv + silu + q / k norm -> q, k, v [rows, H, d] in dt"""
    C = ext.shape[-1]
    y = _BM.conv_silu(o, ext, o.cast_like(conv.reshape(C, conv_k), ext), T, conv_k, True).reshape(-1, C)
    return split_qk_norm(o, y, (y.shape[0],), n_k, n_v, dk, dv, dt)


def rewind(o, conv_k, rule, arrays, keep, before):
    """capture rewind of a recurrent layer: the conv history after `keep` rows + rule(q, k, v, g, beta, S) -> (out, S) re-run on the kept rows.
    arrays = (mixed, q, k, v, g, beta), rows first; None without a usable snapshot."""
    hist, S = before.get("hist"), before.get("S")
    if hist is None or S is None:
        return None
    if conv_k > 1:
        hist = _G.hist_tail(o.concat([hist, arrays[0][:keep]], 0), conv_k)
    return {"hist": hist, "S": rule(*[x[:keep] for x in arrays[1:]], S)[1]}


def replay(run, arrays, keep, before, axis=0):
    """capture rewind of a layer whose fused kernel carries its own state: run(*arrays cut to `keep` rows on `axis`, hist, S) -> (history, S) from the
    snapshot; None without a usable one"""
    hist, S = before.get("hist"), before.get("S")
    if hist is None or S is None:
        return None
    hist, S = run(*[x[(slice(None),) * axis + (slice(keep),)] for x in arrays], hist, S)
    return {"hist": hist, "S": S}


def ref_front(o, hist, mixed, conv, conv_k, n_k, n_v, dk, dv, n_hh=1, flat=False, silu=False):
    """history + rows -> (ext, new history, q [T, n_v, dk], k, v fp32; flat: k / v [T, n_v, d], else [T, n_v, n_hh, d])"""
    T, C = mixed.shape
    ext = o.concat([hist, mixed], 0)
    q, k, v = _BM.gdn_qkv(o, _BM.conv_silu(o, ext, o.cast_like(conv.reshape(C, conv_k), ext), T, conv_k, silu), T, n_k, n_v, dk, dv, n_hh)
    return (ext, _G.hist_tail(ext, conv_k, hist)) + ((q, k[:, :, 0], v[:, :, 0]) if flat else (q, k, v))


def ref_step(o, mixed, zz, g, beta, hist, S, conv, *, conv_k, n_k, n_v, dk, dv, eps, norm, gate_act, rule=_BM.delta_rule):
    """exact fp32 gdn / kda over T rows (beta [T, n_v, 1]): -> (out [T, n_v, dv], new history, S_new, q, k, v, ext)"""
    ext, nh, q, k, v = ref_front(o, hist, mixed, conv, conv_k, n_k, n_v, dk, dv)
    out, S_new = rule(o, q, k, v, g, beta, S)
    return _BM.gated_rmsnorm(o, out, zz, norm, eps, gate_act), nh, S_new, q, k, v, ext


def gdp_rows(o, mixed, zz, g, beta, hist, S, conv, *, conv_k, n_k, n_v, dk, dv, n_hh, eps, norm, gate_act, gate_first, record=None):
    """exact fp32 gated DeltaProduct over T rows of one session: mixed = q [n_k dk] | k [n_k, n_hh, dk] | v [n_v, n_hh, dv] before the causal conv,
    beta [T, n_v * n_hh] (head-major); per token S *= exp(g), then n_hh updates S += beta_j k_j (v_j - S^T k_j)^T, out = S^T q. Equals the plain gdn
    on a timeline of T * n_hh steps (decay on the first step, q on the last). record(t, ext, S): called after row t (an armed verify keeps the
    history and S of every row). -> (out [T, n_v * dv] fp32, new history, S_new)"""
    T = mixed.shape[0]
    ext, nh, q, k, v = ref_front(o, hist, mixed, conv, conv_k, n_k, n_v, dk, dv, n_hh)
    beta = o.cast(beta, "float32").reshape(T, n_v, n_hh)
    if record is None:
        out, S = _BM.delta_rule(o, q, k, v, g, beta, S)
    else:
        outs = []
        for t in range(T):
            o_t, S = _BM.delta_rule(o, q[t:t + 1], k[t:t + 1], v[t:t + 1], g[t:t + 1], beta[t:t + 1], S)
            outs.append(o_t)
            record(t, ext, S)
        out = o.concat(outs, 0)
    return _BM.gated_rmsnorm(o, out, zz, norm, eps, gate_act, gate_first).reshape(T, n_v * dv), nh, S


def begin(state, T, verifying, n_k, n_v, dk, dv, conv_k, zeros):
    """arm a gdn state on first touch -> does this T-row call take the per-row history kernels (spec verify)? (_hT: rows a rewind reads)"""
    if "conv" not in state:
        _G.arm(state, n_k, n_v, dk, dv, conv_k, zeros)
    h = _G.verify_hist(verifying, T, state["rec"].shape[1])
    state["_hT"] = T if h else 0
    return h


def live_window(cv, conv_k):
    """after a history call: live conv window (cols [0, K)) := the last K columns; the history columns stay for a rewind"""
    cv[:, :, :conv_k].copy_(cv[:, :, cv.shape[-1] - conv_k:])


def same_rows(be, x):
    """a block whose products all read the rows x, which nothing writes inside it: the backend may prepare x once for them"""
    f = getattr(be, "same_rows", None)
    return f(x) if f is not None else nullcontext()


def proj_multi(be, x, *ws):
    """the several dense projections of the same rows x -> [be.linear(x, weight=w) for w in ws], in ONE fused launch when the backend has
    linear_multi (same values as linear() per weight, to fp32 rounding on fused 8-bit copies; keyed by shapes / dtype only), else one be.linear() each"""
    fm = getattr(be, "linear_multi", None)
    r = fm(x, ws) if fm is not None else None
    if r is not None:
        return r
    with same_rows(be, x):
        return [be.linear(x, weight=w) for w in ws]
