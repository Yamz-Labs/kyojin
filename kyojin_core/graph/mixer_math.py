"""Reference maths of the mixer blocks around attention (short conv, depth mix, engram epilogue), written ONCE over an
OpTable `o` (graph/ops.py). Backends keep their fused kernels, the state writes and the GEMMs."""
from __future__ import annotations

import math

from kyojin_core.graph import block_math as _BM


def short_conv_div(k: int, dynamic: bool) -> float:
    """the divisor of a short conv: sqrt(the row itself + k static taps [+ k dynamic taps])"""
    return math.sqrt((2 if dynamic else 1) * k + 1)


def short_conv_mix(o, x, ext, taps, *, k: int, heads: int, dyn=None):
    """short causal depthwise conv of rows x [T, C] over ext [k - 1 + T, C] = history | rows: static taps [C, k] plus, when `dyn`
    [T, heads, k] is given, per-row per-head taps (lag 0 = the row itself); residual, scaled by 1 / sqrt(terms)."""
    T, C = x.shape
    out = o.zeros_like(x)
    for j in range(k):
        out = out + ext[j:j + T] * taps[:, j]
    if dyn is not None:
        d = dyn.reshape(T, heads, k)
        for lag in range(k):
            win = ext[k - 1 - lag:k - 1 - lag + T].reshape(T, heads, C // heads)
            out = out + (win * d[:, :, lag:lag + 1]).reshape(T, C)
    return (x + out) / short_conv_div(k, dyn is not None)


def short_conv_hist(o, x, hist, taps, *, k: int, heads: int, dyn=None):
    """short_conv_mix of rows x [T, C] after the history `hist` [k - 1, C] -> (rows out, the next history; None for k = 1: none to keep)"""
    ext = o.concat([hist, o.cast_like(x, hist)], 0)
    return short_conv_mix(o, x, ext, taps, k=k, heads=heads, dyn=dyn), ext[-(k - 1):] if k > 1 else None


def query_rows(query, D: int, rows=None):
    """the depth-mix queries [n, D], or their [rows[0], rows[1]) slice"""
    q = query.reshape(-1, D)
    return q if rows is None else q[rows[0]:rows[1]]


def per_query(out, n_query: int, axis: int):
    """a stacked depth-mix result -> one [T, D] per query (a tuple when n_query > 1); axis = the query axis, 0 or 1"""
    at = (lambda i: out[:, i]) if axis else (lambda i: out[i])
    return at(0) if n_query == 1 else tuple(at(i) for i in range(n_query))


def depth_mix(o, states, q, *, n_query: int, eps: float, cast_f32: bool = True):
    """attention over the S depth states [T, D] of each row: q [n_query, D] against the RMS-normed states -> one [T, D] per query
    (a tuple when n_query > 1)"""
    st = o.permute(_BM.rms_norm(o, o.stack(list(states), 0), None, eps, cast_f32=cast_f32), 1, 0, 2)    # [T, S, D]
    sc = (q @ o.permute(st, 0, 2, 1)) / math.sqrt(st.shape[-1])                                          # [T, nq, S]
    out = o.cast_like(o.softmax(sc, -1), st) @ st
    return per_query(out, n_query, 1)


def engram_mix(o, x, kp, *, kv_b, gate, hc_scale, pre_gamma, valid, hc: int, eps: float):
    """Hy4 engram epilogue: kp [T, (hc + 1) D] = projected n-gram rows -> per-stream gate of the looked-up value into x [T, hc, D]; valid [T, 1]
    zeroes the rows without a full n-gram. Result in x's dtype (the fp32 delta must not promote the residual stream)."""
    T, D = x.shape[0], x.shape[2]
    kvv = kp.reshape(T, hc + 1, D) + kv_b
    key, value = kvv[:, :hc], kvv[:, hc]
    rms = lambda t: _BM.rms_norm(o, t, None, eps, cast_f32=True)
    dot = (rms(x) * rms(key) * gate).sum(-1) / D ** 0.5
    mag = o.sqrt(o.clamp_min(abs(dot), 1e-6))
    g = o.sigmoid(o.where(dot < 0, -mag, mag))
    delta = (rms(value) * pre_gamma)[:, None, :] * (g[:, :, None] + hc_scale)
    return o.cast_like(x + delta * valid[:, :, None], x)
