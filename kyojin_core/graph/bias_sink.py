# SPDX-License-Identifier: MIT
"""`attn_gqa_bias_sink` written once over an OpTable: GQA attention with a relative-bias table, a sink logit (zero value) and an optional window.

The KV store lives here, in two layouts of [rows, n_kv, head_dim]:
  growing   a dict {k, v, start}: rows appended, a windowed layer keeps its last `window` keys
  fixed     `state.fixed` (graph/mla_state.FixedBiasSinkKV) {k, v, kpos, last_p0}: rows at their position, or a ring of `window` rows

A backend passes a `BiasSinkKern`: its kernels, each None where it has none. The reference math (block_math.relbias_attend) serves the rest."""
from __future__ import annotations

from kyojin_core.graph import block_math as BM
from kyojin_core.graph.poshint import host_pos
from kyojin_core.kv import own_rows, window_policy as WP

SHORT = 8                           # rows of a decode / verify step: traced, so no host read of a position
FAR = 1e9                           # position of a row never written: in the future of every query


class BiasSinkKern:
    """the kernels of one backend; every array argument as in `attend`, kpos = key positions [S] or the position of the first key (keys in order)"""

    def short_rows(self, q, K, V, tab, sinks, pos, kpos, ext, glob, window): return None
    def sessions_ready(self, q, k, v, tab, sinks, pos, kpos, ext) -> bool: return False      # session_rows takes one row a session of these stores
    def prompt_rows(self, q, K, V, tab, sinks, pos, kpos, window): return None
    def fused_sdpa(self) -> bool: return False          # o.sdpa is a fused kernel worth an additive mask for prompt rows
    def sdpa_mask(self, tab, sinks, pos, kpos, ext, glob, window, dtype): return None


def _put(o, state, rows, at):
    for name, x in rows.items():
        state[name] = o.put_rows(state[name], x, at, 0)


def _append(o, states, k, v, pos, posf, window) -> bool:
    """one row for each session into its by-position store, in place (kv/own_rows). False = nothing written"""
    return not window and own_rows.append(o, states, ("k", "v", "kpos"), (k, v, posf), pos, pos) is not None


def _fixed_rows(o, state, k, v, pos, posf, window, written=False):
    """append to the fixed buffers -> (K, V, kpos) the rows attend to. A ring is read BEFORE it is written when T > 1: the new rows evict keys the
    first queries still see (one row only evicts pos - window). written: the rows are in the store"""
    T, new_store = k.shape[0], "k" not in state
    if new_store:
        cap = window or int(state.cap)
        for name, x in (("k", k), ("v", v)):
            state[name] = o.zeros((cap, *x.shape[1:]), x.dtype, x)
        state["kpos"] = o.zeros((cap,), "float32", posf) + FAR
    cap = state["k"].shape[0]
    state["last_p0"] = o.cast(pos[:1], "int32")
    new = {"k": o.cast(k, state["k"].dtype), "v": o.cast(v, state["v"].dtype), "kpos": posf}
    if not window:
        if not written and (T > 1 or new_store or not _append(o, [state], k, v, pos, posf, window)):
            _put(o, state, new, pos)
        n = host_pos(pos, -1) + 1 if T > SHORT else min(int(getattr(state, "live", None) or cap), cap)      # live: the compiled step's row bucket
        return tuple(state[name][:n] for name in new)
    if T == 1:
        _put(o, state, new, pos % cap)
        return tuple(state[name] for name in new)
    if T > SHORT:
        p0 = host_pos(pos)
        old, spans = min(p0, cap), WP.ring_spans(p0, T, cap)
    else:
        old, spans = cap, [(i, i + 1) for i in range(T)]
    seen = tuple(o.concat([state[name][:old], x], 0) if old else x for name, x in new.items())
    for a, b in spans:
        _put(o, state, {name: x[a:b] for name, x in new.items()}, pos[a:b] % cap)
    return seen


def _grown_rows(o, state, k, v, pos):
    if "k" not in state:
        state["k"], state["v"], state["start"] = o.own_copy(k), o.own_copy(v), host_pos(pos)
    else:
        state["k"], state["v"] = o.concat([state["k"], k], 0), o.concat([state["v"], v], 0)
    return state["k"], state["v"], state["start"]


def _drop_rows(o, state, window):
    """later chunks only need the last `window` keys"""
    n = state["k"].shape[0] - window
    if window and n > 0:
        state["k"], state["v"], state["start"] = o.contiguous(state["k"][n:]), o.contiguous(state["v"][n:]), state["start"] + n


def _query_tile(T, S):
    """long keys: query tiles of 64; larger ones are faster (8K chunk: 64 / 128 / 256 = 1388 / 1522 / 1594 tok/s vs 1193 untrimmed) but move further
    from the fp32 math path (KL 7.8e-4 / 1.2e-3 / 1.3e-3 vs 6.8e-4 untrimmed)"""
    return 64 if S > 4096 else 256 if T > 256 else T


def _sdpa_tile(o, kern, q, K, V, tab, sinks, pos, kpos, ext, glob, window, scale):
    """the fused SDPA with one more key: a zero value whose additive mask entry is the sink logit"""
    mask = kern.sdpa_mask(tab, sinks, pos, kpos, ext, glob, window, K.dtype)
    if mask is None:
        bias, masked = BM.relbias(o, tab, pos, kpos, ext, glob, window)
        mask = o.concat([o.where(masked[:, None, :], float("-inf"), bias), o.cast(sinks, "float32")[:, :, None]], -1)
        mask = o.cast(o.permute(mask, 1, 0, 2)[None], K.dtype)
    k, v = (o.permute(o.concat([x, o.zeros((1, *x.shape[1:]), K.dtype, x)], 0), 1, 0, 2)[None] for x in (K, V))
    y = o.sdpa(o.permute(o.cast(q, K.dtype), 1, 0, 2)[None], k, v, mask=mask, scale=scale)
    return o.permute(y[0], 1, 0, 2).reshape(q.shape[0], -1)


def _reference_rows(o, kern, q, K, V, tab, sinks, pos, kpos, ext, glob, window, tiled):
    """no kernel took the rows: the fused SDPA over the keys each tile can see (dropping -inf keys is exact up to its reduction order), else the math"""
    T, S, scale = q.shape[0], K.shape[0], q.shape[2] ** -0.5
    fused = tiled and T > SHORT and kern.fused_sdpa()
    step, out = _query_tile(T, S) if fused else 64 if tiled else T, []
    if not fused:
        Kh, Vh = o.permute(K, 1, 0, 2), o.permute(V, 1, 0, 2)
    for q0 in range(0, T, step):
        q1 = min(T, q0 + step)
        rows = q[q0:q1], tab[q0:q1], sinks[q0:q1], pos[q0:q1]
        if fused:
            a, b = WP.tile_keys(q0, q1, S - T, window)
            y = _sdpa_tile(o, kern, rows[0], K[a:b], V[a:b], *rows[1:], kpos[a:b], ext, glob, window, scale)
        else:
            y = BM.relbias_attend(o, rows[0], Kh, Vh, *rows[1:], kpos, ext, glob, window, scale)
        out.append(o.cast(y, "float32"))
    return out[0] if len(out) == 1 else o.concat(out, 0)


def attend(o, kern, q, k_new, v_new, tab, sinks, pos, *, n_head, n_kv, head_dim, glob, window, ext, state):
    """q [T, n_head * hd], k_new / v_new [T, n_kv * hd] (or split by head), tab [T, n_head, ext], sinks [T, n_head], pos [T] -> [T, n_head * hd] fp32"""
    T, window = q.shape[0], 0 if glob else int(window or 0)
    q, k, v = q.reshape(T, n_head, head_dim), k_new.reshape(T, n_kv, head_dim), v_new.reshape(T, n_kv, head_dim)
    posf, fixed = o.cast(pos, "float32"), getattr(state, "fixed", False)
    K, V, kpos = _fixed_rows(o, state, k, v, pos, posf, window) if fixed else _grown_rows(o, state, k, v, pos)
    y = kern.short_rows(q, K, V, tab, sinks, posf, kpos, ext, glob, window)
    if y is None:
        if not fixed:
            kpos = o.cast(o.arange(0, K.shape[0], o.device_of(K)), "float32") + float(kpos)
        if T > SHORT:
            y = kern.prompt_rows(q, K, V, tab, sinks, posf, kpos, window)
    if y is None:
        y = _reference_rows(o, kern, q, K, V, tab, sinks, posf, kpos, ext, glob, window, tiled=fixed)
    if not fixed:
        _drop_rows(o, state, window)
    return y.reshape(T, n_head * head_dim)


def attend_sessions(o, kern, q, k_new, v_new, tab, sinks, pos, *, n_head, n_kv, head_dim, glob, window, ext, states, rows):
    """`attend` of one row for each of N sessions on their fixed stores, in the launches of one session. None, nothing written: the per-session loop
    (several rows a session, a store to allocate, stores of several lengths, no such kernel)"""
    N, window = len(states), 0 if glob else int(window or 0)
    if N < 2 or rows != 1 or q.shape[0] != N or not all(getattr(s, "fixed", False) and "k" in s for s in states):
        return None
    seen = lambda s: (s["k"].shape, s["k"].dtype, s["v"].dtype, None if window else getattr(s, "live", None))
    q, posf = q.reshape(N, n_head, head_dim), o.cast(pos, "float32")
    one = states[0]
    if any(seen(s) != seen(one) for s in states) or not kern.sessions_ready(q, one["k"], one["v"], tab, sinks, posf, one["kpos"], ext):
        return None
    k, v = k_new.reshape(N, 1, n_kv, head_dim), v_new.reshape(N, 1, n_kv, head_dim)
    done = _append(o, states, k, v, pos, posf, window)
    keys = [_fixed_rows(o, s, k[i:i + 1].reshape(1, n_kv, head_dim), v[i:i + 1].reshape(1, n_kv, head_dim), pos[i:i + 1], posf[i:i + 1], window, done) for i, s in enumerate(states)]
    return kern.session_rows(q, *([x[j] for x in keys] for j in (0, 1)), tab, sinks, posf, [x[2] for x in keys], ext, glob, window)


class BiasSinkBlock:
    """the block of a backend with `OPS` (its OpTable), `bias_sink_kern` and `sigmoid_gate`"""
    bias_sink_kern = BiasSinkKern()

    def attn_gqa_bias_sink(self, q, k_new, v_new, tab, sinks, pos, *, gate=None, **kw):
        y = self._bias_sink_out(attend(self.OPS, self.bias_sink_kern, q, k_new, v_new, tab, sinks, pos, **kw), q)
        return y if gate is None else self.sigmoid_gate(y, gate)        # the attn_gate span passes the gate (one launch on CUDA / ROCm)

    def attn_gqa_bias_sink_batch(self, q, k_new, v_new, tab, sinks, pos, *, gate=None, **kw):
        """run_batch hook: one row for each of N sessions; None = the per-session loop"""
        y = attend_sessions(self.OPS, self.bias_sink_kern, q, k_new, v_new, tab, sinks, pos, **kw)
        y = None if y is None else self._bias_sink_out(y, q)
        return y if y is None or gate is None else self.sigmoid_gate(y, gate)

    attn_gqa_bias_sink_batch.compile_safe = True                          # shape-static branches, no host reads

    def _bias_sink_out(self, y, q): return y
