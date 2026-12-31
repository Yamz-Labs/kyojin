# SPDX-License-Identifier: MIT
"""Neutral grouped-query attention over an OpTable `o` and a kernel set `kern`, written once: the `attn_gqa` / `attn_gqa_batch`
blocks of the backends (`be`), head split / join, the causal / sliding-window / masked visibility policy, the dense fp32 reference, the preallocated
and growing KV stores and the multi-session decode step.

`be` supplies: gqa_ops (its OpTable), gqa_kern(n_kv, head_dim) -> Kern, kv_static (True: one in-place, position-indexed store per layer),
kv_dense_store() (no packed / quantized KV); static stores also _attn_gqa_static (attn_gqa_static below), gqa_reference (window / sinks); functional stores
gqa_quantized.

A `Kern` (one per call, holds n_kv / scale) carries the store policy; a backend subclass supplies only kernels:
  fused                      a score kernel exists (else the dense reference below runs)
  sdpa(q, K, V, mask)        q [1, H, T, d], K / V [1, Hkv, S, d]; mask None | "causal" | bool [T, S]
  window_rows(q, K, V, window)   prompt rows = the last T keys, each over its last `window` keys, no mask array (None = the masked launch)
  block_rows(q, K, V, allow) / row_kernel(q, K, V, pos, allow, masked) / early(...)   sparse or one-row kernels, None = not routed
  positions(pos)             the positions of a fixed store as a device array
  session steps also: sessions_ready(...), len_sessions(...), block_sessions(...), shared_sessions(...)"""
from __future__ import annotations

import math

from kyojin_core.backends import caps
from kyojin_core.graph.qsa_allow import BlockRows, DenseAllow, KeyAllow
from kyojin_core.graph import block_math as _BM
from kyojin_core.graph.key_attn import attend_selected
from kyojin_core.graph.mla_state import STEP_ROWS, decode_route
from kyojin_core.graph.poshint import host_pos
from kyojin_core.graph.qsa_allow import sparse_parts
from kyojin_core.graph.tree_rows import TreeRows
from kyojin_core.kv import own_rows, shared_rows, window_policy as WP

FLOATS = ("float16", "bfloat16", "float32")
QUANTIZED_STORES = ("TqGqaKV", "FixedTqKV")


class Kern:
    """store policy of one call; the kernels come from the backend subclass"""
    fused, min_keys, group = True, 0, 0
    gate, gated = None, False                        # an output gate [T, H * d] offered to the kernels; gated: the one that ran has applied sigmoid(gate)

    def __init__(self, o, n_kv: int, head_dim: int):
        self.o, self.n_kv, self.head_dim, self.scale = o, n_kv, head_dim, head_dim ** -0.5

    def out(self, y, q):
        return self.o.cast_like(y, q)

    quantized = staticmethod(lambda state: type(state).__name__ in QUANTIZED_STORES)
    is_prompt = staticmethod(lambda T: T > STEP_ROWS)
    causal_ok = staticmethod(lambda T, off: T > 8 or off == 0)      # short rows take the masked route instead
    offset = staticmethod(lambda state, pos: host_pos(pos))
    block_rows = staticmethod(lambda q, K, V, allow: None)
    window_rows = staticmethod(lambda q, K, V, window: None)
    row_kernel = staticmethod(lambda q, K, V, pos, allow, masked, window=0: None)
    early = staticmethod(lambda q, K, V, pos, allow: None)
    positions = staticmethod(lambda pos: pos)
    shared_sessions = staticmethod(lambda q, ks, vs, lens, n, live: None)
    rows_sessions = staticmethod(lambda q, ks, vs, lens, window, live: None)
    tree_rows = None                             # (q, ks, vs, lens, window, live, TreeRows) -> a draft tree's rows on the session kernel
    key_span = None                                  # (store, lo, n) -> its keys [lo, lo + n) at a device position lo, where the backend has a cheap one

    def rows(self, state, cap):
        live = getattr(state, "live", None)             # Stepper: a static bound >= the live rows (bucketed, one program per bucket)
        return min(int(live), cap) if live else cap

    def write(self, state, k, v, pos):
        """one session's rows into a fixed store {k, v} [1, Hkv, cap, d] at the device positions `pos`"""
        o = self.o
        if "k" not in state:
            for name in ("k", "v"):
                state[name] = o.zeros((1, self.n_kv, state.cap, self.head_dim), k.dtype, k)
            start_origin(o, state)
        state["k"], state["v"] = o.put_rows(state["k"], k, pos, 2), o.put_rows(state["v"], v, pos, 2)
        return state["k"], state["v"]


def start_origin(o, state) -> None:
    """the origin of a new store that may shift (mla_state.FixedMlaKV.fit), there from the first write: the state tree a step is traced over"""
    if getattr(state, "slides", False):
        state["base"], state["_base"] = o.asarray([0], "int32"), 0


def split(o, x, n: int, head_dim: int, batch: int = 1):
    """[batch * T, n * d] rows -> [batch, n, T, d]"""
    return o.permute(x.reshape(batch, x.shape[0] // batch, n, head_dim), 0, 2, 1, 3)


def join(o, kern, y, q):
    """[1, H, T, d] -> [T, H * d] in the backend's result dtype"""
    y = y.squeeze(0)                                 # a view on every library (an integer index is a gather launch in MLX)
    return kern.out(o.permute(y, 1, 0, 2).reshape(y.shape[1], -1), q)


def allow_plan(o, allow, window):
    """the allow descriptor of a verify / indexer pass -> (masked(off, S) dense mask builder | None, the block-rows selection | None)"""
    if allow is None:
        return None, None
    if isinstance(allow, TreeRows):
        return (lambda off, S: allow.to_dense_mask(S, window=window)), None
    if not window and isinstance(allow, (DenseAllow, KeyAllow, BlockRows)):      # causality included; the dense mask is the fallback of the gathered kernels
        return (lambda off, S: allow.mask), allow if isinstance(allow, BlockRows) else None
    raise ValueError(f"attn_gqa: unsupported allow mask {type(allow).__name__} (window {window})")


def dense(o, q, K, V, vis, scale, sinks=None):
    """exact fp32 reference attention: q [1, H, T, d], K / V [1, Hkv, S, d], vis [T, S] -> [1, H, T, d] fp32. sinks [H]: a learned value-less
    logit per head that takes part in the softmax"""
    g = q.shape[1] // K.shape[1]
    f = lambda t: o.cast(t, "float32")
    sc = (f(q[0]) @ o.permute(f(o.repeat_heads(K[0], g, 0)), 0, 2, 1)) * scale
    sc = o.where(vis[None], sc, float("-inf"))
    if sinks is not None:
        sc = o.concat([sc, o.broadcast(f(sinks)[:, None, None], (*sc.shape[:2], 1))], -1)
    p = o.softmax(sc, -1)
    if sinks is not None:
        p = p[..., :-1]
    return (p @ f(o.repeat_heads(V[0], g, 0)))[None]


def _masked(o, kern, q, K, V, vis):
    if kern.fused:
        return kern.sdpa(o.cast_like(q, K), K, V, vis[None, None, :, :])
    return dense(o, q, K, V, vis, kern.scale)


def attend_prompt(o, kern, q, K, V, off: int, window, masked=None, rows_allow=None):
    """T rows written at keys [off, off + T) = the end of K / V: causal / windowed attention over them"""
    T, S = q.shape[2], K.shape[2]
    if kern.fused and rows_allow is not None and not window:
        y = kern.block_rows(o.cast_like(q, K), K, V, rows_allow)
        if y is not None:
            return y
    if kern.fused and masked is None and not window and (T == 1 or kern.causal_ok(T, off)):
        return kern.sdpa(o.cast_like(q, K), K, V, None if T == 1 else "causal")     # one row sees every live row
    lo = WP.first_key(off, T, window) if masked is None and T > 8 else 0             # a sliding prompt chunk reads only the keys it can see
    if lo:
        K, V, S = K[:, :, lo:], V[:, :, lo:], S - lo
    if kern.fused and masked is None and window and T > 8:
        y = kern.window_rows(o.cast_like(q, K), K, V, window)
        if y is not None:
            return y
    if masked is not None:
        vis = masked(off, S)
    else:
        vis = WP.visible(o.arange_like(T, q)[:, None] + off - lo, o.arange_like(S, q)[None, :], window)
    return _masked(o, kern, q, K, V, vis)


def selection_keys(allow):
    """keys a dense or block selection covers, None = as many as the store holds"""
    if isinstance(allow, BlockRows):
        return allow.S
    return allow.mask.shape[1] if isinstance(allow, DenseAllow) else None


def attend_rows(o, kern, q, K, V, pos, window, masked=None, allow=None, rows_allow=None):
    """decode / verify rows at positions `pos` (an array: no host read) over the live keys of a preallocated store"""
    T, S = q.shape[2], K.shape[2]
    if kern.fused and T == 1 and (not window or masked is None):
        y = kern.row_kernel(o.cast_like(q, K), K, V, pos, allow, masked, window=window if window < S else 0)      # a window as wide as the live keys hides none
        if y is not None:
            return y
    n = selection_keys(allow)
    if n is not None and n < S:                  # a selection made over fewer keys than the store's live bound
        K, V, S = K[:, :, :n], V[:, :, :n], n
    if kern.fused and rows_allow is not None and T > 8 and not window:
        y = kern.block_rows(o.cast_like(q, K), K, V, rows_allow)
        if y is not None:
            return y
    if masked is None:
        keys, n = o.arange_like(S, pos), WP.span_keys(window, T)
        if window and kern.fused and kern.key_span is not None and S >= WP.SPAN_GAIN * n:
            lo = o.clip(pos[:1] - window + 1, 0, S - n)
            K, V, keys = kern.key_span(K, lo, n), kern.key_span(V, lo, n), keys[:n] + lo
        vis = WP.visible(pos[:, None], keys[None, :], window)
    elif isinstance(allow, TreeRows):
        vis = masked(0, S)                       # built from the pass's own arrays: no host read
    elif isinstance(allow, (DenseAllow, BlockRows)):
        vis = allow.mask[:, :S]                  # the indexer's live bound may be wider than the store: columns >= S are never read
    else:
        vis = masked(host_pos(pos), S)        # the pass's rows were written at pos[0] .. pos[0] + T - 1
    return _masked(o, kern, q, K, V, vis)


def fixed_store(o, kern, q, k_new, v_new, pos, allow=None, masked=None, rows_allow=None, *, n_head, n_kv, head_dim, window, state, written=False):
    """attn_gqa over a preallocated, position-indexed store (compile / capture safe): write the rows (written: they are there and q comes behind them), then
    the early fused kernel, the prompt attention over [0, off + T) or the decode attention over the live rows"""
    T = q.shape[0]
    qw = q if written else None if kern.quantized(state) else own_rows.append(o, [state], ("k", "v"), (k_new, v_new), pos, q, n_head)      # in place: one launch
    qh = split(o, q, n_head, head_dim) if written or qw is None else qw
    K, V = (state["k"], state["v"]) if qw is not None else kern.write(state, split(o, k_new, n_kv, head_dim), split(o, v_new, n_kv, head_dim), pos)
    tree = allow if isinstance(allow, TreeRows) and kern.tree_rows is not None else None
    if qw is not None and T > 1 and (tree is not None or allow is None and masked is None):
        y = newest_rows(o, kern, qh, [state], kern.positions(pos).reshape(-1)[T - 1:T], window, tree)
        if y is not None:
            return kern.out(y, q)
    y = kern.early(qh, K, V, pos, allow) if not window else None
    if y is None:
        if kern.is_prompt(T) and not isinstance(allow, TreeRows):
            off = kern.offset(state, pos)
            if off + T > K.shape[2]:
                raise ValueError(f"attn_gqa: pos+T ({off + T}) exceeds FixedMlaKV cap ({K.shape[2]})")
            y = attend_prompt(o, kern, qh, K[:, :, :off + T], V[:, :, :off + T], off, window, masked, rows_allow)
        else:
            S = kern.rows(state, K.shape[2])
            if S != K.shape[2]:
                K, V = K[:, :, :S], V[:, :, :S]
            y = attend_rows(o, kern, qh, K, V, pos, window, masked, allow, rows_allow)
    return join(o, kern, y, q)


def newest_rows(o, kern, qh, states, last, window, tree=None):
    """qh [N, H, T, d]: the T rows just written at the end of each of N fixed stores, last [N] = the position of each one's last row, in one launch for all of
    them -> [N * T, H * d]; None = the backend has no such kernel for these shapes. tree: the rows of the one store are a draft tree"""
    caps = {int(st.cap) for st in states}
    if len(caps) > 1:
        return None
    live = [kern.rows(st, int(st.cap)) for st in states]
    ks, vs = [st["k"] for st in states], [st["v"] for st in states]
    lens = o.minimum(o.cast(last, "int32") + 1, o.asarray(live, "int32"))
    if tree is not None:
        return kern.tree_rows(o.cast_like(qh, ks[0]), ks, vs, lens, window, max(live), tree)
    return kern.rows_sessions(o.cast_like(qh, ks[0]), ks, vs, lens, window, max(live))


def growing_store(o, kern, q, k_new, v_new, window, masked=None, rows_allow=None, *, n_head, n_kv, head_dim, state):
    """attn_gqa over a growing store (state.n rows before the call): append the rows (in place through state.gqa_write where the store has it,
    else concatenated to state.lat / state.kpe [n, Hkv, d]), then the prompt attention"""
    T = q.shape[0]
    k, v = k_new.reshape(T, n_kv, head_dim), v_new.reshape(T, n_kv, head_dim)
    off = state.n
    if kern.fused and hasattr(state, "gqa_write") and (state.gk is not None or state.lat is None):
        K, V = state.gqa_write(k, v)                    # rows written into the buffers, no per-call concat of the live rows
    else:
        state.lat = k if state.lat is None else o.concat([state.lat, k], 0)
        state.kpe = v if state.kpe is None else o.concat([state.kpe, v], 0)
        K, V = o.permute(state.lat, 1, 0, 2)[None], o.permute(state.kpe, 1, 0, 2)[None]
    y = attend_prompt(o, kern, split(o, q, n_head, head_dim), K, o.cast_like(V, K) if kern.fused else V, off, window, masked, rows_allow)
    return join(o, kern, y, q)


def push_rows(o, state, k, v, pos, window):
    """append rows [T, n_kv, d] to the growing {k, v, pos} cache; window: only the last window keys plus this chunk can be seen, so it stays bounded"""
    if "k" not in state:
        state["k"], state["v"], state["pos"] = k[:0], v[:0], pos[:0]
    state["k"], state["v"], state["pos"] = o.concat([state["k"], k], 0), o.concat([state["v"], v], 0), o.concat([state["pos"], pos], 0)
    if window:
        keep = WP.keep_rows(window, k.shape[0])
        state["_win"] = int(window)
        if state["k"].shape[0] > keep:
            state["k"], state["v"], state["pos"] = state["k"][-keep:], state["v"][-keep:], state["pos"][-keep:]
    return state["k"], state["v"], state["pos"]


def cached_store(o, q, k_new, v_new, pos, allow=None, *, n_head, n_kv, head_dim, window, sinks=None, state, attend=None):
    """the reference store: a growing {k, v, pos} row cache, visibility from the rows' own positions, exact fp32 attention. The keys are what
    spec/state_iface rewinds. attend(q, K, V, pos, k_pos, window, scale) -> [T, Hq * D]: a card's launch over
    the [rows, heads, D] tensors when no `allow` is given; it builds the visibility of the rows it takes."""
    T = q.shape[0]
    q, k, v = q.reshape(T, n_head, head_dim), k_new.reshape(T, n_kv, head_dim), v_new.reshape(T, n_kv, head_dim)
    tree = isinstance(allow, TreeRows)
    push_rows(o, state, k, v, pos, window if allow is None or tree else 0)
    scale = 1.0 / math.sqrt(head_dim)
    if attend is not None and allow is None:
        return attend(q, state["k"], state["v"], pos, state["pos"], window, scale)
    n = state["k"].shape[0]
    y = attend_selected(o, q, state["k"], state["v"], allow, scale, sinks=sinks, pos_q=pos, pos_k=state["pos"], window=window)
    if y is not None:
        return y.reshape(T, -1)
    vis = allow.visible(state["pos"], window) if tree else WP.visible(pos[:, None], state["pos"][None, :], window)
    if allow is not None and not tree:
        if hasattr(allow, "to_dense_mask"):
            allow = allow.to_dense_mask(n, state["k"].device)
        vis = vis & o.cast_like(allow, vis)
    hkv = lambda t: split(o, t.reshape(t.shape[0], -1), n_kv, head_dim)
    y = dense(o, split(o, q.reshape(T, -1), n_head, head_dim), hkv(state["k"]), hkv(state["v"]), vis, scale, sinks)
    return o.cast(o.permute(y[0], 1, 0, 2).reshape(T, -1), q.dtype)


def _block_modes(allow, n: int):
    """per-session allow list -> (modes, selected blocks per row, block size) | None when the fused session kernels do not take it"""
    modes = [None] * n if allow is None else (list(allow) if isinstance(allow, (list, tuple)) and len(allow) == n else None)
    if modes is None:
        return None
    bsel = r0 = None
    for a in modes:
        if a is None:
            continue
        if not isinstance(a, BlockRows) or a.top_b.shape[0] != 1 or a.top_b.shape[1] <= 0:
            return None
        rr, bs = a.r, int(a.top_b.shape[1])
        if rr <= 0 or bsel is not None and bs != bsel or r0 is not None and rr != r0:
            return None
        bsel, r0 = bs, rr
    return modes, bsel, r0


def _session_dtype(o, kern, states, k_new, n_kv: int, head_dim: int):
    """-> (cap, store dtype, live rows per session) of the fixed stores, or None when they cannot share one launch"""
    cap = dtype = None
    live_all = []
    for st in states:
        if not getattr(st, "fixed", False) or not isinstance(st, dict) or kern.quantized(st):
            return None
        c = int(getattr(st, "cap", 0))
        if c <= 0 or cap is not None and c != cap:
            return None
        cap = c
        live = kern.rows(st, c)
        if live < kern.min_keys:
            return None
        live_all.append(live)
        ki, vi = st.get("k"), st.get("v")
        if ki is None and vi is None:
            continue
        if ki is None or vi is None or ki.ndim != 4 or tuple(ki.shape) != (1, n_kv, cap, head_dim) or tuple(vi.shape) != tuple(ki.shape):
            return None
        if ki.dtype != vi.dtype or o.dtype_of(ki) not in FLOATS or dtype is not None and ki.dtype != dtype:
            return None
        dtype = ki.dtype
    if dtype is None:
        dtype = k_new.dtype
    elif any(st.get("k") is None for st in states) and k_new.dtype != dtype:
        return None
    if o.dtype_of(k_new) not in FLOATS and dtype == k_new.dtype:
        return None
    return cap, dtype, live_all


def _by_groups(o, kern, q, ks, vs, lens, live, groups):
    """one row per session, the first n keys of each group ((sessions, n), ..) read once from the buffer of its first session, every session's own keys
    after them, one softmax over both; the sessions of no group read their own store as always. None = the kernels do not take a group"""
    N = len(ks)
    part = lambda x, ix: x[ix[0]:ix[-1] + 1] if ix[-1] - ix[0] + 1 == len(ix) else o.concat([x[i:i + 1] for i in ix], 0)     # ix is sorted
    order, outs = [], []
    for ix, n in groups:
        if min(live[i] for i in ix) <= n:
            return None
        y = kern.shared_sessions(part(q, ix), [ks[i] for i in ix], [vs[i] for i in ix], part(lens, ix), n, max(live[i] for i in ix))
        if y is None:
            return None
        order += ix
        outs.append(y)
    alone = [i for i in range(N) if i not in order]
    for a in range(0, len(alone), kern.group):
        ix = alone[a:a + kern.group]
        outs.append(kern.len_sessions(part(q, ix), [ks[i] for i in ix], [vs[i] for i in ix], part(lens, ix), window=0))
    order += alone
    shared_rows.used()
    y = outs[0] if len(outs) == 1 else o.concat(outs, 0)
    return y if order == list(range(N)) else o.concat([y[(r := order.index(i)):r + 1] for i in range(N)], 0)


def session_step(o, kern, q, k_new, v_new, pos, allow=None, *, n_head, n_kv, head_dim, window, sinks=None, states, rows):
    """fused one-row decode attention over N fixed-store sessions (each reads its own k / v buffers: no copy, no layout change); None = the
    per-session attn_gqa loop. allow: per-session list of None / one-row BlockRows."""
    N = len(states)
    if N < 2 or rows != 1 or sinks is not None or window and allow is not None and any(a is not None for a in allow) or not kern.sessions_ready(n_head, n_kv, head_dim):
        return None
    posv = pos.reshape(-1)
    if (q.ndim != 2 or tuple(q.shape) != (N, n_head * head_dim) or k_new.ndim != 2 or tuple(k_new.shape) != (N, n_kv * head_dim)
            or v_new.ndim != 2 or tuple(v_new.shape) != tuple(k_new.shape) or posv.shape[0] != N):
        return None
    blocks = _block_modes(allow, N)
    store = blocks and _session_dtype(o, kern, states, k_new, n_kv, head_dim)
    if not store:
        return None
    (modes, bsel, r0), (cap, dtype, live) = blocks, store
    if any(getattr(st, "base", 0) for st in states):
        if bsel is not None:
            return None
        zero = o.asarray([0], "int32")
        posv = posv - o.cast(o.concat([st.get("base", zero) for st in states], 0), o.dtype_of(posv))
    kn, vn = split(o, k_new, n_kv, head_dim, N), split(o, v_new, n_kv, head_dim, N)
    qd = o.cast(split(o, q, n_head, head_dim, N), dtype)
    qw = own_rows.append(o, states, ("k", "v"), (k_new, v_new), posv, qd)
    for r, st in enumerate(states if qw is None else ()):
        if "k" not in st:
            st["k"] = o.zeros((1, n_kv, cap, head_dim), dtype, q)
            st["v"] = o.zeros((1, n_kv, cap, head_dim), dtype, q)
            start_origin(o, st)
        at = posv[r:r + 1]
        st["k"] = o.put_rows(st["k"], kn[r:r + 1], at, 2)
        st["v"] = o.put_rows(st["v"], vn[r:r + 1], at, 2)
    qd = qd if qw is None else qw
    i32 = lambda t: o.cast(t, "int32")
    seen = lambda r: o.minimum(i32(posv[r:r + 1]) + 1, o.asarray([live[r]], "int32"))     # causal length of a row without block selection
    if bsel is not None:
        blk, meta = [], []
        for r, a in enumerate(modes):
            s = o.asarray([live[r]], "int32")
            blk.append(o.zeros((bsel,), "int32", q) if a is None else i32(a.top_b.reshape(bsel)))
            meta.append(o.concat([s, o.asarray([0], "int32") if a is None else i32(a.cc.reshape(1)),
                                  o.minimum(seen(r) if a is None else i32(a.q_ends.reshape(1)), s)], 0))
        blks, meta = o.stack(blk, 0), o.stack(meta, 0)
    else:
        lens = o.minimum(i32(posv) + 1, o.asarray(live, "int32"))
    ks, vs = [st["k"] for st in states], [st["v"] for st in states]
    if bsel is None and not window and (groups := shared_rows.groups(N)):
        y = _by_groups(o, kern, qd, ks, vs, lens, live, groups)
        if y is not None:
            return kern.out(y.reshape(N, n_head * head_dim), q)
    outs = []
    for i in range(0, N, kern.group):                    # more sessions than one launch binds: one launch per group
        j = min(i + kern.group, N)
        outs.append(kern.len_sessions(qd[i:j], ks[i:j], vs[i:j], lens[i:j], window=window) if bsel is None else
                    kern.block_sessions(qd[i:j], ks[i:j], vs[i:j], blks[i:j], meta[i:j], int(r0)))
    y = outs[0] if len(outs) == 1 else o.concat(outs, 0)
    return kern.out(y.reshape(N, n_head * head_dim), q)


def session_rows(be, q, k_new, v_new, pos, allow=None, *, n_head, n_kv, head_dim, window, sinks=None, states, rows: int):
    """`rows` rows of each of N fixed-store sessions: one launch writes them all, one attends them all, or else every session's own attention. None = nothing
    written: the per-session attn_gqa loop writes and attends session by session"""
    from .batch import split_node
    o, kern, N = be.gqa_ops, be.gqa_kern(n_kv, head_dim), len(states)
    if sinks is not None or k_new.ndim != 2 or any(not getattr(st, "fixed", False) or rows > st.cap or kern.quantized(st) for st in states):
        return None
    at = kern.positions(pos).reshape(-1)
    if any(getattr(st, "base", 0) for st in states):               # sliding stores: every session's rows count from its own origin
        base = o.cast(o.concat([st.get("base", o.asarray([0], "int32")) for st in states], 0), o.dtype_of(at))
        at = (at.reshape(N, rows) - base[:, None]).reshape(-1)
    qh = own_rows.append(o, states, ("k", "v"), (k_new, v_new), at, q, n_head)
    if qh is None:
        return None
    if allow is None or isinstance(allow, (list, tuple)) and all(a is None for a in allow):
        y = newest_rows(o, kern, qh, states, at.reshape(N, rows)[:, rows - 1], window)
        if y is not None:
            return kern.out(y, q)
    q = o.permute(qh, 0, 2, 1, 3).reshape(N * rows, -1)
    out = split_node(be, "attn_gqa", (q, k_new, v_new, pos, allow), dict(n_head=n_head, n_kv=n_kv, head_dim=head_dim, window=window, written=True),
                     [(r * rows, (r + 1) * rows) for r in range(N)], N * rows, pos, states, getattr(be, "_host_tokens", None))
    return o.concat(out, 0)


# ---- the blocks ----
def attn_gqa_gated(be, q, k_new, v_new, pos, allow=None, *, gate, state, **dims):
    """attn_gqa then sigmoid_gate(y, gate), the gate inside the attention's last launch where the kernel of the call takes it"""
    kern = be.gqa_kern(dims["n_kv"], dims["head_dim"])
    kern.gate = gate
    y = attn_gqa(be, q, k_new, v_new, pos, allow, state=state, kern=kern, **dims)
    return y if kern.gated else be.sigmoid_gate(y, gate)


def attn_gqa(be, q, k_new, v_new, pos, allow=None, *, n_head, n_kv, head_dim, window, sinks=None, state, kern=None, written=False):
    """causal GQA over one session's KV, rows q [T, n_head * d]: a static-store backend takes the reference (window / sinks) or its in-place store; a functional one the quantized, fixed or growing store"""
    dims = dict(n_head=n_head, n_kv=n_kv, head_dim=head_dim)
    if sinks is not None or (window and be.kv_static):
        if not be.kv_static:
            raise NotImplementedError("attn_gqa: sinks not supported")
        return be.gqa_reference(q, k_new, v_new, pos, allow, window=window, sinks=sinks, state=state, **dims)
    o = be.gqa_ops
    if be.kv_static:
        if state is None:
            raise ValueError("attn_gqa: a GQA layer needs its KV state")
        return be._attn_gqa_static(q, k_new, v_new, pos, allow, state=state, **dims)
    if getattr(state, "base", 0):                   # a shifted sliding store: rows and the tree's slots count from its origin
        base = o.cast(state["base"], o.dtype_of(pos))
        if isinstance(allow, TreeRows):
            allow = TreeRows(allow.pos - base, allow.depth, allow.anc)
        elif allow is not None:
            raise ValueError("attn_gqa: a sliding store takes no key selection")
        pos = pos - base
    masked, rows_allow = allow_plan(o, allow, window)
    kern = kern or be.gqa_kern(n_kv, head_dim)
    if kern.quantized(state):                       # shared TurboQuant KV (KYOJIN_TQ); QSA block-sparse selection: the selected rows dequantized
        qsa = masked is not None and isinstance(allow, (DenseAllow, BlockRows))
        if masked is not None and not qsa:
            raise ValueError("attn_gqa: the TurboQuant store takes no masked mask")
        return be.gqa_quantized(q, k_new, v_new, pos, allow if qsa else None, state=state, **dims)
    if getattr(state, "fixed", False):
        if q.shape[0] > state.cap:
            raise ValueError(f"attn_gqa: T ({q.shape[0]}) exceeds the fixed store cap ({state.cap})")
        return fixed_store(o, kern, q, k_new, v_new, kern.positions(pos), allow, masked, rows_allow, window=window, state=state, written=written, **dims)
    return growing_store(o, kern, q, k_new, v_new, window, masked, rows_allow, state=state, **dims)


def _tq_rows(be, q, k_new, v_new, pos, allow, n0: int, live: bool, *, state, **dims):
    """rows over the TurboQuant store -> (output, live rows afterwards). A selection: decode / verify rows gather the selected rows, prompt rows mask"""
    from kyojin_core.kv import tq_static as TQ
    T = q.shape[0]
    if allow is None:
        return TQ.attend(state, q, k_new, v_new, n0, op=be.attn_tq_decode, pos=pos if be.gqa_ops.is_tensor(pos) else None, **dims), n0 + T
    if TQ.sparse_ok(allow, T):
        a = TQ.attend_sparse(state, q, k_new, v_new, n0, allow, **dims)
        last = allow[-1] if isinstance(allow, (list, tuple)) else allow
        return a, max(n0 + T, host_pos(last.pos, -1) + 1) if live else None
    if not live:
        raise RuntimeError("KYOJIN_TQ store: a captured step needs the PoolRows decode path")
    return TQ.attend_masked_prefill(state, q, k_new, v_new, n0, allow, **dims), n0 + T


def _decode_rows(o, ks, q, k_new, v_new, pos, n0: int, live: bool, state, n_head, n_kv, head_dim):
    """decode / verify rows by the one-row kernel of the kernel set `ks`; None = not such rows. ks.exact_rows: one launch per verify row, the bits
    of the plain step, eager or captured (a captured pass takes the rows' positions from the card: the host count would be frozen into the graph)"""
    T, kk = q.shape[0], state["kk"]
    exact = ks.exact_rows and (live or o.is_tensor(pos) and caps.on_accel(pos))
    if not (T == 1 or exact) or kk.shape[1] > ks.row_cap or not caps.tile_width(head_dim) or n_head % n_kv or not caps.on_accel(q):
        return None
    p = ks.at(pos, n0, n0 + T, kk)
    if T == 1:
        a = ks.out(ks.one_row(q, k_new, v_new, p, state, n_head, n_kv, head_dim), q)
    else:
        a = o.concat([ks.out(ks.one_row(q[t:t + 1], k_new[t:t + 1], v_new[t:t + 1], p[t:t + 1], state, n_head, n_kv, head_dim), q) for t in range(T)], 0)
    if live:
        state["n"] = n0 + T
    return a


def attn_gqa_static(be, q, k_new, v_new, pos, allow=None, *, n_head, n_kv, head_dim, state):
    """the static store of a device backend (preallocated [n_kv, cap, hd], length in state["n"] for prefill / eager, in the `pos` tensor for decode):
    TurboQuant, packed, the rows of a selection (`allow`), the one-row kernel, else fixed_store. The T == 1 step has no host sync and no shape
    change, so the whole decode step can be captured in one device graph. be supplies gqa_ops, attn_tq_decode and gqa_static_kern, the kernel set."""
    from kyojin_core.kv import qc_static as QC, tq_static as TQ
    from kyojin_core.kv.live import ensure_rows
    o, T, live = be.gqa_ops, q.shape[0], not caps.capturing()
    dims = dict(n_head=n_head, n_kv=n_kv, head_dim=head_dim)
    n0 = int(state.get("n", 0))
    need = n0 + T
    # decode rows first, before anything else is built for the call: an eager step pays for each Python object
    if T <= 8 and allow is None and (kk := state.get("kk")) is not None and "_kvfmt" not in state and need <= kk.shape[1]:
        a = _decode_rows(o, be.gqa_static_kern, q, k_new, v_new, pos, n0, live, state, n_head, n_kv, head_dim)
        if a is not None:
            return a
    if T > 1 and allow is None and "kk" in state and "_kvfmt" not in state:
        if (a := be.gqa_static_kern.one_session(be, q, k_new, v_new, pos, state, **dims)) is not None:
            return a
    kern = be.gqa_static_kern(be, state, n0, T, pos, n_head, n_kv, head_dim)

    def done(a, end=need):                       # a captured step: the graph's driver advances n on the host per replay
        if live:
            state["n"] = end
        return kern.out(a.reshape(T, n_head * head_dim), q)
    fresh = "kk" not in state and not TQ.is_tq(state)
    QC.ensure_store(state, q, n0, need, **dims, packed=kern.packed,
                    tq=fresh and live and allow is None and n0 == 0 and (TQ.config() is None or host_pos(pos) == 0))
    if TQ.is_tq(state):
        return done(*_tq_rows(be, q, k_new, v_new, pos, allow, n0, live, state=state, **dims))
    if QC.is_packed(state):
        return QC.gqa_static(state, q, k_new, v_new, pos, allow=allow, **dims)
    if allow is None:
        a = _decode_rows(o, kern, q, k_new, v_new, pos, n0, live, state, n_head, n_kv, head_dim) if T <= 8 else None
        if a is not None:
            return a
        return done(fixed_store(o, kern, q, k_new, v_new, pos, window=0, state=state, **dims))
    if isinstance(allow, TreeRows) and caps.on_accel(q) and caps.tile_width(head_dim) and n_head % n_kv == 0:
        K, V = kern.write(state, split(o, k_new, n_kv, head_dim), split(o, v_new, n_kv, head_dim), pos)
        return done(o.permute(kern.tree_rows(split(o, q, n_head, head_dim), K[0], V[0], allow)[0], 1, 0, 2))
    if (caps.on_accel(q) and caps.tile_width(head_dim) and decode_route(T, allow, 0, True) == "sparse"                  # pool top-K blocks
            and (sel := sparse_parts(o, allow, T)) is not None):
        end = need
        if live:
            last = host_pos(sel[2], -1) + 1
            end = max(need, last)
            if state["kk"].shape[1] < last:
                ensure_rows(state, ("kk", "vv"), last, n0)
        return done(kern.block_top(q, k_new, v_new, *sel), end)
    if (T == 1 and isinstance(allow, KeyAllow) and allow.shape[0] == 1 and o.is_tensor(pos) and caps.on_accel(pos)
            and allow.shape[1] <= state["kk"].shape[1]):
        return done(kern.key_row(q, k_new, v_new, allow))
    kern.write(state, split(o, k_new, n_kv, head_dim), split(o, v_new, n_kv, head_dim), pos)
    return done(kern.selected(q.reshape(T, n_head, head_dim), state["kk"], state["vv"], allow))


def attn_gqa_batch(be, q, k_new, v_new, pos, allow=None, *, n_head, n_kv, head_dim, window, sinks=None, states, rows):
    """attn_gqa over N sessions in one call: the static stores (or the slot arena, graph/arena.py) or session_step; None = the per-session loop"""
    dims = dict(n_head=n_head, n_kv=n_kv, head_dim=head_dim)
    if be.kv_static:
        return be.gqa_sessions(q, k_new, v_new, pos, allow, window=window, sinks=sinks, states=states, rows=int(rows), **dims)
    if rows > 1:
        return session_rows(be, q, k_new, v_new, pos, allow, window=window, sinks=sinks, states=states, rows=int(rows), **dims)
    return session_step(be.gqa_ops, be.gqa_kern(n_kv, head_dim), q, k_new, v_new, pos, allow, window=window, sinks=sinks, states=states,
                        rows=rows, **dims)


attn_gqa_batch.arena = True                         # a static-store backend reads the arena's slot table
attn_gqa_batch.arena_rows = 16                      # rows of a session in one launch (the packed decode kernel's most, and the rows of a padding store)
attn_gqa_batch.arena_window = lambda be: bool(be.kv_static)


def reads_selected(p) -> bool:
    """a static-store arena step reads the keys an indexer selected: no window, a head width its kernel takes"""
    if p.get("window"):
        return False
    from kyojin_core.backends import torch_key_attn_rows as KR
    return KR.reads(int(p["head_dim"]))


attn_gqa_batch.arena_selected = lambda be, p: bool(be.kv_static) and reads_selected(p)
attn_gqa_batch.compile_safe = True                  # shape-static branches, no host reads on the fused path (the fallback returns None)
