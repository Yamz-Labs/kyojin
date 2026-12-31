# SPDX-License-Identifier: MIT
"""DSA token-indexer projections, once over the OpTable `o`; `linear(x, w)` = the backend's x @ w.T (any stored format)."""
from __future__ import annotations

from kyojin_core.engine.indexer_policy import VERIFY_MAX_ROWS, choose_indexer_path
from kyojin_core.graph.qsa_allow import KeyAllow


def front(o, linear, x, n_head, head_dim, eps, q_norm, q_norm_bias, wq, wk, k_norm, k_norm_bias, wts):
    """x [T, D] -> q [T, H, d], k [T, d], w [T, H] * (d * H) ** -0.5, fp32 (both layer norms in fp32)"""
    T, H, d = x.shape[0], int(n_head), int(head_dim)
    f32 = lambda a: o.cast(a, "float32")
    qi = o.layer_norm(f32(x), f32(q_norm), f32(q_norm_bias), eps)
    q = f32(linear(o.cast(qi, o.dtype_of(x)), wq)).reshape(T, H, d)
    k = o.layer_norm(f32(linear(x, wk)), f32(k_norm), f32(k_norm_bias), eps)
    return q, k, f32(linear(x, wts)) * (d ** -0.5 * H ** -0.5)


# ---- per-token keys over a growing {ik [N, d], ipos [N]} buffer (the layout spec/state_iface.TokenIndexKeys rewinds) ----
DENSE_ELEMS = 1 << 26     # T * N * H above which the indexer scores stream (fp32: 256 MB)
STREAM_ELEMS = 1 << 24    # and above which they stream where that is the faster: STREAM_ROWS rows, STREAM_KEYS keys for each one kept
STREAM_ROWS, STREAM_KEYS = 64, 8
BLOCK_ELEMS = 1 << 26     # elements of one [rows, H, keys] score block



def streams(T: int, H: int, N: int, K: int) -> bool:
    """a prompt slice whose selection never holds its [T, N] scores. 512 rows x 32K keys, K 2048: 7.5 -> 2.1 ms (RTX 3090), 16.7 -> 4.3 (gfx1151);
    32 x 128K: 3.2 -> 4.7 there, 2048 x 8K: 6.7 -> 10.5"""
    n = T * H * N
    return n > DENSE_ELEMS or T >= STREAM_ROWS and N >= STREAM_KEYS * K and n >= STREAM_ELEMS


def row_block(T: int, H: int, N: int) -> int:
    """query rows of one score block"""
    return max(1, min(T, BLOCK_ELEMS // max(1, H * N)))


def reserve_keys(o, state, T, k, pos):
    """state["ik"] / ["ipos"] grown by T rows still to be written (k, pos: arrays of their kind) -> N, the rows before them. A concat re-copied the whole
    [N, d] fp32 keys every decode token (O(N) per layer per token); instead the rows go in place into an over-allocated buffer (geometric growth), the state
    arrays being views [:N] of it. In place only from the END of what someone may still view (hw): a rewind moves it back unless a snapshot views the rows
    beyond N (spec/state_iface.TokenIndexKeys.cut); that case, or a restored snapshot, copies into a fresh buffer."""
    ik, ip = state["ik"], state["ipos"]
    n = ik.shape[0]
    buf, pbuf, m = state.get("_ikbuf"), state.get("_ipbuf"), state.pop("_ik16", None)
    same = m is not None and m[0] == o.start_of(ik)
    if not (buf is not None and n == state.get("_ikhw") and o.same_start(ik, buf) and o.same_start(ip, pbuf)
            and n + T <= buf.shape[0] and ik.device == k.device):
        cap = max(n + T, int((n + T) * 1.25) + 1024) if n + T >= 4096 or T <= SPLIT_ROWS else n + T            # a short prompt: no slack before its first decode row
        buf, pbuf = o.new_rows(k, cap), o.new_rows(o.cast_like(ip, ip), cap)
        buf[:n] = ik
        pbuf[:n] = ip
        state["_ikbuf"], state["_ipbuf"] = buf, pbuf
        state.pop("_ikkept", None)                                    # no snapshot views the fresh buffer
    if same:                                                          # the fp16 mirror holds the rows before n, not the ones about to be written
        state["_ik16"] = (o.start_of(buf), min(m[1], n), m[2])
    state["ik"], state["ipos"] = buf[:n + T], pbuf[:n + T]
    state["_ikhw"] = n + T
    return n


def append_keys(o, state, k, pos):
    """state["ik"] / ["ipos"] += the T new rows"""
    n = reserve_keys(o, state, k.shape[0], k, pos)
    state["ik"][n:] = k
    state["ipos"][n:] = o.cast_like(pos, state["ipos"])


def keys16(o, state, fresh=0):
    """state's fp16 mirror of state['ik'] [N, d], derived state kept incrementally: rows appended in place since the last call are converted, a
    rewind slices it, and any other change (compaction, a restored snapshot, a fresh clone) rebuilds it. Hidden keys, so spec/state_iface needs no
    change; the mirror is validated against (the buffer's start, N) on every use. fresh: the last rows, that the caller's launch writes in both."""
    ik = state["ik"]
    n = ik.shape[0]
    have = n - fresh
    start = o.start_of(ik)
    m = state.get("_ik16")
    if m is not None and m[0] == start and m[2].shape[1] == ik.shape[1] and m[2].device == ik.device:
        buf16, n_old = m[2], min(m[1], have)                          # reserve_keys took back the rows written since
        if buf16.shape[0] < n:
            nb = o.empty((max(n, int(n * 1.25) + 64), ik.shape[1]), "float16", ik)
            nb[:n_old] = buf16[:n_old]
            buf16 = nb
    else:
        buf16, n_old = o.empty((max(n, 1), ik.shape[1]), "float16", ik), 0
    if n_old < have:
        buf16[n_old:have] = o.cast(ik[n_old:have], "float16")
    state["_ik16"] = (start, n, buf16)
    return buf16[:n]


SPLIT_ROWS = 8            # up to this many rows the single-source radix top-K splits each row over blocks
LONG_KEYS = 16384         # keys one block ranks well alone


def best_keys(sc, K, core, other, fill_rows=None):
    """THE route of the indexer's top-K over score rows [T, N] -> ids [T, K]: core(sc, K), the single-source launch (None = it declines), unless a few rows of
    many keys would leave the device idle at one block per row; other(sc, K) then. fill_rows: rows from which one block per row fills the device at any N
    (None: never)"""
    T, N = sc.shape
    if core is not None and (T <= SPLIT_ROWS or N <= LONG_KEYS or (fill_rows is not None and T >= fill_rows)):
        idx = core(sc, K)
        if idx is not None:
            return idx
    return other(sc, K)


class KeyStore:
    """what `select` asks of a backend about one key state; `state` is the backend's own dict"""
    session_rows = 1                                      # most rows per session of a batched step

    def append(self, o, state, k, pos): ...               # the T new key rows at their positions -> N, the keys a row may score
    def append_sessions(self, o, states, q, k, pos): return None    # one row of each session in one launch -> (N of each, q behind it); None: one by one
    def fixed_shape(self, T): return False                # a captured step: always an allow, whatever the live length
    def stream(self, state, q, w, pos, K): return None    # a long prompt chunk without its [T, N] scores: ids int32 [T, K] ascending, -1 past the last, or (ids, valid); None: scored by blocks

    def block_rows(self, T, H, N):                        # query rows scored at a time; decode / verify rows stay together
        return T if T <= VERIFY_MAX_ROWS else row_block(T, H, N)

    def operand(self, o, state, N, flat): ...             # what `scores` reads, made once per call
    def scores(self, q, w, keys, pos): ...                # [t, N] fp32, -inf where the row does not see the key
    def session_scores(self, q, w, states, live, pos): return None    # [n * T, max(live)] of n sessions' T rows in one epilogue; None: one by one
    def few_rows(self, o, states, q, k, w, pos, K): return None    # the whole step of len(states) sessions x T decode / verify rows (keys written, scored, ranked) -> KeyAllow each; None: not covered, nothing written
    def captures(self, states, rows, n_head, head_dim): return False    # `few_rows` takes these rows of the states inside a captured step
    def topk(self, sc, K): ...                            # [t, K] key ids, ties to the earlier key; -1 or a hidden key = none
    def visible(self, o, keys, idx, pos): return idx <= pos[:, None]
    def listed(self, idx): return False                   # `topk` gave what KeyAllow.of_ids takes: visible keys alone, ascending, then -1
    def compact(self, q, N, K, streamed): return True     # the attention gathers the ids (False: it reads a dense mask)
    def dense(self, allow): return allow.to_dense_mask()


def _picked(o, keys, idx, kv, pos):
    """the ids of `topk` as KeyAllow parts: (ids,) as a kernel listed them, else (idx, valid)"""
    if keys.listed(idx):
        return (idx,)
    at = o.clamp_min(idx, 0)
    return at, (idx >= 0) & keys.visible(o, kv, at, pos)


def _allow(got, N):
    return KeyAllow.of_ids(got[0], N) if len(got) == 1 else KeyAllow(*got, N)


def select(o, keys, state, q, k, w, pos, K):
    """append the T key rows, then the K best visible keys of each query row: None while N <= K (dense causal attention is the selection)"""
    got = keys.few_rows(o, [state], q, k, w, pos, int(K))
    return got[0] if got is not None else rank(o, keys, state, keys.append(o, state, k, pos), q, w, pos, int(K))


def select_sessions(o, keys, states, q, k, w, pos, K):
    """`select` for len(states) sessions x T rows, rows session-major: the key rows go to each session's own state, then the sessions that select share one
    epilogue and one top-K launch over rows as wide as the longest (a key past a session's length is hidden). keys: one KeyStore per session."""
    n, K = len(states), int(K)
    got = keys[0].few_rows(o, states, q, k, w, pos, K)
    if got is not None:
        return got
    T = q.shape[0] // n
    at = [slice(i * T, (i + 1) * T) for i in range(n)]
    got = keys[0].append_sessions(o, states, q, k, pos) if T == 1 else None
    live, q = got if got is not None else ([keys[i].append(o, st, k[r], pos[r]) for i, (st, r) in enumerate(zip(states, at))], q)
    out, on = [None] * n, [i for i in range(n) if choose_indexer_path(T, live[i], K) != "short_ctx"]
    if len(on) > 1:
        rows = (lambda t: t) if len(on) == n else lambda t: o.concat([t[at[i]] for i in on], 0)
        p = rows(pos)
        sc = keys[0].session_scores(rows(q), rows(w), [states[i] for i in on], [live[i] for i in on], p)
        if sc is not None:
            got = _picked(o, keys[0], keys[0].topk(sc, K), None, p)
            for j, i in enumerate(on):
                a = _allow([t[at[j]] for t in got], live[i])
                out[i] = a if keys[i].compact(q[at[i]], live[i], K, False) else keys[i].dense(a)
            return out
    return [rank(o, keys[i], st, live[i], q[r], w[r], pos[r], K) for i, (st, r) in enumerate(zip(states, at))]


def rank(o, keys, state, N, q, w, pos, K):
    """the selection of `select` over the N keys the state holds"""
    T, H = q.shape[0], q.shape[1]
    path = choose_indexer_path(T, N, K)
    if path == "short_ctx" and not keys.fixed_shape(T):
        return None
    flat, got = path == "prefill_flat", None
    if flat and streams(T, H, N, K):                  # dense [T, H, N] scores + a [T, N] sort grew ~0.25 MB per prompt token
        got = keys.stream(state, q, w, pos, K)
    compact = keys.compact(q, N, K, got is not None)
    if got is not None and not isinstance(got, tuple):
        a = KeyAllow.of_ids(got, N)
        return a if compact else keys.dense(a)
    if got is None:
        kv, step, parts = keys.operand(o, state, N, flat), keys.block_rows(T, H, N), []
        for r0 in range(0, T, step):
            p = pos[r0:r0 + step]
            got = _picked(o, keys, keys.topk(keys.scores(q[r0:r0 + step], w[r0:r0 + step], kv, p), min(K, N)), kv, p)
            o.next_block(parts, *got) if flat else parts.append(got)
        got = parts[0] if len(parts) == 1 else tuple(o.concat(c, 0) for c in zip(*parts))
    a = _allow(got, N)
    return a if compact else keys.dense(a)


def buffered(o, linear, keys, x, pos, *, n_head, head_dim, top_k, eps, q_norm, q_norm_bias, wq, wk, k_norm, k_norm_bias, wts, state):
    """the DSA lightning indexer over per-token keys: projections, then `select`"""
    q, k, w = front(o, linear, x, n_head, head_dim, eps, q_norm, q_norm_bias, wq, wk, k_norm, k_norm_bias, wts)
    return select(o, keys, state, q, k, w, pos, top_k)
