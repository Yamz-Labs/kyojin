# SPDX-License-Identifier: MIT
"""Capture-safe DSA token_indexer decode (hipGraph / CUDA graph): static key buffer, device-side position, fixed-K selection, no host sync.

The eager token_indexer grows its keys by torch.cat and branches on the live length N (None while N <= top_k), which a captured step cannot do. This
module keeps the keys in a static buffer `ikbuf [cap, d]` (one copy: fp16 on HIP, fp32 elsewhere; slot == position, the 0-based contiguous layout of the static KV) and selects the top-K
of ONE row over the whole buffer with the device position as the visibility bound: invisible slots (never written / past a rewind) score -inf. The
selection is the eager one: stable sort, descending, equal scores -> the earliest keys. Output: KeyAllow(idx [1, K], valid [1, K]); valid is False
for padding (fewer than K visible keys == the eager "None, dense causal").

State kind (spec/state_iface.TokenIndexStatic): {"ikbuf": [cap, d], "n": host row count}. A snapshot (`mark`) views the first rows instead of copying
them; `own` moves the session to a fresh buffer before rows a snapshot views can be written again. On with ROCm: the host of an uncaptured
step runs ~500 launches of Python, and where CPU and GPU share one power budget it falls behind the card (gfx1151, 95B MoE: 36 -> 50 ms a step).
KYOJIN_HIP_GRAPH_IDX=0: growing keys, no capture.
"""
from __future__ import annotations

import weakref

import torch

from kyojin_core.backends import caps, torch_key_attn_rows as KR
from kyojin_core.backends.torch_tokidx import GrowKeys
from kyojin_core.engine.indexer_policy import VERIFY_MAX_ROWS
from kyojin_core.graph.qsa_allow import KeyAllow

from kyojin_core.backends.common import make_env_flag

enabled = make_env_flag("KYOJIN_HIP_GRAPH_IDX", "1", exact="1")
MOST_ROWS = 8            # rows of one session `few_rows` takes


def is_static(state) -> bool:
    return isinstance(state, dict) and "ikbuf" in state


def key_dtype(device):
    """what the scores read: fp16 where the build keeps fp16 keys (half the bytes, the ids of the growing keys), else fp32"""
    return torch.float16 if caps.of(torch.device(device)).fp16_key_store else torch.float32


def pair(buf):
    """the (fp32 store, fp16 store) arguments of the key kernels for a one-copy buffer"""
    return (None, buf) if buf.dtype == torch.float16 else (buf, None)


class KeyMark(dict):
    """{"ikbuf": view of the first n rows, "n"}: a prompt-end mark / clone source. Weakly referable, so a regrow can move its view along"""
    VIEW = True                                                        # state_iface.prefix_bytes: no bytes of its own


def mark(state, n: int | None = None) -> KeyMark:
    n = int(state["n"]) if n is None else int(n)
    m = KeyMark(ikbuf=state["ikbuf"][:n], n=n)
    if "_top" in state:
        m["_top"] = state["_top"]
    state["_kept"] = max(int(state.get("_kept", 0)), n)
    state["_marks"] = [r for r in state.get("_marks", ()) if r() is not None] + [weakref.ref(m)]
    return m


def own(state, n: int):
    """call before the row count drops to n: the rows a mark views past n are about to be written over, so those marks move to a copy of their own
    (one for all of them). The session keeps its buffer where it is: captured graphs read it by pointer, a moved buffer recaptures every one of
    them. Nothing to do while n is at or past every mark, the usual rewind of a rejected draft"""
    if int(state.get("_kept", 0)) <= n:
        return
    live = [(r, m) for r, m in ((r, r()) for r in state.get("_marks", ())) if m is not None]
    past = [m for _, m in live if m["n"] > n]
    if past:
        rows = state["ikbuf"][:max(m["n"] for m in past)].clone()
        for m in past:                                                # every holder reads m["ikbuf"] when it uses it: no view is kept aside
            m["ikbuf"], m.VIEW = rows[:m["n"]], False                 # its bytes are the mark's own now (state_iface.prefix_bytes)
    state["_marks"] = [r for r, m in live if m["n"] <= n]
    state["_kept"] = max((m["n"] for _, m in live if m["n"] <= n), default=0)


def ensure(state, need: int, d: int, device):
    """allocate / grow ikbuf to hold `need` rows (outside any capture: a regrown buffer changes the graph key); the live rows [0, n) are kept.
    Marks move to the grown buffer, so none of them holds the old one alive"""
    from kyojin_core.kv.live import ensure_rows, lane_cap
    if "ikbuf" not in state:
        state["ikbuf"] = torch.zeros(lane_cap(need, 0, state.get("max_ctx")), d, dtype=key_dtype(device), device=device)
        state["n"] = 0
        return True
    if not ensure_rows(state, ("ikbuf",), need, int(state["n"]), axis=0):
        return False
    for m in (r() for r in state.get("_marks", ())):
        if m is not None and m["n"] <= int(state["n"]):        # rows past the live count were not carried over
            m["ikbuf"] = state["ikbuf"][:m["n"]]
    return True


def side(state, rows=None):
    """what a captured pass of `rows` rows bakes in of the key count: every key kept (at most top-K with the new rows) or a selection. rows None: a width the
    caller does not know, a value per count near the crossing. Unknown before the first call: equal to nothing"""
    if "_top" not in state:
        return object()
    left = state["_top"] - int(state["n"])
    return min(max(left, 0), MOST_ROWS) if rows is None else left >= rows


def load(state, keys, n: int):
    """the first n rows from `keys` (a restored snapshot), allocating / growing as needed"""
    if "ikbuf" in state and keys.data_ptr() == state["ikbuf"].data_ptr():     # a mark of this buffer: the rows are in place
        own(state, n)
    else:
        if "ikbuf" in state:
            own(state, 0)                                   # overwritten whole: no mark of this session survives in place
        ensure(state, max(n, 1), keys.shape[1], keys.device)
        state["ikbuf"][:n].copy_(keys[:n])
    state["n"] = n


def append(state, k, pos):
    """write the T key rows at their slots (eager: the host count; T == 1 under capture: the device position)"""
    T = k.shape[0]
    buf = state["ikbuf"]
    if T == 1 and torch.is_tensor(pos) and pos.device.type != "cpu":
        buf.index_copy_(0, pos.reshape(-1).to(torch.long), k.to(buf.dtype))          # device-side slot: a replay patches only `pos`
    else:
        n = int(state["n"])
        buf[n:n + T].copy_(k)


class StaticKeys(GrowKeys):
    """a one-row step scores the whole buffer (fixed shapes, no host sync; also the eager path of a static state, so replay == eager bit for bit);
    longer calls (prefill / verify, always eager) score the live rows."""
    session_rows = VERIFY_MAX_ROWS                        # a verify pass of several sessions projects its rows once (graph/token_indexer_batch)

    def append(self, o, state, k, pos):
        T, live = k.shape[0], not (k.is_cuda and torch.cuda.is_current_stream_capturing())
        if live:
            ensure(state, int(state.get("n", 0)) + T, k.shape[1], k.device)
        append(state, k, pos)
        if live:
            state["n"] = int(state["n"]) + T
        return state["ikbuf"].shape[0] if T == 1 else state["n"]

    def few_rows(self, o, states, q, k, w, pos, K):
        """decode / verify rows of the sessions (KR.TABLES tables of them), 8 of one at most. Over the whole buffers, the slots read from the device positions (T consecutive rows of a session follow
        its first), the same launches eager and captured. All sessions of at most K keys: None each, plain causal attention, as with the growing keys (`side`
        puts that choice in the key of a captured step). Short beside long, one decode row each: every row gets its id list, a short one's being all its keys"""
        for st in states:
            st["_top"] = int(K)
        live, T = not (k.is_cuda and torch.cuda.is_current_stream_capturing()), q.shape[0] // len(states)
        if not all(is_static(st) for st in states) and not (live and len(states) == 1) or T > KR.ONE_SESSION or not KR.ranks(q, pos):
            if T > 1 and not live:
                raise RuntimeError(f"token_indexer: {T} rows of a session are captured by the key-attention kernels only")     # capture_into: this width stays eager
            return None
        rows, short = [], []
        for st in states:
            n = int(st.get("n", 0))
            short.append(n + T <= K)
            if live:
                ensure(st, n + T, k.shape[1], k.device)
                st["n"] = n + T
            rows += [(*pair(st["ikbuf"]), None, -1, t) for t in range(T)]
        N = max(st["ikbuf"].shape[0] for st in states)
        if all(short):
            KR.score(q, k, w, pos, rows, min(K, N))                     # writes the keys
            return [None] * len(states)
        ids = KR.rank(q, k, w, pos, rows, N, min(K, N))
        # a decode row of a short session beside a long one lists all its keys (-1 past them): one attention launch reads every session's selection
        return [None if s and T > 1 else KeyAllow.of_ids(ids[i * T:(i + 1) * T], N) for i, s in enumerate(short)]

    def captures(self, states, rows, n_head, head_dim):
        """`few_rows` in a capture: static buffers, each session's rows in one set of the score launch, all rows in the tables of one top-K"""
        return (all(is_static(st) for st in states) and KR.indexes(n_head, head_dim, 1, rows // len(states))
                and rows <= KR.TABLES * KR.lib()[1][0])

    def fixed_shape(self, T): return T == 1

    def rows(self, state, N=None):
        """fp32 keys for the readers that take fp32 only (the streaming top-K, eager decode rows): widened per call from an fp16 store"""
        buf = state["ikbuf"][:state["n"] if N is None else N]
        return buf.float(), torch.arange(buf.shape[0], device=buf.device)

    def operand(self, o, state, N, flat):
        """a prompt slice scores the store as it is (fp16 on HIP, as GrowKeys does)"""
        if not flat:
            return self.rows(state, N)
        ik = state["ikbuf"][:state["n"] if N is None else N]
        return ik, torch.arange(ik.shape[0], device=ik.device)

    def visible(self, o, keys, idx, pos): return idx <= pos.reshape(-1, 1).to(torch.long)
    def compact(self, q, N, K, streamed): return True


KEYS = StaticKeys()


def arena_select(A, q, k, w, pos, top_k: int, rows: int):
    """the step of every bucket row over the slot arena (A: graph/arena.ArenaStates of an index state): keys written at the device positions, the top-K ids
    -> one KeyAllow [bucket * rows, K]. While the graph's bound on any row's length (A.max_kv, part of the capture key) is within top_k every session keeps
    every key: None per session = plain causal attention, the choice the per-set graphs make"""
    N, K = int(A.max_kv), int(top_k)
    sc = KR.score_slots(q, k, w, pos, A.t["tab"] if A.at is None else A.t["tab"][A.at:A.at + 1], A.slots.contiguous() if A.at is None else None, N)
    if N <= K:
        return [None] * len(A)
    from kyojin_core.ext import portable_glue as _pg
    return KeyAllow.of_ids(_pg.try_portable_tok_topk(sc, K), N)


def attend_decode(q, k_new, v_new, pos, allow, K, V, *, n_head, n_kv, head_dim):
    """T == 1 attention over the selected keys of a static fp16 KV [n_kv, cap, d]: write the new row at the device position, gather the K selected rows,
    fp32 softmax over the valid ones. Fixed shapes, no host sync -> [1, n_head * d] in q's dtype."""
    qr = q.reshape(1, n_head, head_dim)
    if allow.ids is not None and KR.attends(qr, [K], [V], allow.ids.shape[1]):
        return KR.attend(qr, allow.ids, [(K, V, K.stride(1), K.stride(0))], head_dim ** -0.5, n_kv=n_kv, new=(k_new, v_new), pos=pos).reshape(1, -1).to(q.dtype)
    pv = pos.reshape(-1).to(device=q.device, dtype=torch.long)
    K.index_copy_(1, pv, k_new.reshape(1, n_kv, head_dim).transpose(0, 1).to(K.dtype))
    V.index_copy_(1, pv, v_new.reshape(1, n_kv, head_dim).transpose(0, 1).to(V.dtype))
    idx = allow.idx[0].to(q.device).clamp(max=K.shape[1] - 1)                      # padding slots (valid False) may sit past a smaller KV cap
    ks, vs = K[:, idx].float(), V[:, idx].float()                                   # [n_kv, Ksel, d]
    g = n_head // n_kv
    s = torch.einsum("hgd,hkd->hgk", q.float().reshape(n_kv, g, head_dim), ks) * (head_dim ** -0.5)
    s = s.masked_fill(~allow.valid[0].to(q.device)[None, None, :], float("-inf"))
    p = torch.nan_to_num(torch.softmax(s, -1), nan=0.0)
    return torch.einsum("hgk,hkd->hgd", p, vs).reshape(1, n_head * head_dim).to(q.dtype)
