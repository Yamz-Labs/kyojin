# SPDX-License-Identifier: MIT
"""THE k-pool indexer: projections, block closing, the all-visible rule, block ranking. Two key forms: `rope` set = pooled keys normed and rotated
(ape-pooled values of the gated keys), else the plain NoPE form (layer-normed keys, scores scaled by d^-0.5). Planning maths: graph/kpool_plan.

A store (be.kpool_store(state)) owns the rows:
  step(be, o, r, T, cur, cur_pos) -> (pos [T], pk [cap, d], their end rows, width of the allow) of a fixed-shape decode / verify step, or None
  append(be, o, r, T, cur) -> (n0, pk [P, d]): the rows written behind the n0 cached ones, every block they complete pooled
StagedBlocks: a plain dict {n, gt_buf / ik_buf [k, d] (the open block's rows from row 0), pk [cap, d], _gend [cap]}, laid out for spec/state_iface rewinds.
graph/mla_state: KpoolState (growing, every row kept), RingBlocks (fixed capacity written at pos: a step is a pure function of its arrays).

`o` = the op table; the backend hooks and their defaults: KpoolIndexerBlocks."""
from __future__ import annotations

import copy
import math

from kyojin_core.graph import block_math as _BM
from kyojin_core.graph import kpool_plan as _plan
from kyojin_core.graph.poshint import host_list, host_pos
from kyojin_core.graph.qsa_allow import PoolRows
from kyojin_core.spec import state_iface as SI


def init_buffers(o, state, d: int, k: int, ref):
    """first use: the staging buffers (k rows) and the pooled-key buffer sized for the served ctx"""
    if "pk" not in state:
        cap_p = _plan.init_blocks(state.get("max_ctx"), k)
        state.update(n=0, gt_buf=o.zeros((k, d), "float32", ref), ik_buf=o.zeros((k, d), "float32", ref),
                     pk=o.zeros((cap_p, d), "float32", ref), _gend=o.arange_like(cap_p, ref) * k + (k - 1))


def grow_blocks(o, state, need_p: int, k: int, ref):
    _plan.grow(o, state, need_p, lambda cap: o.arange_like(cap, ref) * k + (k - 1))


def rows_mm(be, o, a, w):
    """a @ w.T in w's dtype (a cast to it; fp32 result when a was in another dtype): decode / verify rows (<= 8) go through the backend's linear
    (its skinny GEMV), more rows stay the plain product. Same operands and output dtype, fp32 accumulation either way."""
    if not o.is_tensor(w):
        return o.cast(be.linear(a, weight=w), "float32")
    a2 = a if a.dtype == w.dtype else o.cast(a, w.dtype)
    y = o.cast(be.linear(a2, weight=w), a2.dtype) if (a2.ndim == 2 and a2.shape[0] <= 8) else a2 @ w.T   # the product's dtype, whatever the GEMV returns
    return o.cast(y, "float32") if a.dtype != w.dtype else y


def positions(o, be, cur_pos, state, T: int, ref):
    """positions [T] of a static decode / verify step: the engine's device positions, else the state's counter (T == 1: in its own device cell)"""
    if be.has_positions(cur_pos, T):
        return cur_pos.reshape(-1)[:T]
    n = int(state["n"])
    if T > 1:
        return o.arange(n, n + T, ref.device)
    pos0 = state.get("_pos")
    if pos0 is None or pos0.device != ref.device:
        pos0 = state["_pos"] = o.arange_like(1, ref)
    pos0[:] = n
    return pos0


def _rope_tail(be, v, pos, rope):
    rope_dim, rope_base = rope
    return be.rope_heads(v.reshape(v.shape[0], -1), pos, dims=rope_dim, base=rope_base, head_dim=v.shape[-1], mode="norm").reshape(v.shape)


def step_scores(be, o, iq, wt, pk, pos, k, select_tail, gend, scale):
    """decode / verify scores [R, cap] (-inf where not visible): the fused kernel (the visible pooled keys only; scale > 0 folds into the head
    weights: relu(x * c) = c * relu(x)), else sum_h wt * relu(iq @ pk^T [* scale]) masked. iq [R, H, d] fp32, wt [R, H] fp32, pos [R]."""
    R, H, d = iq.shape
    kt = be.fused_kernels(iq)
    if kt is not None and kt.kpool_scores_ok(H, d) and (scale is None or o.is_dtype(pk, "float32")):
        return kt.kpool_scores(iq, wt if scale is None else wt * scale, pk, pos, pk.shape[0], k, select_tail)
    return _plan.mask_visible(o, _plan.dense_scores(o, iq, wt, pk, scale), pos, gend, select_tail)


class Rows:
    """one call's projections, both forms in their own rounding order: keys / gt [T, d] fp32 = the rows pooled and their gate logits"""

    def __init__(self, be, o, cur, qa, w, *, H: int, d: int, k: int, rope, eps):
        self.be, self.o, self.w, self.H, self.d, self.k, self.rope, self.eps = be, o, w, H, d, k, rope, eps
        f32 = lambda a: o.cast(a, "float32")
        if rope is not None:
            if be.kpool_wide_rows:                               # 16-bit stream: the indexer works in fp32
                cur, qa = (f32(a) if o.is_dtype(a, "float16") else a for a in (cur, qa))
            ik = be.kpool_rms(o, be.kpool_mm(o, cur, w["attn_k"]), w["k_norm"], eps)
            self.keys, self.gt = f32(be.kpool_mm(o, ik, w["value"])), f32(be.kpool_mm(o, ik, w["gate"]))
        else:
            nb = w["k_norm_bias"]
            self.keys = o.layer_norm(f32(be.linear(cur, weight=w["attn_k"])), f32(w["k_norm"]), None if nb is None else f32(nb), 1e-6)
            self.gt = f32(be.linear(cur, weight=w["gate"]))
        self.cur, self.qa = cur, qa

    def query(self, pos, sessions: int = 1):
        """(iq [T, H, d], wt [T, H]) fp32 of the rows at `pos`; sessions > 1: that many equal runs of rows, each contiguous from its own position
        (the backend's rope_heads_sessions)"""
        be, o, w, H, d, T = self.be, self.o, self.w, self.H, self.d, self.qa.shape[0]
        f32 = lambda a: o.cast(a, "float32")
        if self.rope is not None:
            q = be.kpool_mm(o, self.qa, w["attn_q_b"]).reshape(T, H, d)
            if sessions == 1:
                iq = f32(_rope_tail(be, q, pos, self.rope))
            else:
                iq = f32(be.rope_heads_sessions(q.reshape(T, -1), pos, sessions=sessions, rows=T // sessions, dims=self.rope[0], base=self.rope[1],
                                                head_dim=d, mode="norm")).reshape(q.shape)
            return iq, (be.kpool_head_mix(o, f32(self.cur), w["proj"]) / math.sqrt(d * H)).reshape(T, H)
        iq = f32(be.linear(self.qa, weight=w["attn_q_b"])).reshape(T, H, d)
        return iq, f32(be.linear(self.cur, weight=w["proj"])).reshape(T, H) * (H ** -0.5)

    def close(self, keys, gt, p0, m: int):
        """the pooled keys [m, d] of blocks p0 .. p0 + m - 1 from their m * k rows"""
        be, o = self.be, self.o
        pl = _plan.pool(o, gt[:m * self.k], keys[:m * self.k], self.w["ape"], m, self.k)
        return pl if self.rope is None else be.rope_blocks(o, be.kpool_rms(o, pl, self.w["norm"], self.eps), p0, self.k, self.rope)


def staged_update(kt, w, rope, k: int, eps, keys, gt, state, pos, T: int, has_rec: bool):
    """the staging writes of one session's T decode / verify rows (keys, gt [T, d] at pos [T]); has_rec: the buffers after each row but the last go
    to the rewind records (state_iface). One launch for several rows where the kernel set has it (rotary form), else a launch a row."""
    rows = getattr(kt, "kpool_rms_rope_update_rows", None)
    if T > 1 and rope is not None and rows is not None:
        rows(keys, gt, w["ape"], w["norm"], state["ik_buf"], state["gt_buf"], state["pk"], pos, k, int(rope[0]), float(rope[1]), float(eps),
             val_rec=state["_irec"] if has_rec else None, gt_rec=state["_grec"] if has_rec else None)
        return
    for t in range(T):
        pt = pos if T == 1 else pos[t:t + 1]
        if rope is not None:
            kt.kpool_rms_rope_update_step(keys[t:t + 1], gt[t:t + 1], w["ape"], w["norm"], state["ik_buf"], state["gt_buf"], state["pk"], pt, k,
                                          int(rope[0]), float(rope[1]), float(eps))
        else:
            kt.kpool_update_step(keys[t:t + 1], gt[t:t + 1], w["ape"], state["ik_buf"], state["gt_buf"], state["pk"], pt, k)
        if has_rec and t < T - 1:              # per-row staging snapshot: a rewind to row t restores it (state_iface)
            state["_grec"][t] = state["gt_buf"]
            state["_irec"][t] = state["ik_buf"]


class StagedBlocks:
    def __init__(self, state):
        self.state = state

    def step(self, be, o, r, T: int, cur, cur_pos):
        state, d, k, rope, w = self.state, r.d, r.k, r.rope, r.w
        init_buffers(o, state, d, k, cur)
        kt = be.fused_kernels(cur)
        if T > 8 or kt is None or o.is_dtype(cur, "float64") or not _plan.static_shape(d, k) or not (rope is None or _plan.static_rope(rope[0], d)):
            return None
        has_rec = "_grec" in state and "_irec" in state and state["_grec"].shape[0] >= T
        if T > 1 and not has_rec and (not be.has_positions(cur_pos, T) or state.get("_tap_rows")):
            return None
        capturing = be.capturing(cur)
        pos, end = positions(o, be, cur_pos, state, T, cur), None
        if not capturing:
            end = host_pos(pos, -1)
            grow_blocks(o, state, end // k + 2, k, cur)
        staged_update(kt, w, rope, k, r.eps, r.keys, r.gt, state, pos, T, has_rec)
        if not capturing:
            state["n"] = end + 1
        return (pos, *_plan.window(state, None if capturing else end // k + 2, min_rows=r.top_k // k), None)

    def append(self, be, o, r, T: int, cur):
        state, k = self.state, r.k
        n0 = int(state["n"])
        rem0, p0 = n0 % k, n0 // k
        buf_v = o.concat([state["ik_buf"][:rem0], r.keys], 0) if rem0 else r.keys
        buf_g = o.concat([state["gt_buf"][:rem0], r.gt], 0) if rem0 else r.gt
        m = buf_g.shape[0] // k
        if m > 0:
            grow_blocks(o, state, p0 + m + 2, k, cur)
            state["pk"][p0:p0 + m] = r.close(buf_v, buf_g, p0, m)
        rem = buf_g.shape[0] - m * k
        if rem > 0:                                                      # the rows past the last full block stay staged
            state["ik_buf"][:rem] = buf_v[m * k:]
            state["gt_buf"][:rem] = buf_g[m * k:]
        state["n"] = n0 + T
        if SI.block_taps(cur.device) and not be.capturing(cur):          # marks: the counter and the open pool block's rows after row r
            state["_tap_ok"] = 1
            for mk, snap in _plan.tap_snapshots(o, state, SI.tap_take(state, T), n0, k, buf_v, buf_g):
                SI.tap_put(state, mk, snap)
        return n0, state["pk"][:(n0 + T) // k]


def _rank_rows(be, o, iq, wt, pk, pos, n0: int, k: int, end_in_tail: bool, n: int, scale, counted: bool, T: int):
    """(order, take) [R, <= n] of prompt rows n0 ..: the best visible blocks of each row"""
    P = pk.shape[0]
    got = be.stream_set(iq, pk, wt, pos, k, end_in_tail, n, scale)       # the selection alone, no [R, P] scores in memory
    if got is not None:
        return got
    sc = be.prompt_scores(iq, pk, wt, n0, k, end_in_tail, scale, T)      # a fused scorer, None = the dense reference
    if sc is None:
        sc = _plan.mask_visible(o, _plan.dense_scores(o, iq, wt, pk, scale), pos, o.arange_like(P, pos) * k + (k - 1), end_in_tail)
    if not counted or be.top_set is None:
        return be.top_blocks3(sc, min(n, P))[1:]
    order = (be.top_set(sc, n) if P else o.cast(sc, "int64"))[:, :n]     # the stable sort's first n ids (as a set)
    cnt = o.clip(_plan.visible_groups(o, pos, P, k, end_in_tail), 0, n)  # visible blocks sort first: take the first min(visible, n)
    return order, o.arange_like(order.shape[1], pos)[None, :] < cnt[:, None]


def selection_rule(be, d: int, k: int, top_k: int, select_tail, rope):
    """(blocks a row takes, score scale, the row's own block is its tail, the tail argument of the selection) of a call"""
    n = max(0, top_k // k - int(bool(select_tail))) if rope is not None else top_k // k
    scale = None if rope is not None else d ** -0.5
    end_in_tail = bool(select_tail) and (rope is not None or be.end_block_in_tail)
    tail = end_in_tail if select_tail or rope is not None or be.end_block_in_tail else None      # sparse_mla.tail_start's rule, None = no tail
    return n, scale, end_in_tail, tail


def buffered(be, o, cur, qa, *, n_head, head_dim, top_k, kpool, select_tail, rope, eps, cur_pos, state, **w):
    """-> a PoolRows (a fixed-shape step, prompt rows), a dense mask (allow_rows) or None (every block visible).
    rope = (rope_dim, rope_base) with value / norm set, or None for the NoPE form; w: the indexer's weights by name."""
    T, d, H, k = cur.shape[0], head_dim, n_head, kpool
    r = Rows(be, o, cur, qa, w, H=H, d=d, k=k, rope=rope, eps=eps)
    r.top_k, cur = top_k, r.cur
    n, scale, end_in_tail, tail = selection_rule(be, d, k, top_k, select_tail, rope)
    store = be.kpool_store(state)
    st = store.step(be, o, r, T, cur, cur_pos)
    if st is not None:                                                   # one batched scoring + one top-k over all rows
        pos, pk, gend, width = st
        iq, wt = r.query(pos)
        sc = step_scores(be, o, iq, wt, pk, pos, k, end_in_tail, gend, scale)
        _, order, take = be.top_blocks3(sc, min(n, pk.shape[0]))
        return be.step_allow(order, take, pos, width, k, tail)
    n0, pk = store.append(be, o, r, T, cur)
    S, P = n0 + T, (n0 + T) // k
    if P <= n and be.causal_when_all_kept(o, cur, T, select_tail, rope):
        return None
    pos = o.arange(n0, S, o.device_of(cur))
    iq, wt = r.query(pos)
    c = be.score_rows(H, P) or T
    parts = [_rank_rows(be, o, iq[a:a + c], wt[a:a + c], pk, pos[a:a + c], n0 + a, k, end_in_tail, n, scale, rope is not None, T) for a in range(0, T, c)]
    order, take = parts[0] if len(parts) == 1 else (o.concat(list(x), 0) for x in zip(*parts))
    return be.allow_rows(order, take, pos, S, k, tail)


def buffered_batch(be, o, cur, qa, *, states, rows, n_head, head_dim, top_k, kpool, select_tail, rope, eps, attn_k, attn_q_b, k_norm, proj, ape,
                   gate, norm, value, pos):
    """a decode / verify step (1 .. 8 rows per session) of N sessions' fixed-shape k-pool indexers at once: the dense products of all rows together
    (each weight read once per 8 rows instead of once per session), each session's pooled-key update and scores on its own buffers into one score
    matrix, one top-k for all rows. The same operations as buffered()'s step path; one PoolRows per session. None = the per-session loop."""
    N, M, d, H, k = len(states), int(rows), int(head_dim), int(n_head), int(kpool)
    if (N < 2 or not 1 <= M <= 8 or value is None or cur.shape[0] != N * M or o.is_dtype(cur, "float64") or not be.has_positions(pos, N * M)
            or pos.reshape(-1).shape[0] != N * M or not _plan.static_shape(d, k) or not _plan.static_rope(rope[0], d) or any("pk" not in st for st in states)):
        return None
    kt = be.fused_kernels(cur)
    if kt is None or not kt.kpool_scores_ok(H, d):
        return None
    records = [M > 1 and "_grec" in st and "_irec" in st and st["_grec"].shape[0] >= M for st in states]
    if M > 1 and any(not rec and st.get("_tap_rows") for st, rec in zip(states, records)):
        return None                                                      # marks without rewind records: buffered()'s appending path
    if any(not o.is_dtype(st["pk"], "float32") for st in states):
        return None
    capturing = be.capturing(cur)
    pos1 = pos.reshape(-1)
    part = lambda x, i: x[i * M:(i + 1) * M]
    ends = [None] * N
    if not capturing:
        ends = host_list(pos1)[M - 1::M]
        for st, end in zip(states, ends):
            grow_blocks(o, st, end // k + 2, k, cur)
    # each session's buffer follows its own length (and the captured window): a row of the matrix is scored up to it
    pks = [_plan.window(st, None if end is None else end // k + 2, min_rows=top_k // k)[0] for st, end in zip(states, ends)]
    caps = [int(pk.shape[0]) for pk in pks]
    cap = max(caps)
    f32 = lambda a: o.cast(a, "float32")
    if o.is_dtype(cur, "float16"):
        cur = f32(cur)
    if o.is_dtype(qa, "float16"):
        qa = f32(qa)
    by8 = lambda f, a, w: o.concat([f(o, a[i:i + 8], w) for i in range(0, a.shape[0], 8)], 0) if a.shape[0] > 8 else f(o, a, w)    # the rows' GEMV
    ik = be.kpool_rms(o, by8(be.kpool_mm, cur, attn_k), k_norm, eps)
    val_t, gt_t = f32(by8(be.kpool_mm, ik, value)), f32(by8(be.kpool_mm, ik, gate))
    for i, st in enumerate(states):
        staged_update(kt, dict(ape=ape, norm=norm), rope, k, eps, part(val_t, i), part(gt_t, i), st, part(pos1, i), M, records[i])
    iq = f32(_rope_tail(be, by8(be.kpool_mm, qa, attn_q_b).reshape(N * M, H, d), pos1, rope))
    wt = (by8(be.kpool_head_mix, f32(cur), proj) / math.sqrt(d * H)).reshape(N * M, H)
    n, _, end_in_tail, tail = selection_rule(be, d, k, top_k, select_tail, rope)
    sc = o.empty((N * M, cap), "float32", cur)
    for i, pk in enumerate(pks):                        # each session on its own pooled keys (aligned buffers: vector loads), its rows of sc
        kt.kpool_scores(part(iq, i), part(wt, i), pk, part(pos1, i), caps[i], k, end_in_tail, out=part(sc, i)[:, :caps[i]])
        if caps[i] < cap:
            part(sc, i)[:, caps[i]:] = -math.inf                         # no block there
    if len({min(n, c) for c in caps}) == 1:
        width, step = min(n, cap), max(1, 16 // M) * M                   # rows a top-n launch covers (kpool_pf.topn): whole sessions, <= 16
        got = [be.top_blocks3(sc[a:a + step], width)[1:] for a in range(0, N * M, step)]
        order, take = got[0] if len(got) == 1 else (o.concat(list(x), 0) for x in zip(*got))
        picks = [(part(order, i), part(take, i)) for i in range(N)]
    else:                                                                # a session with fewer blocks than the top-n: its own width, as alone
        order = None
        picks = [be.top_blocks3(part(sc, i)[:, :c], min(n, c))[1:] for i, c in enumerate(caps)]
    if not capturing:
        for st, end in zip(states, ends):
            st["n"] = end + 1
    if M == 1 and order is not None:                                     # one selection cut into its rows: a reader of all of them takes it whole
        return PoolRows(order, take, pos1, k, tail).rows()
    return [be.step_allow(order, take, part(pos1, i), None, k, tail) for i, (order, take) in enumerate(picks)]


def appended_batch(be, o, cur, qa, *, states, rows, n_head, head_dim, top_k, kpool, select_tail, rope, eps, **w):
    """a decode / verify step (`rows` rows per session) of N growing stores at once: the dense products of all rows together, each session's rows
    appended to its own store and scored against its own pooled keys, then one visibility mask and one top-k over all rows. Per session the same
    operations as buffered(). -> the sessions' selections as the per-session loop returns them, None = that loop (also the NoPE form, whose
    short sessions may stand for the causal mask)."""
    N, M, d, H, k = len(states), int(rows), int(head_dim), int(n_head), int(kpool)
    stores = [be.kpool_store(st) for st in states]
    if (N < 2 or not 1 <= M <= 8 or cur.shape[0] != N * M or be.top_set is not None or o.is_dtype(cur, "float64")
            or rope is None or getattr(be, "rope_heads_sessions", None) is None
            or not all(getattr(type(st), "appends_rows", False) for st in stores)):
        return None
    from kyojin_core.graph.batch import _cat_rows
    n, scale, end_in_tail, tail = selection_rule(be, d, k, top_k, select_tail, rope)
    r = Rows(be, o, cur, qa, w, H=H, d=d, k=k, rope=rope, eps=eps)
    pks, spans = [], []
    for i, store in enumerate(stores):
        own = copy.copy(r)
        own.keys, own.gt = r.keys[i * M:(i + 1) * M], r.gt[i * M:(i + 1) * M]
        n0, pk = store.append(be, o, own, M, cur)
        pks.append(pk)
        spans.append((n0, n0 + M))
    P = [int(pk.shape[0]) for pk in pks]
    pos = o.asarray([a + j for a, _ in spans for j in range(M)], "int32")
    if (dev := o.device_of(cur)) is not None:
        pos = o.to(pos, dev)
    iq, wt = r.query(pos, sessions=N)
    cap = max(P)
    if cap == 0:                                                         # no session has a whole block yet: no launch over 0 keys
        order = o.zeros((N * M, 0), "int32", pos)
        take = order < 0
    else:
        sc = []
        for i, pk in enumerate(pks):
            if not P[i]:                                                 # no whole block yet: nothing to score (as prompt_scores), no launch over 0 keys
                sc.append(o.zeros((M, cap), "float32", iq))
                continue
            one = _plan.dense_scores(o, iq[i * M:(i + 1) * M], wt[i * M:(i + 1) * M], pk, scale)
            sc.append(one if P[i] == cap else o.concat([one, o.zeros((M, cap - P[i]), "float32", one)], 1))       # past a session's blocks: not visible
        sc = _plan.mask_visible(o, o.concat(sc, 0), pos, o.arange_like(cap, pos) * k + (k - 1), end_in_tail)
        _, order, take = be.top_blocks3(sc, min(n, cap))
    cut = lambda x, i: x[i * M:(i + 1) * M]
    if any(be.keeps_blocks(cut(pos, i), end, k) for i, (_, end) in enumerate(spans)):
        return _cat_rows([be.allow_rows(cut(order, i), cut(take, i), cut(pos, i), end, k, tail) for i, (_, end) in enumerate(spans)])
    # dense masks: built once for all rows over the longest session (a row's keys end at its own position), each session takes its columns
    mask = PoolRows(order, take, pos, k, tail, max(end for _, end in spans)).to_dense_mask()
    return _cat_rows([cut(mask, i)[:, :end] for i, (_, end) in enumerate(spans)])


class KpoolIndexerBlocks:
    """the k-pool indexer blocks over the op table `stream_ops`. A backend supplies linear, rope_heads and the launches: top_blocks3(sc, n) ->
    (values, order, take), top_set(sc, n) (None: top_blocks3 already keeps the lower id on ties), prompt_scores(iq, pk, wt, n0, k, tail, scale, rows of the call) -> masked scores | None,
    keeps_blocks(pos, n_tot, k), fused_kernels(x) -> capture-safe kernel module | None, capturing(x), has_positions(pos, T)."""
    kpool_wide_rows = True                   # the rotary form widens an fp16 stream before its products
    top_set = None
    def stream_set(self, *a): return None    # (iq, pk, wt, pos, k, tail, n, scale) -> (order, take) in no order, None = score, then top_set
    end_block_in_tail = True                 # NoPE form: a row that ends a block keeps it through its tail (False: the block competes by score)
    kpool_store = staticmethod(StagedBlocks)

    def kpool_mm(self, o, a, w): return rows_mm(self, o, a, w)               # fp16 / bf16 dense weights (GGUF > 2 MB) without upcasting w
    def kpool_head_mix(self, o, cur, w): return self.kpool_mm(o, cur, w)     # head weights of the rotary form, cur fp32
    def kpool_rms(self, o, v, w, eps): return _BM.rms_norm(o, o.cast(v, "float32"), w, eps)

    def rope_blocks(self, o, pk, p0, k, rope):
        """pooled keys [m, d] rotated at the first row of their block"""
        return _rope_tail(self, pk, o.arange(p0, p0 + pk.shape[0], o.device_of(pk)) * k, rope)

    def causal_when_all_kept(self, o, cur, T, select_tail, rope):
        """may None (the causal mask) stand for a selection that keeps every block"""
        return T > 1 and self.fused_kernels(cur) is not None and not o.is_dtype(cur, "float64")

    def score_rows(self, H, P): return None                                          # query rows per scoring launch (None: all)

    def step_allow(self, order, take, pos, width, k, select_tail):
        return PoolRows(order, take, pos, k, select_tail, width)

    def allow_rows(self, order, take, pos, n_tot, k, select_tail):
        """prompt / growing-store rows: the selection itself where the attention reads its key lists (keeps_blocks), else the dense mask"""
        sel = PoolRows(order, take, pos, k, select_tail, n_tot)
        return sel if self.keeps_blocks(pos, n_tot, k) else sel.to_dense_mask()

    def kpool_indexer_batch(self, cur, qa, *, states, rows, n_head, head_dim, top_k, kpool, select_tail, rope_dim, rope_base, eps, attn_k, attn_q_b,
                            k_norm, proj, ape, gate, norm=None, value=None, k_norm_bias=None):
        """graph/batch.run_batch hook: N sessions x 1 decode row of fixed buffers, or x `rows` rows of growing stores; None = per-session loop"""
        rope = (rope_dim, rope_base)
        if value is not None and (y := appended_batch(self, self.stream_ops, cur, qa, states=states, rows=rows, n_head=n_head, head_dim=head_dim,
                                                      top_k=top_k, kpool=kpool, select_tail=select_tail, rope=rope, eps=eps, attn_k=attn_k,
                                                      attn_q_b=attn_q_b, k_norm=k_norm, proj=proj, ape=ape, gate=gate, norm=norm, value=value,
                                                      k_norm_bias=k_norm_bias)) is not None:
            return y
        return buffered_batch(self, self.stream_ops, cur, qa, states=states, rows=rows, n_head=n_head, head_dim=head_dim, top_k=top_k, kpool=kpool,
                              select_tail=select_tail, rope=(rope_dim, rope_base), eps=eps, attn_k=attn_k, attn_q_b=attn_q_b, k_norm=k_norm, proj=proj,
                              ape=ape, gate=gate, norm=norm, value=value, pos=getattr(self, "_batch_pos", None))

    def kpool_indexer(self, cur, qa, *, n_head, head_dim, top_k, kpool, select_tail, rope_dim, rope_base, eps, attn_k, attn_q_b, k_norm, proj, ape, gate,
                      norm=None, value=None, k_norm_bias=None, state):
        """DSA k-pool indexer: value set = the rotary form, else the NoPE form"""
        return buffered(self, self.stream_ops, cur, qa, n_head=n_head, head_dim=head_dim, top_k=top_k, kpool=kpool, select_tail=select_tail,
                        rope=None if value is None else (rope_dim, rope_base), eps=eps, attn_k=attn_k, attn_q_b=attn_q_b, k_norm=k_norm,
                        k_norm_bias=k_norm_bias, proj=proj, ape=ape, gate=gate, norm=norm, value=value, cur_pos=getattr(self, "_cur_pos", None),
                        state=state)
