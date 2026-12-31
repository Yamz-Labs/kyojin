"""QSA block-mean key indexer, written once over an op table (`ops`) for every state layout and array library.
State: tail_k [R, hd] = the open block's key rows, row of position p at slot p % R; blk_k [cap, hd] = one pooled key per block of r positions.
- counted state (dict): `n` rows held, R = r, blk_k grows, `_blk_ids` its block ids; laid out for the spec/state_iface rewinds;
- FixedQsaState: no counter (positions come from the step), R = r + KEEP_ROWS: rows of a rejected verify tail never overwrite live ones."""
from __future__ import annotations

from kyojin_core.graph.hc_swa_ops import KEEP_ROWS
from kyojin_core.graph import kpool_plan as _plan
from kyojin_core.graph.arena import ArenaStates
from kyojin_core.graph.block_math import rms_norm
from kyojin_core.graph.fixed_state import row
from kyojin_core.graph.mla_state import GrowingRows
from kyojin_core.graph.poshint import host_list, host_pos
from kyojin_core.graph.qsa_allow import BlockRows, block_scores, top_ids
from kyojin_core.kv import own_rows
from kyojin_core.spec.state_iface import in_verify, tap_put, tap_take, taps_on


class FixedQsaState(GrowingRows, dict):
    """QSA indexer state of a fixed shape: pooled block keys [cap // r + 8, hd], the partial block's rows as a ring [r, hd] (row p % r)"""
    fixed = True
    grows = (("blk_k", 0),)

    def __init__(self, cap, spec=None):
        super().__init__()
        self._set_cap(cap)
        self.live = None
        self.spec = spec or {}
        # kv/own_rows: from the spec, so every state of a slot agrees (a program moves between them); the key of the open block is never scored (fold_rows)
        self.appends = {"blk_k": (0, int(self.spec["block"]))} if self.spec.get("block") else {}

    def _ratio(self) -> int:
        return int(self.spec.get("block") or self["tail_k"].shape[0] - KEEP_ROWS)

    def buf_rows(self, name, cap):
        return cap // self._ratio() + 8

    def cap_of(self, name, rows):
        return (rows - 8) * self._ratio()


BLOCKS = ("blk_k", "_blk_ids")            # the pool buffers of a counted state (kpool_plan.grow / window)


def q_norm_rows(ops, q, w, eps):
    """query rows -> fp32 rms(q) * (1 + w)"""
    return ops.rms(ops.cast(q, "float32"), eps) * (1.0 + ops.cast(w, "float32"))


def project(be, ops, x, pos, rows, *, n_head, hd, rope_dim, rope_base, eps, qk, q_norm):
    """one q / k projection: (normed + rotated queries [rows, n_head, hd], key rows [rows, hd] in the projection's dtype)"""
    proj = be.linear(x, weight=qk).reshape(rows, n_head + 1, hd)
    q = proj[:, :n_head]
    qn = ops.q_norm(q, q_norm, eps)
    return ops.rope_q(q_norm_rows(ops, q, q_norm, eps) if qn is None else qn, pos, rope_dim, rope_base), proj[:, n_head]


def block_keys(ops, rows, kw, p0, rope_dim, rope_base, eps):
    """pooled keys of the completed blocks p0 .. p0 + m - 1: rows [m, r, hd] -> rms(block mean) * kw, rotated at the block's first position"""
    m, r = rows.shape[0], rows.shape[1]
    return ops.rope_at(ops.rms(ops.mean_axis(rows, 1), eps) * kw, ops.arange(p0, p0 + m, ops.device) * r, rope_dim, rope_base)


def init_state(ops, state, r: int, hd: int):
    """first use: the open block's rows and the block-key buffer (a counted state: sized for the served ctx)"""
    if state.get("blk_k") is not None and state["blk_k"].shape[0]:
        return
    fixed = getattr(state, "fixed", False)
    cap_p = state.cap // r + 8 if fixed else _plan.init_blocks(state.get("max_ctx"), r)
    state["tail_k"] = ops.zeros((r + KEEP_ROWS if fixed else r, hd), "float32", ops.device)
    state["blk_k"] = ops.zeros((cap_p, hd), "float32", ops.device)
    if not fixed:
        state["n"], state["_blk_ids"] = 0, ops.arange(0, cap_p, ops.device)


def grow_blocks(ops, state, need_p):
    _plan.grow(ops, state, need_p, lambda cap: ops.arange(0, cap, ops.device), *BLOCKS)


def ring_rows(ops, ring, p: int, n: int):
    """the rows of positions p .. p + n - 1"""
    R = ring.shape[0]
    s = p % R
    return ring[s:s + n] if s + n <= R else ops.concat([ring[s:], ring[:s + n - R]], 0)


def ring_put(ops, ring, p: int, rows):
    """ring with `rows` at the positions p .. p + n - 1"""
    R, n = ring.shape[0], rows.shape[0]
    s = p % R
    k = min(n, R - s)
    ring = ops.set_rows(ring, s, rows[:k])
    return ring if k == n else ops.set_rows(ring, 0, rows[k:])


def step_blocks(ops, state, r, need_p, min_rows):
    """(block keys, their ids, S) a decode step scores: the blocks below the live bound S of a fixed state, else kpool_plan.window (S None)"""
    if not getattr(state, "fixed", False):
        return (*_plan.window(state, need_p, min_rows, *BLOCKS), None)
    S = min(int(state.live), state.cap) if state.live else state.cap
    return state["blk_k"][:S // r], ops.arange(0, S // r, ops.device), S


class ArrayQsaOps:
    """the QSA primitives of immutable arrays under a traced step, mixed into an op table; an in-place backend overrides them with its kernels"""
    qsa_fold = None                                        # the one-launch block folds (ext), None = the array ops below
    q_norm = staticmethod(lambda q, w, eps: None)          # q_norm_rows in one launch, None = the array ops

    def rms(self, x, eps):
        """x over its RMS along the last axis, in x's dtype"""
        return rms_norm(self, x, None, eps, cast_f32=False)

    def rope_at(self, x, positions, dims, base):
        """neox rotary of one head per row, x [rows, hd]"""
        return self._rope1(x, positions, dims, base)

    def rope_q(self, q, positions, dims, base):
        """neox rotary of [rows, n_head, hd] at one position per row"""
        return self._rope1(q.swapaxes(0, 1), positions, dims, base).swapaxes(0, 1)

    def traced(self) -> bool:
        """is this step recorded for a replay (no host read of a position)"""
        return True

    def step_ready(self, state, x, T, hd, r, rope_dim) -> bool:
        """can T rows run as a static step (fixed shapes, device positions)"""
        return T <= 8 and getattr(state, "fixed", False)

    def batch_ready(self, states, x, pos, T, hd, r, rope_dim) -> bool:
        return all(self.step_ready(st, x, T, hd, r, rope_dim) for st in states)

    def row_positions(self, pos, state, T):
        return self.cast(pos, self.INDEX)

    def fused_scores(self, qn, blk, cc, hd):
        """the visible block scores of a prompt pass in one kernel, None = qsa_allow.block_scores"""
        return None

    def top_blocks(self, sc, n, single=False):
        """(block ids, valid) [R, n] of the best blocks per row; valid None: the descriptor compares the ids with the completed count"""
        return top_ids(self, sc, n), None

    def pick_blocks(self, states, qn, pos, r, hd, n):
        """the selections of one row of each session, scored and picked at once for all of them, None = block_scores + top_blocks"""
        return None

    def step_allow(self, top, valid, pos, r, S, P):
        return BlockRows(self, top, pos + 1, P, r, S=S, cc=pos // r)

    def rows_allow(self, top, cc, qe, r, S, P, block_topk):
        return BlockRows(self, top, qe[:, 0], P, r, block_topk, S=S, cc=cc[:, 0])

    def fold_rows(self, state, k_raw, k_norm, pos, *, r, hd, rope_dim, rope_base, eps):
        """T key rows into the ring and the block rows they belong to. The block key is written at every row: an incomplete block sits at an index
        >= the completed count, so it is never scored."""
        tail, T = state["tail_k"], k_raw.shape[0]
        R, kf, kw, kn = tail.shape[0], self.cast(k_raw, "float32"), 1.0 + self.cast(k_norm, "float32"), None
        if self.qsa_fold is not None:
            inv = self.rope_inv(rope_dim, rope_base)
            kn = self.qsa_fold.fold_kn(tail, kf, pos, kw, inv, eps, r, R, hd, rope_dim) if T == 1 else \
                self.qsa_fold.fold_kn_batch(tail, kf, pos[:1], kw, inv, eps, r, R, hd, rope_dim, T)
        if T > 1 and kn is not None:
            state["tail_k"], state["blk_k"] = self.put_verify_rows(tail, state["blk_k"], kf, kn, pos, r)
            return
        for t in range(T):
            p = pos[t:t + 1]
            tail = self.put_rows(tail, kf[t:t + 1], p % R, 0)
            if kn is None:
                rows = self.gather(tail, (p - (r - 1) + self.arange(0, r, self.device)) % R, 0)
                row = self.rope_at(self.rms(self.mean_axis(rows, 0)[None], eps) * kw, p - (r - 1), rope_dim, rope_base)
            else:
                row = kn[t:t + 1]
            if T > 1 or own_rows.append(self, [state], ("blk_k",), (row,), p // r, p) is None:
                state["blk_k"] = self.put_rows(state["blk_k"], row, p // r, 0)
        state["tail_k"] = tail

    def put_verify_rows(self, tail, blk, kf, kn, pos, r):
        """(ring, block keys) with T consecutive rows at pos, one write each instead of a chain of T: a block keeps the key of its last row. The rows touch at
        most (T + r - 2) // r + 1 blocks; one that fewer reach repeats the last write (same place, same key)."""
        T, last = kf.shape[0], pos[-1:]
        span = (T + r - 2) // r + 1
        end = self.minimum((pos[:1] // r + self.arange(1, span + 1, self.device)) * r - 1, last)      # the last of these positions in each block
        put = lambda buf, rows, at: self.put_along(buf, at[:, None], self.cast_like(rows, buf), 0)
        return put(tail, kf, pos % tail.shape[0]), put(blk, self.gather(kn, end - pos[:1], 0), end // r)

    def fold_sessions(self, be, states, k_raw, k_norm, pos, *, r, hd, rope_dim, rope_base, eps) -> bool:
        """fold_rows of one row per session in one launch over the stacked rings; False = not available. A round whose pool owns the rings (the states
        hold none) folds them here in every case: row by row where the kernel does not take the shape"""
        bp, cur = getattr(be, "_batch_pool", None), getattr(be, "_cur", None)
        pooled = bp is not None and cur is not None and cur.state in bp["qsa_tail"]
        if self.qsa_fold is None and not pooled:
            return False
        tails = bp["qsa_tail"][cur.state] if pooled else self.stack([st["tail_k"] for st in states], 0)
        out = None if self.qsa_fold is None else self.qsa_fold.fold_kn_sessions(
            tails, self.cast(k_raw, "float32"), pos, 1.0 + self.cast(k_norm, "float32"), self.rope_inv(rope_dim, rope_base), eps, r, tails.shape[1], hd, rope_dim)
        if out is None:
            if pooled:
                for i, st in enumerate(states):
                    st["tail_k"] = row(tails, i)
                    self.fold_rows(st, k_raw[i:i + 1], k_norm, pos[i:i + 1], r=r, hd=hd, rope_dim=rope_dim, rope_base=rope_base, eps=eps)
                bp["qsa_tail"][cur.state] = self.stack([st.pop("tail_k") for st in states], 0)
            return pooled
        kn, tails = out
        if pooled:
            bp["qsa_tail"][cur.state] = tails
        done = own_rows.append(self, states, ("blk_k",), (kn,), pos // r, pos) is not None
        for i, st in enumerate(states):
            if not done:
                st["blk_k"] = self.put_rows(st["blk_k"], kn[i:i + 1], pos[i:i + 1] // r, 0)
            if not pooled:
                st["tail_k"] = row(tails, i)
        return True


def qsa_indexer(be, ops, x, pos, *, n_head, head_dim, budget, compress_ratio, rope_dim, rope_base, eps, qk, q_norm, k_norm, state):
    """allow of T rows: None (every block fits the budget) or a descriptor. A static step reads its positions on the device; any other pass pools its
    rows from the host counter."""
    r, hd = int(compress_ratio), int(head_dim)
    rope = dict(rope_dim=rope_dim, rope_base=rope_base, eps=eps)
    qn, k_raw = project(be, ops, x, pos, x.shape[0], n_head=n_head, hd=hd, qk=qk, q_norm=q_norm, **rope)
    return _rows_pass(ops, x, qn, k_raw, pos, state, r=r, hd=hd, block_topk=int(budget) // r, k_norm=k_norm, **rope)


def _rows_pass(ops, x, qn, k_raw, pos, state, *, r, hd, rope_dim, **kw):
    """the projected rows of one session: a static step where the state is ready for it, else the pooled pass"""
    init_state(ops, state, r, hd)
    run = static_step if ops.step_ready(state, x, x.shape[0], hd, r, rope_dim) else pooled_pass
    return run(ops, qn, k_raw, pos, state, r=r, hd=hd, rope_dim=rope_dim, **kw)


def static_step(ops, qn, k_raw, pos, state, *, r, hd, block_topk, k_norm, **rope):
    """decode / verify rows: fixed shapes, device positions (capture and compile safe)"""
    T = qn.shape[0]
    pos = ops.row_positions(pos, state, T)
    end = None if ops.traced() else host_pos(pos, -1)
    if end is not None:
        grow_blocks(ops, state, end // r + 2)
        state["n"] = end + 1
    ops.fold_rows(state, k_raw, k_norm, pos, r=r, hd=hd, **rope)
    picked = ops.pick_blocks([state], qn, pos, r, hd, block_topk) if T == 1 else None
    if picked is not None:
        return picked[0]
    bk, ids, S = step_blocks(ops, state, r, None if end is None else end // r + 2, block_topk)
    P = bk.shape[0]
    if S is not None and P <= block_topk:
        return None
    sc = block_scores(ops, ops.cast(qn, "float32"), bk, (pos // r)[:, None], hd, ids)
    return ops.step_allow(*ops.top_blocks(sc, min(block_topk, P), single=T == 1), pos, r, S, P)


def pooled_pass(ops, qn, k_raw, pos, state, *, r, hd, block_topk, k_norm, rope_dim, rope_base, eps):
    """an eager pass of any length: whole blocks are pooled from the host counter, the rows of the open block stay in the ring"""
    T = qn.shape[0]
    n0 = int(state["n"]) if "n" in state else host_pos(pos)
    rem0, p0, kf, tail = n0 % r, n0 // r, ops.cast(k_raw, "float32"), state["tail_k"]
    buf = ops.concat([ring_rows(ops, tail, n0 - rem0, rem0), kf], 0) if rem0 else kf
    m = buf.shape[0] // r
    if m > 0:
        grow_blocks(ops, state, p0 + m + 2)
        kn = block_keys(ops, buf[:m * r].reshape(m, r, hd), 1.0 + ops.cast(k_norm, "float32"), p0, rope_dim, rope_base, eps)
        state["blk_k"] = ops.set_rows(state["blk_k"], p0, kn)
    if buf.shape[0] > m * r:
        state["tail_k"] = ring_put(ops, tail, (p0 + m) * r, buf[m * r:])
    S = n0 + T
    if "n" in state:
        state["n"] = S
    if taps_on(ops, kf):                                                   # marks: the counter and the open block's rows after row rr of this call
        state["_tap_ok"] = 1
        for mk, rr in tap_take(state, T):
            rem, tk = (n0 + rr) % r, ops.own_copy(state["tail_k"])
            tap_put(state, mk, {"n": n0 + rr, "tail_k": ring_put(ops, tk, n0 + rr - rem, buf[rem0 + rr - rem:rem0 + rr]) if rem else tk})
    rec = state.get("_trec") if 1 < T <= 8 else None
    if rec is not None and rec.shape[0] >= T:                             # an armed verify: the open block after every row but the last, as fold_rows records it
        for rr in range(1, T):
            rem, tk = (n0 + rr) % r, ops.own_copy(state["tail_k"])
            rec[rr - 1] = ring_put(ops, tk, n0 + rr - rem, buf[rem0 + rr - rem:rem0 + rr]) if rem else tk
    P = S // r
    if P <= block_topk:
        return None
    q_pos = ops.cast(ops.to(pos, ops.device), ops.INDEX)
    cc, bk = (q_pos // r)[:, None], state["blk_k"][:P]
    sc = ops.fused_scores(qn, bk, cc, hd)
    if sc is None:
        sc = block_scores(ops, ops.cast(qn, "float32"), bk, cc, hd)
    return ops.rows_allow(ops.top_blocks(sc, min(block_topk, P))[0], cc, q_pos[:, None] + 1, r, S, P, block_topk)


def qsa_indexer_batch(be, ops, x, pos, *, states, rows, n_head, head_dim, budget, compress_ratio, rope_dim, rope_base, eps, qk, q_norm, k_norm):
    """static_step of N sessions x `rows` rows: ONE q / k projection, norm and rope; at one row per session also ONE fold launch and one score + top-k per
    group of sessions scoring the same number of blocks. One allow per session, or None = the per-session loop. `rows` a list: the rows of each session
    (prompt slices of a mixed pass), the projection once, then each session's own pass."""
    N, r, hd, block_topk = len(states), int(compress_ratio), int(head_dim), int(budget) // int(compress_ratio)
    if isinstance(states, ArenaStates):
        if isinstance(rows, (list, tuple)):                           # arena_fold takes the same number of rows from every slot
            return None
        T = int(rows)
        qn_k = project(be, ops, x, pos, N * T, n_head=n_head, hd=hd, qk=qk, q_norm=q_norm, rope_dim=rope_dim, rope_base=rope_base, eps=eps)
        arena_fold(ops, states, qn_k[1], k_norm, ops.cast(pos.reshape(-1), ops.INDEX), r=r, hd=hd, rope_dim=rope_dim, rope_base=rope_base, eps=eps)
        return [None] * N                                              # SlotArena.max_pos = the budget: every block fits
    if isinstance(rows, (list, tuple)):
        if N < 2 or x.shape[0] != sum(rows):
            return None
        rope, outs, a = dict(rope_dim=rope_dim, rope_base=rope_base, eps=eps), [], 0
        qn, k_raw = project(be, ops, x, pos, sum(rows), n_head=n_head, hd=hd, qk=qk, q_norm=q_norm, **rope)
        for st, T in zip(states, rows):
            outs.append(_rows_pass(ops, x[a:a + T], qn[a:a + T], k_raw[a:a + T], pos[a:a + T], st, r=r, hd=hd, block_topk=block_topk, k_norm=k_norm, **rope))
            a += T
        return outs
    T = int(rows)
    if N < 2 or x.shape[0] != N * T or not ops.batch_ready(states, x, pos, T, hd, r, rope_dim):
        return None
    rope = dict(rope_dim=rope_dim, rope_base=rope_base, eps=eps)
    for st in states:
        init_state(ops, st, r, hd)
    qn, k_raw = project(be, ops, x, pos, N * T, n_head=n_head, hd=hd, qk=qk, q_norm=q_norm, **rope)
    pos = ops.cast(pos.reshape(-1), ops.INDEX)
    if T == 1 and not ops.traced():
        for st, end in zip(states, host_list(pos)):
            grow_blocks(ops, st, int(end) // r + 2)
            st["n"] = int(end) + 1
    if T > 1 or not ops.fold_sessions(be, states, k_raw, k_norm, pos, r=r, hd=hd, **rope):
        cut = [slice(i * T, (i + 1) * T) for i in range(N)]
        return [static_step(ops, qn[c], k_raw[c], pos[c], st, r=r, hd=hd, block_topk=block_topk, k_norm=k_norm, **rope) for c, st in zip(cut, states)]
    picked = ops.pick_blocks(states, qn, pos, r, hd, block_topk)
    if picked is not None:
        return picked
    outs, groups = [None] * N, {}
    for i, st in enumerate(states):
        bk, ids, S = step_blocks(ops, st, r, None, st["blk_k"].shape[0])       # a counted state: its whole buffer (one shape for the lanes)
        if S is None or bk.shape[0] > block_topk:
            groups.setdefault((S, bk.shape[0]), []).append((i, bk, ids))
    for (S, P), g in groups.items():
        pick = (lambda a: a) if len(g) == N else lambda a: ops.stack([a[i] for i, _, _ in g], 0)              # noqa: B023
        p, bks = pick(pos), ops.stack([bk for _, bk, _ in g], 0)
        top, valid = ops.top_blocks(block_scores(ops, ops.cast(pick(qn), "float32"), bks, (p // r)[:, None], hd, g[0][2]), min(block_topk, P))
        for j, (i, _, _) in enumerate(g):
            outs[i] = ops.step_allow(top[j:j + 1], None if valid is None else valid[j:j + 1], p[j:j + 1], r, S, P)
    return outs


def arena_fold(ops, A, k_raw, k_norm, pos, *, r, hd, rope_dim, rope_base, eps):
    """fold_rows of the same number of rows per slot, all slots at once, on the slot arena's rings and block keys (A: graph/arena.ArenaStates);
    k_raw [N * T, hd] session-major. A verify (T > 1) records each ring after every row but the last, as fold_rows does"""
    kf, dev = ops.cast(k_raw, "float32"), ops.device_of(k_raw)
    N, R = len(A), int(A.t["tail_k"].shape[1])
    T = kf.shape[0] // N
    rec = T > 1 and "_trec" in A.t
    inplace = not rec and A.t["tail_k"].is_contiguous()
    if inplace:
        flat, base = A.t["tail_k"].reshape(-1, hd), A.slots.long() * R
    else:
        flat, base = A.take("tail_k").reshape(N * R, hd), ops.arange(0, N, dev) * R
    kf, pos = kf.reshape(N, T, hd), pos.reshape(N, T)
    kw = 1.0 + ops.cast(k_norm, "float32")
    for t in range(T):
        p = pos[:, t]
        flat = ops.put_rows(flat, kf[:, t], base + p % R, 0)
        at = base[:, None] + (p[:, None] - (r - 1) + ops.arange(0, r, dev)[None, :]) % R
        rows = ops.gather(flat, at.reshape(-1), 0).reshape(N, r, hd)
        A.put_at("blk_k", p // r, ops.rope_at(ops.rms(ops.mean_axis(rows, 1), eps) * kw, p - (r - 1), rope_dim, rope_base))
        if t < T - 1 and rec:
            A.record("_trec", t, flat.reshape(N, R, hd))
    if not inplace:
        A.put("tail_k", flat.reshape(N, R, hd))


class QsaBlocks:
    """the entries of the indexer. Hook: qsa_ops(x), the op table (OpTable + ArrayQsaOps + the backend's launches) of a step on x"""

    def qsa_indexer(self, x, pos, *, state=None, **kw):
        return qsa_indexer(self, self.qsa_ops(x), x, pos, state=state, **kw)

    def qsa_indexer_batch(self, x, pos, **kw):
        """N sessions x one row (graph.batch.run_batch); None = the per-session loop"""
        return qsa_indexer_batch(self, self.qsa_ops(x), x, pos, **kw)

    qsa_indexer_batch.compile_safe = True
    qsa_indexer_batch.ragged = True                     # `rows` may be a list, one count per session (graph.batch.run_batch)
    qsa_indexer_batch.packs = lambda be: getattr(be, "chunk_sessions", None) is not None and not in_verify()      # with the recurrent layers of the pass
    qsa_indexer_batch.arena = True
    qsa_indexer_batch.arena_verify = lambda be: True
    qsa_indexer_batch.arena_max_pos = lambda params: int(params["budget"])
