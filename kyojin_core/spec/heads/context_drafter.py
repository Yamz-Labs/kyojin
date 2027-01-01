# SPDX-License-Identifier: MIT
"""The one drafter over a head whose per-request context is position-indexed (`state.n_ctx` tap rows observed): block packs (DFlash / DFlash2 /
speculators DSpark), the rnn_hidden DSpark head and the mHC DSpark head, on every backend and in every engine loop (solo, lane, batch).

Here: token history, tap queue, prefix reuse, clone, confidence stages, batched drafts. The head (engine/state_iface.DraftHeadIface) is only:
  new_state() / clear(st) / truncate(st, c) / grow(st, rows)     its context store (st.n_ctx)
  observe(st, taps, pos0=None)                                   context rows in
  draft(st, anchor, pos, depth) -> tokens                        fixed-depth rule
  draft_conf(st, anchor, pos, n) -> (tokens, probabilities)      the whole block; a head with draft_more returns its open chain as a third value
  draft_more(st, chain, n) / draft_conf_many(sts, anchors, poss, depth)   where the head has them
FixedDepthDrafter is the part that needs only new_state / clear / observe / draft."""
from __future__ import annotations

import contextlib
import copy
import functools
import weakref
from typing import Any

from kyojin_core.backends import caps
from kyojin_core.engine.state_iface import DraftHeadIface, SlotHead
from kyojin_core.engine.runtime_iface import get_runtime
from kyojin_core.engine.verify_ahead import DraftBehind, accepted_path
from kyojin_core.graph.ops import get_ops, traces
from kyojin_core.spec import draft_rank, head_ops as HO
from kyojin_core.spec.batch_spec import LoopBatchDraft
from kyojin_core.spec.breakeven import BE_COOL
from kyojin_core.spec.drafters import BlockConf, Drafter
from kyojin_core.spec.tree import Lattice

class RankedDrafts:
    """what a head whose drafts can be ranked with their requests' noise (spec/draft_rank) keeps: whose noise, how far to trust the drafter, and what
    the last ranked draft held, a lane each"""
    picks = ()                                                     # the samplers whose noise ranks the next draft, one a lane of it (None: not ranked)
    trust = None                                                   # draft_rank.DraftTrust, from the first ranked draft on: it outlives the requests
    _shown = ()                                                    # a lane of the last ranked draft: (candidates, what `learn` reads) | None

    def rank_with(self, *picks) -> None:
        """whose noise ranks the drafts from here on (none, or None: greedy, a grammar, or the run has left)"""
        self.picks, self._shown = picks, ()
        if self.trust is None and any(getattr(p, "foresee", None) is not None for p in picks):
            self.trust = draft_rank.DraftTrust()

    @property
    def foresee(self):
        """the lone draft's ranking: foresee(table, K, ab, start, reach) of its sampler, None where it has none"""
        return getattr(self.picks[0], "foresee", None) if self.picks else None

    def shown(self, lane: int = 0):
        """what `learn_drawn` needs of a lane's ranked draft (None: not ranked)"""
        return self._shown[lane] if lane < len(self._shown) else None

    def learn_drawn(self, drawn, shown=None) -> None:
        """the tokens the target drew where a ranked draft stood; shown: that draft's `shown`, None: the lone draft of this round"""
        if shown is None:
            shown, self._shown = self.shown(), ()
        if shown is not None:
            draft_rank.learn(self.trust, *shown, drawn)


class TracedPasses:
    """the compiled passes of a head over a traced table"""
    MAX_TRACED = 64

    def compiled(self, key, fn):
        """fn compiled by the head's table, once per key (its static shape)"""
        got = self.__dict__.setdefault("_traced", {})
        f = got.pop(key, None)
        if f is None:
            while len(got) >= self.MAX_TRACED:
                got.pop(next(iter(got)))                       # least recently used first
            f = get_ops(self.OPS).compile(fn)
        got[key] = f
        return f


class ContextHead(TracedPasses, RankedDrafts, DraftHeadIface):
    """what the heads with a position-indexed context share: where a feed starts, and the compiled passes of a traced table"""
    strict_feed = False                                            # raise on a context gap instead of writing at the given positions
    MAX_GRAPHS = 6                                                 # captured passes kept at least (a feed per session, a draft per length of a round): each holds its context store and a pool
    MAX_GRAPHS_CEIL = 32                                           # and at most, however many drafters live
    _users = None                                                  # WeakSet of the live drafters over this head

    def add_user(self, drafter) -> None:
        if self._users is None:
            self._users = weakref.WeakSet()
        self._users.add(drafter)

    def drop_passes(self) -> None:
        """give the captured passes and their graph memory back (the engine's _free_spec_graphs); a later round records its own again"""
        if self._g:
            get_ops(self.OPS).sync_device()                        # a pass launched behind a verify may still be running
            self._g = self._ran = self._behind = None              # (its rows are fed again: the same rows at the same slots)

    def graph_cap(self) -> int:
        """a feed and a draft graph per live drafter: fewer, and sessions taking turns evict each other's graph and capture at every pass"""
        return max(self.MAX_GRAPHS, min(2 * len(self._users or ()), self.MAX_GRAPHS_CEIL))
    CUT_ROWS = False                                               # a batched pass drafts no more than the round can verify, one captured pass per length: measured for the head
    FEED_ROWS = 16                                                 # context rows of a captured feed: what a verify pass keeps
    _g = _capt = None                                              # the captured passes: key -> (graph, its [token, position] buffer)
    BEHIND = True                                                  # a captured draft may be launched behind the verify pass that decides where it starts
    ahead = None                                                   # ahead(table, k, root, pos): the next verify pass, launched behind a draft nobody has read (the lone run sets it)

    def _read_ranked(self, out, picks, K: int) -> list:
        """a pass's [lanes, S, K + K * K] table of candidates, read once and ranked on the host, each lane with the noise of its own sampler (picks, one a
        lane; None: not ranked) -> [(its table, what `learn` reads | None where nothing was re-ranked)] per lane. A table that comes wider was ranked already"""
        o = get_ops(self.OPS)
        w = K * (K + 1)
        picks = picks if len(picks) == len(out) and out.shape[-1] == w else ()
        noise = [None] * len(picks)
        if picks and not o.TRACES:        # a lane's noise rows are the device's: gathered at its candidates, read with the table (a traced table's keys are the host's)
            noise = [p.noise_of(out[j, :, :K]) if hasattr(p, "noise_of") else None for j, p in enumerate(picks)]
            if any(n is not None for n in noise):
                none = o.zeros(tuple(out.shape[1:-1]) + (K,), "float32", o.device_of(out))
                out = o.concat([out, o.stack([none if n is None else o.cast(n, "float32") for n in noise], 0)], -1)
        got = []
        for j, t in enumerate(o.to_numpy(out)):
            if picks:
                t, met = t[:, :w], t[:, w:]
                if hasattr(picks[j], "foresee") and (o.TRACES or noise[j] is not None):
                    t = picks[j].foresee(t, K, self.trust.ab, noise=None if o.TRACES else met)
            t, aux = draft_rank.foreseen(t, K)
            got.append((t, None if aux is None else (HO.edges_of(t)[0], aux)))
        return got

    def _seen(self, out, start=0, reach: int = 0):
        """a captured draft's output with the noise of the positions it stands at (`start` ahead of the text), where the head reports a table"""
        return out
    _ran = _behind = None                                          # the last captured draft (state, tag, make, store); the one launched behind a verify pass

    def _graph_ok(self) -> bool:
        """an eager table on an accelerator records the draft pass as one device graph"""
        if self._capt is None:
            safe = getattr(getattr(self, "be", None), "capture_safe", None)
            self._capt = bool(not get_ops(self.OPS).TRACES and caps.on_accel(self.dev) and caps.current().accel and caps.expandable_active()
                              and (safe() if callable(safe) else True))
        return self._capt

    def _captured(self, tag, make, inputs, store):
        """(captured graph of make(*buffers), its static input buffers) over the arrays `store` of one session's context, written in place;
        inputs() makes the buffers, tag = what else shapes the pass"""
        o = get_ops(self.OPS)
        if self._g is None:
            self._g = {}
        key = (tag, *(o.input_sig(x)[:-1] for x in store))               # the arrays, not their version: a feed changes the rows, not the graph
        got = self._g.pop(key, None)
        if got is None:
            while len(self._g) >= self.graph_cap():
                self._g.pop(next(iter(self._g)))
            bufs = inputs()
            got = o.graph_fn(functools.partial(make, *bufs), lambda: key, lambda: ()), bufs
        self._g[key] = got                                              # last used, last dropped
        return got

    def _replay(self, tag, make, anchor, pos, store):
        """one session's draft pass make(token [1], position [1]) as a captured graph"""
        self._behind = None                                        # the graphs share their memory: its output is gone
        o = get_ops(self.OPS)
        g, at = self._draft_graph(tag, make, store)
        at.copy_(o.as_long([int(anchor), int(pos)], None))
        return g.run()

    def _draft_graph(self, tag, make, store):
        o = get_ops(self.OPS)
        g, (at,) = self._captured(tag, lambda at: make(at[:1], at[1:]), lambda: (o.zeros((2,), "int64", self.dev),), store)
        return g, at

    def _feed_graph(self, taps, store):
        o, F = get_ops(self.OPS), self.FEED_ROWS
        make = lambda: (o.zeros((F, int(taps.shape[1])), o.dtype_of(taps), self.dev), o.zeros((F,), "int64", self.dev))
        return self._captured(("feed", o.dtype_of(taps)), lambda rows, at: self._feed_fn(rows, at, *store), make, store)

    def draft_behind(self, shape, target, taps, p0: int) -> None:
        """the feed and the draft of the next round, queued behind the verify pass whose tokens `target` [T] and `taps` [T, D] nobody has read
        (engine/verify_ahead.DraftBehind). Only after a round whose drafts came from the captured pass, in step with the text"""
        ran, self._ran, self._behind = self._ran, None, None
        T, F = int(taps.shape[0]), self.FEED_ROWS
        if ran is None or T > F or int(ran[0].n_ctx) != p0:
            return
        st, tag, make, store = ran
        o = get_ops(self.OPS)
        with o.nograd():
            path, k = accepted_path(o, o.send_long(shape, self.dev), target)
            last = o.clip(o.arange(0, F, self.dev), None, k - 1)
            g, (rows, at) = self._feed_graph(taps, store)
            rows.copy_(o.gather(taps, o.gather(path, last)))
            at.copy_(last + p0)
            g.run()
            g, at = self._draft_graph(tag, make, store)
            at.copy_(o.concat([o.gather(target, o.gather(path, (k - 1).reshape(1))), (k + p0).reshape(1)], 0))
            out = self._seen(g.run(), k, T)
            host = o.host_zeros(tuple(out.shape), str(o.dtype_of(out)).rpartition(".")[2], True)
            host.copy_(out, non_blocking=True)                      # behind the draft, before the row moves of this round's commit: the reader waits for neither more nor less
            self._behind = DraftBehind(st, p0, tag, get_runtime(self.OPS).read_later(at), host, (out, at[:1]))

    def _replay_feed(self, taps, p0: int, store) -> None:
        """one feed of up to FEED_ROWS context rows as a captured graph of that many rows: the rows past the fed ones repeat the last one at its own
        position, so they write what is already there"""
        self._behind = None
        o, T, F = get_ops(self.OPS), int(taps.shape[0]), self.FEED_ROWS
        g, (rows, at) = self._feed_graph(taps, store)
        rows[:T].copy_(taps)
        if T < F:
            rows[T:].copy_(taps[T - 1:])
        at.copy_(o.as_long([p0 + min(i, T - 1) for i in range(F)], None))
        g.run()

    def feed_start(self, st, pos0) -> int:
        """the position of a feed's first row (None: the context's end)"""
        have = int(st.n_ctx)
        p0 = have if pos0 is None else int(pos0)
        if self.strict_feed and p0 != have and not (have == 0 and p0 > 0):
            raise ValueError(f"{self.drafter_name} draft head context gap: have {have}, got pos0={p0}")
        return p0

    def _at(self, pos):
        """position argument(s) of a pass: an array for a traced table (no re-trace per step), host ints for an eager one (no device read)"""
        o = get_ops(self.OPS)
        if o.TRACES:
            return o.asarray(pos, "int32")
        return [int(p) for p in pos] if isinstance(pos, (list, tuple)) else int(pos)

    def _node(self, n, x, **over):
        """a node of the target's graph (its embedding / lm_head) run on the target's backend"""
        kw = dict(n.params, **over)
        for role, name in n.weights.items():
            kw[role] = self.W(name)
        return getattr(self.be, n.block)(x, **kw)


LAZY_ROWS = 128                                                    # queued context rows that force a flush through the head


class FixedDepthDrafter(Drafter):
    """Token history and fixed-depth drafts: all of a head without per-draft probabilities or a rewind (block_head.BlockHead)."""
    needs_taps = True
    head: Any
    _g = property(lambda self: getattr(self.head, "_g", None))      # the head's captured graphs: the policy does not price a round that captured one

    @property
    def catch_up_rows(self) -> tuple:
        """a traced table's head reads a backlog in one block: the one BreakEven's first plain stretch leaves (BE_COOL rows, the last pair included)"""
        return (BE_COOL - 1,) if traces(self.head.OPS) else ()

    def __init__(self, head):
        self.head, self.state = head, head.new_state()
        if callable(getattr(head, "add_user", None)):
            head.add_user(self)
        self.ids: list[int] = []
        self.name = head.drafter_name
        if head.depth is not None:                                 # None: the engine's own depth
            self.depth = head.depth
        self.stats = {"calls": 0, "drafted": 0}
        if head.bound_kind:
            self.bound_kind = head.bound_kind
        if head.taps:
            self.tap_names = list(head.taps)

    def reset(self, ids) -> None:
        self.ids = [int(t) for t in ids]
        self.head.clear(self.state)

    def push(self, toks) -> None:
        self.ids.extend(int(t) for t in toks)

    def feed(self, taps, pos0: int | None = None) -> None:
        if taps is not None and int(taps.shape[0]) > 0:
            self.head.observe(self.state, taps, pos0)

    def _at_anchor(self) -> tuple:
        return self.state, self.ids[-1], len(self.ids) - 1

    def propose(self, depth: int) -> list:
        if depth <= 0 or not self.ids:
            return []
        with self._as_ranked():
            out = self.head.draft(*self._at_anchor(), depth)
        self._note_tops()
        self.stats["calls"] += 1
        self.stats["drafted"] += len(out)
        return out

    @contextlib.contextmanager
    def _as_ranked(self):
        """a lane of a batch drafted on its own (a head without a batched pass) is ranked as the batched pass ranks it (spec/batch_spec.ranked); a lone
        run has no `ranker`: it tells the head itself"""
        pick, rank = self.__dict__.get("ranker"), getattr(self.head, "rank_with", None)
        if pick is None or rank is None:
            yield
            return
        rank(pick)
        try:
            yield
            self.shown = self.head.shown()
        finally:
            rank()                                                 # the head is shared: another lane's draft must not meet this one's noise

    def _note_tops(self) -> None:
        """the candidates of the block just drafted, dated by the text they follow (the head is shared: another session's draft replaces them)"""
        got = getattr(self.head, "tops", None)
        self._tops = (len(self.ids), Lattice.of(got[0])) if got else None

    def tree_sources(self, depth: int):
        """the head's candidates of every position of the block it drafted for this very text (a round that drafted elsewhere has none)"""
        at, tops = self.__dict__.get("_tops") or (0, None)
        return (tops.upto(depth) if tops is not None and at == len(self.ids) else []), []


class ContextDrafter(BlockConf, FixedDepthDrafter, SlotHead):
    """The engine keeps the context in step itself (prefill slices -> prefill_chunk / feed, plain rows -> feed, verify -> feed of the kept rows), so
    pending() is a check, not a consumer: the same round can be retried.

    Lazy feed (eager tables): feed(taps) at the context's end only queues the rows; the queue goes through the head in ONE call (same K / V,
    positions explicit) the first time anything reads `state` (a draft, pending(), the engine setting n_ctx, a clone) or when LAZY_ROWS rows
    wait: a slot whose drafts are not used this round does not pay the head's context projection (~25 small launches) per round. A traced
    table's arrays are lazy already: its rows go to the head at once."""
    ext = 0
    cold_start = True
    batch_draft = LoopBatchDraft

    @property
    def m(self):
        return self.head

    # ---- the context store and its queue ----
    @property
    def state(self):
        self.flush()
        return self.__dict__.get("_st")

    @state.setter
    def state(self, st):
        self.drop_pending()                                        # a new context store: queued rows were the old one's
        self._st = st

    def context_bytes(self) -> int:
        """device bytes of the context store (admission: every armed slot holds one); the queued rows stay queued"""
        o, st = get_ops(self.head.OPS), self.__dict__.get("_st")
        vals = vars(st).values() if hasattr(st, "__dict__") else [getattr(st, n) for n in getattr(type(st), "__slots__", ())]
        return sum(_tensor_bytes(o, v) for v in vals)

    def drop_pending(self) -> None:
        self._pend, self._pend_n = [], 0

    def flush(self) -> None:
        """the queued context rows through the head now (one call; a round fed ahead, behind its verify pass, is told apart from those after it)"""
        p = self.__dict__.get("_pend")
        if p:
            self.drop_pending()
            if len(p) > 1 and getattr(self.head, "_behind", None) is not None:
                self.head.observe(self._st, p[0], None)
                p = p[1:]
            self.head.observe(self._st, p[0] if len(p) == 1 else get_ops(self.head.OPS).concat(p, 0), None)

    def feed(self, taps, pos0: int | None = None) -> None:
        if taps is None or int(taps.shape[0]) <= 0:
            return
        if pos0 is not None or traces(self.head.OPS):              # at once (reading `state` lands the queue first)
            self.head.observe(self.state, taps, pos0)
            return
        self._pend.append(taps)
        self._pend_n += int(taps.shape[0])
        if self._pend_n >= LAZY_ROWS:
            self.flush()

    def reset(self, ids) -> None:
        self.drop_pending()
        super().reset(ids)

    def prefill_chunk(self, taps, pos0) -> None:
        self.head.observe(self.state, taps, int(pos0))

    def reserve(self, need) -> None:
        self.head.grow(self.state, int(need) + self.head.block)

    reserve_rows = reserve

    def resync(self, ids, pos: int) -> None:
        if int(self.state.n_ctx) != pos:
            self.reset(ids)

    def pending(self):
        """the anchor position when the observed context ends right before it (the draft would read every row), else None (plain round)"""
        n = len(self.ids) - 1
        return n if n >= 0 and int(self.state.n_ctx) == n else None

    # ---- prefix reuse ----
    def can_reuse_prefix(self, ids, cached) -> bool:
        """prefix hit: the first `cached` tokens are the ones this drafter already observed"""
        c = int(cached or 0)
        can_cut = getattr(self.head, "can_truncate", None)
        return (0 < c <= int(self.state.n_ctx) and len(self.ids) >= c and self.ids[:c] == [int(t) for t in ids[:c]]
                and (can_cut is None or bool(can_cut(self.state, c))))

    def reuse_prefix(self, ids, cached) -> bool:
        """keep the context of positions < cached, drop every later entry (rings included); the new rows are then fed from `cached`"""
        if not self.can_reuse_prefix(ids, cached):
            return False
        if self.head.truncate(self.state, int(cached)) is False:
            return False
        self.ids = [int(t) for t in ids]
        return True

    def clone_from(self, src, ids, cached) -> bool:
        """another slot's drafter over the same head holds the shared prefix (prefix coalescing): copy its context, keep positions < cached; the
        engine then feeds this slot's rows from `cached`. Without it one cloned slot left the whole batch without drafts."""
        if type(src) is not type(self) or getattr(src, "head", None) is not self.head or not src.can_reuse_prefix(ids, cached):
            return False
        self.state = clone_state(get_ops(self.head.OPS), src.state)
        self.ids = list(src.ids)
        return self.reuse_prefix(ids, cached)

    # ---- host park: the context leaves with its conversation and comes back with it (else it drafts cold from the hit) ----
    def park_dump(self, prefix):
        """payload of the context rows before len(prefix); None: this head cannot, or its context is not this conversation's"""
        n = len(prefix)
        if self.head.dump_ctx is None or not self.can_reuse_prefix(prefix, n):
            return None
        return {"ctx": self.head.dump_ctx(self.state, n), "n": n}

    def park_load(self, payload, ids, n: int) -> bool:
        if self.head.load_ctx is None or not 0 < n <= int(payload["n"]):
            return False
        self.drop_pending()
        st = self.state
        self.head.load_ctx(st, payload["ctx"])                     # into the live store: its captured graphs stay
        self.head.truncate(st, n)
        self.ids = [int(t) for t in ids[:n]]
        return True

    # ---- confidence stages, batched drafts ----
    def _block_conf(self, k: int):
        h = self.head
        if h.draft_more is None:
            with self._as_ranked():
                out = h.draft_conf(*self._at_anchor(), h.max_draft)
            self._note_tops()
            return out
        toks, ps, self._open = h.draft_conf(*self._at_anchor(), k)
        return toks, ps

    def _block_more(self, n: int):
        return self.head.draft_more(self.state, self._open, n) if self.head.draft_more is not None else ([], [])

    @property
    def has_fixed_rule(self) -> bool:
        return getattr(self.head, "cut", None) is not None

    def fixed_rule(self, toks: list, ps: list, k: int) -> list:
        """what propose(k) keeps of a draft that a batched pass made: k drafts at most, then the head's cut"""
        n = min(k, len(toks), self.head.cut(ps))
        self.stats["drafted"] -= len(toks) - n                     # the pass counted all it made
        return toks[:n]

    @staticmethod
    def batch_propose(drafters, depth: int):
        """batched-round hook (LoopBatchDraft, spec/lane_rounds): the drafts of N slots over ONE shared head in one block pass; None when the slots
        do not share a head or it has no such pass (the per-slot loop then runs). A slot out of step drafts nothing (padded by the caller)."""
        return HO.batch_propose(drafters, depth) if drafters[0].head.draft_conf_many is not None else None


def _tensor_bytes(o, v) -> int:
    if o.is_tensor(v):
        return int(v.nbytes)
    if isinstance(v, dict):
        return sum(_tensor_bytes(o, x) for x in v.values())
    if isinstance(v, (list, tuple)):
        return sum(_tensor_bytes(o, x) for x in v)
    return 0


def _clone_val(o, v):
    if o.is_tensor(v):
        return o.own_copy(v)
    if isinstance(v, dict):
        return {k: _clone_val(o, x) for k, x in v.items()}
    if isinstance(v, (list, tuple)):
        return type(v)(_clone_val(o, x) for x in v)
    return v


def clone_state(o, st):
    """own copy of a context store (SimpleNamespace, dataclass or __slots__ object): arrays, dicts and lists/tuples copied recursively, scalars kept"""
    new = copy.copy(st)
    for nm in (list(vars(st)) if hasattr(st, "__dict__") else type(st).__slots__):
        setattr(new, nm, _clone_val(o, getattr(st, nm)))
    return new
