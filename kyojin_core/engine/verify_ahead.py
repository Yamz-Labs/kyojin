# SPDX-License-Identifier: MIT
"""The verify pass of a speculative round, built while the device still computes the drafts it reads (lazy arrays: building a compiled program costs the host
about 1 us per primitive, 0.9 ms for a 1100-launch step, and the device has nothing to run meanwhile).

  prepare(st, first, drafts)   from the drafter's wait: the program of 1 + len(drafts) rows over [first, drafts], the drafts still device arrays. Nothing is
                               submitted and the states are put back: the pass has not happened
                               launch=True (the round verifies every draft, whatever their probabilities): the pass is submitted behind the drafts, the states
                               are the ones after it and the device has no gap between draft and verify
  Ahead.ids                    the host tokens of these rows, set once the drafts are read
  take(st, ids, ..)            step(): the prepared pass of exactly these tokens at this position, its states and captures in place; every other one is
                               dropped first (a graph kept alive holds the KV buffers, which are then copied instead of written in place)
  before(st)                   the snapshots of the states before a launched pass (the round's own, taken after the launch, would hold its rows)
Only a program step() has already traced is prepared, and only one that reads no host rows (PLE rows gathered on the device included): the result is the
same graph over the same values."""
from __future__ import annotations

from kyojin_core.engine import decode_plan
from kyojin_core.engine.decode_plan import collect_arrays
from kyojin_core.engine.graph_decode_ops import ple_states, rollback
from kyojin_core.spec import state_iface as SI


class Ahead:
    __slots__ = ("n", "rows", "ids", "out", "put", "states", "snaps")

    def __init__(self, n: int, rows: int, out, put, states, snaps=None):
        self.n, self.rows, self.out, self.put, self.states, self.snaps, self.ids = n, rows, out, put, states, snaps, None


def arrays_of(o, *objs) -> list:
    out: list = []
    collect_arrays(objs, out, o.is_dev)
    return out


def restorable(states) -> bool:
    """every state's round snapshot is a whole one: a launched pass can be taken back"""
    kinds = [SI._kind_of(s) for s in states.values() if s]
    return all(k is not None and type(k).snapshot_light is SI.StateKind.snapshot_light for k in kinds)


def tail_marks(states) -> tuple:
    """the device PLE tails' host counters (graph/ple_block: rows launched and not read back): attributes, which no state snapshot holds"""
    return tuple((s, s._ahead, s._last) for s in states)


def set_tails(marks) -> None:
    for s, ahead, last in marks:
        s._ahead, s._last = ahead, last


def drop(st) -> None:
    """no prepared pass is left: the states are those before a launched one"""
    held, st.ahead = st.ahead, ()
    for a in held:
        if a.snaps is not None:
            st.drop_caps()
            SI.restore_states(a.states, a.snaps)


def before(st):
    return next((a.snaps for a in getattr(st, "ahead", ()) if a.snaps is not None), None)


def prepare(st, first: int, drafts, program, launch: bool = False):
    """-> the Ahead (kept in st.ahead), or None: this pass is built by step() as usual. program(key, toks, pos, cap) = one call of a traced program"""
    T = 1 + sum(int(d.shape[0]) for d in drafts)
    if T > min(8, st.max_rows) or not st._pipe_base_ok():
        return None
    st.o.flush_lane(st)
    key = st._prog_key(T, "all", True, st._set_live(st.n + T), T > 1) + (("pledev",) if st._ple_nodes else ())
    if key not in st.progs:
        return None
    o, state = st.o, st.ex.state
    snap = lambda s: decode_plan.snap_state(s, getattr(o, "array_type", None))      # noqa: E731
    # device PLE rows: prepared, not launched (Mac 2-row round: off 13.30 ms, prepared 12.65, launched 12.78)
    snaps = SI.snapshot_states(state) if launch and not st._ple_nodes and restorable(state) else None
    undo = rollback([state], snap)
    tails = tail_marks(ple_states([st]) if st._ple_nodes else ())
    try:
        out = program(key, o.cat_rows([o.int32([int(first)]), *(o.int32(d) for d in drafts)]), o.span(st.n, st.n + T), T > 1)
        if snaps is None:
            items, after = rollback([state], snap), tail_marks(s for s, *_ in tails)
            a = Ahead(st.n, T, out, lambda: (items(), set_tails(after)), state)
    except BaseException:
        undo()
        set_tails(tails)
        raise
    if snaps is None:
        undo()
        set_tails(tails)
    else:
        a, undo = Ahead(st.n, T, out, None, state, snaps), None      # no reference to the arrays before: the pass writes the KV buffers in place
        o.async_eval(*arrays_of(o, out, state))
    st.ahead = (*st.ahead, a)
    return a


def take(st, ids, all_rows: bool, argmax: bool):
    """the outputs of the prepared pass of `ids` (its states are now the sequence's), None = there is none"""
    if not st.ahead:
        return None
    ok = all_rows and argmax and isinstance(ids, list)
    a = next((x for x in st.ahead if x.n == st.n and x.states is st.ex.state and x.ids == ids), None) if ok else None
    if a is None:
        drop(st)
        return None
    st.ahead = ()
    if a.put is not None:
        a.put()
    st._capsig_c = None                                      # a wider pass prepared after this one may have grown the buffers
    st.n += a.rows
    return a.out


# ---- the verify pass behind a captured draft: its tree is built on the device from the drafter's own table, the host reads neither before the launch
class DeviceTree:
    """the rows of a tree pass as device arrays: ids [T] what each row reads, depth [T], anc bool [T, T] (graph/tree_rows.TreeRows)"""
    __slots__ = ("ids", "depth", "anc")

    def __init__(self, ids, depth, anc):
        self.ids, self.depth, self.anc = ids, depth, anc


class TreeAhead(Ahead):
    """a launched tree pass: its graph outputs, the states' snapshots from before it, and read() -> its spec/tree.DraftTree once the device has built it"""
    __slots__ = ("_read", "tree")

    def __init__(self, n: int, rows: int, out, states, snaps, read):
        super().__init__(n, rows, out, None, states, snaps)
        self._read, self.tree = read, None

    def read(self):
        if self.tree is None:
            self.tree = self._read()
        return self.tree


def launch_tree(st, graph, table, k: int, root, rows: int, snapshot, read_later):
    """the verify pass of the best tree of `rows` rows over the drafter's `table` (head_ops.tree_table) at row st.n, queued behind the draft that fills it
    -> TreeAhead, None where the device does not build trees. graph.run(DeviceTree, position) = the captured pass"""
    from kyojin_core.graph.ops import ops_of
    from kyojin_core.spec import tree
    got = ops_of(table).draft_tree(table, root, k, tree.KIDS, rows)
    if got is None:
        return None
    shape, score, anc = got
    hosts = read_later(shape), read_later(score)
    snaps, states = snapshot(st.ex.state), st.ex.state
    out = graph.run(DeviceTree(shape[3], shape[2], anc), st.n)
    return TreeAhead(st.n, rows, out, states, snaps, lambda: tree.read(*(h() for h in hosts)))


# ---- the other half of the round: the next draft behind the verify pass that decides where it starts (queued launches: the host is free while the pass runs)
def accepted_path(o, shape, target):
    """`shape` [3, T] on the device (spec/tree.shape), target [T] = the model's token after every row -> (path [T], k): path[:k] = the accepted rows in text
    order, what DraftTree.walk / round.accepted find on the host. A row is accepted when its token is the target's after its parent and its parent is"""
    tok, parent, depth = shape[0], shape[1], shape[2]
    hit = (tok == o.gather(target, parent)) | (depth == 0)
    for _ in range((int(shape.shape[1]) - 1).bit_length()):          # pointer jumping: 2^i ancestors after i steps
        hit, parent = hit & o.gather(hit, parent), o.gather(parent, parent)
    return o.argsort(o.where(hit, depth, depth + shape.shape[1])), o.cast(hit, tok.dtype).sum()


class DraftBehind:
    """the draft of the next round, launched behind a verify pass that has not been read:  launch(head, st, ..) feeds the rows the pass will keep and drafts after
    them, both from device values; the round then goes on as if nothing had happened, and two calls find their work done:
      feed(st, p0, T)          the feed of the kept rows (T = the host's count)
      draft(tag, anchor, pos)  the captured draft's output on the host, when it started from this very token and position (at() waits and tells); None: drafted as usual
    One use each. A round that ends the request, or keeps less, leaves rows past the context: no draft reads them, the next feed writes over them."""
    __slots__ = ("st", "p0", "fed", "tag", "at", "out", "dev")

    def __init__(self, st, p0: int, tag, at, out, dev=None):
        self.st, self.p0, self.fed, self.tag, self.at, self.out, self.dev = st, p0, 0, tag, at, out, dev

    def feed(self, st, p0: int, T: int) -> bool:
        ok = st is self.st and p0 == self.p0 and not self.fed
        self.fed = T if ok else -1
        return ok

    def draft(self, st, tag, anchor: int, pos: int, then=None):
        """then(output, anchor): launches to queue behind the draft before anybody waits for it, from its device output and the token it started from"""
        if st is not self.st or tag != self.tag or self.fed <= 0 or pos != self.p0 + self.fed:
            return None
        if then is not None and self.dev is not None:
            then(*self.dev)
        return self.out if self.at() == [int(anchor), int(pos)] else None       # waits for the draft: `out` is its host copy


class DraftBehindMany:
    """DraftBehind of a batched round: every lane's kept rows fed and the next block drafted behind the verify pass, all from device values.
    lane j of the launch: its state sts[j] held p0[j] context rows. fed() -> the rows the device kept per lane, at() -> [anchors, positions] the draft
    started from; both wait for those values only. out: the draft's own copy, lanes on axis `axis`, `rows` steps a lane.
      feed(st, T)   st's T queued rows are the ones fed behind the verify: the context holds them already
      draft(..)     the drafts of the lanes asked for, when every one of them started from this very token and position (None: draft as usual)"""
    __slots__ = ("sts", "p0", "fed", "at", "out", "axis", "top", "rows")

    def __init__(self, sts, p0, fed, at, out, axis: int, top: int, rows: int):
        self.sts, self.p0, self.fed, self.at, self.out, self.axis, self.top, self.rows = sts, p0, fed, at, out, axis, top, rows

    def _lane(self, st):
        return next((j for j, x in enumerate(self.sts) if x is st), None)

    def feed(self, st, T: int) -> bool:
        j = self._lane(st)
        if j is None or int(st.n_ctx) != self.p0[j] or self.fed()[j] != T:
            return False
        st.n_ctx = self.p0[j] + T
        return True

    def draft(self, sts, top: int, anchors, poss, rows: int):
        """-> (lane indices into `out`) | None"""
        who = [self._lane(st) for st in sts]
        if top != self.top or rows > self.rows or any(j is None for j in who):
            return None
        toks, pos = self.at()
        if any(int(a) != toks[j] or int(p) != pos[j] for j, a, p in zip(who, anchors, poss)):
            return None
        return who
