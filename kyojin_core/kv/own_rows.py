"""In-place appends to the key / value buffers of N sessions on a backend whose arrays are immutable values.

Snapshots, forks and restored prefixes share a session's buffers. A row may be written in place only where nobody else reads it: the buffer belongs to this state
and the row is past every row written since it does. `Owner` keeps that on the host, per buffer: the array object it handed out last and the first row not written
yet. Anything else (a restore, a rewind, a prefill or a verify, which make new arrays) no longer matches and the buffer is taken again by one functional update,
which copies it only if it is shared. A traced step asks `append`, which writes in place inside `writing()` only. The rows a verify pass wrote and its rewind rejects
were never handed to anybody: `kept` gives them back, once, right after the pass."""
from __future__ import annotations

import contextlib
import weakref

AXES = {"k": 2, "v": 2, "ikT": 1}                             # the row axis of the buffers a decode step appends to
NDIM = {"k": 4, "v": 4, "ikT": 2}                             # its layout; a "k" of another one is written here only when its state says so (`appends`)
_ON = [False]
_OWNERS: weakref.WeakSet = weakref.WeakSet()


def layout(st, name):
    """(row axis, positions a row holds) of a buffer a decode step appends to, or None. A state with buffers of its own lists them in `appends`; the row of an open
    group of positions is written again at each of them, so no reader may use it before the group is complete"""
    own = getattr(st, "appends", None)
    if own is not None:
        return own.get(name)
    return (AXES[name], 1) if name in AXES else None


@contextlib.contextmanager
def writing(on: bool = True):
    """a trace whose buffers `Owner.take` holds: `append` may write in place"""
    old, _ON[0] = _ON[0], on
    try:
        yield
    finally:
        _ON[0] = old


def append(o, states, names, rows, at, q, heads: int = 0):
    """rows[i] [N * M, ...], M rows a session, in the order of the sessions: row at[r] of the buffer names[i] of session r // M. -> q, to be read by whoever reads the
    rows (heads: q [N * M, heads * d] in the order of an attention, [N, heads, M, d]), or None (nothing written: the caller appends session by session): not in a trace that owns the buffers, no such launch on this backend, a buffer that does not exist yet"""
    fn = getattr(o, "append_rows", None)
    if fn is None or not _ON[0] or any(st.get(n) is None or layout(st, n) is None for st in states for n in names):
        return None
    bufs = [[st[n] for st in states] for n in names]
    if any(b.shape != bs[0].shape or b.dtype != bs[0].dtype for bs in bufs for b in bs):
        return None
    out, q = fn(rows, bufs, [layout(states[0], n)[0] for n in names], at, q, heads)
    for n, bs in zip(names, out):
        for st, b in zip(states, bs):
            st[n] = b
    return q


def _buffers(states):
    for st in states.values():
        if isinstance(st, dict) and getattr(st, "fixed", False):
            own = getattr(st, "appends", None)
            for n in AXES if own is None else own:
                if st.get(n) is not None and (own is not None or len(st[n].shape) == NDIM[n]):
                    yield st, n, *layout(st, n)


class Owner:
    def __init__(self):
        # (id of the state, buffer name) -> (weak reference to its array, first row not written yet, the row its last pass began at | None)
        self.held: dict = {}
        _OWNERS.add(self)

    def take(self, o, lanes, poss) -> None:
        """every buffer of these lanes writable in place from row poss[i] on; one without a row poss[i] has none to give"""
        for ln, p in zip(lanes, poss):
            for st, n, ax, span in _buffers(ln.ex.state):
                at = (p - getattr(st, "base", 0)) // span
                if at >= st[n].shape[ax]:
                    continue
                ref, end, _ = self.held.get((id(st), n), (None, 0, None))
                if ref is None or ref() is not st[n] or at < end:
                    buf, st[n] = st[n], None                  # the name keeps its place: a compiled round reads the arrays of a state in order
                    st[n] = o.own_rows(buf, at, ax)
                    del buf                                   # the last reference: the copy is skipped when nobody else holds the buffer

    def wrote(self, lanes, poss, rows: int = 1) -> None:
        """the round wrote rows poss[i] .. poss[i] + rows - 1 of every lane"""
        if len(self.held) > 4096:
            self.held = {k: v for k, v in self.held.items() if v[0]() is not None}
        for ln, p in zip(lanes, poss):
            for st, n, _, span in _buffers(ln.ex.state):
                at = p - getattr(st, "base", 0)
                self.held[id(st), n] = (weakref.ref(st[n]), (at + rows) // span, at if rows > 1 and span == 1 else None)


def kept(states, keep: int) -> None:
    """the pass that just ran over these states keeps its first `keep` rows: the next write may begin behind them. Said before anybody else is given the buffers;
    any other move back finds the rows taken"""
    for own in [x for x in _OWNERS if x.held]:
        for st, n, _, _ in _buffers(states):
            ref, end, at = own.held.get((id(st), n), (None, 0, None))
            if at is not None and ref() is st[n]:
                own.held[id(st), n] = (ref, min(end, at + int(keep)), None)
