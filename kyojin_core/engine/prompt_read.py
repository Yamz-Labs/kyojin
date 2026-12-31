# SPDX-License-Identifier: MIT
"""THE prompt read of every engine: the forwards of one prompt, the host-table read-ahead around each, the scopes they run in, the hand-over and the
cleanup. A backend gives run() (one forward), scope() and close(); a drafter's trailing taps go through tap_tail_add."""
from __future__ import annotations

import contextlib
import threading

from kyojin_core import arrays
from kyojin_core.backends.linear_route import text_start
from kyojin_core.engine.chunk import read_prompt
from kyojin_core.engine.host_rows import host_rows


_METER = threading.local()


class RowCost:
    """what a prompt row takes of the device in a forward, measured: the peak bytes above those allocated before it, over the rows of the widest forward seen
    (its fixed cost is in them, so the figure errs high). reach: the last position read under the meter: the cost is not known beyond it"""

    def __init__(self, rt):
        self.rt, self.rows, self.bytes, self.reach = rt, 0, 0, 0

    def forward(self, run, rows: int, end: int):
        self.rt.reset_peak()
        before = self.rt.active_bytes()
        out = run()
        took = max(0, self.rt.peak_bytes() - before)
        if (rows, took) > (self.rows, self.bytes):
            self.rows, self.bytes = rows, took
        self.reach = max(self.reach, end)
        return out

    @property
    def row_bytes(self) -> float:
        return self.bytes / self.rows if self.rows else 0.0


@contextlib.contextmanager
def metered(cost: RowCost):
    """the prompt forwards of this thread inside the block are measured into `cost`"""
    _METER.cost = cost
    try:
        yield cost
    finally:
        _METER.cost = None


class PromptRead:
    """rows start..n of `ids` on executor `ex`, `chunk` rows per forward. ahead: the ids the NEXT read starts with (a prompt fed in slices): their table
    rows are read during this read's last forward. should_stop: asked between two forwards (cancel, hand-over)."""

    def __init__(self, ex, ids, start: int = 0, chunk: int = 1, marks=(), ahead=None, should_stop=None):
        self.ex, self.ids, self.n, self.start, self.chunk, self.marks = ex, ids, len(ids), int(start), int(chunk), marks
        self.ahead, self.should_stop = ahead if ahead is not None and len(ahead) else (), should_stop

    def rows(self, left: int) -> int:
        """rows of a forward with `left` prompt rows to go"""
        return self.chunk

    def end(self, a: int) -> int:
        return min(self.n, a + self.rows(self.n - a))

    def scope(self, rows: int):
        return contextlib.nullcontext()

    def run(self, part, a: int):
        raise NotImplementedError

    def fed(self, out, a: int, b: int, done: int) -> None:
        """rows b..done of the forward that started at a are read (engine.chunk.read_prompt)"""

    def stop(self) -> bool:
        return self.should_stop is not None and bool(self.should_stop())

    def close(self) -> None:
        """after the last forward, also when one raised"""

    def forward(self, a: int, end: int):
        left = self.n - end
        host_rows(self.ex).read_ahead(self.ids[a:end], self.ids[end:end + self.rows(left)] if left else list(self.ahead[:self.chunk]))
        with self.scope(end - a), text_start(end - a) if a == 0 else contextlib.nullcontext():
            if (cost := getattr(_METER, "cost", None)) is not None:
                return cost.forward(lambda: self.run(self.ids[a:end], a), end - a, end)
            return self.run(self.ids[a:end], a)

    def read(self) -> tuple:
        """-> (the last forward's output, rows read): fewer than n = stopped"""
        try:
            return read_prompt(self.n, self.start, self.end, self.forward, self.fed, self.marks, self.stop)
        finally:
            self.close()


def tap_tail_cut(tail, n: int):
    """the tap tail of a state cut back to its first n rows: the taps of the positions below n, None = none left"""
    if tail is None or tail[0] >= n:
        return None
    base, left, kept = tail[0], n - tail[0], []
    for ch in tail[1]:
        if left <= 0:
            break
        kept.append(ch if int(ch.shape[0]) <= left else ch[:left])
        left -= int(kept[-1].shape[0])
    return (base, kept, sum(int(c.shape[0]) for c in kept))


def tap_tail_add(tail, rows, pos0: int, win: int):
    """tap_tail (base, [chunks], total rows) of the drafter taps of positions base .. base + total - 1, extended by `rows` (the taps of positions
    pos0 ..) and cut to the last `win` rows; a gap (pos0 != base + total) restarts it at pos0."""
    if rows is None or int(rows.shape[0]) <= 0:
        return tail
    n_new = int(rows.shape[0])
    if tail is not None and tail[0] + tail[2] == pos0:
        base, chunks, tot = tail[0], tail[1] + [rows], tail[2] + n_new
    else:
        base, chunks, tot = pos0, [rows], n_new
    while tot > win and chunks:
        cut = min(tot - win, int(chunks[0].shape[0]))
        chunks = chunks[1:] if cut == int(chunks[0].shape[0]) else [chunks[0][cut:]] + chunks[1:]
        base, tot = base + cut, tot - cut
    return (base, chunks, tot)


def tap_tail_owned(tail):
    """`tail` as a cache may hold it: every chunk in an array of its own. A row slice (MLX, torch) keeps its whole source buffer alive (the taps of a
    whole prefill piece) while the prefix cache bills the slice only. The chunks stay apart: the drafter is fed, and keeps its state, chunk by chunk."""
    if tail is None:
        return None
    base, chunks, tot = tail
    rows = [c + 0 for c in chunks]                                     # + 0 always copies
    ops = getattr(arrays.of(chunks[0]), "ops", None)
    if ops is not None:
        ops.materialize(*rows)                                         # a lazy copy still holds its source
    return (base, rows, tot)
