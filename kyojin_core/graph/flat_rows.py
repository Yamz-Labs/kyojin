# SPDX-License-Identifier: MIT
"""The rows of a verify pass in which every session brings its own number of drafts.
Two layouts of the same rows, tied by index arrays that are inputs of the pass (one capture / trace serves every way to share the rows out):
A stateful block that can leave rows out is told which grid rows exist (query_positions): the others are not computed.
  flat  S rows, session after session: [last, d1 .. dk] of each one, then the spare rows of the captured total. Row-wise blocks (projections,
        experts, norms, head) run on it: a row that nobody drafted is not there.
  grid  N x M rows, M = most drafts + 1: what a stateful block's `<block>_batch` takes. A row past a session's drafts repeats its last one: it is
        written where a rejected draft is written and leaves with it (the rewind to the accepted rows), so no state kind knows about it. A spare
        flat row is in no session's grid: it reaches no state.
No array library here: gi / fi / pos come from the caller (a captured round's static buffers, a traced program's inputs)."""
from __future__ import annotations


def total_for(rows: int, totals) -> int:
    """the smallest captured total that holds `rows` rows"""
    return min(t for t in totals if t >= rows)


def grid_width(R: int) -> int:
    """the width a compiled verify pass takes for R rows a session at most: exact up to 8 rows, then the next multiple of 8. The width is static in a
    program, so each one is traced again (in every live bucket), and above 8 rows a pass costs nearly the same up to the next multiple"""
    return int(R) if R <= 8 else -(-int(R) // 8) * 8


def equal_totals(lanes: int, kmax: int) -> list:
    """the row totals worth a capture / trace of their own: those of an equal number of drafts, kmax, its half, its quarter"""
    return [int(lanes) * (k + 1) for k in sorted({max(1, int(kmax) >> s) for s in range(3)})]


def verify_totals(lanes: int, kmax: int) -> list:
    """the row totals a batched verify of unequal draft counts may run: the equal ones, one draft a lane fewer (5 drafts, 4 lanes: 17 .. 20 rows
    would pad to 24), and 2, 4, .. rows a lane"""
    R = int(kmax) + 1
    return sorted({*equal_totals(lanes, kmax), *([int(lanes) * int(kmax)] if kmax > 1 else []), *(int(lanes) << j for j in range(1, R.bit_length()) if 1 << j < R)})


def layout(ks, M: int, S: int, lanes: int | None = None) -> tuple:
    """drafts per session -> (gi [lanes * M]: the flat row behind every grid row, fi [S]: the grid row behind every flat row, the first flat row of
    each session + the end). lanes > len(ks): the free lanes of a bucket read row 0"""
    lanes = len(ks) if lanes is None else int(lanes)
    offs, gi, fi = [0], [], []
    for i, k in enumerate(ks):
        if not 0 <= k < M:
            raise ValueError(f"session {i}: {k} drafts, a pass of {M} rows per session")
        a = offs[-1]
        gi += [a + min(j, k) for j in range(M)]
        fi += range(i * M, i * M + k + 1)
        offs.append(a + k + 1)
    if offs[-1] > S:
        raise ValueError(f"{offs[-1]} rows in a pass of {S}")
    return gi + [0] * ((lanes - len(ks)) * M), fi + [0] * (S - offs[-1]), offs


def lane_positions(p0s, M: int, lanes: int | None = None) -> list:
    """the grid's positions: M rows from each session's own (a free lane: from 0)"""
    p0s = [int(p) for p in p0s]
    p0s += [0] * ((len(p0s) if lanes is None else int(lanes)) - len(p0s))
    return [p + j for p in p0s for j in range(M)]


def query_positions(ks, gp, M: int) -> list:
    """the grid's positions (lane_positions) with -1 on the rows that do not exist: past a session's drafts, and every row of a free lane. A block may
    leave such a row out (no flat row reads its output); what it WRITES still goes to the real position"""
    n = [k + 1 for k in ks] + [0] * (len(gp) // M - len(ks))
    return [p if j % M < n[j // M] else -1 for j, p in enumerate(gp)]


def row_names(nodes, seeds=("tokens", "pos", "rope_pos")) -> tuple:
    """(the values with one entry per row: what follows from the tokens or positions; those made and read by stateful blocks only: they stay in the grid)"""
    rows, readers = set(seeds), {}
    for n in nodes:
        if any(v in rows for v in n.ins):
            rows.update(n.outs)
        for v in n.ins:
            readers.setdefault(v, []).append(bool(n.state))
    return rows, {v for n in nodes if n.state for v in n.outs if all(readers.get(v, (False,)))}


class FlatRows:
    """one pass's two layouts for graph/batch.run_batch: gi, fi, pos (the grid's positions) device arrays, M rows a session in the grid"""
    __slots__ = ("M", "gi", "fi", "pos", "query", "host", "rows", "inner", "held")

    def __init__(self, M: int, gi, fi, pos, host=None, query=None):
        self.M, self.gi, self.fi, self.pos = int(M), gi, fi, pos
        self.query = query                                         # query_positions of the grid on the device, None: every grid row is computed
        self.host = host                                           # the grid's host tokens (a lazy pass that reads rows on the host)
        self.rows, self.inner, self.held = set(), set(), {}

    def open(self, names, outputs) -> None:
        """a pass starts (names: row_names of the graph's nodes); held = value slot -> its grid form, kept for the next stateful block that reads it"""
        self.rows, inner = names
        self.inner, self.held = inner - set(outputs), {}

    def grid(self, o, name: str, j: int, x):
        """input `name` (slot j) as a stateful block takes it"""
        if j in self.held:
            return self.held[j]
        if name not in self.rows or name in self.inner:
            return x
        if (take := getattr(x, "batch_take", None)) is not None:
            return take(self.gi)
        return x if x is None else o.gather(self._rows_of(o, name, x, self.fi), self.gi)

    def flat(self, o, name: str, j: int, x):
        """output `name` of a stateful block for the row-wise ones"""
        if name in self.inner or x is None:
            return x
        self.held[j] = self._rows_of(o, name, x, self.gi)
        return o.gather(x, self.fi)

    @staticmethod
    def _rows_of(o, name: str, x, ix):
        """x, refused when its first axis is not the rows of the layout it comes from: ungathered it would put rows of one session under another"""
        n = int(ix.shape[0])
        if not o.is_row_tensor(x, n):
            raise TypeError(f"{name}: {type(x).__name__} {tuple(getattr(x, 'shape', ()))} has no axis of {n} rows")
        return x
