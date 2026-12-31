# SPDX-License-Identifier: MIT
"""The routed experts of many rows on stored weights, written once for every format and backend: the (token, slot) pairs sorted by expert, then per
chunk of experts decode -> gate / up product -> activation -> down product, then the un-sorted, weighted slot sum.

The sort, the chunks and the slot sum are written here over the primitives of graph/ops (`o`); a backend supplies decode (ONE call per format), mm,
act, and a one-launch combine where it has one. No array library here."""
from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np

from kyojin_core.determinism import slot_sum
from kyojin_core.graph.grouped_experts import pick, run as run_grouped, run_rows


@dataclass
class Slots:
    """the S = T * k routed pairs of one layer in pass order: `order` pass row -> pair (None: pairs run unsorted), `ids` the expert of each row, `xs` the
    input rows, `w` their routing weights (`wt` [T, k] as routed), `runs` = expert_runs on the host (None: counts not read back)"""
    T: int
    k: int
    order: Any
    ids: Any
    xs: Any
    w: Any = None
    runs: Any = None
    inv: Any = None
    out: Any = None
    run_ids: Any = None
    wt: Any = None


@dataclass
class Chunk:
    """experts decoded together: `ids` (None = the whole stack), `counts` rows of each, pass rows [lo, hi), `first` = index of its first run"""
    ids: Any
    counts: Any
    lo: int
    hi: int
    first: int = 0
    pad: Any = None
    tab: Any = None       # device tables a port builds once per chunk


def expert_runs(counts, by_rows: bool = False) -> list:
    """[(expert, first sorted row, rows)] of the experts with rows; by_rows: fewest rows first, so a chunk holds experts of similar size"""
    runs, a = [], 0
    for e, c in enumerate(counts):
        if c:
            runs.append((e, a, c))
        a += c
    return sorted(runs, key=lambda r: r[2]) if by_rows else runs


def chunks(runs, cap: int) -> list:
    """the runs, `cap` experts at a time; the rows of the pass follow the order of `runs`"""
    out, a = [], 0
    for i in range(0, len(runs), cap):
        part = runs[i:i + cap]
        counts = [r[2] for r in part]
        out.append(Chunk([r[0] for r in part], counts, a, a + sum(counts), i))
        a += sum(counts)
    return out


def group_pairs(o, flat, k: int, n_expert: int, counted: bool):
    """flat expert ids of T * k routed pairs -> (order, inverse | None, sorted ids, row of each sorted pair, rows per expert on the host | None)"""
    got = o.pair_groups(flat, k, n_expert)
    if got is None:
        order = o.expert_order(flat, n_expert)
        got = order, None, flat[order], order // k
    order, inv, ids, rows = got
    ids = o.cast(ids, o.PAIR_ID_DTYPE or flat.dtype)
    return order, inv, ids, rows, o.sorted_counts(ids, n_expert) if counted else None


class ExpertPass:
    """One backend + format over the op table `o`, E experts. `inner` = the roles multiplied before the activation, `cap` = experts decoded at once
    (None: the whole stack in one product, no host readback), by_rows: chunks of experts with similar row counts, grouped False: few pairs run in
    routed order, dtype = of the rows (None: as given), saturate: rows clamped to the fp16 range first, down_scale fp32 [E] | None."""
    inner: tuple = ("gate", "up")
    cap: int | None = None
    o: Any = None
    E: int = 0
    by_rows = False
    grouped = True
    dtype: Any = None
    saturate = False
    down_scale: Any = None

    def sort(self, x, sel, w=None) -> Slots:
        """the routed pairs grouped by expert (stable), at most one host readback (the row count of every expert, only for `cap`)"""
        o, (T, k) = self.o, sel.shape
        if self.saturate:
            x = o.clip(x, -65504.0, 65504.0)
        x = o.contiguous(x if self.dtype is None else o.cast(x, self.dtype))
        wt, flat = None if w is None else o.cast(w, "float32"), sel.reshape(-1)
        if not self.grouped:
            return Slots(T, k, None, flat, o.repeat_heads(x, k, 0), wt=wt)
        order, inv, ids, rows, counts = group_pairs(o, flat, k, self.E, self.cap is not None)
        runs = None if counts is None else expert_runs(counts, self.by_rows)
        if self.by_rows and runs:                                      # rows follow the runs: every chunk stays one slice
            at = o.as_index(np.concatenate([np.arange(a, a + c) for _e, a, c in runs]), order)
            order, inv, ids, rows = order[at], None, ids[at], rows[at]
        return Slots(T, k, order, ids, x[rows], None if wt is None else wt.reshape(-1)[order], runs, inv, wt=wt)

    def decode(self, role, s: Slots, c: Chunk):
        raise NotImplementedError

    def mm(self, role, weight, s: Slots, c: Chunk, rows):
        raise NotImplementedError

    def act(self, s: Slots, c: Chunk, *inner):
        raise NotImplementedError

    def combine(self, s: Slots, ys: list):
        """fp32 [T, H] = sum over the slots of a row, in slot order, of out (* scale[expert]) * w; without weights the rows [T * k, H] back in slot order"""
        o = self.o
        y = s.out if s.out is not None else ys[0] if len(ys) == 1 else o.concat(ys, 0)
        if s.wt is None:
            return o.unsort(y, s.order, s.inv)
        y = o.cast(y, "float32")
        if self.down_scale is not None:
            y = y * self.down_scale[s.ids][:, None]
        return slot_sum(o.unsort(y * s.w[:, None], s.order, s.inv).reshape(s.T, s.k, y.shape[-1]))

    def ffn(self, s: Slots, c: Chunk, rows):
        """the expert FFN of one chunk"""
        h = self.act(s, c, *[self.mm(r, self.decode(r, s, c), s, c, rows) for r in self.inner])
        return self.mm("down", self.decode("down", s, c), s, c, h)

    def blocks(self, s: Slots) -> list:
        """the rows of the pass cut into the pieces ffn runs: chunks of `cap` experts, or one piece without host counts"""
        return [Chunk(None, None, 0, s.T * s.k)] if s.runs is None else chunks(s.runs, self.cap)

    def run(self, x, sel, w=None):
        s = self.sort(x, sel, w)
        return self.combine(s, [self.ffn(s, c, s.xs if c.ids is None else s.xs[c.lo:c.hi]) for c in self.blocks(s)])


class OneExpertPass(ExpertPass):
    """experts whose whole FFN is one callable expert(e, rows) -> fp32 rows of the input's width (bound linears, no stacked kernel)"""
    cap = 1

    def __init__(self, o, n_expert: int, expert, dtype=None):
        self.o, self.E, self.expert, self.dtype = o, int(n_expert), expert, dtype

    def sort(self, x, sel, w=None):
        s = super().sort(x, sel, w)
        s.out = self.o.empty((s.T * s.k, x.shape[1]), "float32", x)
        return s

    def ffn(self, s, c, rows):
        s.out = self.o.set_rows(s.out, c.lo, self.expert(c.ids[0], rows))


class ExpertKernels:
    """The launches of one backend + format for a layer's routed experts. few_rows / fused return None when no such kernel takes the call; per_expert
    returns the ExpertPass that always serves. `c` = the checked call of the caller (SwitchCall, graph/packed_experts.PackedCall)."""
    o: Any = None

    def by_row(self, c):
        """the graph/grouped_experts.RowKernels of a decode-size call, None: too many rows, or a format / activation without them"""
        return None

    def few_rows(self, c):
        g = self.by_row(c)
        return None if g is None else run_rows(g, c)

    def grouped(self, c):
        """(graph/grouped_experts.Shape of the call, the grouped kernels of this backend and format, best first)"""
        return None, ()

    def fused(self, c):
        s, kernels = self.grouped(c)
        if not kernels:
            return None
        if s.pairs == 0 and c.w is not None:                       # nothing routed: no launch
            return self.o.zeros((s.T, s.D), "float32", c.x)
        g, why = pick(kernels, s)
        self.routed(why)
        return None if g is None else run_grouped(g, c)

    def routed(self, why: str) -> None:
        """hook: a grouped kernel took the call ("") or the reason none did"""

    def per_expert(self, c) -> ExpertPass:
        raise NotImplementedError

    def finish(self, c, y):
        return y


def climb(p: ExpertKernels, c):
    """the one order of the three ways: a decode launch, a prompt launch, the pass over transient weights"""
    y = p.few_rows(c)
    if y is None:
        y = p.fused(c)
    if y is None:
        y = p.per_expert(c).run(c.x, c.sel, c.w)
    return p.finish(c, y)


@dataclass
class SwitchCall:
    """x [T, H], sel [T, k], w [T, k] (None: the caller weighs the slots) over separate gate / up / down stacks"""
    x: Any
    sel: Any
    w: Any
    T: int
    k: int


def flat(t, n: int):
    return t if t.ndim == 2 else t.reshape(-1, n)


def routed_rows(x, sel, w, who: str, H: int | None = None):
    """(x [T, H], sel [T, k], w [T, k] or None) of one routed layer, shapes checked; `who` names the caller in the error"""
    if sel.ndim < 2:
        raise ValueError(f"{who} requires sel.dim() >= 2, got shape {tuple(sel.shape)}")
    x2, sel2, w2 = flat(x, x.shape[-1]), flat(sel, sel.shape[-1]), None if w is None else flat(w, w.shape[-1])
    if x2.shape[0] != sel2.shape[0] or (w2 is not None and tuple(w2.shape) != tuple(sel2.shape)) or (H is not None and x2.shape[1] != H):
        raise ValueError(f"{who} shape mismatch: x={tuple(x2.shape)} sel={tuple(sel2.shape)} w={w2 if w2 is None else tuple(w2.shape)} H={H}")
    return x2, sel2, w2


def run_switch(p: ExpertKernels, x, sel, w=None):
    """gated experts of three stored stacks: x [.., H], sel [.., k] -> [.., H] summed over the slots, or [.., k, H] without w"""
    x2, sel2, w2 = routed_rows(x, sel, w, type(p).__name__)
    y = climb(p, SwitchCall(x2, sel2, w2, int(x2.shape[0]), int(sel2.shape[1])))
    return y if x.ndim == 2 and w is not None else y.reshape(*x.shape[:-1], *(() if w is not None else (sel.shape[-1],)), y.shape[-1])
