# SPDX-License-Identifier: MIT
"""The routed experts of many rows through grouped kernels that read the stored weights, written once for every format and backend: which kernel takes a
call (`Takes`), the tile plan, and the order rows -> gate | up + activation -> down -> weighted slot sum.

A tile = at most `tile` pass rows of ONE expert. The kernels of a backend (`Grouped`) supply the launches; no array library and no host readback here."""
from __future__ import annotations

from dataclasses import dataclass, replace
from typing import Any

from kyojin_core.graph.moe_block import combine, in_slices


@dataclass(frozen=True)
class Shape:
    """formats of the three projections (None: not a plain expert stack), E experts of H -> I -> D, T rows of k slots"""
    gate: Any
    up: Any
    down: Any
    E: int
    H: int
    I: int
    D: int
    T: int
    k: int
    act: str = "swiglu"

    @property
    def pairs(self) -> int:
        return self.T * self.k

    @property
    def per_expert(self) -> float:
        """mean rows per expert when every expert the pairs can reach is used"""
        return self.pairs / max(1, min(self.E, self.pairs))


@dataclass(frozen=True)
class Takes:
    """What one grouped kernel accepts. `mult`: H, I, D are multiples of these; `same`: gate and up share a format; 0 / () = no bound."""
    gate: tuple
    down: tuple
    mult: tuple = (1, 1, 1)
    same: bool = True
    acts: tuple = ()
    max_experts: int = 0
    min_rows: int = 0
    min_pairs: int = 0
    min_per_expert: float = 0.0
    max_per_expert: float = 0.0

    def why_not(self, s: Shape) -> str:
        """"" = taken, else the first bound the call breaks"""
        if s.pairs < self.min_pairs or s.T < self.min_rows:
            return "rows"
        for role, fmts in (("gate", self.gate), ("up", self.gate), ("down", self.down)):
            fmt = getattr(s, role)
            if fmt not in fmts:
                return f"{role}:" + ("not_experts" if fmt is None else f"fmt={fmt}")
        if self.same and s.gate != s.up:
            return "gate!=up"
        if self.acts and s.act not in self.acts:
            return f"act={s.act}"
        for name, m in zip("HID", self.mult):
            if getattr(s, name) % m:
                return f"{name}%{m}"
        if self.max_experts and s.E > self.max_experts:
            return "experts"
        if s.per_expert < self.min_per_expert or (self.max_per_expert and s.per_expert > self.max_per_expert):
            return "rows_per_expert"
        return ""


@dataclass
class Tiles:
    """the pairs grouped by expert: `order` pass row -> pair, `off` [E + 1] first pass row of each expert, `first` [E + 1] its first tile (first[E] = tiles in
    use), `n` = static bound of the tiles"""
    order: Any
    off: Any
    first: Any
    tile: int
    n: int


def first_tiles(o, off, tile: int):
    """[E + 1] first tile of every expert from its first pass row"""
    return o.concat([o.zeros((1,), off.dtype, off), o.cumsum((off[1:] - off[:-1] + (tile - 1)) // tile, 0)], 0)


class Grouped:
    """One grouped kernel family bound to the stacks of a layer. `takes` = its bounds, `tile` = rows of one expert per tile."""
    o: Any = None
    takes: Takes
    tile = 128
    E = 0

    def bind(self, c):
        """before the plan: a kernel with several tiles sets `tile` for this call"""

    def rows(self, c, t: Tiles):
        """the staged input rows"""
        raise NotImplementedError

    def gate_up(self, c, t: Tiles, x):
        """pass rows of the hidden layer, activation applied"""
        raise NotImplementedError

    def down(self, c, t: Tiles, h):
        raise NotImplementedError

    def products(self, c, t: Tiles, x):
        """both products; a kernel that runs them in one launch overrides this"""
        return self.down(c, t, self.gate_up(c, t, x))

    def slots(self, c, t: Tiles, y):
        """the result in the caller's order: weighted sum over the slots of a row, or the slot rows when c.w is None"""
        raise NotImplementedError


def tiles_most(pairs: int, tile: int, n_expert: int) -> int:
    """the most tiles `pairs` can fill: no more experts are in use than there are pairs, so a few rows launch no empty group per expert of the stack"""
    return pairs // tile + min(n_expert, pairs)


def tiles(o, flat, n_expert: int, tile: int, pairs: int) -> Tiles:
    """the plan of `pairs` flat expert ids"""
    return Tiles(*o.expert_tiles(flat, n_expert, tile), tile, pairs // tile + n_expert)


def run(g: Grouped, c):
    g.bind(c)
    t = tiles(g.o, c.sel.reshape(-1), g.E, g.tile, c.T * c.k)
    return g.slots(c, t, g.products(c, t, g.rows(c, t)))


def pick(kernels, s: Shape):
    """(the first kernel that takes the call | None, why the last one did not)"""
    why = "none"
    for g in kernels:
        why = g.takes.why_not(s)
        if not why:
            return g, ""
    return None, why


class RowKernels:
    """The launches of a decode / verify step bound to one call: every (row, slot) pair reads its own expert, nothing is sorted. weighted = the down launch
    already multiplied by the routing weight."""
    o: Any = None
    weighted = False
    out: Any = None                # dtype of the slot sum, None = fp32
    max_slots = 0                  # (row, slot) pairs one launch takes, 0 = any: more rows go in slices

    def gate_up(self, c, ids):
        """the hidden layer of every pair, activation applied (or its two factors, when the down launch applies it)"""
        raise NotImplementedError

    def down(self, c, ids, h):
        """[T * k, D]"""
        raise NotImplementedError

    def total(self, y):
        """[T, k, D] weighted pairs -> [T, D]"""
        return y.sum(1)


def run_rows(g: RowKernels, c):
    if g.max_slots and c.T * c.k > g.max_slots:
        return in_slices(g.o, g.max_slots // c.k, lambda x, sel, w: run_rows(g, replace(c, x=x, sel=sel, w=w, T=int(x.shape[0]))), c.x, c.sel, c.w)
    ids = c.sel.reshape(-1)
    y = g.down(c, ids, g.gate_up(c, ids))
    if c.w is None:
        return y
    y = y.reshape(c.T, c.k, -1)
    return g.total(y) if g.weighted else combine(g.o, y, c.w, g.out)
