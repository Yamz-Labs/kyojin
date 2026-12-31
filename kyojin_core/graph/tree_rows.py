# SPDX-License-Identifier: MIT
"""A token tree as the rows of ONE pass (spec/tree.py builds it): row t is written in KV slot pos[t] = n0 + t, sits at text position n0 + depth[t], and
sees the n0 rows before the pass plus its own ancestors. The executor hands the pass's TreeRows to the two kinds of node that read positions: a rope
gets the text positions, an attention its slots and this mask as `allow`. Array ops only on the pass's own inputs: it traces and captures."""
from __future__ import annotations

from kyojin_core.graph.ops import ops_of

TREE = "tree"                                                # the executor input


def takes_tree(graph) -> bool:
    """every state is an attention KV indexed by row and every other node works row by row: a recurrent block (its state after row t is one text), an
    indexer, or a position read elsewhere refuses the tree, and the round verifies its chain"""
    v = getattr(graph, "_kyo_takes_tree", None)
    if v is None:
        nodes = getattr(graph, "nodes", None) or ()                  # none listed: nothing says how its rows read each other
        v = bool(nodes) and "rope_pos" not in tuple(getattr(graph, "inputs", ()) or ())
        for n in nodes:
            if n.block == "attn_gqa":
                v = v and tuple(n.ins[3:]) == ("pos",) and "sinks" not in (n.weights or {})
            elif n.state or ("pos" in n.ins and n.block != "rope_heads"):
                v = False
        graph._kyo_takes_tree = v
    return v


class TreeRows:
    __slots__ = ("o", "pos", "depth", "anc", "_made")

    def __init__(self, pos, depth, anc):
        self.o, self.pos, self.depth, self.anc = ops_of(pos), pos, depth, anc
        self._made = {}                                      # every attention layer of the pass reads the same masks

    @staticmethod
    def inputs(tree, pos) -> tuple:
        """(depth, ancestors) of a spec.tree.DraftTree as device arrays: a traced step takes them as its own inputs"""
        o, dev = ops_of(pos), ops_of(pos).device_of(pos)
        return o.cast(o.send_long(tree.depth, dev), pos.dtype), o.send(tree.ancestors(), dev)

    @property
    def text_pos(self):
        return self.pos[:1] + self.depth

    def visible(self, slots, window: int = 0):
        """bool [T, S]: the keys in KV slots `slots` [S] (any order; a slot past the pass's rows is not visible)"""
        o, T = self.o, self.depth.shape[0]
        rel = o.cast(slots, self.pos.dtype) - self.pos[:1]
        old, at = rel < 0, o.clip(rel, 0, T - 1)
        vis = old[None, :] | (o.gather(self.anc, at, 1) & (rel < T)[None, :])
        if window:
            key = o.where(old, rel, o.gather(self.depth, at, 0))         # both sides relative to n0
            vis = vis & (self.depth[:, None] - key[None, :] < window)
        return vis

    def to_dense_mask(self, n: int, device=None, window: int = 0):
        key = int(n), int(window or 0)
        if key not in self._made:
            self._made[key] = self.visible(self.o.arange_like(key[0], self.pos), window)
        return self._made[key]

    def once(self, key, make):
        """a device array every layer of the pass reads: built by the first one that asks"""
        if key not in self._made:
            self._made[key] = make()
        return self._made[key]

    def words(self, depths: bool = False):
        """int32 [T]: bit j = row j is visible to the row (the device kernels' form of the mask, T <= 32); depths: [2 T], then the rows' depths"""
        key = "words", bool(depths)
        if key not in self._made:
            o, T = self.o, self.depth.shape[0]
            if depths:
                self._made[key] = o.concat([self.words(), o.cast(self.depth, "int32")], 0)
            else:
                bit = o.cast(self.anc, self.pos.dtype) << o.arange_like(T, self.pos)[None, :]    # no host constant: a graph capture refuses the copy
                self._made[key] = o.cast(bit.sum(1), "int32")
        return self._made[key]

    def node_call(self, be, n, call, ins, kw):
        """(call, ins, kw) of node n in this pass"""
        if n.block == "attn_gqa":
            return call, ins, {**kw, "allow": self}
        if n.block != "rope_heads":
            return call, ins, kw
        T, at = self.depth.shape[0], [self.text_pos if v == "pos" else x for v, x in zip(n.ins, ins)]
        per_row = getattr(be, "rope_heads_sessions", None)               # a rope that takes ONE offset per call: T sequences of one row
        return (call, at, kw) if per_row is None else (per_row, at, {**kw, "sessions": T, "rows": 1})


def rows_for(want: int, ex, n: int) -> int:
    """`want` when the executor's graph and KV stores take a tree of that many rows at row n, else 0"""
    if not want or getattr(ex, "g", None) is None or not takes_tree(ex.g):
        return 0
    dense = getattr(ex.be, "kv_dense_store", None)                       # a packed / quantized store has its own row kernels: no mask there
    if dense is not None and not dense():
        return 0
    for st in ex.state.values():
        cap = int(getattr(st, "cap", 0) or 0)
        if cap and getattr(st, "grow_cap", None) is None and n + want > cap:
            return 0
    return want


def reads_tree(nodes) -> bool:
    """a fused span over these nodes would miss the tree: run them one by one"""
    return any(n.block in ("attn_gqa", "rope_heads") for n in nodes)
