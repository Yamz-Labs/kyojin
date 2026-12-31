"""Order of the launches that fill the device on a prompt chunk.

A graph whose routed experts read the same stream as the mixer of their layer leaves the two free to run side by side. A device with concurrent encoders (Metal) then
interleaves their threadgroups, and each one runs with the caches and the threadgroup memory of the other in the way. `plan` finds the pairs once per graph; a backend
with `run_after(ins, held)` (the inputs, not ready before `held` is computed) gets one edge per pair. Values are unchanged: it is an order, not another computation."""
from __future__ import annotations

from .fuse_moe import EXPERT_BLOCKS

RECURRENT = ("gdn", "kda")
# rows of a pass from which the order pays. 28 expert layers beside a recurrent or attention mixer, M5 Ultra, prompt tok/s without -> with (medians):
# 1024 rows 4558 -> 4517, 2048 5259 -> 5221, 4096 4219 -> 4244, 6144 3909 -> 4120, 8192 3970 -> 4203
MIN_ROWS = 4096


def heavy(block: str) -> bool:
    return block in EXPERT_BLOCKS or block == "moe_decode" or block in RECURRENT or block.startswith("attn_")


def plan(graph) -> dict:
    """{node id: id of the heavy node before it that it does not depend on}"""
    above, made, out, prev = {}, {}, {}, None                # above[id] = the heavy nodes a node depends on, as a bit set
    bit = {}
    for n in graph.nodes:
        a = 0
        for v in n.ins:
            a |= made.get(v, 0)
        if heavy(n.block):
            if prev is not None and not a & bit[prev]:
                out[n.id] = prev
                a |= bit[prev] | above[prev]
            bit[n.id], above[n.id], prev = 1 << len(bit), a, n.id
            a |= bit[n.id]
        for o in n.outs:
            made[o] = a
    return out


class LaunchOrder:
    """the edges of one pass: `before` a node takes its inputs, `after` it keeps its outputs for the node that waits on them"""

    def __init__(self, edges: dict, run_after):
        self.edges, self.run_after, self.kept, self.held = edges, run_after, set(edges.values()), {}

    def before(self, nid, ins):
        held = self.held.pop(self.edges.get(nid), None)
        return ins if held is None else self.run_after(ins, held)

    def after(self, nid, out):
        if nid in self.kept:
            self.held[nid] = out


def begin(ex, pos):
    """the order of one run of executor `ex`, None = as built (few rows, a hook that waits on every node, a backend without run_after, nothing to order)"""
    fn, rows = getattr(ex.be, "run_after", None), getattr(pos, "size", None)
    if fn is None or ex.hook or not isinstance(rows, int) or rows < MIN_ROWS:
        return None
    edges = ex.__dict__.get("_order_edges")
    if edges is None:
        edges = ex._order_edges = plan(ex.g)
    return LaunchOrder(edges, fn) if edges else None
