# SPDX-License-Identifier: MIT
"""The walk of a fused span and the launches every device plans alike, written once: `walk` runs a span's nodes in order and offers each one to the
device's rule for its block; `mix_rule` / `mix_pair` = depth_mix nodes over one set of states as one launch, their private norms in its epilogue.
No array library here. A mix kit (graph/span_walk.SpanWalker, engine/fused_seams.MixKit) brings
  array(w)                              the weight when its kernels can read it, else None
  derived(key, srcs, make)              make() once per source weights
  rows32(qs), norm_rows(ws)             query rows joined in fp32; the norm weights as the kernel's epilogue reads them
  mix_takes(states, queries, eps)       the states are in the kernel's contract
  mix(states, q, eps, nw, eps_n, pair)  the launch -> one [T, D] per query, or None = outside its contract"""
from __future__ import annotations

from math import prod

from .exec import run_node
from .mixer_math import query_rows
from .pattern_plan import plain_rms, readers, sole_reader


class Walk:
    """one run of a span: its values so far (loc), the nodes already folded into a launch (done)"""

    def __init__(self, be, span, vals, weight, state):
        self.be, self.nodes, self.outs, self.weight, self.state = be, span.nodes, set(span.outs), weight, state
        self.loc, self.done, self._rd = dict(vals), set(), readers(span.nodes)

    def sole(self, v):
        """the index of the only span node reading value v; None: several, or v leaves the span"""
        return sole_reader(self._rd, self.outs, v)

    def tail(self, n, block: str):
        """(index, node) of the `block` node that alone reads node n's one output, else (None, None)"""
        k = self.sole(n.outs[0]) if len(n.outs) == 1 else None
        return (k, self.nodes[k]) if k is not None and self.nodes[k].block == block else (None, None)


def walk(be, span, vals, weight, state, rules: dict, node=run_node) -> dict:
    """rules: block -> rule(w, i, n) = True when it computed node i (and marked in w.done what it folded in); every other node runs per block"""
    w = Walk(be, span, vals, weight, state)
    for i, n in enumerate(w.nodes):
        if i not in w.done and not ((rule := rules.get(n.block)) and rule(w, i, n)):
            node(be, n, w.loc, weight, state)
    return {o: w.loc[o] for o in span.outs}


def _launch(kit, loc, weight, mixes, ws=(), eps_n: float = 1e-6):
    """the depth_mix nodes `mixes` (same states, same eps) as one launch, their rows through the rmsnorms of
    weights `ws` (one per query) -> [T, D] per query or None"""
    a, states = mixes[0], [loc[v] for v in mixes[0].ins]
    qs, counts, eps = [kit.array(weight(n.weights["query"])) for n in mixes], [int(n.params["n_query"]) for n in mixes], float(a.params["eps"])
    if any(q is None for q in qs) or not kit.mix_takes(states, sum(counts), eps):
        return None
    D = states[-1].shape[-1]
    cuts = [n.params.get("rows") for n in mixes]
    if any(len(range(prod(q.shape) // D)[slice(*(c or (None,)))]) < k for q, c, k in zip(qs, cuts, counts)):     # the kernel grid is the query rows
        return None
    q = kit.derived(("mixq", *(tuple(c or ()) for c in cuts), *counts), qs, lambda: kit.rows32([query_rows(q, D, c)[:k] for q, c, k in zip(qs, cuts, counts)]))
    return kit.mix(states, q, eps, kit.derived(("mixnw",), ws, lambda: kit.norm_rows(ws)) if ws else None, eps_n, len(mixes) > 1)


def mix_norms(kit, w: Walk, n) -> tuple:
    """the norms a launch of depth_mix node n may absorb -> (their indices, weights, eps): every output feeds exactly one private plain rmsnorm of
    the span, all of one eps; else ([], [], 1e-6)"""
    none, ks = ([], [], 1e-6), [w.sole(o) for o in n.outs]
    if len(ks) != int(n.params["n_query"]) or any(k is None or w.nodes[k].block != "rmsnorm" or not plain_rms(w.nodes[k]) for k in ks):
        return none
    D, eps = w.loc[n.ins[-1]].shape[-1], w.nodes[ks[0]].params["eps"]
    ws = [kit.array(w.weight(w.nodes[k].weights["weight"])) for k in ks]
    if any(w.nodes[k].params["eps"] != eps for k in ks) or any(x is None or x.ndim != 1 or x.shape[0] != D for x in ws):
        return none
    return ks, ws, float(eps)


def mix_rule(kit, w: Walk, i, n, bare: bool = True) -> bool:
    """depth_mix node n with its norms in the epilogue. bare: the launch also runs without any (else the block runs the node)"""
    ks, ws, eps = mix_norms(kit, w, n)
    out = _launch(kit, w.loc, w.weight, [n], ws, eps) if ks or bare else None
    if out is None:
        return False
    w.loc.update(zip([w.nodes[k].outs[0] for k in ks] or n.outs, out))
    w.done.update(ks)
    return True


def mix_pair(kit, span, vals, weight):
    """two depth_mix nodes over the SAME states (a looped model's cross-pass message mixes) as ONE launch over their joined query rows: the states
    are read once, every (token, query) runs the body of its own launch. None = not the same states / eps, or outside the kernel's contract"""
    a, b = span.nodes
    if tuple(a.ins) != tuple(b.ins) or float(a.params["eps"]) != float(b.params["eps"]):
        return None
    out = _launch(kit, vals, weight, [a, b])
    return None if out is None else {o: y for o, y in zip((*a.outs, *b.outs), out) if o in span.outs}
