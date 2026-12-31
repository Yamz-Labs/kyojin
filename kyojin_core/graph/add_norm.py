# SPDX-License-Identifier: MIT
"""Residual add + rmsnorm seam: which adds feed one full-width weighted norm (the backend may run both in one launch), and which projections
only such an add (or a gdn block) reads, so they may be written in fp16."""
from __future__ import annotations


def add_norm_plan(graph):
    """(plan, k16, k16i): adds whose sum feeds one full-width weighted rmsnorm {add id: norm weight}; weights only a planned add reads (fp16 out); gdn in-block projections"""
    nodes, plan, uses, k16 = list(getattr(graph, "nodes", ())), {}, {}, set()
    for n in nodes:
        if n.block == "add" and "scale" not in n.weights:
            nm = [m for m in nodes if m.block == "rmsnorm" and m.ins[:1] == n.outs[:1] and "weight" in m.weights
                  and not m.params.get("split") and not m.params.get("head_dim") and float(m.params.get("scale", 1.0)) == 1.0]
            if len(nm) == 1:
                plan[n.id] = nm[0].weights["weight"]
    prod = {o: m for m in nodes for o in getattr(m, "outs", ())}
    for v in [i for m in nodes for i in getattr(m, "ins", ())] + list(getattr(graph, "outputs", ())): uses[v] = uses.get(v, 0) + 1
    for n in nodes:
        p = prod.get(n.ins[1]) if n.block == "add" and n.id in plan and len(n.ins) > 1 and uses.get(n.ins[1]) == 1 else None
        role = {"linear": "weight", "dense_mlp": "down", "gdn": "o"}.get(getattr(p, "block", None))
        if role is not None and role in p.weights and "bias" not in p.weights:
            k16.add(p.weights[role])
    return plan, frozenset(k16), frozenset(n.weights[r] for n in nodes if n.block == "gdn" for r in ("qkv", "z") if r in n.weights)
