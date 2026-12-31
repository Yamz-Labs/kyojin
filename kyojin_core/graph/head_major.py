# SPDX-License-Identifier: MIT
"""Graph edges a device backend may keep head-major in many-row prefill (backends/attn_kernels.pf_head_major), by node identity."""
from __future__ import annotations


def mark_head_major(graph, out: dict) -> None:
    """adds to `out` {id(node): node}: a rope_heads whose output only an attn_mla reads, as its q, for the shapes the CK prefill covers
    (hd == vd == 256), and that attn_mla when only sigmoid_gate nodes read its output (as x). Every other reader would see a [T, H, d] view
    instead of [T, H * d]."""
    nodes = list(getattr(graph, "nodes", ()))
    keep = set(getattr(graph, "outputs", ()) or ())
    prod, readers = {}, {}
    for n in nodes:
        for v in getattr(n, "outs", ()):
            prod[v] = n
        for j, v in enumerate(getattr(n, "ins", ())):
            readers.setdefault(v, []).append((n.block, j))
    for n in nodes:
        p, ins, outs = getattr(n, "params", None) or {}, getattr(n, "ins", ()), getattr(n, "outs", ())
        if n.block != "attn_mla" or int(p.get("hd", 0) or 0) != 256 or int(p.get("vd", 0) or 0) != 256 or not ins:
            continue
        r = prod.get(ins[0])
        if r is not None and r.block == "rope_heads" and len(r.outs) == 1 and r.outs[0] not in keep and readers.get(r.outs[0]) == [("attn_mla", 0)]:
            out[id(r)] = r
        rd = readers.get(outs[0], []) if len(outs) == 1 else []
        if rd and outs[0] not in keep and all(rr == ("sigmoid_gate", 0) for rr in rd):
            out[id(n)] = n
