# SPDX-License-Identifier: MIT
"""Which weights of a draft-head graph are read quantised, for any backend: every linear of the head (norms, embeddings and the lm head stay)
that the backend can quantise as stored (`eligible(name, w)`) with an input width that divides by the group (nn.quantize's own rule)."""
from __future__ import annotations


def head_weights(g, W, *, extra=(), bits: int, group: int, eligible, quantize):
    """-> (weights callable for the head executor, {name: quantised weight}); names not selected pass through to W"""
    q = {}
    if bits:
        names = set(extra)
        for n in g.nodes:
            if n.block not in ("embed", "rmsnorm", "lm_head"):
                names.update(v for v in n.weights.values() if isinstance(v, str))
        for nm in sorted(names):
            w = W(nm)
            if eligible(W, nm, w) and int(w.shape[1]) % group == 0:
                q[nm] = quantize(w, bits)
    if not q:
        return W, q
    return (lambda nm: q[nm] if nm in q else W(nm)), q
