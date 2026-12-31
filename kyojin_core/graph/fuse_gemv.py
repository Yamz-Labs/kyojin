"""Graph pass: fold the glue around a GEMV into one `linear_pe` node (L1 F2), for any graph built from the catalog (no model name).

  rmsnorm(x) -> n ; linear(n) -> y [; linear(n) -> y2 ...]   (every reader of n is a plain linear)  ==>  linear_pe(x, pro=rmsnorm) -> y, ...
  linear(.) -> y ; add(y, r) | add(r, y) -> z                 (y read by that node alone)            ==>  linear_pe(., r, epi=add) -> z
  linear(.) -> y ; sigmoid_gate(y, g) -> z                                                          ==>  linear_pe(., g, epi=sigmoid_gate) -> z
  linear(.) -> y ; sigmoid_gate(v, y) -> z                                                          ==>  linear_pe(., v, epi=sigmoid_gate_g) -> z

Both can apply to one linear. A norm read by several linears is recomputed in each fused GEMV (one row, K reads per threadgroup: free at
decode); it is removed only when every reader is fused. Eligible: plain weighted rmsnorm (eps only), linear without bias, add without
scale, sigmoid_gate without round_sigmoid. The fused node sits where the epilogue node was (its inputs exist there), keeps the output name.
Numerics = the unfused nodes (gpu_port.h GPE_* helpers): T-rounded norm output, T-rounded GEMV output, one T rounding per epilogue op.
Applied by the Executor only when the backend implements `linear_pe` (no knob), after fuse_moe, leaving fused_patterns spans alone;
compose() is the oracle and the fallback for formats a backend kernel does not cover.
"""
from __future__ import annotations

from .spec import Graph, Node, readers, rewrite

EPIS = ("add", "sigmoid_gate", "sigmoid_gate_g")


def _plain_norm(n: Node) -> bool:
    return (n.block == "rmsnorm" and len(n.ins) == 1 and len(n.outs) == 1 and "weight" in n.weights
            and set(n.params) <= {"eps"})


def _plain_linear(n: Node) -> bool:
    return n.block == "linear" and len(n.ins) == 1 and len(n.outs) == 1 and set(n.weights) == {"weight"} and not n.params


def fuse_gemv(g: Graph, skip=frozenset(), prologue: bool = True, epilogue: bool = True) -> Graph:
    """returns a new Graph (the input is not modified)."""
    nodes = list(g.nodes)
    rd = readers(nodes)
    outs = set(g.outputs)
    pro = {}                                              # linear index -> norm index
    if prologue:
        for i, n in enumerate(nodes):
            if not _plain_norm(n) or n.id in skip or n.outs[0] in outs:
                continue
            rs = rd.get(n.outs[0], [])
            if rs and all(_plain_linear(nodes[k]) and nodes[k].id not in skip for k in rs):
                for k in rs:
                    pro[k] = i
    epi = {}                                              # linear index -> (epilogue node index, kind, aux value)
    claimed = set()
    if epilogue:
        for i, n in enumerate(nodes):
            if not _plain_linear(n) or n.id in skip or n.outs[0] in outs:
                continue
            y = n.outs[0]
            rs = rd.get(y, [])
            if len(rs) != 1:
                continue
            a = nodes[rs[0]]
            if rs[0] in claimed or a.id in skip or len(a.outs) != 1 or len(a.ins) != 2 or a.ins[0] == a.ins[1]:
                continue
            if a.block == "add" and not a.params and not a.weights:
                kind, aux = "add", a.ins[1] if a.ins[0] == y else a.ins[0]
            elif a.block == "sigmoid_gate" and not a.params.get("round_sigmoid"):
                kind, aux = ("sigmoid_gate", a.ins[1]) if a.ins[0] == y else ("sigmoid_gate_g", a.ins[0])
            else:
                continue
            epi[i] = (rs[0], kind, aux)
            claimed.add(rs[0])                            # one GEMV per epilogue node (add(q, k): q takes it, k stays plain)
    drop, repl = set(), {}
    for i in sorted(set(pro) | set(epi)):
        n = nodes[i]
        params = {"pro": "", "epi": ""}
        weights = dict(n.weights)
        x = n.ins[0]
        fused = (n.id,)
        if i in pro:
            nn = nodes[pro[i]]
            params.update(pro="rmsnorm", eps=nn.params["eps"])
            weights["norm"] = nn.weights["weight"]
            x = nn.ins[0]
            fused = (nn.id,) + fused
            drop.add(pro[i])
        ins, out, at = (x,), n.outs[0], i
        if i in epi:
            j, kind, aux = epi[i]
            params["epi"] = kind
            ins, out, at = (x, aux), nodes[j].outs[0], j
            fused += (nodes[j].id,)
            drop.add(i)
        repl[at] = Node(n.id, "linear_pe", ins, (out,), params, weights, "", dict(n.tags, fused=fused))
    return rewrite(g, drop, repl)


def compose(be, x, aux=None, *, pro, epi, weight, norm=None, eps=1e-6):
    """linear_pe by composition on backend `be` (the oracle, and the fallback): be.rmsnorm -> be.linear -> be.add | be.sigmoid_gate."""
    if pro == "rmsnorm":
        x = be.rmsnorm(x, eps=eps, weight=norm)
    y = be.linear(x, weight=weight)
    if epi == "add":
        return be.add(y, aux)
    if epi == "sigmoid_gate":
        return be.sigmoid_gate(y, aux)
    if epi == "sigmoid_gate_g":
        return be.sigmoid_gate(aux, y)
    return y
