# SPDX-License-Identifier: MIT
"""Fused span moe_shared: routed experts + a shared SwiGLU expert (+ its scalar sigmoid gate) + their sum, for any model whose MoE layer has them.

    moe_shared_gated  moe_experts, dense_mlp, linear, sigmoid_gate, add      shared * sigmoid(x . w_gate) + routed
    moe_shared        moe_experts, dense_mlp, add                            shared + routed

One body for every device; a device names the routes its kernels serve, tried in order (backends/torch_tables.DeviceTable.moe_shared):
  coop      the coop decode pair takes the shared output (and computes its scalar gate) in the down kernel's epilogue; rows <= coop_rows(topk)
  fold      one row, no gate: the shared expert rides as an extra slot (weight 1) of the routed launch pair (EXL3_DEC_SHARED_FOLD=0 = off)
  epilogue  one row, gated: the shared down GEMV carries sigmoid_gate + add (bitwise the per-block ops); in a graph capture the shared chain
            runs on a forked stream beside the routed one
A route returns None outside its contract; none left = the executor runs the span node by node."""
from __future__ import annotations

from kyojin_core.backends import caps
from kyojin_core.graph import exl3_linear as EL
from kyojin_core.graph.exec import run_node
from kyojin_core.graph.fuse_moe import shared_expert_wiring
from kyojin_core.graph.moe_block import parse_swiglu
from kyojin_core.graph.pattern_plan import shared_fold_act, shared_swiglu_limit

FIRES = {"fused": 0, "refused": 0}
_GUD = ("gate", "up", "down")


class _Layer:
    """one span at one step: its nodes, its values and the kernel module `ek` of the backend"""

    def __init__(self, be, ek, span, vals, weight, state):
        self.be, self.ek, self.vals, self.weight, self.state = be, ek, dict(vals), weight, state
        nodes = span.nodes
        self.routed, self.shared, self.sum = nodes[0], nodes[1], nodes[-1]
        self.gate, self.sigmoid = nodes[2:4] if len(nodes) == 5 else (None, None)
        self.x, self.sel, self.w = (vals[v] for v in self.routed.ins)

    def stacks(self, n):
        return tuple(self.weight(n.weights[r]) for r in _GUD)

    def run(self, *nodes):
        for n in nodes:
            run_node(self.be, n, self.vals, self.weight, self.state)

    def one_row(self) -> bool:
        return caps.on_accel(self.x) and self.x.numel() == self.x.shape[-1]


def coop(s):
    lim = shared_swiglu_limit(s.routed, s.shared, parse_swiglu)
    if lim is None or (s.gate is not None and set(s.gate.weights) != {"weight"}):
        return None
    if not (caps.on_accel(s.x) and s.x.dim() == 2 and 1 <= s.x.shape[0] <= s.ek.coop_rows(s.sel.shape[-1])):
        return None                                                      # prefill rows: refused before any weight / stack lookup
    gw = None
    if s.gate is not None:
        gw = s.weight(s.gate.weights["weight"])
        if not s.be.xp.is_tensor(gw) or tuple(gw.shape) != (1, s.x.shape[-1]):
            return None
    (g, u, d), (sg, su, sd) = s.stacks(s.routed), s.stacks(s.shared)
    return s.ek.moe_experts_coop_shared(s.be, s.x, s.sel, s.w, gate=g, up=u, down=d, sh_gate=sg, sh_up=su, sh_down=sd, sh_scalar=gw, act_limit=lim)


def fold(s):
    act = shared_fold_act(s.routed, s.shared, parse_swiglu)
    if s.gate is not None or act is None or not s.one_row() or not s.ek.shared_fold_enabled():
        return None
    lim, beta, lb = act
    (g, u, d), (sg, su, sd) = s.stacks(s.routed), s.stacks(s.shared)
    if not s.ek._all_stack(g, u, d) or not s.ek._all_exl3(sg, su, sd):
        return None
    return s.ek.moe_experts_dec_shared(s.be, s.x, s.sel, s.w, gate=g, up=u, down=d, sh_gate=sg, sh_up=su, sh_down=sd,
                                       act_limit=lim, act_beta=beta, act_lb=lb)


def epilogue(s):
    """the routed experts and the gate linear run as their own blocks, so once they ran this route always answers: a down GEMV outside the epilogue's
    contract finishes the span's nodes here (counted as refused)"""
    if s.gate is None:
        return None
    act = s.shared.params.get("act", "")
    swiglu, lim = parse_swiglu(act, float(s.shared.params.get("limit", 0.0) or 0.0))
    if not swiglu:
        return None
    g, u, d = s.stacks(s.shared)
    ek, be, x, v = s.ek, s.be, s.x, s.vals
    if not ek._all_exl3(g, u, d):
        return None
    routed, logit = s.routed.outs[0], s.gate.outs[0]
    fork = ek.shared_fork_enabled() and s.one_row()
    if fork:
        EL.side_workspace_ready(x.device)                                # eagerly (the warm-up passes), never inside the capture
    if fork and caps.capturing():
        def shared_chain():                                              # reads nothing of the routed output
            s.run(s.gate)
            return ek.dense_mlp_gate_pre(be, x, act, g, u, lim)
        a = ek.beside(be, shared_chain, lambda: s.run(s.routed))
        y = None if a is None else ek.dense_mlp_gate_post(be, x, a, d, v[logit], v[routed])
    else:
        s.run(s.routed, s.gate)
        y = ek.dense_mlp_gate_add(be, x, act, g, u, d, lim, v[logit], v[routed])
    if y is None:
        s.run(s.shared, s.sigmoid, s.sum)
        FIRES["refused"] += 1
        FIRES["fused"] -= 1
        return v[s.sum.outs[0]]
    return y


ROUTES = {"coop": coop, "fold": fold, "epilogue": epilogue}


def span_fn(names):
    """the span fn of a device whose kernels serve the routes `names`"""
    routes = tuple(ROUTES[n] for n in names)

    def moe_shared(be, span, vals, weight, state):
        ek = getattr(be, "_exl3_kernels", None)
        y = None
        if ek is not None and shared_expert_wiring(span):
            layer = _Layer(be, ek, span, vals, weight, state)
            y = next((y for y in (r(layer) for r in routes) if y is not None), None)
        FIRES["fused" if y is not None else "refused"] += 1
        return None if y is None else {layer.sum.outs[0]: y}
    return moe_shared
