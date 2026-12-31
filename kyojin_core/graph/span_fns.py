# SPDX-License-Identifier: MIT
"""Fused spans that need no kernel of their own: they call one backend block that fuses the pair, else the span runs node by node.
Written once for every device; the block itself is the capability (absent, or None returned = outside its kernels' contract)."""
from __future__ import annotations

from kyojin_core import arrays
from kyojin_core.graph.exec import Lanes, run_nodes
from kyojin_core.graph.mrope import node_ins
from kyojin_core.graph.pattern_plan import plain_rms


def attn_gate(be, span, vals, weight, state):
    """gated attention: attn_gqa_bias_sink(..., gate=g) multiplies by sigmoid(g) inside its split-K combine launch (bitwise the sigmoid_gate
    kernel); the gate linear itself is hoisted into attn_in_proj. Per block when the attention output is read elsewhere or round_sigmoid is set."""
    a, sg = span.nodes
    if (sg.params.get("round_sigmoid") or sg.ins[0] != a.outs[0] or a.outs[0] in span.outs
            or a.weights or not hasattr(be, "attn_gqa_bias_sink")):
        return run_nodes(be, span, vals, weight, state)
    be._cur = a
    if isinstance(state, Lanes):
        o = state.call(a, node_ins(a, vals), dict(a.params), dict(gate=vals[sg.ins[1]]))
        return run_nodes(be, span, vals, weight, state) if o is None else {sg.outs[0]: o}
    o = be.attn_gqa_bias_sink(*node_ins(a, vals), **dict(a.params), state=state[a.state], gate=vals[sg.ins[1]])
    return {sg.outs[0]: o}


attn_gate.lanes = True


def hc_res_mix(be, span, vals, weight, state):
    """a gated hyper-connection residual write (no comb) + the next site's mixer reading it, ONE norm pass: hc_residual_gated_mix stores
    x + post * out and normalises the stored rows in the same launch (bitwise the two blocks on a 16-bit stream)."""
    r, m = span.nodes
    f = getattr(be, "hc_residual_gated_mix", None)
    if f is None or len(r.ins) != 3 or tuple(m.ins) != (r.outs[0],) or r.state or m.state or r.weights:
        return run_nodes(be, span, vals, weight, state)
    kw = dict(m.params)
    for role, name in m.weights.items():
        kw[role] = weight(name)
    res = f(*node_ins(r, vals), **kw)
    if res is None:
        return run_nodes(be, span, vals, weight, state)
    x, mo = res
    mo = (mo,) if len(m.outs) == 1 else tuple(mo)
    outs = {r.outs[0]: x, **dict(zip(m.outs, mo))}
    return {o: outs[o] for o in span.outs}


def qk_norm_rope(be, span, vals, weight, state):
    """per-head q and k norms + their rope: be.qk_norm_rope computes the four nodes in one launch, with the rounding of the four: on a 16-bit
    stream the executor hands the norms on in fp16. None = the executor runs the nodes itself (run_nodes has no stream cast)"""
    qn, kn, qr, kr = span.nodes
    f = getattr(be, "qk_norm_rope", None)
    p, r = qn.params, qr.params
    if (f is None or p != kn.params or not set(p) <= {"eps", "weight_offset"} or r != kr.params or r.get("mode", "neox") != "neox" or r.get("mrope_section")
            or set(r) - {"dims", "base", "head_dim", "mode", "mrope_section", "mrope_interleaved"} or not r.get("head_dim")
            or set(qn.weights) != {"weight"} or set(kn.weights) != {"weight"} or qr.weights or kr.weights
            or qr.ins != (qn.outs[0], "pos") or kr.ins != (kn.outs[0], "pos") or set(span.outs) & {qn.outs[0], kn.outs[0]}):
        return None
    q = vals[qn.ins[0]]
    y = f(q, vals[kn.ins[0]], node_ins(qr, {**vals, qn.outs[0]: None})[1], weights=[weight(n.weights["weight"]) for n in (qn, kn)], eps=p["eps"],
          weight_offset=p.get("weight_offset", 0.0), dims=r["dims"], base=r["base"], head_dim=r["head_dim"], norm16=arrays.of(q).is_fp16(q))
    return None if y is None else dict(zip((qr.outs[0], kr.outs[0]), y))


def norm_add_rmsnorm(be, span, vals, weight, state):
    """x + rmsnorm(y), and the rmsnorm of that sum, on rows of a 16-bit stream: be.norm_add_rmsnorm. None = the executor runs the nodes itself, with its stream rule.
    be._cur_half: the rule of a run_batch pass (True: 16-bit block outputs over an fp32 residual, False: fp32); None or absent: Executor, a stream as wide as x"""
    f, half = getattr(be, "norm_add_rmsnorm", None), getattr(be, "_cur_half", None)
    if f is None or half is False:
        return None
    p, a, n = span.nodes
    x, y = vals.get(a.ins[0]), vals[p.ins[0]]
    if (len(a.ins) != 2 or a.ins[1] != p.outs[0] or a.ins[0] == p.outs[0] or p.outs[0] in span.outs or n.ins != a.outs or a.params or a.weights or len(p.ins) != 1
            or not all(plain_rms(m, offset=True) and set(m.weights) == {"weight"} for m in (p, n)) or not all(arrays.of(v).is_fp16(v) for v in ((y,) if half else (x, y)))):
        return None
    r = f(x, y, [weight(m.weights["weight"]) for m in (p, n)], eps=[m.params["eps"] for m in (p, n)], offsets=[m.params.get("weight_offset", 0.0) for m in (p, n)],
          wide=bool(half))
    return None if r is None else {k: v for k, v in zip((a.outs[0], n.outs[0]), r) if k in span.outs}


FNS = {"attn_gate": attn_gate, "hc_res_mix": hc_res_mix, "norm_add_rmsnorm": norm_add_rmsnorm, "qk_norm_rope": qk_norm_rope}

