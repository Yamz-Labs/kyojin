"""Graph pass: fuse a MoE decode site into one `moe_decode` node, for any graph built from the catalog (no model name).

  moe_route(x) -> sel, w ; moe_experts|moe_latent(x, sel, w) -> re                                  ==>  moe_decode(x) -> sel, w, re
  experts on another row than the router (explicit latent in-projection, Hy4): experts(xe, sel, w)  ==>  moe_decode(x, xe) -> sel, w, re
  ... + dense_mlp(x) -> sh ; add(re, sh) -> f   (plain shared expert, summed right after the routed)  ==>  moe_decode(x) -> sel, w, f

A site is fused only when sel / w are read by the experts node alone and are not graph outputs; the shared expert is folded only when
it reads the same x, its output and the routed output are read by the one add alone (q35's gated shared expert stays outside).
Combine order of a backend kernel = the unfused order: routed k = 0..top_k-1, then shared, then whatever consumes the output
(spec verify rows must equal batch-1 rows bitwise). Every produced value keeps its name, so consumers are untouched.

Node params: the route params under their own names, the experts params (act, n_expert, beta, ...) under theirs, plus
`experts` = the unfused experts block name and, with a shared expert, `shared_act`. Weights: route roles (router, bias, scale),
experts roles, shared roles prefixed `shared_` (gate_up, gate, up, down -> shared_gate_up, ...). Applied by the Executor only when the
backend implements `moe_decode` (no knob); Backend.moe_decode_ref is the composition oracle a backend may call for rows it does not cover.
"""
from __future__ import annotations

from .spec import Graph, Node, readers, rewrite

EXPERT_BLOCKS = ("moe_experts", "moe_latent")
ROUTE_PARAMS = ("top_k", "score", "norm", "scale", "eps", "n_routers")
ROUTE_WEIGHTS = ("router", "bias", "scale")


def fuse_moe(g: Graph, shared: bool = True, skip=frozenset()) -> Graph:
    """returns a new Graph (the input is not modified). `skip`: node ids left untouched (a backend fused_patterns span already
    claims them, e.g. the ink2 moe_ffn span or the EXL3 shared fold: the site stays unfused for that backend)."""
    nodes = list(g.nodes)
    rd = readers(nodes)
    outs = set(g.outputs)
    drop, repl = set(), {}
    for i, r in enumerate(nodes):
        if r.block != "moe_route" or len(r.ins) != 1 or len(r.outs) != 2:
            continue
        x = r.ins[0]
        sel, w = r.outs
        rs, rw = rd.get(sel, []), rd.get(w, [])
        if len(rs) != 1 or rs != rw or sel in outs or w in outs:
            continue
        j = rs[0]
        e = nodes[j]
        if r.id in skip or e.id in skip:
            continue
        if e.block not in EXPERT_BLOCKS or len(e.ins) != 3 or tuple(e.ins[1:]) != (sel, w) or len(e.outs) != 1 or j in drop or j in repl:
            continue
        xe = e.ins[0]                                     # == x unless an explicit projection (produced before j) feeds the experts
        clash = (set(r.params) & set(e.params)) | (set(r.weights) & set(e.weights))
        if clash:
            continue
        params = dict(e.params, **r.params, experts=e.block)
        weights = dict(r.weights, **e.weights)
        fused_ids = (r.id, e.id)
        y = e.outs[0]
        extra = ()
        if shared:
            ry = rd.get(y, [])
            sh = next((k for k in rd.get(x, []) if k > j and nodes[k].block == "dense_mlp" and nodes[k].id not in skip and tuple(nodes[k].ins) == (x,)
                       and len(nodes[k].outs) == 1 and k not in drop and k not in repl), None)
            if sh is not None and len(ry) == 1 and y not in outs:
                a = nodes[ry[0]]
                so = nodes[sh].outs[0]
                if (a.block == "add" and a.id not in skip and tuple(a.ins) == (y, so) and rd.get(so, []) == [ry[0]] and so not in outs
                        and len(a.outs) == 1 and not a.params):
                    s = nodes[sh]
                    params["shared_act"] = s.params.get("act")
                    for k_, v_ in s.params.items():
                        if k_ != "act":
                            params["shared_" + k_] = v_
                    for k_, v_ in s.weights.items():
                        weights["shared_" + k_] = v_
                    y = a.outs[0]
                    extra = (sh, ry[0])
                    fused_ids += (s.id, a.id)
        tags = dict(e.tags, fused=fused_ids)
        repl[j] = Node(e.id, "moe_decode", (x,) if xe == x else (x, xe), (sel, w, y), params, weights, "", tags)
        drop.add(i)
        drop.update(extra)
    return rewrite(g, drop, repl)


def shared_expert_wiring(span) -> bool:
    """span = routed experts, shared expert, [gate linear, sigmoid_gate,] add: True when the add is its only output and is exactly routed + (gated) shared"""
    nodes = span.nodes
    ex, sh, ad = nodes[0], nodes[1], nodes[-1]
    shared = sh.outs[0]
    if len(nodes) == 5:
        gl, sg = nodes[2], nodes[3]
        if gl.ins[0] != ex.ins[0] or tuple(sg.ins) != (shared, gl.outs[0]) or sg.params.get("round_sigmoid"):
            return False
        shared = sg.outs[0]
    return (len(ex.ins) == 3 and sh.ins[0] == ex.ins[0] and len(ad.ins) == 2 and set(ad.ins) == {ex.outs[0], shared}
            and ad.params.get("scale") is None and tuple(span.outs) == (ad.outs[0],)
            and not any(o in span.outs for n in nodes[:-1] for o in n.outs)
            and set(sh.weights) == {"gate", "up", "down"} and not (sh.params.get("beta") or sh.params.get("linear_beta")))


def unfuse(n: Node):
    """the unfused nodes of a moe_decode node (same ids / values): the composition a backend falls back to."""
    p = dict(n.params)
    eb = p.pop("experts")
    rp = {k: p.pop(k) for k in ROUTE_PARAMS if k in p}
    sp = {k[len("shared_"):]: p.pop(k) for k in list(p) if k.startswith("shared_")}
    w = dict(n.weights)
    rw = {k: w.pop(k) for k in ROUTE_WEIGHTS if k in w}
    sw = {k[len("shared_"):]: w.pop(k) for k in list(w) if k.startswith("shared_")}
    ids = n.tags.get("fused", (n.id + ".route", n.id))
    x, xe, (sel, wt, y) = n.ins[0], n.ins[-1], n.outs
    route = Node(ids[0], "moe_route", (x,), (sel, wt), rp, rw, "", dict(n.tags))
    if not sw:
        return [route, Node(ids[1], eb, (xe, sel, wt), (y,), p, w, "", dict(n.tags))]
    if "act" in sp and sp["act"] is None:
        sp.pop("act")
    re_, so = y + ".routed", y + ".shared"
    return [route, Node(ids[1], eb, (xe, sel, wt), (re_,), p, w, "", dict(n.tags)),
            Node(ids[2], "dense_mlp", (x,), (so,), sp, sw, "", dict(n.tags)),
            Node(ids[3], "add", (re_, so), (y,), {}, {}, "", dict(n.tags))]


def compose(be, x, xe=None, *, experts, **kw):
    """moe_decode(x[, xe]) by composition on backend `be` (the oracle, and the fallback for rows a fused kernel does not cover):
    be.moe_route -> be.<experts> [-> be.dense_mlp shared, be.add]. Returns (sel, w, y) exactly as the unfused nodes do."""
    rk = {k: kw.pop(k) for k in ROUTE_PARAMS + ROUTE_WEIGHTS if k in kw}
    sk = {k[len("shared_"):]: kw.pop(k) for k in list(kw) if k.startswith("shared_")}
    sel, w = be.moe_route(x, **rk)
    y = getattr(be, experts)(x if xe is None else xe, sel, w, **kw)
    if sk:
        if sk.get("act") is None:
            sk.pop("act", None)
        y = be.add(y, be.dense_mlp(x, **sk))
    return sel, w, y
