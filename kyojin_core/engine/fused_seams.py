"""V1 kyojin-mac's residual add + RMSNorm seam on V2's MLX graphs: decrows.enable_foreign (installed by kyojin-mac 1.9.8's load_foreign on every foreign pack)
runs `h = x + r; n = rms_norm(h)` as ONE launch (add_rms, the vendored V1 kernel, bit-equal to the stock pair) for rounds of 1..FOREIGN_ROWS rows
(decode, verify, multi-user). Here: the step-compiler pattern add -> rmsnorm (graph/program.py), fused when
  the stream is 16-bit (the backend's *_STREAM knob fp16 | bf16), the add's output is the norm's input, the add has no scale, the norm is a plain full-width norm (no split,
  no per-head groups, scale 1) with a weight, x / r / weight share the stream dtype after V1's cast, rows <= decrows.FOREIGN_ROWS, and V1's switches are on;
anything else returns None: the two nodes run one by one (the fp32 stream is never touched)."""
from __future__ import annotations


import types
from kyojin_core.backends.common import make_fused_patterns
from kyojin_core.graph.conv_ring import conv_taps
from kyojin_core.graph.fuse_moe import shared_expert_wiring
from kyojin_core.graph.mrope import node_ins
from kyojin_core.graph.pattern_plan import clip_absorbable, plain_rms
from kyojin_core.graph.span_fns import hc_res_mix
from kyojin_core.graph.span_rules import mix_pair, mix_rule, walk

FOREIGN_ROWS = 128


FLOATS = ("float32", "bfloat16", "float16")
HALF = ("bfloat16", "float16")

def _name(dtype) -> str:
    return str(dtype).split(".")[-1]


def add_rmsnorm(be, span, vals, weight, state):
    o = be.OPS
    a, n = span.nodes
    if n.ins[0] != a.outs[0] or len(n.ins) != 1 or a.params.get("scale") is not None or len(a.ins) != 2:
        return None
    p = n.params
    if not plain_rms(n, offset=True):
        return None
    st = be.stream
    if _name(st) not in HALF or not o.on_gpu():
        return None
    x, r = vals[a.ins[0]], vals[a.ins[1]]
    if x.dtype != st or r.dtype != st or x.shape != r.shape or x.ndim != 2:
        return None
    if not o.fold_on() or not (1 <= x.shape[0] <= FOREIGN_ROWS):
        return None
    w = weight(n.weights["weight"])
    if w is None or w.ndim != 1 or w.shape[0] != x.shape[-1]:
        return None
    w = be._norm_weight(x, w, float(p.get("weight_offset", 0.0) or 0.0))         # = MLXBackend.rmsnorm's weight (V1: offset in bf16, then model dtype)
    h, y = o.add_rms(x, r, w, float(p["eps"]))
    out = {a.outs[0]: h, n.outs[0]: y}
    return {o: out[o] for o in span.outs}


def norm_add_rmsnorm(be, span, vals, weight, state):
    """a sandwich layer's output: rmsnorm(y) -> add to the stream -> the next rmsnorm, in one launch; outside the kernel's contract the first norm runs alone and
    the other two as add_rmsnorm"""
    p, a, n = span.nodes
    o, x, y = be.OPS, vals.get(a.ins[0]), vals[p.ins[0]]
    fold = getattr(o, "norm_add_rms", None)
    one = (fold is not None and len(a.ins) == 2 and a.ins[1] == p.outs[0] and a.ins[0] != p.outs[0] and p.outs[0] not in span.outs and "scale" not in a.params
           and "scale" not in a.weights and n.ins == a.outs and len(p.ins) == 1 and all(plain_rms(m, offset=True) for m in (p, n)))
    st = be.stream
    if (one and _name(st) in HALF and o.on_gpu() and o.fold_on() and x.dtype == y.dtype == st and x.shape == y.shape and x.ndim == 2 and 1 <= x.shape[0] <= FOREIGN_ROWS):
        v, w = (be._norm_weight(x, weight(m.weights["weight"]), float(m.params.get("weight_offset", 0.0) or 0.0)) for m in (p, n))
        if v.shape == w.shape == (x.shape[-1],) and v.dtype == w.dtype == st:
            h, z = fold(x, y, v, w, float(p.params["eps"]), float(n.params["eps"]))
            return {k: q for k, q in ((a.outs[0], h), (n.outs[0], z)) if k in span.outs}
    vals = dict(vals)
    _run_node(be, p, vals, weight, state)
    first = vals[p.outs[0]]
    rest = add_rmsnorm(be, types.SimpleNamespace(nodes=(a, n), outs=tuple(k for k in span.outs if k != p.outs[0])), vals, weight, state)
    return None if rest is None else {**rest, **({p.outs[0]: first} if p.outs[0] in span.outs else {})}


def _qk_front(be, span, vals, weight):
    """the q / k norms, q's scale and the rotary of both, every row at its own position, in one launch (ext/mlx/qk_rows) -> ({value: array}, the nodes after them),
    None = node by node"""
    qn, kn, *rest = span.nodes
    ropes = [n for n in rest if n.block == "rope_heads"]
    a, *tail = rest[len(ropes):]
    q, k, p = vals[qn.ins[0]], vals[kn.ins[0]], qn.params
    if (not be.OPS.on_gpu() or not be.OPS.fold_on() or len(ropes) not in (0, 2) or a.weights
            or set(p) - {"eps", "scale", "head_dim", "weight_offset"} or {**p, "scale": 1.0} != {"scale": 1.0, **kn.params} or float(kn.params.get("scale") or 1.0) != 1.0
            or any(set(n.weights) - {"weight"} or len(n.ins) != 1 for n in (qn, kn)) or set(qn.weights) != set(kn.weights)):
        return None
    hd, r, src = int(a.params["head_dim"]), ropes[0].params if ropes else {}, ropes or [qn, kn]
    if (a.ins[:2] != (src[0].outs[0], src[1].outs[0]) or set(span.outs) & {o for n in (qn, kn, *ropes) for o in n.outs} or not qn.weights and p.get("head_dim") != hd
            or ropes and (r != ropes[1].params or r.get("mode", "neox") != "neox" or r.get("dims") != hd or r.get("head_dim") != hd or r.get("mrope_section")
                          or set(r) - {"dims", "base", "head_dim", "mode", "mrope_section", "mrope_interleaved"}
                          or any(n.weights or n.ins != (s.outs[0], "pos") for n, s in zip(ropes, (qn, kn))))):
        return None
    ws = [be._norm_weight(q, weight(n.weights["weight"]), float(p.get("weight_offset", 0.0) or 0.0)) for n in (qn, kn) if n.weights]
    qk = be.km("qk_rows")
    pos = node_ins(ropes[0], {**vals, qn.outs[0]: None})[1] if ropes else vals["pos"]       # mrope run: `rope_pos`; [n, F] = an image row
    if not hasattr(pos, "dtype") or ropes and (pos.ndim != 1 or pos.shape[0] != q.shape[0]) or not qk.takes(q, k, hd, ws):
        return None
    y = qk.norm_rope(q, k, pos, head_dim=hd, eps=float(p["eps"]), scale=float(p.get("scale", 1.0) or 1.0), weights=ws, base=float(r.get("base", 0.0)))
    return dict(zip((src[0].outs[0], src[1].outs[0]), y)), [a, *tail]


def gqa_row(be, span, vals, weight, state):
    """an attention with its norms: `_qk_front`, then the attention, of ONE row with the sigmoid gate in its last launch. Nodes: rmsnorm q, rmsnorm k, rope q, rope k
    (or no rotary), attn_gqa, then maybe the gate's own linear and sigmoid_gate. None = node by node"""
    from kyojin_core.graph.gqa_block import attn_gqa, attn_gqa_gated
    front = _qk_front(be, span, vals, weight)
    if front is None:
        return None
    vals, (a, *tail) = {**vals, **front[0]}, front[1]
    lin, sg = [n for n in tail if n.block == "linear"], [n for n in tail if n.block == "sigmoid_gate"]
    one = vals[a.ins[0]].shape[0] == 1
    gated = sg and one and len(lin) <= 1 and not (
        sg[0].params.get("round_sigmoid") or sg[0].ins[0] != a.outs[0] or lin and (sg[0].ins[1] != lin[0].outs[0] or a.outs[0] in lin[0].ins)) and not (
        set(span.outs) - set(sg[0].outs) - {o for n in lin for o in n.outs})
    for n in lin if gated else ():
        _run_node(be, n, vals, weight, state)
    be._cur = a
    ins, kw = node_ins(a, vals), dict(a.params, state=state[a.state])
    if gated:
        vals[sg[0].outs[0]] = attn_gqa_gated(be, *ins, gate=vals[sg[0].ins[1]], **kw)
    else:
        vals[a.outs[0]] = attn_gqa(be, *ins, **kw)
        for n in tail:
            _run_node(be, n, vals, weight, state)
    return {o: vals[o] for o in span.outs}


gqa_row.front = _qk_front                        # a pass of several sessions runs it, then the attention's own hook over their states (graph/batch)


def _node_weights(n, weight):
    return {role: weight(name) for role, name in n.weights.items()}


def moe_tail(be, span, vals, weight, state, sgs=None):
    """V1 decfuse MOEFOLD (kyojin_add_rms_moe): the routed-expert combine sum_k w_k y_k + sigmoid(shared gate) * shared, the residual add and the next
    RMSNorm in ONE launch, on the 16-bit stream, decode / verify rows. Pattern: moe_experts, dense_mlp (shared), linear (shared gate, 1 output),
    sigmoid_gate, add (experts + shared), add (residual), rmsnorm. Experts through the GGUF stacked ForeignSwitchGLU only; anything else -> None
    (the nodes run one by one). sgs: sigmoid(shared gate) [T] f32 already computed (moe_block's router launch)."""
    o = be.OPS
    e, sh, g, sg, fs, rs, n = span.nodes
    st = be.stream
    if _name(st) != "float16" or not o.on_gpu():
        return None
    xin = e.ins[0]
    if (sh.ins[0] != xin or g.ins[0] != xin or list(sg.ins) != [sh.outs[0], g.outs[0]] or sorted(fs.ins) != sorted([e.outs[0], sg.outs[0]])
            or fs.outs[0] not in rs.ins or len(rs.ins) != 2 or n.ins[0] != rs.outs[0] or len(n.ins) != 1):
        return None
    if (e.params.get("act") != "swiglu" or sh.params.get("act") != "swiglu" or sg.params.get("round_sigmoid") or fs.params.get("scale") is not None
            or rs.params.get("scale") is not None or len(e.ins) != 3):
        return None
    p = n.params
    if not plain_rms(n, offset=True):
        return None
    x2, sel, wts = vals[e.ins[0]], vals[e.ins[1]], vals[e.ins[2]]
    resid = vals[rs.ins[0] if rs.ins[1] == fs.outs[0] else rs.ins[1]]
    if not o.fold_on() or x2.dtype != st or resid.dtype != st or x2.ndim != 2 or resid.shape != x2.shape or not (1 <= x2.shape[0] <= FOREIGN_ROWS):
        return None
    ew = _node_weights(e, weight)
    down, gate, up = ew.get("down"), ew.get("gate"), ew.get("up")
    if not hasattr(down, "switch") or gate is None or up is None or set(ew) != {"down", "gate", "up"}:
        return None
    sw = down.switch(gate, up, clamp=0.0)
    T, H = x2.shape
    K = int(sel.shape[-1])
    y = o.gather_experts(sw, x2, sel, T, K)
    if y.dtype != st:
        return None
    shv = be.dense_mlp(x2, act="swiglu", **_node_weights(sh, weight))
    if sgs is None:
        gl = be.linear(x2, **_node_weights(g, weight))
        if gl.shape != (T, 1):
            return None
        sgs = o.sigmoid(o.cast(gl, "float32")).reshape(T)
    if shv.dtype != st or shv.shape != x2.shape or sgs.shape != (T,):
        return None
    w = weight(n.weights["weight"])
    if w is None or w.ndim != 1 or w.shape[0] != H:
        return None
    w = be._norm_weight(x2, w, float(p.get("weight_offset", 0.0) or 0.0))
    if w.dtype != st:
        return None
    scs = o.cast(wts, "float32").reshape(T * K)
    h, yn = o.add_rms_moe(resid, y, scs, sgs, shv, T, K, H, w, float(p["eps"]))
    out = {rs.outs[0]: h, n.outs[0]: yn}
    if any(o not in out for o in span.outs):
        return None
    return {o: out[o] for o in span.outs}


SUM_ROWS = 8                        # rows of a decode round or a verify pass


def moe_shared_sum(be, span, vals, weight, state):
    """routed experts + a shared expert behind its scalar sigmoid gate, decode and verify rows: the slot sum, the gate's product, its sigmoid and the add in one launch
    (o.gated_slots), the bits of the nodes. Stored expert stacks; anything else -> None, the nodes run one by one"""
    e, sh, g, _, ad = span.nodes
    x, o = vals[e.ins[0]], be.OPS
    if (not o.on_gpu() or not shared_expert_wiring(span) or e.params.get("act") != "swiglu" or set(e.weights) != {"down", "gate", "up"} or set(g.weights) != {"weight"}
            or x.ndim != 2 or x.shape[0] > SUM_ROWS or x.dtype != be.stream or _name(x.dtype) not in HALF):
        return None
    ew, gw = _node_weights(e, weight), weight(g.weights["weight"])
    if not hasattr(ew["down"], "switch") or not o.is_tensor(gw) or gw.shape != (1, x.shape[1]):
        return None
    y = ew["down"].switch(ew["gate"], ew["up"], clamp=0.0)(x, vals[e.ins[1]])
    out = o.gated_slots(y, vals[e.ins[2]], be.dense_mlp(x, **sh.params, **_node_weights(sh, weight)), x, gw)
    return None if out is None else {ad.outs[0]: out}


_GW32: dict = {}


def _route_v1(o, r, g, x, vals, weight):
    """The router logits and their select (2 launches): softmax over the f32 router rows, top-k (lowest index on ties), renormalised, and the
    shared-expert gate row as logit E with its sigmoid -> (inds [T, K] uint32, scs [T, K] f32, sgs [T] f32), or None when the route node does not match
    (score / norm / scale / bias / multi-router, router not a plain f32 [E, H] array, shared gate not a [1, H] array on the router's input)."""
    p = r.params
    if (p.get("score") != "softmax" or not p.get("norm") or o.is_tensor(p.get("scale")) or float(p.get("scale", 1.0)) != 1.0
            or int(p.get("n_routers", 1)) != 1 or set(r.weights) != {"router"} or len(r.ins) != 1 or g.ins[0] != r.ins[0]):
        return None
    rw, gw = weight(r.weights["router"]), weight(g.weights.get("weight"))
    if not o.is_tensor(rw) or not o.is_tensor(gw) or o.dtype_of(rw) != "float32" or rw.ndim != 2 or set(g.weights) != {"weight"}:
        return None
    E, H = rw.shape
    K = int(p["top_k"])
    if x.ndim != 2 or x.shape[1] != H or H % 256 or not (1 <= K <= min(E, 16)) or E > 1024 or gw.size != H or o.dtype_of(x) not in FLOATS:
        return None
    hit = _GW32.get(id(gw))
    if hit is None or hit[0] is not gw:
        hit = _GW32[id(gw)] = (gw, o.cast(gw.reshape(H), "float32"))
    T = x.shape[0]
    inds, scs, sgs = o.route_select(x, rw, hit[1], K)
    return inds.reshape(T, K), scs.reshape(T, K), sgs


def moe_block(be, span, vals, weight, state):
    """moe_route + moe_tail: the router and the shared-expert gate in V1's two launches (_route_v1), then moe_tail with that gate. A route that does not
    match runs as its own block and moe_tail still folds the tail."""
    r, g = span.nodes[0], span.nodes[3]
    if g.block != "linear" or len(r.outs) != 2:
        return None
    x = vals[r.ins[0]]
    rt = _route_v1(be.OPS, r, g, x, vals, weight)
    v2 = dict(vals)
    if rt is None:
        kw = dict(r.params)
        kw.update({role: weight(name) for role, name in r.weights.items()})
        sel, w = be.moe_route(x, **kw)
        v2[r.outs[0]], v2[r.outs[1]] = sel, w
        sgs = None
    else:
        v2[r.outs[0]], v2[r.outs[1]], sgs = rt
    rest = types.SimpleNamespace(nodes=span.nodes[1:], outs=span.outs)
    return moe_tail(be, rest, v2, weight, state, sgs=sgs)


def _run_node(be, n, loc, weight, state):
    from kyojin_core.graph.exec import run_node
    run_node(be, n, loc, weight, state, strict_weights=False, set_cur=False)


CLIP_DIMS = range(1, 513)       # head widths the short conv's clip epilogue takes


def _long(o, span, vals) -> bool:
    """a prefill-sized span on the device: decode rows keep the per-node path"""
    x = vals.get(span.nodes[0].ins[0])
    return o.on_gpu() and x is not None and int(x.shape[0]) > 8


def _conv_clip(w, i, n):
    """short_conv + the clip that alone reads it, in one launch"""
    k, c = w.tail(n, "head_norm_clip")
    x = w.loc[n.ins[0]]
    if k is None or not clip_absorbable(c, int(x.shape[1]), CLIP_DIMS):
        return False
    p, q = n.params, c.params
    y = w.be.conv_kernel(x, w.loc[n.ins[1]] if p["dynamic"] else None, conv_taps(w.weight(n.weights["taps"]), int(p["k"]), int(x.shape[1])), w.state[n.state],
                         k=int(p["k"]), off=int(p["off"]), heads=int(q["heads"]), clip=dict(dim=int(q["dim"]), mode=q["mode"], clip=float(q["clip"])))
    if y is None:
        return False
    w.loc[c.outs[0]] = y
    w.done.add(k)
    return True


def _clip_tau(w, i, n):
    """a per-head clip + the position temperature that alone reads it, in one launch"""
    k, t = w.tail(n, "pos_scale")
    if k is None or t.ins[0] != n.outs[0]:
        return False
    p = n.params
    y = w.be.OPS.head_clip(w.loc[n.ins[0]], heads=int(p["heads"]), dim=int(p["dim"]), mode=p["mode"], clip=float(p["clip"]),
                           scale=w.weight(n.weights["scale"]) if "scale" in n.weights else None,
                           pos=w.loc[t.ins[1]], alpha=float(t.params["alpha"]), floor=float(t.params["floor"]))
    if y is None:
        return False
    w.loc[t.outs[0]] = y
    w.done.add(k)
    return True


def kv_conv_clip(be, span, vals, weight, state):
    """short_conv + short_conv + head_norm_clip+ + pos_scale* + rel_bias_table: each conv with its clip, each clip with its temperature"""
    if not _long(be.OPS, span, vals) or not be.OPS.hybrid_on():
        return None
    return walk(be, span, vals, weight, state, dict(short_conv=_conv_clip, head_norm_clip=_clip_tau), _run_node)


class MixKit:
    """the depth-mix launch of graph/span_rules on a backend with `mix_ok` and an op table with `depth_mix_rows` (states read lazily, any row count)"""

    def __init__(self, be):
        self.be, self.o = be, be.OPS

    def array(self, w):
        return w if self.o.is_tensor(w) else None

    def derived(self, key, srcs, make):
        cache, key = self.be.__dict__.setdefault("_mix_rows", {}), (*key, *map(id, srcs))
        hit = cache.get(key)
        if hit is None or any(a is not b for a, b in zip(hit[0], srcs)):
            hit = (tuple(srcs), make())
            if self.o.try_eval(hit[1]):                              # not while a trace runs: its values are not arrays yet
                cache[key] = hit
        return hit[1]

    def rows32(self, qs):
        return self.o.concat([self.o.cast(q, "float32") for q in qs])

    def norm_rows(self, ws):
        return ws[0] if all(w is ws[0] for w in ws) else self.o.stack([self.o.cast(w, "float32") for w in ws])

    def mix_takes(self, states, queries: int, eps) -> bool:
        return self.be.mix_ok(states, queries, eps)

    def mix(self, states, q, eps, nw, eps_n, pair):
        D, nq = int(states[0].shape[-1]), int(q.shape[0])
        if nw is not None and (nq > 4 or D > 4096):
            return None
        out = self.o.depth_mix_rows(states, q, D, eps, **({} if nw is None else dict(norm_w=nw, norm_eps=eps_n, out_dtype=self.o.dtype("float32"))))
        return [out[:, k] for k in range(nq)]


def depth_mix_pair(be, span, vals, weight, state):
    return mix_pair(MixKit(be), span, vals, weight) if be.OPS.on_gpu() else None


def _control_norm(w, i, n):
    """loop_control + the norm that alone reads it, in one launch"""
    k, r = w.tail(n, "rmsnorm")
    if k is None or not plain_rms(r):
        return False
    (cur, msg), nw = (w.loc[v] for v in n.ins), w.weight(r.weights["weight"])
    if not (w.be.OPS.is_tensor(nw) and nw.ndim == 1 and nw.shape[0] == cur.shape[-1] <= 4096):
        return False
    y = w.be.loop_gate(cur, msg, eps=float(n.params["eps"]), norm=(nw, float(r.params["eps"])), **{role: w.weight(n.weights[role]) for role in ("down", "gain", "forget")})
    if y is None:
        return False
    w.loc[r.outs[0]] = y
    w.done.add(k)
    return True


def mix_ctl_norm(be, span, vals, weight, state):
    """depth_mix + loop_control* + rmsnorm+: the norms in the mix's launch, or each controller with its norm"""
    if not _long(be.OPS, span, vals):
        return None
    kit, rules = MixKit(be), {}
    rules["depth_mix"] = lambda w, i, n: mix_rule(kit, w, i, n, bare=False)
    if be.OPS.hybrid_on():
        rules["loop_control"] = _control_norm
    return walk(be, span, vals, weight, state, rules, _run_node)


fused_patterns = make_fused_patterns([
    ("moe_block_v1", ("moe_route", "moe_experts", "dense_mlp", "linear", "sigmoid_gate", "add", "add", "rmsnorm"), moe_block),
    ("moe_tail_v1", ("moe_experts", "dense_mlp", "linear", "sigmoid_gate", "add", "add", "rmsnorm"), moe_tail),
    ("moe_shared_sum", ("moe_experts", "dense_mlp", "linear", "sigmoid_gate", "add"), moe_shared_sum),
    ("kv_conv_clip_mlx", ("short_conv", "short_conv", "head_norm_clip+", "pos_scale*", "rel_bias_table"), kv_conv_clip),
    ("depth_mix_pair_mlx", ("depth_mix", "depth_mix"), depth_mix_pair),
    ("mix_ctl_norm_mlx", ("depth_mix", "loop_control*", "rmsnorm+"), mix_ctl_norm),
    ("hc_res_mix", ("hc_residual", "hc_gated_mix"), hc_res_mix),
    *(("gqa_row", ("rmsnorm", "rmsnorm", "rope_heads*", "attn_gqa", *gate), gqa_row) for gate in (("linear", "sigmoid_gate"), ("sigmoid_gate",), ())),
    ("norm_add_rmsnorm", ("rmsnorm", "add", "rmsnorm"), norm_add_rmsnorm),
    ("add_rmsnorm_v1", ("add", "rmsnorm"), add_rmsnorm),
])
