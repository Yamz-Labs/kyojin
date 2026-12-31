# SPDX-License-Identifier: MIT
"""Planning of the fused spans, once: which node consumes what, which pairs share one launch, which epilogue a launch may absorb.
Pure graph matching over Node lists; the vendor span functions keep the device / dtype / shape contract of their kernels and the launches."""
from __future__ import annotations

HEAD = 128                                  # head width of the clip epilogues
CLIP_MODES = ("l2clip", "rms")


def readers(nodes):
    """value -> indices of the span nodes that read it"""
    r = {}
    for i, n in enumerate(nodes):
        for v in n.ins:
            r.setdefault(v, []).append(i)
    return r


def sole_reader(rd, outs, v):
    """the index of the one span node that reads value v (rd = readers(nodes)), None when several do or v leaves the span: its reader may be folded away"""
    return rd[v][0] if v not in outs and len(rd.get(v, ())) == 1 else None


def plain_rms(n, offset: bool = False) -> bool:
    """an rmsnorm a fused launch computes as is: a stored weight, no split heads, no output scale, no 1 + w offset (offset: the caller applies it)"""
    p = n.params
    return ("weight" in n.weights and not p.get("split") and not p.get("head_dim") and float(p.get("scale", 1.0)) == 1.0
            and (offset or not p.get("weight_offset")))


def ready_group(n, i, nodes, done, have, limit: int):
    """node i and the later pending nodes of its block with every input computed (mutually independent streams); rmsnorms also share eps and are whole-row"""
    b = n.block
    return [k for k in range(i, len(nodes)) if k not in done and nodes[k].block == b and all(v in have for v in nodes[k].ins)
            and (b != "rmsnorm" or (nodes[k].params.get("eps") == n.params.get("eps") and not nodes[k].params.get("split") and "weight" in nodes[k].weights))][:limit]


def clip_absorbable(c, channels: int, dims=(HEAD,)) -> bool:
    """a fused conv launch can carry node c as its epilogue: an unscaled per-head l2clip / rms over the conv's channels, of a head width in `dims`"""
    return (c is not None and c.block == "head_norm_clip" and not c.weights and c.params["dim"] in dims
            and c.params["heads"] * c.params["dim"] == channels and c.params["mode"] in CLIP_MODES)


def residual_operand(add, value):
    """the other operand of a two-input add node that reads `value`"""
    return add.ins[1] if add.ins[0] == value else add.ins[0]


def clip_pair(nodes, i, done, outs):
    """scale_l2clip node i (q) + the next pending one of the same head count (rel), with the position-temperature nodes folded into the pair
    when both clips have the same one, and the rel-bias table node reading the rel result.
    -> None or dict(r=rel index, qt, rt=pos_scale indices or None, rel_out=value the table reads, table=rel_bias_table index or None)"""
    q = nodes[i]
    if q.block != "head_norm_clip" or q.params["mode"] != "scale_l2clip":
        return None
    r = next((j for j in range(i + 1, len(nodes)) if j not in done and nodes[j].block == "head_norm_clip" and nodes[j].params["mode"] == "scale_l2clip"
              and nodes[j].params["heads"] == q.params["heads"]), None)
    if r is None:
        return None
    rr = nodes[r]
    scaled = lambda v: next((j for j, m in enumerate(nodes) if m.block == "pos_scale" and m.ins[0] == v), None)
    qt, rt = scaled(q.outs[0]), scaled(rr.outs[0])
    if (qt is None) != (rt is None) or (qt is not None and (nodes[qt].params != nodes[rt].params or nodes[qt].ins[1] != nodes[rt].ins[1])):
        return None
    if qt is not None and (q.outs[0] in outs or rr.outs[0] in outs):            # the un-scaled clips are read outside: do not fold tau into them
        return None
    rel_out = rr.outs[0] if qt is None else nodes[rt].outs[0]
    table = next((j for j, m in enumerate(nodes) if j not in done and m.block == "rel_bias_table" and m.ins == (rel_out,)), None)
    return dict(r=r, qt=qt, rt=rt, rel_out=rel_out, table=table)


def by_input(nodes):
    """{input value: the nodes reading it}, in node order"""
    by = {}
    for n in nodes:
        by.setdefault(n.ins[0], []).append(n)
    return by


def joint_linears(nodes, hoisted, read, max_segments: int):
    """the linears of a span that join one segmented launch. read(n) -> segment or None (the kernel cannot read it).
    The span's own run is all-or-nothing (as before hoisting); a hoisted linear joins on its own verdict. -> (segments by node, per-block nodes)"""
    segs = {i: s for i, s in ((i, read(n)) for i, n in enumerate(nodes)) if s is not None}
    core = [i for i, n in enumerate(nodes) if n.id not in hoisted]
    if len(core) > max_segments or any(i not in segs for i in core):
        segs = {i: s for i, s in segs.items() if nodes[i].id in hoisted}
    return [segs[i] for i in sorted(segs)], [n for i, n in enumerate(nodes) if i not in segs]


def shared_swiglu_limit(ex, sh, parse):
    """routed experts + plain shared expert that one launch can carry: both SwiGLU with the same clamp, no beta, gate / up / down only.
    parse(act, limit) -> (is_swiglu, limit) of the vendor kernels; -> the clamp, or None"""
    if set(ex.weights) != {"gate", "up", "down"} or any(ex.params.get(k) for k in ("beta", "linear_beta")):
        return None
    (se, le), (ss, ls) = (parse(n.params.get("act", ""), float(n.params.get("limit", 0.0) or 0.0)) for n in (ex, sh))
    return le if se and ss and le == ls else None


def shared_fold_act(ex, sh, parse):
    """routed experts + plain shared expert that exl3_dec_moe_shared can carry (SwiGLU with matching clamp, or SiTU with matching beta / linear_beta).
    -> (act_limit, act_beta, act_lb), or None"""
    if set(ex.weights) != {"gate", "up", "down"}:
        return None
    eb, elb = float(ex.params.get("beta", 0.0) or 0.0), float(ex.params.get("linear_beta", 0.0) or 0.0)
    sb, slb = float(sh.params.get("beta", 0.0) or 0.0), float(sh.params.get("linear_beta", 0.0) or 0.0)
    if eb or elb or sb or slb:
        el, sl = float(ex.params.get("limit", 0.0) or 0.0), float(sh.params.get("limit", 0.0) or 0.0)
        if (ex.params.get("act") == "situ" and sh.params.get("act") == "situ"
                and eb > 0.0 and eb == sb and elb == slb and el == 0.0 and sl == 0.0):
            return 0.0, eb, elb
        return None
    lim = shared_swiglu_limit(ex, sh, parse)
    return None if lim is None else (lim, 0.0, 0.0)


# ---- the ONE table of fused spans: block sequences valid for any model with these blocks; each device registers its own fns
PATTERNS = [
    ("attn_in_proj", ("linear+^",)),                                                   # q k v r (+ dk dv) + the later sink / gate linears of the same inputs: one launch
    ("kv_conv_clip", ("short_conv", "short_conv", "head_norm_clip+", "pos_scale*", "rel_bias_table")),   # served glue conv + clip + tau + bias table
    ("attn_gate", ("attn_gqa_bias_sink", "sigmoid_gate")),                              # gated attention (gate linear hoisted into attn_in_proj): gate in the combine launch
    ("moe_ffn", ("depth_mix", "loop_control*", "rmsnorm", "moe_route", "moe_experts", "short_conv", "add")),   # ffn depth mix (+ loop gate) + norm + router + experts + post conv + residual
    ("mix_ctl_norm", ("depth_mix", "loop_control*", "rmsnorm+")),                      # attention input: depth mix (+ looped-core message gate) + norms
    ("hc_res_mix", ("hc_residual", "hc_gated_mix")),                                    # gated hyper-connection: residual write folded into the next site's norm
    ("moe_tail", ("moe_route", "moe_experts", "short_conv", "add")),                    # the ffn after a mix_ctl_norm span (looped-core passes)
    ("post_conv_add", ("short_conv", "add")),                                           # post conv + residual in one launch
    ("norm_add_rmsnorm", ("rmsnorm", "add", "rmsnorm")),                               # a block's output norm + residual + the next norm in one launch (16-bit prompt rows)
    ("qk_norm_rope", ("rmsnorm", "rmsnorm", "rope_heads", "rope_heads")),               # per-head q / k norms + their rope in one launch
]


MOE_SHARED = ("moe_shared", ("moe_experts", "dense_mlp", "add"))
MOE_SHARED_GATED = ("moe_shared_gated", ("moe_experts", "dense_mlp", "linear", "sigmoid_gate", "add"))
MIX_PAIR = ("mix_pair", ("depth_mix", "depth_mix"))    
