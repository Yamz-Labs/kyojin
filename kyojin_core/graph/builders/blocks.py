"""The one node accumulator and the sublayers every family builder is made of. A family states its config reading and its weight names;
the shape of a sublayer (node ids, value names, order) is written here once."""
from __future__ import annotations

from ..spec import Graph, Node


def presence(tensors, unknown: bool = True):
    """name -> is the tensor in the pack; `unknown` = the answer when the pack's tensor names are not known"""
    return (lambda n: unknown) if tensors is None else (lambda n: n in tensors)


def first(*values):
    """the first value that is not None"""
    return next((v for v in values if v is not None), None)


def inputs_of(c, *names):
    """graph inputs; an mrope text config (rope mrope_section) adds "rope_pos", which its rope_heads nodes read (graph/mrope.py)"""
    from ..mrope import ROPE_INPUT, section
    return names + ((ROPE_INPUT,) if section(c) else ())


class GB:
    def __init__(self):
        self.nodes, self.states = [], {}

    def add(self, id_, block, ins, outs, params=None, weights=None, state="", **tags):
        """append a node; returns its output name (a list when it has several)"""
        self.nodes.append(Node(id_, block, tuple(ins), tuple(outs), params or {}, weights or {}, state, tags))
        return outs if len(outs) > 1 else outs[0]

    def graph(self, model_type, config, inputs, outputs=("logits",)) -> Graph:
        return Graph(model_type, config, inputs, outputs, self.nodes, self.states)

    def norm(self, id_, x, out, eps, weight=None, **params):
        return self.add(id_, "rmsnorm", [x], [out], {"eps": eps, **params}, {"weight": weight} if weight else {})

    def linear(self, id_, x, out, weight, bias=None, **tags):
        return self.add(id_, "linear", [x], [out], {}, {"weight": weight, **({"bias": bias} if bias else {})}, **tags)

    def add2(self, id_, x, y, out, weights=None):
        return self.add(id_, "add", [x, y], [out], {}, weights)

    def embed(self, table, out="h", norm_eps=0.0, **params):
        return self.add("embed", "embed", ["tokens"], [out], {"norm_eps": norm_eps, **params}, {"table": table})

    def head(self, x, weight, vocab, softcap=0.0, out="logits", **params):
        return self.add("head", "lm_head", [x], [out], {"vocab": vocab, "softcap": softcap, **params}, {"weight": weight})


# ------------------------------------------------------------------ attention
def rope_qk(b, t, q, k, params):
    q = b.add(f"{t}.qr", "rope_heads", [q, "pos"], [f"{t}.qr"], dict(params))
    return q, b.add(f"{t}.kr", "rope_heads", [k, "pos"], [f"{t}.kr"], dict(params))


def rms_qk(b, t, L, q, k, eps, **params):
    """weighted RMSNorm on the q and k heads (canonical attn.q_norm / attn.k_norm)"""
    q = b.norm(f"{t}.qn", q, f"{t}.qn", eps, f"{L}.attn.q_norm.weight", **params)
    return q, b.norm(f"{t}.kn", k, f"{t}.kn", eps, f"{L}.attn.k_norm.weight", **params)


def gqa(b, t, x, L, state, nh, nkv, hd, *, window=0, w=None, o=None, split=False, qk=None, vn=None, rope=None, extra=None, gate_w=None,
        k_as_v=False, q_out="q", a_out="a", o_names=("o", "op")):
    """q / k / v linears [-> gate split] [-> q, k norms] [-> v norm] [-> rope] -> attn_gqa [-> sigmoid gate] -> o.
    w(role) / o = linear weights (default canonical `{L}.attn.{role}.weight`); split: q carries the output gate per head; gate_w: a separate gate
    projection of x; qk(q, k) / vn(v) / extra(): family hooks (norms, additional attention inputs)"""
    w = w or (lambda r: {"weight": f"{L}.attn.{r}.weight"})
    lin = lambda r, out: b.add(f"{t}.{r}", "linear", [x], [out], {}, w(r))
    gate = None
    q = lin("q", f"{t}.{q_out}")
    if split:
        q, gate = b.add(f"{t}.split", "split_gate", [q], [f"{t}.q0", f"{t}.gate"], {"n_head": nh, "head_dim": hd})
    k = lin("k", f"{t}.k")
    v = k if k_as_v else lin("v", f"{t}.v")
    if qk:
        q, k = qk(q, k)
    if vn:
        v = vn(v)
    if rope:
        q, k = rope_qk(b, t, q, k, rope)
    ins = [q, k, v, "pos"] + (extra() if extra else [])
    a = b.add(f"{t}.attn", "attn_gqa", ins, [f"{t}.{a_out}"], {"n_head": nh, "n_kv": nkv, "head_dim": hd, "window": window}, state=state)
    if gate_w:
        gate = b.linear(f"{t}.g", x, f"{t}.g", gate_w)
    if gate:
        a = b.add(f"{t}.sg", "sigmoid_gate", [a, gate], [f"{t}.ag"])
    return b.add(f"{t}.{o_names[0]}", "linear", [a], [f"{t}.{o_names[1]}"], {}, o or {"weight": f"{L}.attn.o.weight"})


# ------------------------------------------------------------------ ffn
def names(fmt: str, roles=("gate", "up", "down")) -> dict:
    """{role: weight name} from a name pattern with one `{}` for the role"""
    return {r: fmt.format(r) for r in roles}


def dense(b, id_, x, out, weights, act="swiglu", limit=0.0, **tags):
    return b.add(id_, "dense_mlp", [x], [out], {"act": act, **({"limit": float(limit)} if limit else {})}, weights, **tags)


def mlp(b, t, L, x, act="swiglu", limit=0.0):
    """the canonical dense MLP of layer L"""
    return dense(b, f"{t}.mlp", x, f"{t}.mlp", names(L + ".mlp.{}.weight"), act, limit)


def route(b, t, x, params, weights, w_out="w", **tags):
    return b.add(f"{t}.route", "moe_route", [x], [f"{t}.sel", f"{t}.{w_out}"], params, weights, **tags)


def experts(b, t, x, sel, weights, n_expert, act="swiglu", out="re", **params):
    return b.add(f"{t}.experts", "moe_experts", [x, sel[0], sel[1]], [f"{t}.{out}"], {"act": act, "n_expert": n_expert, **params}, weights)


def moe_shared(b, t, L, x, e, has, limit=0.0):
    """+ the canonical shared expert when the pack has one"""
    if not has(f"{L}.moe.shared.gate.weight"):
        return e
    s = dense(b, f"{t}.shared", x, f"{t}.sh", names(L + ".moe.shared.{}.weight"), limit=limit)
    return b.add2(f"{t}.fsum", e, s, f"{t}.f")


def routed_moe(b, t, L, x, c, has, top_k, score, scale, norm, n_expert, clamp):
    """canonical routed MoE with a score-space router bias (+ shared expert)"""
    sel = route(b, t, x, {"top_k": top_k, "score": score, "norm": norm, "scale": scale},
                {"router": f"{L}.moe.router.weight", "bias": f"{L}.moe.router.bias"})
    e = experts(b, t, x, sel, names(L + ".moe.experts.{}.weight"), n_expert, f"swiglu_clamp@{clamp}" if clamp else "swiglu")
    return moe_shared(b, t, L, x, e, has, clamp)


# ------------------------------------------------------------------ mHC streams
def mhc_gates(b, t, L, x, which, hc, eps, hc_eps, iters):
    return b.add(f"{t}.g{which}", "hc_gates", [x], [f"{t}.pre_{which}", f"{t}.post_{which}", f"{t}.comb_{which}"],
                 {"hc": hc, "eps": eps, "hc_eps": hc_eps, "magnitude": 2.0, "iters": iters}, names(L + ".hc." + which + ".{}", ("fn", "base", "scale")))


def mhc_in(b, t, x, pre, norm_w, which, eps):
    """single-pass mHC: the site input collapses the streams with the pre computed by the PREVIOUS site (None = identity), then the input norm."""
    c = b.add(f"{t}.c{which}", "hc_collapse", [x] + ([pre] if pre else []), [f"{t}.in_{which}"], {"hc": 4})
    return b.norm(f"{t}.n{which}", c, f"{t}.nin_{which}", eps, norm_w)


# ------------------------------------------------------------------ the single-stream layer stack
def stack(b, h, n, mixer, ffn, eps, *, prefix="layers", x2="x2", res_weights=None, passes=1, between=None, **norm):
    """n x (rmsnorm -> mixer -> add -> rmsnorm -> ffn -> add). mixer(i, t, L, x) and ffn(i, t, L, x, r1) return the sublayer output;
    res_weights(L): weights of the second residual; **norm: extra rmsnorm params. passes > 1 runs the n stored layers again with shared weights:
    i counts the applied layers (each has its own state), L names the stored one; between(h, p) maps the hidden state after pass p < passes - 1"""
    for i in range(n * passes):
        if between and i and i % n == 0:
            h = between(h, i // n - 1)
        L, t = f"{prefix}.{i % n}", f"l{i}"
        x = b.norm(f"{t}.an", h, f"{t}.x", eps, f"{L}.attn_norm.weight", **norm)
        r1 = b.add2(f"{t}.res1", h, mixer(i, t, L, x), f"{t}.r1")
        y = b.norm(f"{t}.fn", r1, f"{t}.{x2}", eps, f"{L}.ffn_norm.weight", **norm)
        h = b.add2(f"{t}.res2", r1, ffn(i, t, L, y, r1), f"{t}.out", res_weights(L) if res_weights else None)
    return h
