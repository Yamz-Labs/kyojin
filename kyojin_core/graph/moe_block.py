# SPDX-License-Identifier: MIT
"""MoE bodies written ONCE over the OpTable (graph/ops.py), `o` = get_ops("mlx" | "torch"): routing (scores, stable top-k, renorm, scale, single / multi router)
and the latent-expert composition; the routed-expert kernel choice is one table lookup (weight format, row class). Backends keep their kernels."""
from dataclasses import dataclass

from kyojin_core.graph import block_math as BM

DECODE_ROWS = 8                                  # rows of a decode / verify step; above it a layer is in prefill


@dataclass
class MoeCall:
    """one moe_experts call, as handed to the kernels of a backend's table"""
    be: object
    x: object
    sel: object
    w: object
    act: object
    n_expert: object = None
    down: object = None
    gate_up: object = None
    gate: object = None
    up: object = None
    gate_up_scale: object = None
    down_scale: object = None
    beta: float = 0.0
    linear_beta: float = 0.0
    clamp: float = 0.0

    def kw(self) -> dict:
        """the keywords of the moe_experts op, to hand the call to another implementation of it"""
        return {k: getattr(self, k) for k in ("act", "n_expert", "down", "gate_up", "gate", "up", "gate_up_scale", "down_scale", "beta", "linear_beta")}


def expert_fmt(c) -> str:
    """the weight format a call is keyed by: a pack object's marker, else the fmt of down / gate_up / up, else 'dense'"""
    if getattr(c.down, "exl3_moe", False):
        return "exl3_object"
    for s in (c.down, c.gate_up, c.up):
        f = getattr(s, "fmt", None)
        if isinstance(f, str):
            return f
    return "dense"


def pick(table, key, rows: int, c):
    """THE kernel choice of the MoE ops: table = {key | '*': ((row class 'decode' | 'prefill' | 'any', kernel),...)}, filled by each backend.
    Entries of the call's key come first, then '*', in order; a kernel returns None to decline, the last '*' entry never does"""
    cls = "decode" if rows <= DECODE_ROWS else "prefill"
    for k in (key, "*"):
        for want, kernel in table.get(k, ()):
            if want in ("any", cls):
                y = kernel(c)
                if y is not None:
                    return y
    raise LookupError(f"moe: no kernel for {key!r}, {cls} rows")


def experts_entry(table, prepare=lambda c: c):
    """the `moe_experts` block of a backend over its kernel table, keyed by weight format; prepare(call) = the backend's view of the call"""
    def moe_experts(self, x, sel, w, *, act, n_expert, down, gate_up=None, gate=None, up=None, gate_up_scale=None, down_scale=None, beta=0.0,
                    linear_beta=0.0, clamp=0.0):
        if clamp and act in ("swiglu", "swiglu_clamp"):                 # one form for every kernel table: the limit rides in the act string
            act, clamp = f"swiglu_clamp@{float(clamp)}", 0.0
        c = prepare(MoeCall(self, x, sel, w, act, n_expert, down, gate_up, gate, up, gate_up_scale, down_scale, beta, linear_beta, clamp))
        return pick(table, expert_fmt(c), c.x.shape[0], c)
    return moe_experts


def route_pick(o, sc, *, top_k, norm, scale, bias=None, eps=1e-20, den="add", keys=None):
    """pick from scores sc [T, E]: select on keys (default sc) (+ bias), stable descending (ties -> lowest id); weights = the UNBIASED scores at the picked ids, renormalised
    when `norm`, times scale (float or per-expert array). `den`: 'add' (sum + eps) | 'clamp' (max(sum, eps)) | 'guard' (a zero sum divides by 1)"""
    keys = sc if keys is None else keys
    sel = o.top_idx(keys if bias is None else keys + o.cast(bias, "float32"), top_k)
    w = o.take_last(sc, sel)
    if norm:
        s = o.ssum(w)
        w = w / (s + eps if den == "add" else o.clamp_min(s, eps) if den == "clamp" else o.where(s != 0, s, 1.0))
    return sel, w * (o.cast_like(scale, w)[sel] if hasattr(scale, "dtype") else scale)


def is_multi(n_routers, score, scale):
    # the multi-router (ERNIE) form: several routers, or a sigmoid score with a per-expert scale array
    return n_routers != 1 or (score == "sigmoid" and hasattr(scale, "dtype"))


def route(o, logits, *, top_k, score, norm, scale, bias=None, eps=1e-20, n_routers=1, multi=False):
    """router scoring after the fp32 logits [T, R * E] -> (sel, w); score names in backends/route_score.py; 'sigmoid_stable' divides by max(sum, eps).
    Multi router: scores = sum_r sigmoid(logits_r), pick on scores + bias, a zero sum divides by 1"""
    if multi or n_routers != 1:                   # multi: the caller took the multi-router form (is_multi), also for one router
        if score != "sigmoid":
            raise ValueError("multi router: score must be sigmoid")
        E = logits.shape[-1] // n_routers
        sc = sum(o.sigmoid(logits[:, r * E:(r + 1) * E]) for r in range(n_routers))
        return route_pick(o, sc, top_k=top_k, norm=norm, scale=scale, bias=bias, den="guard")
    from kyojin_core.backends.route_score import scores
    return route_pick(o, scores(o, logits, score), top_k=top_k, norm=norm, scale=scale, bias=bias, eps=eps, den="clamp" if score == "sigmoid_stable" else "add",
                      keys=logits if score == "sigmoid_logit" else None)


def latent_moe(o, x, sel, w, experts, lin, *, latent_in, latent_out, latent_norm=None, latent_eps=1e-6, norm=None, slot_norm=None, **kw):
    """lin(latent_in) -> experts(lat, sel, w, **kw) -> [rms_norm(latent_norm)] -> lin(latent_out); `experts` is a backend's moe_experts (kw = its
    expert weights and act), so every expert format it serves works under the latent projections. The shared expert is a separate dense_mlp + add.
    norm(routed, weight, eps): a backend's fused form of the weighted RMSNorm (default block_math.rms_norm); slot_norm(pairs, w, weight, eps): the slot sum and that norm in one"""
    routed = experts(lin(x, latent_in), sel, w if slot_norm is None else None, **kw)
    if slot_norm is not None:
        routed = slot_norm(routed, w, latent_norm, latent_eps)
    elif latent_norm is not None:
        routed = BM.rms_norm(o, routed, latent_norm, latent_eps) if norm is None else norm(routed, latent_norm, latent_eps)
    return lin(routed, latent_out)


class LatentMoeBlocks:
    """the block moe_latent. A backend gives `_latent_ops(x, latent_in, latent_norm)` -> (lin(a, weight), fused norm or None)"""

    def _slot_norm(self, x, sel, latent_norm, experts):
        """latent_moe's slot_norm for this call, None: the slot sum and the norm apart"""
        return None

    def moe_latent(self, x, sel, w, *, latent_in, latent_out, latent_norm=None, latent_eps=1e-6, **experts):
        lin, norm = self._latent_ops(x, latent_in, latent_norm)
        return latent_moe(self.OPS, x, sel, w, self.moe_experts, lin, latent_in=latent_in, latent_out=latent_out, latent_norm=latent_norm,
                          latent_eps=latent_eps, norm=norm, slot_norm=None if latent_norm is None else self._slot_norm(x, sel, latent_norm, experts), **experts)


def split_act(act, limit=0.0):
    """the one parser of the act string: 'kind@L' -> (kind, L), else (act, limit); 'swiglu_clamp' is swiglu with a limit"""
    if isinstance(act, str) and "@" in act:
        act, limit = act.split("@", 1)
    act = {"swiglu_clamp": "swiglu", "relu2": "relu2_clamp", "squared_relu": "relu2_clamp"}.get(act, act)
    return act, float(limit or 0.0)


def relu2_limit(act):
    """C of the non-gated activation 'relu2_clamp@C' (its `gate_up` stack is the up projection only), else None"""
    kind, limit = split_act(act)
    return limit if kind == "relu2_clamp" else None


def split_gate_up(y, interleaved=False):
    """fused gate_up rows [..., 2 * FF], halves concatenated or interleaved -> (g, u)"""
    FF = y.shape[-1] // 2
    return (y[..., 0::2], y[..., 1::2]) if interleaved else (y[..., :FF], y[..., FF:])


def sat_half(o, v):
    """fp16 with the saturating clamp of the hidden streams"""
    return o.cast(o.clip(v, -65504.0, 65504.0), "float16")


def fp16_rows(o, x):
    """rows of any float type as saturated fp16: the clamp runs in fp32 (65504 is not a bf16 value)"""
    return sat_half(o, o.cast(x, "float32"))


def expert_glu(o, g, u, act, beta=0.0, linear_beta=0.0, limit=0.0, *, half_silu=False):
    """block_math.glu_act, except SwiGLU under the served per-expert contract: silu(g) capped at `limit`, u in +-limit (glu_act clamps g before
    the silu); half_silu: silu(g) rounded to fp16 before the cap and the product (the per-expert trellis path)"""
    if g is None:                                                  # non-gated: relu2_clamp@C
        return BM.glu_act(o, None, u, act)
    act, limit = split_act(act, limit)
    if act in ("silu", "swiglu") and (limit or half_silu):
        s = o.silu(g)
        if half_silu:
            s = o.cast(sat_half(o, s), "float32")
        if limit > 0.0:
            s, u = o.clip(s, float("-inf"), limit), o.clip(u, -limit, limit)
        return s * u
    return BM.glu_act(o, g, u, act, beta, linear_beta, limit)


def parse_swiglu(act, limit=0.0):
    """(is swiglu / silu, its clamp) of an activation name"""
    kind, lim = split_act(act, limit)
    return (True, lim) if kind in ("swiglu", "silu") else (False, 0.0)


def in_slices(o, step: int, fn, *rows):
    """fn(*rows) on at most `step` leading rows of every array, the outputs joined on the row axis (one launch per slice); up to `step` rows the arrays
    go through untouched (a plan their producer attached to them is reused)"""
    T = rows[0].shape[0]
    return fn(*rows) if T <= step else o.concat([fn(*(r[i:i + step] for r in rows)) for i in range(0, T, step)], 0)


def exl3_act(act, beta=0.0, linear_beta=0.0, limit=0.0, *, gated=True):
    """(kind, limit, beta, linear_beta) of an activation the EXL3 routed experts take: 'situ' (no clamp), 'geglu', 'swiglu' (+ its limit), not `gated`:
    'relu2_clamp@C' (kind keeps its C: block_math.glu_act reads it there); else None"""
    if not gated:
        cap = relu2_limit(act)
        kind = act if str(act).startswith("relu2_clamp@") else f"relu2_clamp@{cap!r}"
        return None if cap is None or beta or linear_beta else (kind, cap, 0.0, 0.0)
    if act == "situ":
        return ("situ", 0.0, float(beta), float(linear_beta)) if beta and not limit else None
    if beta or linear_beta:
        return None
    if act == "geglu":
        return None if limit else ("geglu", 0.0, 0.0, 0.0)
    on, cap = parse_swiglu(act, limit)
    return ("swiglu", cap, 0.0, 0.0) if on else None


def expert_ffn(o, x, *, act, down, up=None, gate=None, gate_up=None, beta=0.0, linear_beta=0.0, limit=0.0, interleaved=False):
    """one routed-expert FFN on rows x: every projection is a callable rows -> rows, already bound to its expert(s) and scales.
    gate_up (fused) or gate + up, or up alone (non-gated relu2_clamp@C) -> block_math.glu_act -> down"""
    if gate_up is not None:
        g, u = split_gate_up(gate_up(x), interleaved)
    else:
        g, u = None if gate is None else gate(x), up(x)
    return down(BM.glu_act(o, g, u, "swiglu" if act == "swiglu_clamp" else act, beta, linear_beta, limit))


def combine(o, y, w, dtype=None):
    """routed-slot sum: expert outputs y [..., k, H] x routing weights w [..., k] in fp32 -> [..., H], rounded to `dtype` (None: fp32)"""
    fn = getattr(o, "weighted_slots", None)                         # one launch of the backend, or None: not these shapes
    out = None if fn is None else fn(y, w, dtype)
    if out is None:
        out = (o.cast(y, "float32") * w[..., None]).sum(-2)
        out = out if dtype is None else o.cast(out, dtype)
    return out


def expert_major(flat, T: int, K: int):
    """gather plan of T rows x K routed slots, flat = expert id per (row, slot): (order = pairs sorted expert-major, per_tok [T][K] = where each
    row's pairs landed, wi [T][K] = the pair ids in the same per-row order (their routing weights), runs = [(expert, lo, hi)] over `order`)"""
    order = sorted(range(T * K), key=lambda i: (flat[i], i))
    pos = [0] * (T * K)
    for r, i in enumerate(order):
        pos[i] = r
    wi = [sorted(range(t * K, (t + 1) * K), key=lambda i: (flat[i], i)) for t in range(T)]
    runs, lo = [], 0
    for hi in range(1, len(order) + 1):
        if hi == len(order) or flat[order[hi]] != flat[order[lo]]:
            runs.append((flat[order[lo]], lo, hi))
            lo = hi
    return order, [[pos[i] for i in row] for row in wi], wi, runs


def stack_loop(o, c, out, ids, picks, add):
    """the reference path, expert by expert: add(out, tokens, ffn(e, x[tokens]) * w[pairs]), over expert stacks with .mm(e, x) (None = that projection is absent), optional per-expert output scales"""
    def proj(st, e, sc=None):
        if st is None:
            return None
        return (lambda a: st.mm(e, a)) if sc is None else (lambda a: st.mm(e, a) * sc[e])

    def ffn(e, xe):
        return expert_ffn(o, xe, act=c.act, beta=c.beta, linear_beta=c.linear_beta, limit=c.clamp, gate_up=proj(c.gate_up, e, c.gate_up_scale),
                          gate=proj(c.gate, e), up=proj(c.up, e), down=proj(c.down, e, c.down_scale))
    for e in ids:
        tok, slot = picks(e)
        out = add(out, tok, ffn(e, c.x[tok]) * c.w[tok, slot][:, None])
    return out


# ---- kernel-fed expert paths over dense / stack-protocol experts ----
def indexed_experts(o, c, gemv, dense3, sort_pairs: int = 0):
    """rows on dense [E, N, K] expert stacks: one indexed product per projection over the (row, slot) pairs, each expert read in place, fp32
    accumulate; fixed launches, no host sync (graph capturable), unlike the per-expert loop. gemv(x, t, idx, rows_per_input, scale=[, grouped=True]) is
    the backend kernel, dense3(stack) -> (t [E, N, K], row scale | None). From sort_pairs pairs on (0 = never) they run grouped by expert, so a prompt
    chunk reads each expert once."""
    K, idx, x = int(c.sel.shape[-1]), c.sel.reshape(-1), c.x.reshape(-1, c.x.shape[-1])
    div = K
    kw, inv = {}, None
    if 0 < sort_pairs <= idx.shape[0]:
        order = o.argsort(idx)
        inv, x, idx, div, kw = o.argsort(order), x[order // K], idx[order], 1, {"grouped": True}

    def _scale(y, sc):
        if sc is None:
            return y
        s_ = o.cast(o.to(sc, o.device_of(y))[idx], "float32")
        return y * (s_.reshape(-1, 1) if s_.ndim == 1 else s_.reshape(y.shape[0], -1))

    def _proj(st, div, out_scale=None):
        if st is None:
            return None
        t, sc = dense3(st)
        return lambda a: _scale(gemv(a, t, idx, div, scale=sc, **kw), out_scale)
    y = expert_ffn(o, x, act=c.act, beta=c.beta, linear_beta=c.linear_beta, limit=c.clamp, gate_up=_proj(c.gate_up, div, c.gate_up_scale),
                   gate=_proj(c.gate, div), up=_proj(c.up, div), down=_proj(c.down, 1, c.down_scale))
    return combine(o, (y if inv is None else y[inv]).reshape(*c.sel.shape, -1), c.w, c.x.dtype)


def fused_experts(o, c, situ, combine_rows):
    """the per-expert loop with its glue folded: ONE host sync (sel.tolist()), ONE index upload, rows gathered once, the expert GEMMs on slices of
    that gather, one activation pass over all (token, expert) pairs (situ), one weighted combine kernel (combine_rows)."""
    x, (T, K) = c.x, c.sel.shape
    order, per_tok, wi, runs = expert_major([e for r in c.sel.tolist() for e in r], T, K)
    tab = o.to(o.host_ints([per_tok, wi], "int32"), x.device, non_blocking=True)
    if T > 1:                                                              # one gather of every pair's input row (T == 1: all pairs read row 0)
        xs = o.gather(x, o.to(o.host_ints([i // K for i in order], "int64"), x.device, non_blocking=True), 0)
    gs, us = [], []
    for e, lo, hi in runs:
        n = hi - lo
        xe = xs[lo:hi] if T > 1 else (x if n == 1 else o.contiguous(o.broadcast(x, (n, x.shape[-1]))))
        if c.gate_up is not None:
            h = c.gate_up.mm(e, xe)
            g_, u_ = split_gate_up(h if c.gate_up_scale is None else h * c.gate_up_scale[e])
        else:
            g_, u_ = c.gate.mm(e, xe), c.up.mm(e, xe)
        gs.append(g_)
        us.append(u_)
    G, U = (gs[0], us[0]) if len(gs) == 1 else (o.concat(gs, 0), o.concat(us, 0))
    a = situ(G, U, c.beta, c.linear_beta)
    ys = []
    for e, lo, hi in runs:
        y = c.down.mm(e, a[lo:hi])
        ys.append(y if c.down_scale is None else y * c.down_scale[e])
    return combine_rows(ys[0] if len(ys) == 1 else o.concat(ys, 0), c.w, tab, T, K, x.dtype)
