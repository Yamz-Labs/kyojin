"""Op classes and per-pass cost (bytes read, FLOPs) of each graph node. Classes come from the catalog block of the node only (never a node id or a model
name); the block -> class table of tools/mac_ceiling_profile.py (`_DIRECT`) is the base, with linears / norms / rope split out as their own rows."""
from __future__ import annotations

import math

import mac_ceiling_profile as cp

OP_CLASSES = ("dense_linear", "moe_router", "moe_experts", "attention", "norm", "rope", "mhc", "lm_head", "glue", "launch_gaps", "host_syncs")
_LINEAR = frozenset(("linear", "group_linear", "dense_mlp"))
_NORM = frozenset(("rmsnorm", "layernorm", "head_norm_clip"))
_ROPE = frozenset(("rope_heads", "rope_head_norm", "pos_scale"))
_FROM_CP = {"attention": "attention", "mhc": "mhc", "router": "moe_router", "moe_experts": "moe_experts", "lm_head": "lm_head", "norms": "norm", "other": "glue"}
_EXPERTS = frozenset(("moe_experts", "moe_latent"))
_MLA = frozenset(("attn_mla", "attn_sparse_dsa"))
_POOL = frozenset(("attn_swa_pool", "attn_mla_dsa"))


def op_class(node) -> str:
    b = node.block
    if b in _LINEAR:
        return "dense_linear"
    if b in _NORM:
        return "norm"
    if b in _ROPE:
        return "rope"
    if b == "row_select":
        return "lm_head"
    if b == "short_conv":
        return "attention"
    c = cp._DIRECT.get(b)
    if c:
        return _FROM_CP[c]
    return "attention" if b.startswith("attn_") else "glue"


def classify(graph) -> dict:
    return {n.id: op_class(n) for n in graph.nodes}


def attn_kind(node) -> str:
    b, p = node.block, node.params
    if b in _MLA:
        return "mla"
    if b in _POOL:
        return "pool"
    if b.startswith("attn_gqa"):
        return "sliding" if int(p.get("window") or 0) and not p.get("glob") else "gqa"
    return b


def label(node, fmt: str | None, serves: str | None) -> str:
    """informational `node` field of an op row: the variant inside the class (format of a linear, attention kind)"""
    c = op_class(node)
    if c == "dense_linear":
        return f"{fmt or '?'}:{serves or '?'}"
    if c == "attention":
        return attn_kind(node)
    if c == "moe_experts":
        return f"{fmt or '?'}"
    return node.block


# ---------------------------------------------------------------------------------------------------------------------------- weight info
def runtime_info(obj):
    """(fmt, nbytes, shape) of a resolved weight object (torch tensor, mx array, expert stack with .shape/.nbytes, packed object), None if unknown"""
    if obj is None:
        return None
    shape = tuple(int(x) for x in getattr(obj, "shape", ()) or ())
    nb = getattr(obj, "nbytes", None)
    if callable(nb):
        nb = None
    if nb is None and hasattr(obj, "element_size") and hasattr(obj, "numel"):
        nb = int(obj.element_size() * obj.numel())
    dt = str(getattr(obj, "dtype", "") or "").replace("torch.", "").replace("mlx.core.", "")
    fmt = {"float32": "f32", "float16": "f16", "bfloat16": "bf16"}.get(dt, dt or str(getattr(obj, "mode", "") or getattr(obj, "fmt", "") or type(obj).__name__.lower()))
    if nb is None:
        return None
    return fmt, int(nb), shape


def _numel(shape):
    return math.prod(shape) if shape else 0


class _One:
    def __init__(self, n):
        self.nodes = [n]


def top_k_of(graph) -> dict:
    """moe node id -> top-k of the router feeding it (its `sel` input), graph-wide max as a fallback"""
    prod = {o: n for n in graph.nodes for o in n.outs}
    k_all = max([int(n.params.get("top_k", 0)) for n in graph.nodes if n.block == "moe_route"] or [0])
    out = {}
    for n in graph.nodes:
        if n.block in _EXPERTS:
            r = next((prod[v] for v in n.ins[1:] if v in prod and prod[v].block == "moe_route"), None)
            out[n.id] = int(r.params.get("top_k", 0)) if r is not None else k_all
    return out


def gathered_rows(p) -> int:
    """table rows one token reads in a hashed n-gram lookup: one per (order >= 2, head) pair, else one per hash modulus, else one"""
    ng, h = int(p.get("ngram") or 0), int(p.get("heads") or 0)
    if ng > 1 and h:
        return (ng - 1) * h
    return len(p.get("primes") or ()) or 1


def node_cost(node, T: int, ctx: int, winfo: dict, topk: int = 0, head_rows: int | None = None, kv_elt: int = 2) -> tuple:
    """(bytes read, FLOPs) of one pass of T rows appended at position ctx. winfo: role -> (fmt, nbytes, shape) or None.
    Experts: the expected number of distinct experts hit by T rows (uniform routing, 1-(1-k/E)^T) are read; FLOPs = 2 T k params/E.
    Attention: KV bytes from tools/mac_ceiling_profile.kv_bytes at ctx+T; score + value FLOPs over the causal mean of the visible rows.
    Elementwise blocks (norm, rope, glue): their weights only (activations are not counted). A `table` weight outside embed (hashed n-gram
    lookups): T x gathered_rows rows of it, never the whole table."""
    b, p = node.block, node.params
    infos = {r: i for r, i in winfo.items() if i is not None}
    wbytes = sum(i[1] for i in infos.values())
    mat = sum(_numel(i[2]) for i in infos.values() if len(i[2]) >= 2)
    if b == "embed":
        t = infos.get("table")
        rows = t[2][0] if t and t[2] else 1
        return (t[1] / max(1, rows) * T if t else 0) + sum(i[1] for r, i in infos.items() if r != "table"), 0
    t = infos.get("table")
    if t is not None and t[2]:                                          # hashed-row lookups (engram family): only the gathered rows are read
        infos = {r: i for r, i in infos.items() if r != "table"}
        wbytes = sum(i[1] for i in infos.values()) + t[1] / max(1, t[2][0]) * T * gathered_rows(p)
        mat = sum(_numel(i[2]) for i in infos.values() if len(i[2]) >= 2)
    if b in _EXPERTS:
        E = int(p.get("n_expert") or 0)
        k = topk or E
        frac = 1.0 - (1.0 - min(1.0, k / E)) ** T if E else 1.0
        by = fl = 0.0
        for r, (fmt, nb, sh) in infos.items():
            if E and sh and sh[0] == E:                                 # stacked expert tensor
                by += nb * frac
                fl += 2.0 * T * k * _numel(sh) / E
            else:
                by += nb
                fl += 2.0 * T * _numel(sh) if len(sh) >= 2 else 0
        return by, fl
    if op_class(node) == "attention":
        try:
            kvb = cp.kv_bytes(_One(node), ctx + T, kv_elt)
        except (KeyError, TypeError, ValueError):
            kvb = 0.0
        win = int(p.get("window") or 0)
        vis = ctx + (T + 1) / 2.0
        vis = min(vis, win) if win and not p.get("glob") else vis
        nh = int(p.get("n_head") or 0)
        if b in _MLA:
            R, P = int(p.get("kv_lora") or 0), int(p.get("rope_dim") or 0)
            if b == "attn_sparse_dsa":
                vis = min(vis, int(p.get("topk") or vis))
            fl = T * vis * nh * (2 * (R + P) + 2 * R) + 2.0 * T * mat                    # absorbed scores + latent values, k_b / v_b up-projections
        elif b in _POOL:
            r = abs(int(p.get("ratio") or 0))
            rows = min(ctx + T, win) + ((ctx + T) / r if r > 1 else 0) if win else vis
            fl = 4.0 * T * rows * nh * int(p.get("head_dim") or 0) + 2.0 * T * mat
        elif "head_dim" in p and nh:
            fl = 4.0 * T * vis * nh * int(p["head_dim"]) + 2.0 * T * mat
        else:
            fl = 2.0 * T * mat                                                          # recurrent / conv mixers: weights only (state is constant size)
        return wbytes + kvb, fl
    if b == "lm_head":
        hr = T if head_rows is None else head_rows
        return wbytes, 2.0 * hr * mat
    return wbytes, 2.0 * T * mat
