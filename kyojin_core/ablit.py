"""Runtime refusal-direction ablation for the core graph engine (kyojin_core). Generic: any graph whose blocks write the residual through
`hc_residual` (ins = [x, post, sublayer_out, comb]) gets one patch site per sublayer output; no model name, no weight edit, no re-quantisation.

    y <- y - w * R^T (R y)       on the sublayer output right before the residual write (same maths as the MLX engine hook and the box tool)

Sites are listed in graph order: site 2L = attention output of layer L, site 2L+1 = FFN / MoE output of layer L.
Spec = JSON {hidden, n_layers, attn_w[L], mlp_w[L], r_file} + <spec>.safetensors with "r" [hidden], "R" [K, hidden] or "R" [L, K, hidden]
(same layout as the MLX engine, so one spec file serves both). Switched off (no patches installed) = bit-identical.
Also: `Capture`, a patch that records the residual stream (mean over the mHC streams, last row) after each layer, to compute directions."""
from __future__ import annotations
import json, os
import importlib

from kyojin_core import arrays


class _LazyTorch:
    """torch on first use: the graph-topology helpers (sites, manifest, check_spec, resolve) serve the MLX engine too, which runs without torch"""
    def __getattr__(self, name):
        return getattr(importlib.import_module("torch"), name)


torch = _LazyTorch()


_HC_RESIDUAL = ("hc_residual", "hc_residual_pre_norm", "hc_residual_pre_norm_ext")   # the plain mHC write and the graph/fuse_mhc fused forms (MLX)
_STREAM_WRITE = ("stream_write", "stream_write_read")                                # wide-residual stream write (ins = [S, sublayer_out]), alone or with its reads


def sites(graph):
    """-> list of (layer, kind, node_id): the producer node of each residual-write sublayer output, in graph order (site 2L = attention, 2L+1 = FFN / MoE).
    Residual writes are found by topology, not by model name: `hc_residual` (ins = [x, post, sublayer_out, comb]), `stream_write` (ins = [S, sublayer_out]),
    and plain `add` nodes whose one input is the residual stream (the embedding output or the previous residual write). The routed + shared add inside an MoE block is not on the stream, so it is skipped."""
    prod = {o: n.id for n in graph.nodes for o in n.outs}
    stream = set()
    for n in graph.nodes:                                    # seed: embedding outputs
        if "embed" in n.block and "hc" not in n.block:
            stream.update(n.outs)
    res = []
    for n in graph.nodes:
        if n.block in _HC_RESIDUAL:                          # ins = [x, post, sublayer_out, comb (, pre_in)], outs[0] = the new stream
            res.append(n.ins[2]); stream.update(n.outs[:1])
        elif n.block in _STREAM_WRITE:                       # ins = [S, sublayer_out], outs[0] = the new wide stream; [S, a, b]: a + b is written, both are edited
            res.append(n.ins[1:]); stream.update(n.outs[:1])
        elif n.block == "add" and len(n.ins) == 2:
            a, b = n.ins
            if a in stream or (not stream and b not in stream):
                res.append(b)
            elif b in stream:
                res.append(a)
            else:
                continue
            stream.update(n.outs)
    return [(i // 2, "attn" if i % 2 == 0 else "mlp", prod[v]) for i, vs in enumerate(res) for v in ((vs,) if isinstance(vs, str) else vs) if v in prod]


def band_weights(n_layers, lo=0.30, hi=0.75, weight=3.5, attn=True, mlp=True, ramp=0.0):
    """Per-layer weights for a band of layers [lo*n, hi*n) (fractions) at `weight`; `ramp` (fraction of the band) linearly fades the weight in and out at both ends."""
    a, b = int(round(lo * n_layers)), int(round(hi * n_layers))
    w = []
    for L in range(n_layers):
        if not (a <= L < b):
            w.append(0.0); continue
        e = min(L - a + 1, b - L) / max(1.0, ramp * (b - a)) if ramp > 0 else 1.0
        w.append(float(weight) * min(1.0, e))
    return (w if attn else [0.0] * n_layers), (w if mlp else [0.0] * n_layers)


def layer_out_nodes(graph):
    """node ids of the residual stream after each layer: output of every second hc_residual / stream_write, or (plain-add graphs) of every second residual add."""
    res = [n.id for n in graph.nodes if n.block in _HC_RESIDUAL or n.block in _STREAM_WRITE]
    if res:
        return res[1::2]
    stream, adds = set(), []
    for n in graph.nodes:
        if "embed" in n.block and "hc" not in n.block:
            stream.update(n.outs)
        elif n.block == "add" and len(n.ins) == 2 and (n.ins[0] in stream or n.ins[1] in stream):
            stream.update(n.outs); adds.append(n.id)
    return adds[1::2]


def _proj(R, w):
    cache = {}
    def f(y):
        return arrays.of(y).project_out(y, R, w, cache)       # torch (Triton fused on the accelerator), MLX (Metal), numpy
    return f


def make_patches(graph, R, attn_w, mlp_w, device, dtype=None):
    """R [K,d] or [L,K,d]; attn_w / mlp_w: per-layer weight lists (0 = untouched). Returns {node_id: fn}."""
    R = R.to(device=device, dtype=dtype or torch.float32)
    return site_patches(graph, R, attn_w, mlp_w, _proj)


def site_patches(graph, R, attn_w, mlp_w, make) -> dict:
    """{node id: make(directions of that layer, weight)} over the hook sites with a non-zero weight: the one site loop of every backend"""
    p = {}
    for L, kind, nid in sites(graph):
        w = float((attn_w if kind == "attn" else mlp_w)[L])
        if w != 0.0:
            p[nid] = make(R[L] if R.ndim == 3 else R, w)
    return p


def _tensor_path(path, sp):
    base = os.path.dirname(path)
    for c in (sp.get("r_file"), path + ".safetensors", os.path.splitext(path)[0] + ".safetensors"):   # core: ablit.json.safetensors; 1.x tool: edit_spec.safetensors
        if c:
            c = c if os.path.isabs(c) else os.path.join(base, c)
            if os.path.isfile(c):
                return c
    raise FileNotFoundError("ablation tensors not found next to " + path)


def convert(src, dst):
    """Convert a spec between the 1.x tool layout (edit_spec.json + edit_spec.safetensors {r}) and the core layout (ablit.json + ablit.json.safetensors {R}).
    Direction is detected from the tensor keys. Per-layer R [L,K,d] cannot go back to the single-direction 1.x layout (raises)."""
    from safetensors.torch import load_file, save_file
    sp = json.load(open(src)); t = load_file(_tensor_path(src, sp))
    if "r" in t:                                             # 1.x -> core
        r = t["r"].float().reshape(1, -1); r = r / r.norm()
        save_file({"R": r.contiguous()}, dst + ".safetensors")
        json.dump({"hidden": int(r.shape[1]), "n_layers": len(sp["attn_w"]), "attn_w": sp["attn_w"], "mlp_w": sp["mlp_w"],
                   "from": "tools/ablit edit_spec", **{k: sp[k] for k in ("model", "candidate", "direction_mode") if k in sp}}, open(dst, "w"), indent=1)
        return "1x->core"
    R = t["R"]
    if R.dim() != 2 or R.shape[0] != 1:
        raise ValueError("only a single direction R [1,d] converts to the 1.x layout, got " + str(tuple(R.shape)))
    save_file({"r": R[0].float().contiguous()}, os.path.splitext(dst)[0] + ".safetensors")
    json.dump({**{k: v for k, v in sp.items() if k not in ("r_file",)}, "norm_preserve": False}, open(dst, "w"), indent=1)
    return "core->1x"


FORMAT = "kyojin-ablit/2"     # v1 = {hidden, n_layers, attn_w, mlp_w}; v2 adds the hook points + their writer weight names, the recipe and a quality card


def manifest(graph, attn_w, mlp_w):
    """Hook points of a spec on this graph, found by topology (no model name): one entry per patched site with the layer, the kind
    (attn / mlp), the weight, the graph node and the names of the matrices that write the residual there (the fold targets)."""
    nodes = {n.id: n for n in graph.nodes}
    prod = {o: n for n in graph.nodes for o in n.outs}
    out = []
    for L, kind, nid in sites(graph):
        w = float((attn_w if kind == "attn" else mlp_w)[L])
        if w == 0.0:
            continue
        n = nodes[nid]
        out.append({"layer": L, "kind": kind, "w": w, "node": nid, "block": n.block,
                    "writers": sorted(_writer_names(n, prod))})
    return out


def check_spec(sp, graph, hidden=None):
    """Refuse a spec made for another model instead of applying it wrongly: layer count, hidden size and (v2 files) the writer names of
    every hook point must match this graph. Raises ValueError."""
    st = sites(graph)
    nl = 1 + max(L for L, _, _ in st) if st else 0
    if len(sp["attn_w"]) != nl or len(sp["mlp_w"]) != nl:
        raise ValueError("ablation spec has %d/%d layer weights, graph has %d layers" % (len(sp["attn_w"]), len(sp["mlp_w"]), nl))
    if hidden is not None and sp.get("hidden") is not None and int(sp["hidden"]) != int(hidden):
        raise ValueError("ablation spec hidden %s != direction size %s" % (sp["hidden"], hidden))
    if sp.get("sites"):
        cur = {(s["layer"], s["kind"]): s for s in manifest(graph, sp["attn_w"], sp["mlp_w"])}
        for s in sp["sites"]:
            c = cur.get((s["layer"], s["kind"]))
            if c is None or (s.get("writers") and c["writers"] and s["writers"] != c["writers"]):
                raise ValueError("ablation hook point L%d %s does not match this graph (%s)" % (s["layer"], s["kind"], c and c["writers"]))


def read_spec_np(path):
    """(spec dict, R float32 numpy [K, d] or [L, K, d], unit rows): the spec without torch nor mlx (the MLX engine, the server's switch check)"""
    import numpy as np
    from safetensors.numpy import load_file
    sp = json.load(open(path))
    t = load_file(_tensor_path(path, sp))
    R = (t["R"] if "R" in t else t["r"].reshape(1, -1)).astype(np.float32)
    return sp, R / np.linalg.norm(R, axis=-1, keepdims=True)


def signature(path):
    """short content hash of a spec (JSON + its tensor file): the cache namespaces (prefix cache, disk KV tier) of an ablated server carry it, so
    states computed with another spec, or without one, are never reused"""
    import hashlib
    h = hashlib.blake2b(digest_size=8)
    with open(path, "rb") as f:
        h.update(f.read())
    with open(_tensor_path(path, json.load(open(path))), "rb") as f:
        h.update(f.read())
    return h.hexdigest()


def _read(path):
    sp = json.load(open(path))
    from safetensors.torch import load_file
    t = load_file(_tensor_path(path, sp))
    R = t["R"] if "R" in t else t["r"].reshape(1, -1)
    return sp, (R / R.norm(dim=-1, keepdim=True)).float()


def load_spec(path, graph, device):
    sp, R = _read(path)
    check_spec(sp, graph, R.shape[-1])
    return make_patches(graph, R, sp["attn_w"], sp["mlp_w"], device)


def load_patches(path, graph):
    """{node id: fn} without torch (MLX; graph = the executor's own graph, fused mHC forms included) and a report; ValueError when the spec
    does not fit the graph (check_spec: layer count, hidden size, hook points)"""
    sp, R = read_spec_np(path)
    check_spec(sp, graph, R.shape[-1])
    patches = site_patches(graph, R, sp["attn_w"], sp["mlp_w"], _proj)
    return patches, {"spec": path, "hook_sites": len(patches), "signature": signature(path)}


def write_spec(path, r, attn_w, mlp_w, card=None, graph=None, recipe=None, quality=None, model=None):
    """r: [d], [K,d] or per-layer [L,K,d] (rows kept as given, each normalised). With `graph`, writes the v2 file: hook points + writer names
    (check_spec verifies them at load), plus the recipe string, the quality card (judged refusal / false refusal / KL) and a model note."""
    from safetensors.torch import save_file
    r = r.float(); r = r.reshape(1, -1) if r.dim() == 1 else r; r = r / r.norm(dim=-1, keepdim=True)
    save_file({"R": r.contiguous()}, path + ".safetensors")
    sp = {"hidden": int(r.shape[-1]), "n_layers": len(attn_w), "attn_w": list(map(float, attn_w)), "mlp_w": list(map(float, mlp_w)), **({"card_note": card} if card else {})}
    if graph is not None:
        sp.update(format=FORMAT, sites=manifest(graph, attn_w, mlp_w), directions=list(r.shape))
    sp.update({k: v for k, v in (("recipe", recipe), ("quality", quality), ("model", model)) if v is not None})
    json.dump(sp, open(path, "w"), indent=1)


class Capture:
    """patches {node_id: fn}; fn records out[-1].mean over streams (out shape [T, hc, d]) and returns out unchanged."""
    def __init__(self, nodes):
        self.rec = {}
        self.patches = {nid: self._mk(i) for i, nid in enumerate(nodes)}

    def _mk(self, i):
        def f(y):
            v = y[-1]
            self.rec[i] = (v.float().mean(0) if v.dim() == 2 else v.float()).cpu()
            return y
        return f

    def take(self):
        n = len(self.rec); out = torch.stack([self.rec[i] for i in range(n)]); self.rec = {}
        return out                                          # [n_layers, d]


def resolve(model_dir, setting=None):
    """Spec path to use, or None. setting: None -> "auto". "off"/"0"/"" -> None; "auto" -> <model_dir>/decensor/ablit.json if present
    (the shipped pack carries it, so the shipped model runs ablated by default); anything else = explicit spec path (must exist)."""
    if setting is None:
        setting = "auto"
    s = str(setting).strip()
    if s.lower() in ("off", "0", "false", "no", "none", ""):
        return None
    if s.lower() == "auto":
        p = os.path.join(model_dir or "", "decensor", "ablit.json")
        return p if os.path.isfile(p) else None
    if not os.path.isfile(s):
        raise FileNotFoundError("ablation spec not found: " + s)
    return s


def fold(W, R, w, bias=None):
    """Zero-cost form of the hook: fold the projection into a matrix that WRITES to the residual stream (o_proj, down_proj, every expert down, shared down).
    W [d, in] (rows = residual dim) full precision. y = W x  ->  y - w R^T(R y) = (W - w R^T (R W)) x. Exact for linear writers with no norm between the
    writer and the residual add (attention o_proj, MLP / expert down). Bias b -> b - w R^T (R b). R [K,d] unit rows. Quantised packs (EXL3 ...) cannot be
    folded after the fact: fold the full-precision weights BEFORE quantisation (conversion option), else use the runtime hook (fused, measured +0.12 %)."""
    Rf = R.to(device=W.device, dtype=torch.float32); Wf = W.float()
    Wn = (Wf - w * (Rf.T @ (Rf @ Wf))).to(W.dtype)
    if bias is None:
        return Wn
    b = bias.float(); return Wn, (b - w * ((b @ Rf.T) @ Rf)).to(bias.dtype)


_WRITER_ROLES = ("o", "down", "latent_out")                  # roles of the matrices that write the residual stream (attention / linear-attention out, dense / expert / shared down, latent MoE up-to-residual)


def _is_writer(role):
    return role in _WRITER_ROLES or role.endswith("_down") or role.endswith("down")


def _writer_names(node, prod=None):
    """names of the matrices whose output IS the sublayer output at a site: writer roles of a fused block (o / down / latent_out ...),
    the weight (+ bias) of a plain `linear` node, or the union of both inputs of a sublayer-internal `add` (e.g. routed + shared MoE sum)."""
    ws = getattr(node, "weights", None) or {}
    if node.block == "linear":
        return [nm for role, nm in ws.items() if role in ("weight", "bias")]
    if node.block == "add" and prod is not None:
        out = []
        for inp in node.ins:
            src = prod.get(inp)
            if src is not None and src is not node:
                out.extend(_writer_names(src, prod))
        return out
    if "latent_out" in ws:                                   # latent MoE: experts.down writes latent space; only latent_out writes the residual stream
        return [ws["latent_out"]]
    return [nm for role, nm in ws.items() if _is_writer(role)]


def _fold_tensor(t, R, w, hidden):
    """Fold into a dense float torch tensor ([out,in], [E,out,in] or the transposed layouts); None if the tensor is not foldable (quantised, not a tensor, ambiguous)."""
    if not isinstance(t, torch.Tensor) or not t.is_floating_point() or t.dtype == getattr(torch, "float8_e4m3fn", None) or t.dim() not in (1, 2, 3):
        return None
    Rf = R.to(device=t.device, dtype=torch.float32)
    if t.dim() == 1:                                         # bias of the writer: b - w R^T (R b)
        return (t.float() - w * ((t.float() @ Rf.T) @ Rf)).to(t.dtype) if t.shape[0] == hidden else None
    if t.shape[-2] == hidden:                                # rows = residual dim
        return (t.float() - w * (Rf.T @ (Rf @ t.float()))).to(t.dtype)
    if t.shape[-1] == hidden:                                # transposed storage [.., in, d]
        tf = t.float(); return (tf - w * ((tf @ Rf.T) @ Rf)).to(t.dtype)
    return None


def fold_weights(graph, wfn, R, attn_w, mlp_w, hidden, device="cpu"):
    """Zero-cost application at load, where the weights are dense float (bf16 / f16 / f32). wfn: name -> tensor (the loader's weight callable).
    Returns (wfn2, hook_patches, report): sites whose writer matrices ALL fold are folded (no per-token cost); every other site (quantised / fp8 / unknown layout) keeps the
    fused runtime hook. Folded tensors are new tensors (the original dense copy stays in the loader cache unless the loader drops it)."""
    R = R.float(); folded, rest, nf = {}, {}, 0
    R_all = R
    prod = {o: n for n in graph.nodes for o in n.outs}
    for L, kind, nid in sites(graph):
        w = float((attn_w if kind == "attn" else mlp_w)[L])
        if w == 0.0:
            continue
        r = R_all[L] if R_all.dim() == 3 else R_all
        node = next(n for n in graph.nodes if n.id == nid)
        names = _writer_names(node, prod)
        new = {}
        for nm in names:
            t = wfn(nm); f = _fold_tensor(t, r, w, hidden) if t is not None else None
            if f is None:
                new = None; break
            new[nm] = f
        if names and new is not None:
            folded.update(new); nf += 1
        else:
            rest[nid] = _proj(r.to(device), w)
    def wfn2(name):
        return folded[name] if name in folded else wfn(name)
    return wfn2, rest, {"folded_sites": nf, "hook_sites": len(rest)}


def load_spec_fold(path, graph, device, wfn):
    """Like load_spec but folds into dense weights where possible. -> (wfn2, patches, report)."""
    sp, R = _read(path)
    check_spec(sp, graph, R.shape[-1])
    return fold_weights(graph, wfn, R, sp["attn_w"], sp["mlp_w"], int(R.shape[-1]), device)
