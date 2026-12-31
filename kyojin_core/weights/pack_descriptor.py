"""One backend-neutral reading of a pack's metadata (path, format, model_type, config) plus shared tensor-role / key-parsing helpers.

No torch / mlx import here: the torch graph engine (server/graph_engine.load_pack) and the MLX engine (server/mlx_engine.load_meta) both read a
pack through PackDescriptor.from_path, then upload the weights with their own backend.
"""
from __future__ import annotations

import json
import math
import os
import re
from dataclasses import dataclass

from .formats import BIG_TABLE_ROWS, BYTE_PAIR_FORMATS, FP8_B128, NP_DTYPE

EXL3_FMTS = frozenset({"exl3"})                                   # trellis-coded formats routed to the EXL3 linear
ST_QUANT_FMTS = frozenset({"f8_e4m3", "f8_e5m2", "u8", "i8"})     # stored dtypes of a quantised safetensors linear payload (FP8, NVFP4 / MXFP4 packed nibbles)
QUANT_ROW_TABLES = frozenset({"token_embd.weight", "per_layer_token_embd.weight", "embed.weight", "engram.table.weight"})
RAW_DEV_BLOCK_BYTES = {"q5_0": 22, "q4_0": 18, "q8_0": 34}        # bytes per 32-value block for raw-byte device row decode
ROUTE_EXACT = 2048                                                # every row count up to here is checked; V1 branch thresholds all sit below it
ROUTE_ROWS = tuple(range(1, ROUTE_EXACT + 1)) + (4096, 8192, 16384, 32768, 65536)

_MOE_EXPERTS = r"^((?:(?:mtp\.)?layers|mtp)\.\d+\.moe\.experts)"         # a trunk layer, or the draft layer under either of its canonical names
_MOE_EXPERT_ROLE_RE = re.compile(_MOE_EXPERTS + r"\.(gate|up|down)\.weight$")
_MOE_EXPERT_ZERO_RE = re.compile(_MOE_EXPERTS + r"\.0\.gate\.weight$")
_UD_EXPERT_ROLE_RE = re.compile(r"^((?:layers|mtp_layers)\.\d+\.experts)\.(up|down)\.weight$")
_MLA_ABSORB_ROLES = frozenset({"k_b", "v_b", "attn_k_b", "attn_v_b"})
_ST_LINEAR_SUFFIXES = (".weight_packed", ".weight")


def mla_absorb_role(name: str) -> bool:
    """the MLA absorb weights by role: `...k_b[.weight]` / `...attn_v_b[.weight]` (catalog weight names, every MLA family)"""
    parts = [p for p in name.split(".") if p != "weight"]
    return bool(parts) and parts[-1] in _MLA_ABSORB_ROLES


def is_quant_row_table(name: str, native: str | None = None) -> bool:
    """whether a tensor's canonical or native name is a quantized lookup / embedding row table"""
    return name in QUANT_ROW_TABLES or native in QUANT_ROW_TABLES


def st_prefix(native: str) -> str | None:
    """strip `.weight_packed` or `.weight` from a native safetensors linear tensor name, else None"""
    for sfx in _ST_LINEAR_SUFFIXES:
        if native.endswith(sfx):
            return native[:-len(sfx)]
    return None


def quant_params(config: dict, path: str, w_shape, s_shape, has_biases: bool) -> tuple[int, int, str, bool]:
    """(group_size, bits, mode, has_global_scale) of a group-quantized module `path`: the per-path entry of config['quantization'] over the global one,
    checked against the stored shapes (packed u32 columns and scale columns must give the same input width)."""
    q = config.get("quantization") or config.get("quantization_config") or {}
    p = q.get(path, q) if isinstance(q.get(path, None), dict) else q
    mode = str(p.get("mode", "affine"))
    gs = int(p.get("group_size", {"mxfp4": 32, "nvfp4": 16, "mxfp8": 32}.get(mode, 64)))
    bits = int(p.get("bits", {"mxfp4": 4, "nvfp4": 4, "mxfp8": 8}.get(mode, 4)))
    k_w, k_s = int(w_shape[-1]) * 32 // bits, int(s_shape[-1]) * gs
    if k_w != k_s or (mode == "affine") != has_biases:
        raise ValueError(f"{path}: config quantization (mode {mode}, {bits} bits, group {gs}) does not match the stored shapes {tuple(w_shape)} / scales {tuple(s_shape)}"
                         f" / biases {'present' if has_biases else 'absent'}")
    return gs, bits, mode, bool(p.get("global_scale", False))


def is_modelopt_expert_stack(ws, name: str, shape) -> bool:
    """ModelOpt stacked NVFP4 / MXFP8 experts: 3-D `<base>.weight` with a `<base>.block_scale` companion in `ws`"""
    return len(shape) == 3 and name.endswith(".weight") and (name[:-7] + ".block_scale") in ws


def is_gguf_expert_stack(name: str, native_name: str = "") -> bool:
    """stacked GGUF experts naming convention (`*_exps.weight` or `*.moe.experts.*`)"""
    return name.endswith("_exps.weight") or native_name.endswith("_exps.weight") or ".moe.experts." in name


def parse_moe_expert_role(name: str) -> tuple[str, str] | None:
    """(prefix, role) of a stacked routed-expert weight `{layers|mtp|mtp.layers}.L.moe.experts.{gate|up|down}.weight`, else None"""
    m = _MOE_EXPERT_ROLE_RE.match(name)
    return (m.group(1), m.group(2)) if m else None


def parse_ud_expert_role(name: str) -> tuple[str, str] | None:
    """(prefix, role) of a non-gated routed-expert stack `{layers|mtp_layers}.L.experts.{up|down}.weight`, else None"""
    m = _UD_EXPERT_ROLE_RE.match(name)
    return (m.group(1), m.group(2)) if m else None


def exl3_expert_prefix(ws, name: str) -> str | None:
    """prefix of per-expert EXL3 linears behind a stacked `<pre>.{gate|up|down}.weight` name, else None"""
    parsed = parse_moe_expert_role(name)
    if parsed is None:
        return None
    pre = parsed[0]
    first = f"{pre}.0.gate.weight"
    if first not in ws:
        return None
    return pre if str(ws.get(first).fmt).lower() in EXL3_FMTS else None


def exl3_expert_order(names, match_fn) -> list[str]:
    """sorted EXL3 expert stack prefixes discovered in `names` where `match_fn(f"{pre}.gate.weight")` is truthy"""
    return sorted({
        m.group(1)
        for nm in names
        for m in (_MOE_EXPERT_ZERO_RE.match(nm),)
        if m and match_fn(m.group(1) + ".gate.weight")
    })


def st_expert_names(ws, name: str) -> list[str] | None:
    """Per-expert names `<pre>.{0..E-1}.<role>.weight` behind a stacked expert name `<pre>.<role>.weight` when they are quantised safetensors linears
    (2-D u8 / fp8 payloads with scale companions), else None."""
    from .source import count_indexed
    parsed = parse_moe_expert_role(name)
    if parsed is None or getattr(ws, "kind", None) != "safetensors":
        return None
    pre, role = parsed
    first = f"{pre}.0.{role}.weight"
    if first not in ws:
        return None
    t0 = ws.get(first)
    if len(t0.shape) != 2 or str(t0.fmt).lower() not in ST_QUANT_FMTS:
        return None
    return [f"{pre}.{i}.{role}.weight" for i in range(count_indexed(ws, f"{pre}.{{}}.{role}.weight"))]


def exl3_ud_prefix(ws, name: str) -> tuple[str, int] | None:
    """(prefix, n_experts) of a canonical NON-gated EXL3 routed-expert stack `{layers|mtp_layers}.L.experts.{up|down}.weight` whose per-expert
    EXL3 linears `{prefix}.experts.E.{w1|w2}.weight` are in the pack (w1 = up, w2 = down), else None"""
    from .formats import is_exl3_fmt
    parsed = parse_ud_expert_role(name)
    if parsed is None:
        return None
    pre = parsed[0]
    if f"{pre}.0.w1.weight" not in ws or f"{pre}.0.w2.weight" not in ws:
        return None
    if not is_exl3_fmt(ws.get(f"{pre}.0.w1.weight").fmt):
        return None
    n = 0
    while f"{pre}.{n}.w1.weight" in ws:
        n += 1
    return pre, n


def slice_names(ws, name: str) -> list[str] | None:
    """grouped slice tensor names `<pre>.slice.{0..G-1}.weight` behind an absent `<pre>.o_a.weight`, else None"""
    from .source import count_indexed
    if not name.endswith(".o_a.weight") or name in ws:
        return None
    pre = name[:-len("weight")] + "slice."
    out = [f"{pre}{i}.weight" for i in range(count_indexed(ws, pre + "{}.weight"))]
    return out or None


def stored_in_parts(ws, name) -> bool:
    """`name` is no tensor of the pack but the loaders bind it from several: experts stored one by one, group slices, n-gram shards"""
    from .pack_ops import dense_expert_names, engram_shards
    return bool(engram_shards(ws, name)) or any(
        match(ws, name) is not None for match in (exl3_expert_prefix, exl3_ud_prefix, st_expert_names, mx5_expert_names, dense_expert_names, slice_names))


def dense_ahead_plan(ws, max_bytes: int):
    """the dense (non-expert, non-table) tensors in bind order (sorted names) with the byte ranges each binds, prefix-summed: [(name, ranges)], index, cum, state"""
    ents, idx, cum, tot = [], {}, [], 0
    for n in sorted(ws.names()):
        t = ws.get(n)
        if getattr(t, "ssd", False) or len(t.shape) > 2 or ".experts." in n or t.meta.get("concat") or int(t.nbytes) > max_bytes:
            continue
        rs = [(pt.loc[0], int(pt.loc[1]), int(pt.nbytes)) for pt in (t.parts.values() if t.parts else [t]) if getattr(pt, "loc", None) is not None]
        if not rs:
            continue
        idx[t.name] = len(ents)
        ents.append((t.name, rs))
        cum.append(tot)
        tot += sum(r[2] for r in rs)
    return ents, idx, cum, [0, 0]             # [cursor, evicted-up-to]


def raw_dev_rows_ok(fmt: str, dim: int, row_bytes: int, nbytes: int, cap_gb: float = 24.0) -> bool:
    """True iff raw GGUF row bytes (q5_0 / q4_0 / q8_0) satisfy block alignment, row width, and byte cap"""
    f = str(fmt).lower()
    if f not in RAW_DEV_BLOCK_BYTES or dim % 32 or row_bytes != RAW_DEV_BLOCK_BYTES[f] * (dim // 32):
        return False
    return int(nbytes) <= cap_gb * (1 << 30)


def validate_gguf_stack(shape, nbytes: int, name: str, owner: str = "MlxGgufStack") -> tuple[int, int, int]:
    """validate positive 3-D stacked GGUF expert shape and byte divisibility; returns (E, n_out, k_in)"""
    if len(shape) != 3 or any(int(s) <= 0 for s in shape):
        raise ValueError(f"{owner} requires positive 3-D shape, got {shape!r} for {name}")
    E, n_out, k_in = int(shape[0]), int(shape[1]), int(shape[2])
    if int(nbytes) <= 0 or int(nbytes) % (E * n_out) != 0:
        raise ValueError(f"{owner} nbytes {nbytes} not divisible by E*out {E * n_out} for {name}")
    return E, n_out, k_in


def validate_positive_shape(shape, name: str) -> None:
    """raise ValueError if any dimension of `shape` is non-positive"""
    if any(int(d) <= 0 for d in shape):
        raise ValueError(f"non-positive shape {shape!r} on {name}")


def exl3_hadamard_keys(parts: dict) -> tuple[str, str]:
    """(su_key, sv_key) for EXL3 tensor parts: prefers `suh`/`svh`, falls back to `su`/`sv`"""
    return ("suh" if "suh" in parts else "su"), ("svh" if "svh" in parts else "sv")


def cb_of(parts) -> str:
    """the codebook of one packed EXL3 linear from its marker tensor: mul1 / mcg, neither = 3inst"""
    return "mul1" if "mul1" in parts else "mcg" if "mcg" in parts else "3inst"


def mx5_expert_names(ws, name: str):
    """(layer, role) of a canonical Mistral-native routed-expert stack `{prefix}.experts.{up|down}.weight` whose per-expert MXFP4 tensors
    `{prefix}.experts.E.{w1|w2}.weight` (+ `.weight_scale`) are in the pack, else None"""
    from kyojin_core.weights.params_json import expert_stack_name
    k = expert_stack_name(name)
    if k is None or f"{k[0]}.experts.0.{k[1]}.weight_scale" not in ws:
        return None
    return k


def mlx_quant_prefix(ws, native: str) -> str | None:
    """strip `.weight` from a native safetensors name when a `<prefix>.scales` companion exists in `ws`, else None"""
    if not native.endswith(".weight") or (native[:-len("weight")] + "scales") not in ws:
        return None
    return native[:-len(".weight")]


def has_fp8_scale_companion(ws, name: str) -> bool:
    """True when `name` ends with `.weight` and its `<prefix>.scale` companion exists in `ws`"""
    return name.endswith(".weight") and (name[:-6] + "scale") in ws


def trained_scale(ws, t):
    """name of the FP8 scale a 16-bit matrix was trained with: `<prefix>.qscale_weight`, one value per row and block of 32 x n columns; else None"""
    nat, shp = str(getattr(t, "native", "") or ""), tuple(int(x) for x in t.shape)
    q = nat[:-len("weight")] + "qscale_weight"
    if len(shp) != 2 or str(t.fmt).lower() not in ("bf16", "f16") or not nat.endswith(".weight") or q not in ws:
        return None
    s = tuple(int(x) for x in ws.get(q).shape)
    return q if len(s) == 2 and s[0] == shp[0] and s[1] > 0 and shp[1] % (32 * s[1]) == 0 else None


ROUTES = ("concat", "exl3_rows", "exl3", "engram", "table", "fp8_scaled", "modelopt", "byte_pair", "st_quant", "mlx_quant", "trained_fp8", "stored", "fp8_b128",
          "stack", "other")


def routes(ws, name: str, t, big_rows: int = BIG_TABLE_ROWS):
    """THE dispatch on shape + quant kind of a stored tensor: the candidate routes, most specific first (lazy)."""
    fmt, shp = str(t.fmt).lower(), tuple(t.shape)
    ssd = bool(getattr(t, "ssd", False))
    scaled = fmt == "f8_e4m3" and (ssd or len(shp) == 2) and has_fp8_scale_companion(ws, name)
    if (getattr(t, "meta", None) or {}).get("concat"):
        yield "concat"
    if fmt == "exl3_rows":
        yield "exl3_rows"
    if fmt in EXL3_FMTS:
        yield "exl3"
    if ssd and scaled:
        yield "engram"
    if ssd or (len(shp) == 2 and int(shp[0]) > big_rows):
        yield "table"
    if scaled and len(shp) == 2:
        yield "fp8_scaled"
    if is_modelopt_expert_stack(ws, name, shp):
        yield "modelopt"
    if len(shp) == 2 and fmt in BYTE_PAIR_FORMATS:
        yield "byte_pair"
    if len(shp) == 2 and fmt in ST_QUANT_FMTS:
        yield "st_quant"
    if fmt == "u32" and len(shp) in (2, 3):
        yield "mlx_quant"
    if trained_scale(ws, t) is not None:
        yield "trained_fp8"
    if fmt in NP_DTYPE:
        yield "stored"
    if fmt == FP8_B128:
        yield "fp8_b128"
    if len(shp) == 3:
        yield "stack"
    yield "other"


def dispatch(ws, name: str, t, handlers: dict, big_rows: int = BIG_TABLE_ROWS):
    """the first candidate route a provider serves: `handlers[route](name, t)`, None = not served here (next candidate)"""
    for r in routes(ws, name, t, big_rows):
        h = handlers.get(r)
        if h is not None:
            v = h(name, t)
            if v is not None:
                return v
    return None


def validate_mlx_quant_concat(name: str, qs: list) -> None:
    """ensure all MlxQuantLinear parts in a concat group share identical quantization metadata"""
    q0 = qs[0]
    if any((q.group_size, q.bits, q.mode, q.in_features, q.biases is None) != (q0.group_size, q0.bits, q0.mode, q0.in_features, q0.biases is None)
           or (q.global_scale is None) != (q0.global_scale is None) for q in qs):
        raise ValueError(f"{name}: concat parts with different mlx quantisations {[(q.mode, q.bits, q.group_size) for q in qs]}")


def validate_st_expert_packs(first_name: str, packs: list) -> None:
    """ensure all per-expert safetensors packs for one role share identical (fmt, n, k)"""
    sigs = {(p.fmt, p.n, p.k) for p in packs}
    if len(sigs) != 1:
        raise ValueError(f"{first_name}: experts of one role differ in format / shape {sorted(sigs)}")


def all_source_names(ws) -> set[str]:
    """all canonical and native tensor names exposed by a WeightSource"""
    ns = set(ws.names())
    for n in list(ns):
        nt = getattr(ws.get(n), "native", None)
        if nt:
            ns.add(nt)
    return ns


def plan_fusion_groups(ws, graph, already_cached=()) -> tuple[list[list[str]], dict[str, list[str]]]:
    """resolve same-input fusion groups (weights/fuse_linear.py) into canonical names present in `ws` and absent from `already_cached`.
    Returns `(groups, fuse_of)` where `fuse_of[canon_name] -> group`."""
    from . import fuse_linear as FU
    fuse_of: dict[str, list[str]] = {}
    groups: list[list[str]] = []
    for g in FU.fusion_groups(graph):
        canon = [ws.get(n).name for n in g if n in ws and n not in already_cached]
        if len(canon) >= 2:
            groups.append(canon)
            for n in canon:
                fuse_of[n] = canon
    return groups, fuse_of


def plan_fused_group(FL, dev, member_devs: list, widths: list[int]) -> tuple[list[frozenset[int]], list[int]] | None:
    """compute per-member `alone` row-count sets where `route_branch` disagrees with the grouped split route, plus cumulative output `cuts`.
    Returns None when no member shares the group's kernel even at decode (rows 1..8)."""
    gr = {R: route_branch(FL, dev, R, split=True) for R in ROUTE_ROWS}
    alone = [frozenset(R for R in ROUTE_ROWS if route_branch(FL, d, R) != gr[R]) for d in member_devs]
    if all(a.issuperset(range(1, 9)) for a in alone):
        return None
    cuts = [0]
    for w in widths:
        cuts.append(cuts[-1] + int(w))
    return alone, cuts


def ahead_sets(room: int, set_bytes: int, most: int) -> int:
    """how many expert stack sets of `set_bytes` may wait in host memory: what fits in `room` (the bytes left past a margin), at most `most`"""
    return max(0, min(int(most), int(room) // max(1, int(set_bytes))))


def moe_ahead_targets(order: list[str], current: str, cached, in_flight, ahead: int) -> list[str]:
    """next up to `ahead` expert stack prefixes after `current` in `order` that are neither in `cached` nor `in_flight`"""
    if current not in order or ahead <= 0:
        return []
    i = order.index(current)
    return [nxt for nxt in order[i + 1:i + 1 + ahead] if nxt not in cached and nxt not in in_flight]


def dense_ahead_window(ents, idx: dict, cum: list[int], state: list[int], name: str, ahead_bytes: int) -> tuple[list[tuple], list[tuple]]:
    """advance the dense read-ahead cursor for `name`; returns `(drop_ranges, prefetch_ranges)`."""
    i = idx.get(name)
    if i is None:
        return [], []
    drop = [(a, b, c) for j in range(state[1], i) for a, b, c in ents[j][1]]
    state[1] = max(state[1], i)
    j = max(state[0], i)
    prefetch = []
    while j < len(ents) and cum[j] - cum[i] < ahead_bytes:
        prefetch.extend((a, b, c) for a, b, c in ents[j][1])
        j += 1
    state[0] = j
    return drop, prefetch


def stack_mxfp4_experts_np(src, layer, n_expert: int) -> tuple[dict, dict]:
    """Read and stack per-expert MXFP4 weights (uint32 [E, N, K/8]) and scales (uint8 [E, N, K/32]) on host."""
    import numpy as np
    from kyojin_core.graph.packed_experts import mxfp4_bytes
    from kyojin_core.weights.hc_hybrid_hf import _lp
    W, S = {}, {}
    for w in ("w1", "w2", "w3"):
        names = [f"{_lp(layer)}block_sparse_moe.experts.{e}.{w}.weight" for e in range(n_expert)]
        q, S[w], _ = mxfp4_bytes([src.u8(k) for k in names], [src.u8(k + "_scale_inv") for k in names])
        W[w] = q.view(np.uint32)
    return W, S


def route_branch(FL, d, R: int, split: bool = False) -> tuple:
    """The branch DevPack.apply (ext/mlx/foreign_linear.py: DevPack.route) takes for R rows, and with split=True what DevPack.apply_split runs for a
    same-input group. Several branches depend on n * k: a group is bitwise its members only at the row counts where the group and every member agree."""
    PI8 = FL.PI8
    if split and not (R >= PI8.HOOK_ROWS and not d.E and not PI8.why_not(d, R)) and not (R <= FL.MMA_MAX or d.wide_stored(R)):
        return ("_decode", d.w16 is not None)                                # apply_split: (x @ w[a:b].T) on the decoded (or resident) matrix, per member
    if R >= PI8.HOOK_ROWS and not d.E:
        return ("pi8",)
    r = d.route(R)
    return (r, False) if r == "_decode" else (r,)


@dataclass(frozen=True)
class PackDescriptor:
    path: str
    format: str            # "safetensors" | "gguf"
    model_type: str
    config: dict           # {"model_type", "format", "raw", "path"} (add.source.read_config shape)
    config_json_first: bool = False   # config came straight from config.json (flat HF config), not source.read_config

    @staticmethod
    def raw_config_json(pack_path: str) -> dict:
        """the config.json beside a pack (dir or file) as is; {} when absent or unreadable (no model_type required)"""
        base = os.path.dirname(pack_path) if not os.path.isdir(pack_path) else pack_path
        try:
            with open(os.path.join(base, "config.json"), encoding="utf-8") as fh:
                return json.load(fh)
        except (OSError, ValueError):
            return {}

    @classmethod
    def from_path(cls, pack_path: str, *, config_json_first: bool = False) -> "PackDescriptor":
        """config_json_first=False: source.read_config (params.json / GGUF metadata aware), format from the config.
        True (MLX meta): a config.json beside the pack is read as is, unless a Mistral-5 params.json sits next to it;
        otherwise the same as False."""
        from kyojin_core.add import source
        from kyojin_core.weights import params_json as MN
        pack = pack_path
        if config_json_first:
            base = os.path.dirname(pack) if os.path.isfile(pack) else pack
            cfg_path = os.path.join(base, "config.json")
            if os.path.isfile(cfg_path) and not MN.has_params_pack(base):
                with open(cfg_path, encoding="utf-8") as fh:
                    raw = json.load(fh)
                try:
                    fmt = source.detect_format(pack)
                except Exception:  # noqa: BLE001
                    fmt = "safetensors"
                config = {"model_type": raw["model_type"], "format": fmt, "raw": raw, "path": pack}
                return cls(pack, fmt, raw["model_type"], config, True)
        fmt = source.detect_format(pack)
        config = source.read_config(pack, fmt)
        return cls(pack, fmt, config["model_type"], config, False)

    def graph_cfg(self) -> dict:
        """the flat config the graph builders read"""
        from kyojin_core.add import wire
        if self.config_json_first:
            return wire.hf_graph_config(self.config)
        return wire.graph_config(self.config)

    def stop_meta(self):
        """GGUF stop metadata (None for a config.json-first pack: its tokenizer sits beside the pack)"""
        if self.config_json_first:
            return None
        from kyojin_core.add import wire
        return wire.stop_meta(self.config)


_PACK_MTP_LINEAR_NAMES = (
    "mtp.fc.weight", "mtp.fc_embedding.weight", "mtp.fc_hidden.weight",
    "mtp.layers.0.attn.q.weight", "mtp.layers.0.attn.k.weight", "mtp.layers.0.attn.v.weight", "mtp.layers.0.attn.o.weight",
    "mtp.layers.0.mlp.gate.weight", "mtp.layers.0.mlp.up.weight", "mtp.layers.0.mlp.down.weight",
    "mtp.layers.0.moe.shared.gate.weight", "mtp.layers.0.moe.shared.up.weight", "mtp.layers.0.moe.shared.down.weight",
    "mtp.layers.0.moe.shared.gate_scalar.weight",
)


def fp8_native_names(graph, backend) -> set:
    """Weights the backend reads as block-128 fp8 in place (weights/formats.FP8_B128): those of the graph nodes whose block is in
    backend.fp8_native_blocks. Every other fp8_b128 tensor is dequantised by the binder."""
    blocks = set(getattr(backend, "fp8_native_blocks", ()) or ())
    return {w for n in graph.nodes if n.block in blocks for w in n.weights.values() if isinstance(w, str)} if blocks else set()


def stored_dtype_names(graph, backend) -> set:
    """Dense weights bound in their stored float type whatever the dtype rule: those under a node weight role the backend lists in
    stored_dtype_roles (TorchRocm: the MoE router, read in place in bf16 by the decode GEMV)."""
    roles = set(getattr(backend, "stored_dtype_roles", ()) or ())
    by_block = getattr(backend, "stored_dtype_block_roles", {}) or {}
    return {w for n in graph.nodes for r, w in n.weights.items()
            if isinstance(w, str) and (r in roles or r in by_block.get(n.block, ()))} if (roles or by_block) else set()


LINEAR_BLOCKS = ("linear", "dense_mlp", "lm_head")
LINEAR_ROLES = {"gdn": ("qkv", "z", "o")}          # projections a recurrent block runs through be.linear() alone; its other weights are read as arrays


def linear_weight_names(nodes) -> tuple:
    """(weights of the linear blocks, projections of the recurrent blocks: stored bytes too, but their input stays fp16, an int8 one would enter the state; every other weight)"""
    lin, rec, other = set(), set(), set()
    for n in nodes:
        for role, w in n.weights.items():
            (lin if n.block in LINEAR_BLOCKS else rec if role in LINEAR_ROLES.get(n.block, ()) else other).add(w)
    return lin, rec - lin - other, other


def mtp_gguf_roles(ws, graph, raw_expert_fmts, fq_ok: bool, *, kq_block_group=None, moe_kq_fmts=()):
    """Collect linear, non-linear, and native-capturable expert weight names from the pack's MTP head (if any).
    MTP expert stacks are only added when the entire node triplet/pair is handled by a native capturable kernel."""
    lin, non_lin, exps = set(), set(), []
    cfg = getattr(graph, "config", None)
    mg = None
    if isinstance(cfg, dict):
        try:
            from kyojin_core.graph.builders import build_mtp
            mg = build_mtp(cfg, ws)
        except Exception:
            mg = None
    if mg is not None:
        kq_bg = kq_block_group or {}
        moe_kq = set(moe_kq_fmts or ())
        raw_exp = set(raw_expert_fmts)
        mi = (getattr(mg, "config", None) or {}).get("mtp_input")
        if isinstance(mi, dict):
            for k in ("fc", "fc_hidden", "eh_proj"):
                nm = mi.get(k)
                if isinstance(nm, str) and nm in ws:
                    lin.add(nm)
            hg = mi.get("head_graph")
            if hg is not None:
                new, rec, other = linear_weight_names(getattr(hg, "nodes", ()))
                lin |= new
                non_lin |= rec | other
        new, rec, other = linear_weight_names(getattr(mg, "nodes", ()))
        lin |= new
        non_lin |= rec | other
        for n in getattr(mg, "nodes", ()):
            if n.block != "moe_experts" or not raw_exp:
                continue
            act = str(n.params.get("act", "")).split("@")[0]
            beta = float(n.params.get("beta", 0.0) or 0.0)
            wn = n.weights
            if "gate" in wn and "up" in wn and "down" in wn and act in ("swiglu", "silu") and not beta and fq_ok:
                ts = [ws.get(wn[k]) if wn[k] in ws else None for k in ("gate", "up", "down")]
                if all(t is not None and len(getattr(t, "shape", ())) == 3 and getattr(t, "fmt", None) in (raw_exp & moe_kq)
                       and int(t.shape[2]) % kq_bg[t.fmt] == 0 for t in ts):
                    exps.extend(wn[k] for k in ("gate", "up", "down"))
            elif "gate_up" in wn and "down" in wn and act == "situ" and beta > 0.0:
                gu = ws.get(wn["gate_up"]) if wn["gate_up"] in ws else None
                dn = ws.get(wn["down"]) if wn["down"] in ws else None
                from kyojin_core.weights.formats import RAW_EXPERT_DECODE_FORMATS
                if (gu is not None and dn is not None and len(getattr(gu, "shape", ())) == 3 and len(getattr(dn, "shape", ())) == 3
                        and getattr(gu, "fmt", None) in (raw_exp & RAW_EXPERT_DECODE_FORMATS) and getattr(dn, "fmt", None) == getattr(gu, "fmt", None)):
                    exps.extend((wn["gate_up"], wn["down"]))
    # Fallback linear names for PackMTPDrafter heads without a registered build_mtp (e.g. GqaMTP).
    for nm in _PACK_MTP_LINEAR_NAMES:
        if nm in ws:
            lin.add(nm)
    return lin, non_lin, exps
