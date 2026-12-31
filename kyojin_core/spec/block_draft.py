# SPDX-License-Identifier: MIT
"""Block (DFlash-family) drafter packs, backend-agnostic part: what an external drafter directory IS, read from its config only (no model names).

A block drafter is a small transformer that reads hidden states of the target ("taps") as attention context and drafts a whole block of tokens in
one pass ([anchor, mask, mask, ...] -> one token per row). Two pack formats are recognised:
  dflash       config.dflash_config {target_layer_ids, block_size, mask_token_id, ...} + Qwen3-style backbone fields at the top level.
               tap k = OUTPUT of target layer k (SGLang / vLLM DFlash capture after layer k); drafts come from block rows 1.. (the anchor row is
               the bonus token); bidirectional block unless dflash_config.causal / is_causal.
  speculators  config.transformer_layer_config (backbone) + aux_hidden_state_layer_ids (+ speculators_model_type dspark / dflash ...).
               tap k = INPUT of target layer k (hidden_states[k] of HF output_hidden_states = output of layer k - 1); sample_from_anchor: drafts
               come from block rows 0..; sliding layers are causal inside the block unless sliding_window_non_causal (training mask of speculators).
Optional parts are detected from the weights by the backend (grouped dynamic convolutions, candidate selector, Markov bias head, confidence head,
own embedding / lm_head). One .gguf file (KV `<arch>.target_layers` / `.block_size`) is the dflash format under other names
(gguf_config, gguf_name). Env: KYOJIN_DRAFT_DIR=dir[,dir] external packs (first that binds wins over in-pack heads).
The tap convention is tap k = output of target layer k + shift; KYOJIN_SPEC_DEPTH caps drafted tokens per round."""
from __future__ import annotations

import json
import os
import sys
import threading
import time

from kyojin_core import settings


def draft_dirs(env=None) -> list[str]:
    """KYOJIN_DRAFT_DIR=dir[,dir2]: external drafter packs (the first that binds is used)"""
    e = os.environ if env is None else env
    return [d.strip() for d in str(e.get("KYOJIN_DRAFT_DIR", "")).split(",") if d.strip()]


_DRAFT_KEYS = ("draft_pack", "dflash_pack", "dflash2_pack", "drafter_pack", "draft_pack_path")
_MANIFEST_FILES = ("manifest.json", "kyojin-manifest.json", "pack_manifest.json")


def _pack_values(v) -> list[str]:
    if isinstance(v, str):
        return [v.strip()] if v.strip() else []
    if isinstance(v, dict):
        vals = []
        for k in ("path", "file", "pack", "pack_path", "draft_pack", "dflash_pack", "dflash2_pack"):
            if k in v:
                vals.extend(_pack_values(v[k]))
        return vals
    if isinstance(v, (list, tuple)):
        return [p for x in v for p in _pack_values(x)]
    return []


def _decl_scan(obj, base: str, out: list[str]) -> None:
    """collect declared drafter pack paths from a config / manifest dict (generic keys, host-agnostic)."""
    if not isinstance(obj, dict):
        return
    for k in _DRAFT_KEYS:
        if k in obj:
            for p in _pack_values(obj[k]):
                out.append(os.path.expanduser(p if os.path.isabs(p) else os.path.join(base, p)))
    for k in ("dflash", "dflash2", "speculative", "drafter", "spec", "draft", "drafters"):
        v = obj.get(k)
        if isinstance(v, dict):
            _decl_scan(v, base, out)
            for kk in ("path", "file", "pack", "pack_path"):
                if kk in v:
                    for p in _pack_values(v[kk]):
                        out.append(os.path.expanduser(p if os.path.isabs(p) else os.path.join(base, p)))
        elif isinstance(v, (list, tuple)):
            for item in v:
                for p in _pack_values(item):
                    out.append(os.path.expanduser(p if os.path.isabs(p) else os.path.join(base, p)))
    for k in ("text_config", "raw"):
        v = obj.get(k)
        if isinstance(v, dict):
            _decl_scan(v, base, out)


def _json_decl(path: str, out: list[str]) -> None:
    try:
        with open(path) as f:
            obj = json.load(f)
    except (OSError, ValueError):
        return
    if isinstance(obj, dict):
        _decl_scan(obj, os.path.dirname(os.path.abspath(path)), out)


def _hv(c):
    """(hidden_size, vocab_size) of a config dict, top level or text_config"""
    for d in (c, c.get("text_config") if isinstance(c.get("text_config"), dict) else None):
        if isinstance(d, dict) and d.get("hidden_size") and d.get("vocab_size"):
            return int(d["hidden_size"]), int(d["vocab_size"])
    return None


GGUF_PEEK = 1 << 20              # a drafter's own keys come before its tokenizer: a neighbour without them in its first bytes is not parsed (a header takes about a second)
_GGUF_NAMES = {"fc": "fc", "enc.output_norm": "hidden_norm", "output_norm": "norm", "token_embd": "embed_tokens", "output": "lm_head",
               "selector_hidden": "candidate_selector.hidden_projection", "selector_predecessor": "candidate_selector.predecessor_codebook",
               "selector_successor": "candidate_selector.successor_codebook",
               "dspark_norm": "markov_head.dflare_norm", "dspark_hidden_out": "markov_head.hidden_out", "markov_w1": "markov_head.markov_w1",
               "joint_proj": "markov_head.rnn_proj"}
_GGUF_BARE = {"dspark_fuse.weight": "fuse_weight", "mask_embd.weight": "mask_embed"}          # tensors the directory format stores without a suffix
_GGUF_LAYER = {"attn_norm": "input_layernorm", "ffn_norm": "post_attention_layernorm", "attn_q": "self_attn.q_proj", "attn_k": "self_attn.k_proj",
               "attn_v": "self_attn.v_proj", "attn_output": "self_attn.o_proj", "attn_q_norm": "self_attn.q_norm", "attn_k_norm": "self_attn.k_norm",
               "ffn_gate": "mlp.gate_proj", "ffn_up": "mlp.up_proj", "ffn_down": "mlp.down_proj", "attn_conv_proj": "attention_conv.kernel_projection",
               "ffn_conv_proj": "mlp_conv.kernel_projection",
               "attn_k_ctx": "self_attn.k_proj_ctx", "attn_v_ctx": "self_attn.v_proj_ctx", "attn_k_ctx_norm": "self_attn.k_norm_ctx", "dflare_norm": "dflare_norm"}


def gguf_name(name: str) -> str | None:
    """the directory format's name of a tensor of a .gguf block drafter (None: not one the head reads)"""
    if name in _GGUF_BARE:
        return _GGUF_BARE[name]
    if not name.startswith("blk."):
        stem, _, kind = name.rpartition(".")
        n = _GGUF_NAMES.get(stem) if kind in ("weight", "bias") else None
        return n and f"{n}.{kind}"
    _, i, rest = name.split(".", 2)
    if rest in ("attn_conv_base", "ffn_conv_base"):
        return f"layers.{i}.{'attention' if rest[0] == 'a' else 'mlp'}_conv.base_kernel"
    n = _GGUF_LAYER.get(rest.removesuffix(".weight"))
    return n and f"layers.{i}.{n}.weight"


def gguf_config(path: str) -> dict | None:
    """a .gguf header as the config.json it stands for: a model's sizes, and `dflash_config` / `mtp_config` for a block / rnn drafter; None = not a readable .gguf"""
    from kyojin_core.weights.gguf import GgufError, GgufFile
    try:
        g = GgufFile(path, header_only=True, _shard=True)
    except (GgufError, OSError, ValueError):
        return None
    try:
        arch, ts = g.kv.get("general.architecture"), g.tensors
        kv = {k[len(arch) + 1:]: v for k, v in g.kv.items() if arch and k.startswith(arch + ".")}
        table = next((ts[n] for n in ("token_embd.weight", "selector_predecessor.weight") if n in ts), None)
        c = {"hidden_size": kv.get("embedding_length"), "vocab_size": table.shape[0] if table is not None else kv.get("vocab_size"),
             "num_nextn_predict_layers": kv.get("nextn_predict_layers", 0), "quantization_config": {"quant_method": g.kv.get("general.file_type")}}
        rnn = "dspark.markov_rank" in kv and "joint_proj.weight" in ts
        if "target_layers" not in kv or "block_size" not in kv or not (rnn or "fc.weight" in ts):
            return c
        n, heads = int(kv["block_count"]), int(kv["attention.head_count"])
        slide = kv.get("attention.sliding_window_pattern") or [bool(kv.get("attention.sliding_window"))] * n
        if rnn:                                                                                 # the head a model directory keeps in mtp.safetensors
            return {**c, "mtp_config": {
                "markov_head_type": "rnn_hidden", "hidden_size": kv["embedding_length"], "num_hidden_layers": n, "num_attention_heads": heads,
                "num_key_value_heads": int(kv.get("attention.head_count_kv", heads)), "head_dim": kv.get("attention.key_length", kv["embedding_length"] // heads),
                "intermediate_size": kv["feed_forward_length"], "rms_norm_eps": kv["attention.layer_norm_rms_epsilon"],
                "rope_theta": kv.get("rope.freq_base", 10000.0), "local_layer_ids": [i for i, x in enumerate(slide) if x],
                "sliding_window_size": kv.get("attention.sliding_window", 1024), "block_size": kv["block_size"], "markov_rank": kv["dspark.markov_rank"],
                "target_layer_ids": [int(t) for t in kv["target_layers"]]}}
        return {**c, "num_hidden_layers": n, "num_attention_heads": heads, "num_key_value_heads": int(kv.get("attention.head_count_kv", heads)),
                "head_dim": kv.get("attention.key_length"), "rms_norm_eps": kv["attention.layer_norm_rms_epsilon"],
                "rope_parameters": {"rope_theta": kv.get("rope.freq_base", 10000.0)}, "sliding_window": kv.get("attention.sliding_window"),
                "layer_types": ["sliding_attention" if s else "full_attention" for s in slide],
                "dflash_config": {"target_layer_ids": [int(t) - 1 for t in kv["target_layers"]],        # stored as the layer that READS the state
                                  "block_size": kv["block_size"], "mask_token_id": g.kv["tokenizer.ggml.mask_token_id"],
                                  "causal": bool(kv.get("attention.causal", False)), "conv_group_size": kv.get("conv_group_size", 16),
                                  "selector_top_k": kv.get("selector_top_k", 16)}}
    finally:
        g.close()


def _quant_method(c):
    """quantization method a config declares, None = not quantized"""
    q = c.get("quantization_config")
    return q.get("quant_method") if isinstance(q, dict) else None


SIBLING_READ_S = 5.0            # a directory beside the pack may be a link to a disk that sleeps or hangs: an open() there held the start for minutes (22/12)


def _read_configs(dirs) -> tuple[dict, list[str]]:
    """({dir: its config.json as a dict, a .gguf block drafter: its header as one}, the dirs that gave no answer in SIBLING_READ_S):
    one daemon thread each, so a dead disk costs the limit once"""
    got, done = {}, set()

    def read(d):
        try:
            if d.endswith(".gguf"):
                with open(d, "rb") as f:
                    c = gguf_config(d) if b".target_layers" in f.read(GGUF_PEEK) else None
            else:
                c = load_config(d)
            if isinstance(c, dict):
                got[d] = c
        except (OSError, ValueError):
            pass
        done.add(d)

    ts = [threading.Thread(target=read, args=(d,), daemon=True, name="sibling-config") for d in dirs]
    for t in ts:
        t.start()
    end = time.monotonic() + SIBLING_READ_S
    for t in ts:
        t.join(max(0.0, end - time.monotonic()))
    late = [d for d in dirs if d not in done]
    return {d: got[d] for d in dirs if d not in late and d in got}, late


NESTED_DIR = "drafter"            # where a downloaded model keeps its drafter, inside its own directory (the `dir` of its catalog source, ux/models.json)


def _drafts_for(path: str, c: dict, tgt) -> bool:
    """the config `c` read at `path` is a block drafter (or an rnn head .gguf) of a model of sizes `tgt`"""
    return _hv(c) == tgt and (isinstance(c.get("dflash_config"), dict) or path.endswith(".gguf") and "mtp_config" in c)


def _report_late(late) -> None:
    if late:
        print(f"[kyojin] drafter search: no answer after {SIBLING_READ_S:g}s from {', '.join(late)} (external or network disk?), left out", file=sys.stderr, flush=True)


def nested_drafters(pack_dir) -> list[str]:
    """Block drafters inside the model's directory, under `drafter/`: that directory itself, or the .gguf files in it, with the same hidden size and
    vocab as the model's. `pack_dir`: the model directory (safetensors, or one holding its .gguf) or a .gguf file in it. So a model started by its
    path drafts as the launcher's --dflash-dir start does."""
    if not pack_dir:
        return []
    p = os.path.abspath(pack_dir)
    one = p.endswith(".gguf") and os.path.isfile(p)
    root = os.path.dirname(p) if one else p
    nested = os.path.join(root, NESTED_DIR)
    try:
        if os.path.isfile(os.path.join(nested, "config.json")):
            found = [nested]
        else:
            found = [os.path.join(nested, n) for n in sorted(os.listdir(nested)) if n.endswith(".gguf")]
        if not found:
            return []
        if not one and not os.path.isfile(os.path.join(root, "config.json")):     # a GGUF directory: the model's sizes are in its file's header
            p = next((os.path.join(root, n) for n in sorted(os.listdir(root)) if n.endswith(".gguf") and not n.startswith("mmproj")), p)
            one = p.endswith(".gguf")
        own = gguf_config(p) if one else load_config(p)
    except (OSError, ValueError):
        return []
    tgt = _hv(own) if own else None
    if tgt is None or one and own["num_nextn_predict_layers"]:
        return []
    got, late = _read_configs(found)
    _report_late(late)
    return [d for d, c in got.items() if _drafts_for(d, c, tgt)]


def sibling_drafters(pack_dir) -> list[str]:
    """Block drafters sitting next to the model pack: a sibling whose config declares one (`dflash_config`) with the same hidden size and vocab as the
    model's: directories beside a pack directory, directories and .gguf files beside a .gguf model (none for one that carries its own draft layers).
    Decided by pack content only (no name, no glob on names): the drafters stored in the model's own quantization method first (published for that
    pack), then a stable order."""
    if not pack_dir:
        return []
    one = str(pack_dir).endswith(".gguf") and os.path.isfile(pack_dir)
    pd = os.path.realpath(pack_dir) if one else os.path.abspath(pack_dir)
    try:
        own = gguf_config(pd) if one else load_config(pd)
    except (OSError, ValueError):
        return []
    tgt = _hv(own) if own else None
    if tgt is None or one and own["num_nextn_predict_layers"]:
        return []
    parent = os.path.dirname(pd)
    try:
        dirs = [os.path.join(parent, n) for n in sorted(os.listdir(parent)) if one or not n.endswith(".gguf")]
    except OSError:
        return []
    got, late = _read_configs([d for d in dirs if d != pd])
    _report_late(late)
    out = [(_quant_method(c) != _quant_method(own), d) for d, c in got.items() if _drafts_for(d, c, tgt)]
    return [d for _, d in sorted(out)]


def declared_draft_packs(pack_dir=None, cfg=None) -> list[str]:
    """Drafter `.pack` paths declared by the model pack: a manifest entry / config key (draft_pack,
    dflash_pack, dflash2_pack, drafter_pack, or a nested draft/dflash/spec object), relative to the
    declaring file. No model name, no glob: only what the pack declares. With no declaration: a compatible drafter
    inside the pack, else next to it. KYOJIN_NO_DFLASH (--no-dflash): none of these."""
    if settings.get("KYOJIN_NO_DFLASH"):
        return []
    out: list[str] = []
    if isinstance(cfg, dict):
        _decl_scan(cfg, pack_dir or os.getcwd(), out)
    if pack_dir:
        for name in ("config.json",) + _MANIFEST_FILES:
            p = os.path.join(pack_dir, name)
            if os.path.isfile(p):
                _json_decl(p, out)
    if not out:                                             # nothing declared: a compatible drafter inside the model pack, else next to it
        out.extend(nested_drafters(pack_dir) or sibling_drafters(pack_dir))
    return out


def draft_pack_paths(env=None, pack_dir=None, cfg=None) -> list[str]:
    """Explicit DF2P `.pack` paths to try in order: KYOJIN_DRAFT_PACK (--draft-pack / KYOJIN_DRAFT_PACK,
    comma list), `.pack` entries of KYOJIN_DRAFT_DIR, then the model pack's declared drafter (manifest
    entry / config key). Existing paths are kept in declaration order; duplicates are dropped."""
    e = os.environ if env is None else env
    out = [p.strip() for p in str(e.get("KYOJIN_DRAFT_PACK", "")).split(",") if p.strip()]
    for d in draft_dirs(env):
        if os.path.isfile(d) or d.endswith(".pack"):
            out.append(d)
    out.extend(declared_draft_packs(pack_dir, cfg))
    seen, res = set(), []
    for p in out:
        p = os.path.expanduser(p)
        if p not in seen:
            seen.add(p)
            res.append(p)
    return res


def describe(cfg: dict) -> dict:
    """config -> {fmt, bb (backbone config), ids (target layer ids), shift (tap = output of layer id + shift), block, mask, sample_from_anchor,
    causal (per draft layer), in_scale, out_mult, max_draft}"""
    if isinstance(cfg.get("dflash_config"), dict):
        dc = cfg["dflash_config"]
        bb = cfg
        nl = int(bb["num_hidden_layers"])
        causal = [bool(dc.get("causal", bb.get("is_causal", False)))] * nl
        d = dict(fmt="dflash", bb=bb, ids=[int(i) for i in dc["target_layer_ids"]], shift=0, block=int(dc["block_size"]), mask=int(dc["mask_token_id"]),
                 sample_from_anchor=bool(dc.get("sample_from_anchor", False)), causal=causal,
                 in_scale=float(dc.get("input_embedding_scale", bb.get("input_embedding_scale", 1.0))),
                 out_mult=float(dc.get("output_multiplier", bb.get("output_multiplier", 1.0))))
    elif isinstance(cfg.get("transformer_layer_config"), dict) and cfg.get("aux_hidden_state_layer_ids"):
        bb = cfg["transformer_layer_config"]
        nl = int(bb["num_hidden_layers"])
        types = bb.get("layer_types") or ["full_attention"] * nl
        if bb.get("is_causal") is not None:
            causal = [bool(bb["is_causal"])] * nl
        else:
            swnc = bool(cfg.get("sliding_window_non_causal", False))
            causal = [(t == "sliding_attention" and not swnc) for t in types]
        d = dict(fmt="speculators", bb=bb, ids=[int(i) for i in cfg["aux_hidden_state_layer_ids"]], shift=-1, block=int(cfg.get("block_size", 8)),
                 mask=int(cfg["mask_token_id"]), sample_from_anchor=bool(cfg.get("sample_from_anchor", False)), causal=causal, in_scale=1.0, out_mult=1.0)
    else:
        raise ValueError("block drafter: config has neither dflash_config nor transformer_layer_config + aux_hidden_state_layer_ids")
    d["max_draft"] = d["block"] if d["sample_from_anchor"] else d["block"] - 1
    return d


def load_config(ddir: str) -> dict:
    if ddir.endswith(".gguf"):
        return gguf_config(ddir) or {}
    with open(os.path.join(ddir, "config.json")) as f:
        return json.load(f)


def apply_dims(h, ddir: str, cfg: dict, d: dict, cap: int) -> None:
    """the backbone dimensions / drafting constants of a block drafter head `h` (torch or MLX), read from its config and describe() `d`"""
    bb = d["bb"]
    h.dir, h.fmt, h.desc = ddir, d["fmt"], d
    h.D = int(bb["hidden_size"])
    h.NH, h.NKV = int(bb["num_attention_heads"]), int(bb["num_key_value_heads"])
    h.HD = int(bb.get("head_dim") or h.D // h.NH)
    h.eps = float(bb.get("rms_norm_eps", 1e-6))
    rp = bb.get("rope_parameters") or {}
    if rp.get("rope_type", "default") not in ("default", None):
        raise ValueError(f"block drafter: rope_type {rp.get('rope_type')} not supported")
    h.theta = float(rp.get("rope_theta", bb.get("rope_theta", 10000.0)))
    h.block, h.mask_id, h.sfa = int(d["block"]), int(d["mask"]), bool(d["sample_from_anchor"])
    h.in_scale, h.out_mult = float(d["in_scale"]), float(d["out_mult"])
    h.max_draft = int(d["max_draft"])
    h.cap = int(cap)
    h.vocab = int(bb.get("vocab_size") or cfg.get("draft_vocab_size"))


def tap_layers(desc: dict, env=None) -> list[int]:
    """target layer whose OUTPUT is each tap (index into the target's layer outputs; -1 would be the embedding)"""
    shift = int(desc["shift"])
    return [int(k) + shift for k in desc["ids"]]


# a stream (hyper-connection) target keeps its residual as hc parallel streams between layers: a layer output is [T, hc, D], not [T, D]. The
# hidden-width state a draft was trained on is that output mixed down the way the NEXT site reads it, with its learned gate (SGLang's Qwen4
# DFlash capture: attn_hyper_connection.mix(x)[0]; the uniform hc average scores cos > 0.99 at 0 % of positions against it): the first
# consumer of the stream that mixes it down, by op (graph value index of the mixed state). A stream graph with no known mix refuses the bind.
_STREAM_MIX_OUT = {"hc_gated_mix": 0}


def stream_tap(g, nm: str) -> str:
    for n in g.nodes:
        if n.block in _STREAM_MIX_OUT and nm in n.ins:
            return n.outs[_STREAM_MIX_OUT[n.block]]
    raise KeyError(f"block drafter: stream target, no hidden-width mix of {nm} ({sorted(_STREAM_MIX_OUT)})")


def graph_tap_names(layers, g, exc=KeyError, tail: str = "") -> tuple[str, ...]:
    """target graph value names of the taps of layer-output indices `layers` -> "l{i}.out" (a stream target: its hidden-width mix, stream_tap);
    `exc` (message ending `tail`) when a layer output is absent. ONE copy for the mlx / torch block drafters and the DFlash2 head"""
    outs = {o for n in g.nodes for o in n.outs}
    streams = any(n.block == "expand_streams" for n in g.nodes)
    names = []
    for i in layers:
        nm = f"l{int(i)}.out"
        if nm not in outs:
            raise exc(f"target graph has no layer output {nm}{tail}")
        names.append(stream_tap(g, nm) if streams else nm)
    return tuple(names)


def tap_names(desc: dict, g) -> tuple[str, ...]:
    """target graph value names of the drafter's taps (tap_layers); KeyError when absent"""
    return graph_tap_names(tap_layers(desc), g)


def depth(desc: dict, env=None) -> int:
    """drafted tokens per round: KYOJIN_SPEC_DEPTH, else the pack's block; capped by the block"""
    e = os.environ if env is None else env
    v = e.get("KYOJIN_SPEC_DEPTH")
    return max(1, min(int(v), desc["max_draft"])) if v else desc["max_draft"]
