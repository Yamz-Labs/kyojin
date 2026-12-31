# SPDX-License-Identifier: MIT
"""The ONE reader of a pack's generation_config.json (eos ids for the stop set, sampling defaults for the server); read() also opens its other
JSON side files by name. Generic: no model name.

    read(pack)      -> the dict ({} when the file is missing or unreadable); `pack` = the pack dir, or a file inside it (a bare GGUF)
    eos(gc)         -> the eos_token_id values (int or list) as a set
    stop_ids(tokenizer, family, *sources) -> the stop set: the chat family's stop tokens + every eos source (int, list or set; None skipped), as ints
    load_tokenizer_family(pack, model_type, arch) -> (tok_dir, tokenizer, family): the tokenizer + chat family both engines (torch graph_engine, MLX mlx_engine) load
    pack_stop_ids(pack, cfg, tokenizer, family, tok_dir, raw_gguf) -> the ONE stop set of a pack, same inputs for both engines
    bind_tokenizer(pack, model_type, cfg, arch, raw_gguf) -> (tok_dir, tokenizer, family, eos): tokenizer + family + stop set, tokenizer.eos_ids set (the one load step of both engines)
    sampling(gc)    -> {temperature, top_p, top_k, min_p} the pack sets, as the server's defaults; {} when do_sample is false (the pack asks for greedy)"""
from __future__ import annotations

import json
import os

SAMPLING_KEYS = (("temperature", float), ("top_p", float), ("top_k", int), ("min_p", float))


def read(pack: str, name: str = "generation_config.json") -> dict:
    base = os.path.dirname(pack) if os.path.isfile(pack) else pack
    path = os.path.join(base or "", name)
    try:
        with open(path, encoding="utf-8") as fh:
            gc = json.load(fh)
    except (OSError, ValueError):
        return {}
    return gc if isinstance(gc, dict) else {}


def eos(gc: dict) -> set:
    e = gc.get("eos_token_id")
    if e is None:
        return set()
    return {int(t) for t in (e if isinstance(e, list) else [e]) if t is not None}


def stop_ids(tokenizer, family, *sources) -> set:
    from kyojin_core.chat import registry
    stops = {tokenizer.token_to_id(t) for t in registry.stop_tokens_of(family)}
    for e in sources:
        if e is not None:
            stops |= set(e if isinstance(e, (list, tuple, set, frozenset)) else [e])
    return {int(t) for t in stops if t is not None}


GGUF_EOS_KEYS = ("tokenizer.ggml.eos_token_id", "tokenizer.ggml.eot_token_id", "tokenizer.ggml.additional_eos_token_ids")


def load_tokenizer_family(pack: str, model_type: str, arch: str | None = None):
    """(tok_dir, tokenizer, family): tokenizer dir (beside the pack, KYOJIN_TOKENIZER_DIR, else built from GGUF metadata), its Tok, and the chat family (`arch` wins over the model_type's)"""
    from kyojin_core.chat import registry
    from kyojin_core.server import tok_dir as _td
    from kyojin_core.server.tok import Tok
    d = _td.tokenizer_dir(pack)
    return d, Tok(d), arch or registry.family_of(model_type)


def pack_stop_ids(pack: str, cfg: dict, tokenizer, family, tok_dir: str | None = None, raw_gguf: dict | None = None) -> set:
    """The stop set, identical for torch and MLX: family stop tokens + eos of the pack's generation_config.json + cfg["eos_token_id"] (flat config.json /
    GGUF-derived config) + GGUF metadata eos / eot / additional eos (`raw_gguf`, wire.stop_meta) + generation_config.json of a tokenizer dir built
    from the GGUF (`tok_dir`, only when it carries the build mark). Every source is a union member: a missing one adds nothing."""
    from kyojin_core.server import tok_dir as _td
    gguf = [raw_gguf.get(k) for k in GGUF_EOS_KEYS] if isinstance(raw_gguf, dict) else []
    built = eos(read(tok_dir)) if tok_dir and _td.built_from_gguf(tok_dir) else None
    return stop_ids(tokenizer, family, eos(read(pack)), (cfg or {}).get("eos_token_id"), built, *gguf)


def bind_loaded(p, pack: str, cfg: dict, arch: str | None = None):
    """what a full loader binds besides its weights and backend: graph, draft head, tokenizer + chat family + stop set"""
    from kyojin_core.graph import builders
    from kyojin_core.spec.binder import bind_pool_head
    p.graph = builders.build(cfg)
    p.spec_head = bind_pool_head(p, cfg)
    p.tok_dir, p.tokenizer, p.family, p.eos = bind_tokenizer(pack, p.model_type, cfg, arch)
    return p


def bind_tokenizer(pack: str, model_type: str, cfg: dict, arch: str | None = None, raw_gguf: dict | None = None):
    """(tok_dir, tokenizer, family, eos): load_tokenizer_family + pack_stop_ids, with tokenizer.eos_ids = eos; the load step torch and MLX share"""
    tok_dir, tokenizer, family = load_tokenizer_family(pack, model_type, arch)
    tokenizer.eos_ids = eos_set = pack_stop_ids(pack, cfg, tokenizer, family, tok_dir, raw_gguf)
    return tok_dir, tokenizer, family, eos_set


def sampling(gc: dict, log=None) -> dict:
    """the pack's recommended sampling; a value of the wrong type is skipped alone (log says so). top_k <= 0 is HF's "disabled": 0"""
    if gc.get("do_sample") is False:
        return {}
    out = {}
    for key, typ in SAMPLING_KEYS:
        v = gc.get(key)
        if v is None:
            continue
        try:
            if isinstance(v, bool):
                raise TypeError
            out[key] = typ(v)
        except (TypeError, ValueError, OverflowError):
            if log:
                log(f"[kyojin] the pack's generation_config.json {key}={v!r} is ignored (not a number)")
    if out.get("top_k", 0) < 0:
        out["top_k"] = 0
    return out
