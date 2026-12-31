# SPDX-License-Identifier: MIT
"""Where a pack declares its block draft head, and the rnn_hidden layout (`mtp_config` + `mtp.safetensors`): ONE copy for every engine."""
from __future__ import annotations

import json
import os


def mtp_cfg(cfg: dict | None) -> dict | None:
    m = (cfg or {}).get("mtp_config")
    return m if isinstance(m, dict) and m.get("block_size") and m.get("markov_head_type") == "rnn_hidden" else None


def head_config(config: dict | None, tok_dir: str | None = None) -> dict:
    """the config that declares a block draft head ({} = none), by config, never by model name: mtp_config in the loaded config, its raw metadata or
    the HF config.json next to the tokenizer (GGUF packs), else dspark_block_size in the raw metadata (stages in the pack)"""
    c = dict(config or {})
    raw = c.get("raw") or {}
    for cand in (c, raw, c.get("text_config") or {}):
        if isinstance(cand, dict) and mtp_cfg(cand):
            return cand
    for d in (tok_dir, os.environ.get("KYOJIN_TOKENIZER_DIR")):
        p = os.path.join(d, "config.json") if d else None
        if p and os.path.isfile(p):
            with open(p) as f:
                hc = json.load(f)
            if mtp_cfg(hc):
                return hc
    return raw if isinstance(raw, dict) and raw.get("dspark_block_size") else {}


def mtp_file(*dirs) -> str | None:
    for d in dirs:
        if not d:
            continue
        base = os.path.dirname(d) if os.path.isfile(d) else d
        for cand in (os.path.join(base, "mtp.safetensors"), os.path.join(base, "base", "mtp.safetensors"),
                     os.path.join(os.path.dirname(base), "base", "mtp.safetensors")):
            if os.path.isfile(cand):
                return cand
    return None


def tap_names(cfg: dict) -> tuple:
    """graph output names of mtp_config.target_layer_ids (input of applied layer i = output a{i-1}.out, the last id = final `hidden`)"""
    m = mtp_cfg(cfg) or {}
    tc = cfg.get("text_config", cfg)
    lc = tc.get("loop_config") or {"core_start": cfg.get("loop.core_start", 0), "core_end": cfg.get("loop.core_end", 0), "num_passes": cfg.get("num_loops", 1)}
    cs, ce, n_loops = int(lc.get("core_start", 0)), int(lc.get("core_end", 0)), int(lc.get("num_passes", 1))
    n_core = (ce - cs) if n_loops > 1 else 0
    n_app = int(cfg["block_count"]) if "block_count" in cfg else int(tc.get("num_hidden_layers", 0)) + max(0, n_loops - 1) * n_core
    out = []
    for tid in (int(i) for i in (m.get("target_layer_ids") or ())):
        if tid == n_app:
            out.append("hidden")
        elif tid == 0:
            out.append("emb")
        elif n_core and cs < tid < cs + n_loops * n_core and (tid - cs) % n_core == 0:
            out.append(f"a{cs - 1}.out" if cs > 0 else "emb")
        else:
            out.append(f"a{tid - 1}.out")
    return tuple(out)
