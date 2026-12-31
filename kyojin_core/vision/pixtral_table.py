# SPDX-License-Identifier: MIT
"""Torch-free, mlx-free index of the Pixtral tower tensors of a Mistral-format pack."""
from __future__ import annotations

import json
import os
import re

from .base import pack_config
from .params_json import MODEL_TYPE
from .tables import KeyTable, require_readable, sidecar_files

_PREFIXES = ("vision_encoder.", "pre_mm_projector_norm.", "patch_merger.", "vision_language_adapter.", "vision_language_projection.")


_EMBED = "tok_embeddings.weight"                                      # canonical name of the token embedding
_EMBED_SPELLINGS = re.compile(r"^(?:(?:model|language_model|text_model)\.)*(?:tok_embeddings|embed_tokens)\.weight$")


_AUX_SHARD = re.compile(r"^model-(?:mtp|draft)")         # a drafter shipped beside the pack: its embedding is not the pack's


def _norm_name(k: str) -> str:
    k = k.removeprefix("mm_embeddings.")
    if _EMBED_SPELLINGS.match(k):
        return _EMBED
    return k.replace("vision_language_projection.0.", "vision_language_adapter.w_in.").replace("vision_language_projection.2.", "vision_language_adapter.w_out.")


class TowerIndex(KeyTable):
    """the tower keys (+ the token embedding) of a pack and its vision sidecar; indexed shards that hold none of them are not opened"""

    def __init__(self, pack_dir: str, from_raw):
        base = os.path.dirname(pack_dir) if os.path.isfile(pack_dir) else pack_dir
        keep = lambda n: n.startswith(_PREFIXES) or n == _EMBED
        files = None
        for name in ("consolidated.safetensors.index.json", "model.safetensors.index.json"):
            idx = os.path.join(base, name)
            if os.path.exists(idx):
                with open(idx, encoding="utf-8") as fh:
                    wm = json.load(fh).get("weight_map", {})
                files = sorted({f for k, f in wm.items() if keep(_norm_name(k))})
                break
        if files is None:
            files = sorted(f for f in os.listdir(base) if f.endswith(".safetensors"))
            files = [f for f in files if not _AUX_SHARD.match(f)] or files      # a directory of only such shards is its own model
        side = sidecar_files(base)
        super().__init__(base, side + [f for f in files if f not in side], from_raw, keep, _norm_name)


def open_pack(pack_dir: str, from_raw):
    """shared from_pack front of the torch and MLX Pixtral towers: -> (vision_config, table, image_token_id, {break id: row, end id: row}) or None"""
    cfg = pack_config(pack_dir)
    vc = cfg.get("vision_config")
    if not vc or vc.get("model_type") != MODEL_TYPE:
        return None
    tbl = TowerIndex(pack_dir, from_raw)
    require_readable({k: v for k, v in tbl.where.items() if k != _EMBED})     # the two embedding rows are read `dense` below
    if "vision_encoder.patch_conv.weight" not in tbl:
        if tbl.unreadable:
            print(f"[kyojin] vision: no tower weights yet ({', '.join(tbl.unreadable)} unreadable: download not finished)")
        return None
    ids = [int(vc["image_break_token_id"]), int(vc["image_end_token_id"])]
    rows = tbl.get(_EMBED, rows=ids, dense=True)
    if rows is None:
        print("[kyojin] vision: no dense token embedding in the pack (a quantized one is not read for the image BREAK / END rows)")
        return None
    tid = cfg.get("image_token_id") if cfg.get("image_token_id") is not None else vc["image_token_id"]
    return vc, tbl, tid, {ids[0]: rows[0], ids[1]: rows[1]}
