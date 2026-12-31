# SPDX-License-Identifier: MIT
"""A Mistral-format pack (params.json + consolidated*.safetensors, no config.json) as the config.json-shaped dict the vision contract reads.

params.json carries the image tower under "vision_encoder" (or "multimodal": {"vision_encoder_args": ...} in the older layout):
    {"vision_encoder": {"image_token_id", "image_break_token_id", "image_end_token_id", "hidden_size", "num_hidden_layers", "num_attention_heads",
                        "intermediate_size", "patch_size", "image_size" / "max_image_size", "rope_theta", "spatial_merge_size",
                        "mm_projector_id": "patch_merge", "add_pre_mm_projector_layer_norm", "projector_gelu_tanh_approximate", "adapter_bias"}}
-> {"image_token_id": 10, "vision_config": {"model_type": "pixtral_mistral", ..., "out_hidden_size": dim, "norm_eps": norm_eps}}.
{} when the pack has no params.json or no image tower.
"""
from __future__ import annotations

import json
import os

MODEL_TYPE = "pixtral_mistral"


def pack_config(pack_dir: str) -> dict:
    base = os.path.dirname(pack_dir) if os.path.isfile(pack_dir) else pack_dir
    try:
        with open(os.path.join(base, "params.json"), encoding="utf-8") as fh:
            p = json.load(fh)
    except (OSError, ValueError):
        return {}
    mm = p.get("multimodal") or {}
    enc = p.get("vision_encoder") or mm.get("vision_encoder_args")
    if not isinstance(enc, dict) or not enc:
        return {}
    vc = dict(enc)
    for k in ("image_token_id", "spatial_merge_size", "mm_projector_id", "projector_gelu_tanh_approximate", "add_pre_mm_projector_layer_norm"):
        if k in mm and k not in vc:
            vc[k] = mm[k]
    if "use_mlp_bias" in mm and "adapter_bias" not in vc:
        vc["adapter_bias"] = mm["use_mlp_bias"]
    vc.setdefault("image_size", vc.get("max_image_size"))
    vc["model_type"] = MODEL_TYPE
    vc["out_hidden_size"] = int(p["dim"])
    vc["norm_eps"] = float(p.get("norm_eps", 1e-5))
    tid = vc.get("image_token_id")
    return {"image_token_id": None if tid is None else int(tid), "vision_config": vc, "_mistral": True}
