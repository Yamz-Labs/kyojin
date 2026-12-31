"""Config normalisation. A model config is a flat dict with "model_type"; GGUF metadata (`<arch>.key`) is normalised by stripping the arch prefix."""
from __future__ import annotations


def from_gguf_meta(meta: dict) -> dict:
    arch = meta.get("general.architecture")
    if not arch:
        raise ValueError("GGUF metadata without general.architecture")
    p = arch + "."
    cfg = {k[len(p):]: v for k, v in meta.items() if k.startswith(p)}
    cfg["model_type"] = arch
    return cfg
