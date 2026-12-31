# SPDX-License-Identifier: MIT
"""A GGUF model's vision tower from its mmproj file (llama.cpp's separate projector GGUF, general.type = mmproj), torch-free.

The server reads a vision tower through two things: a config.json-shaped dict (vision_config, image_token_id, mrope) and a weights table
keyed by HF names (`model.visual.blocks.0.attn.qkv.weight`). A GGUF pack has neither, so this module builds both from the files next to the
model GGUF: `pack_config(pack_dir)` (the config dict, with `_pp` = the image processor dict) and `MmprojTable` (HF key -> tensor, read lazily
from the mmproj with the repo's own GGUF reader). Everything downstream (VitConfig, VitTower / MlxVitTower, preprocess, DeepStack taps, mrope)
is the same code the safetensors packs use. No model name: the layout comes from `clip.projector_type`, a table of tensor-name rules below.

Add a projector layout by adding one row to PROJECTORS in weights/ids/mmproj_names.py (mmproj tensor-name regex -> HF key) and its vision model_type."""
from __future__ import annotations

import os
import re

import numpy as np

from kyojin_core.weights.ids.mmproj_names import PROJECTORS, SIGNATURES, _TOKENS  # noqa: F401  (data tables)
_CACHE: dict = {}


def _base(pack_dir: str) -> str:
    return os.path.dirname(pack_dir) if os.path.isfile(pack_dir) else pack_dir


def find_mmproj(pack_dir: str) -> str | None:
    """the mmproj GGUF next to the model GGUF: the F16 one when several, else the first by name"""
    base = _base(pack_dir)
    try:
        fs = sorted(f for f in os.listdir(base) if f.lower().startswith("mmproj") and f.endswith(".gguf"))
    except OSError:
        return None
    if not fs:
        return None
    pick = next((f for f in fs if "f16" in f.lower()), fs[0])
    return os.path.join(base, pick)


def _ptype(kv: dict) -> str:
    """the projector layout name: converters write it as clip.projector_type or clip.vision.projector_type"""
    return str(kv.get("clip.projector_type") or kv.get("clip.vision.projector_type"))


def _row_key(kv: dict, names) -> str | None:
    """the PROJECTORS row of an mmproj: its projector_type when the table has it, else the layout whose signature tensors it has"""
    pt = _ptype(kv)
    if pt in PROJECTORS:
        return pt
    return next((k for k, sig in SIGNATURES.items() if all(n in names for n in sig)), None)


def _model_gguf(pack_dir: str) -> str | None:
    if os.path.isfile(pack_dir) and pack_dir.endswith(".gguf"):
        return pack_dir
    try:
        fs = sorted(f for f in os.listdir(pack_dir) if f.endswith(".gguf") and not f.lower().startswith(("mmproj", "mtp")))
    except OSError:
        return None
    return os.path.join(pack_dir, fs[0]) if fs else None


def pack_config(pack_dir: str) -> dict | None:
    """config.json-shaped dict of the model's vision (keys vision_config, image_token_id, ..., text_config.rope_parameters.mrope_section,
    _pp = image processor dict), or None: no mmproj, a projector layout this module has no row for, or no image token in the model"""
    mp = find_mmproj(pack_dir)
    if mp is None:
        return None
    key = (os.path.abspath(pack_dir), mp)
    if key in _CACHE:
        return _CACHE[key]
    out = _CACHE[key] = _build(pack_dir, mp)
    return out


def _build(pack_dir: str, mp: str) -> dict | None:
    from kyojin_core.weights.gguf import GgufFile
    g = GgufFile(mp, header_only=True)
    try:
        kv, names = g.kv, set(g.tensors)
    finally:
        g.close()
    if kv.get("general.type") != "mmproj" or not kv.get("clip.has_vision_encoder"):
        return None
    rk = _row_key(kv, names)
    if rk is None:
        return None
    row = PROJECTORS[rk]
    ds = [i for i, f in enumerate(kv.get("clip.vision.is_deepstack_layers") or []) if f]
    patch = int(kv["clip.vision.patch_size"])
    vc = dict(model_type=row[0], hidden_size=int(kv["clip.vision.embedding_length"]), num_heads=int(kv["clip.vision.attention.head_count"]),
              depth=int(kv["clip.vision.block_count"]), intermediate_size=int(kv["clip.vision.feed_forward_length"]),
              out_hidden_size=int(kv["clip.vision.projection_dim"]), patch_size=patch,
              temporal_patch_size=2 if "v.patch_embd.weight.1" in names else 1, spatial_merge_size=int(kv.get("clip.vision.spatial_merge_size", 2)),
              num_position_embeddings=_pos_rows(mp), deepstack_visual_indexes=ds,
              hidden_act="gelu_pytorch_tanh", rms_norm_eps=float(kv.get("clip.vision.attention.layer_norm_epsilon", 1e-6)))
    vc.update(row[2] if len(row) > 2 else {})
    cfg: dict = {"vision_config": vc, "_mmproj": mp, "_mmproj_row": rk,
                 "_pp": dict(patch_size=patch, temporal_patch_size=vc["temporal_patch_size"], merge_size=vc["spatial_merge_size"],
                             image_mean=list(kv.get("clip.vision.image_mean") or [0.5] * 3), image_std=list(kv.get("clip.vision.image_std") or [0.5] * 3))}
    mg = _model_gguf(pack_dir)
    if mg is None:
        return None
    g = GgufFile(mg, header_only=True)
    try:
        toks = g.kv.get("tokenizer.ggml.tokens") or []
        want = {t: k for t, k in _TOKENS.items()}
        for i, t in enumerate(toks):
            k = want.get(t if isinstance(t, str) else getattr(t, "decode", lambda: "")())
            if k:
                cfg[k] = i
        arch = g.kv.get("general.architecture", "")
        sec = g.kv.get(f"{arch}.rope.dimension_sections")
        if sec is not None and any(int(s) for s in sec):
            cfg["text_config"] = {"rope_parameters": {"mrope_section": [int(s) for s in sec[:3]]}}
    finally:
        g.close()
    return cfg if "image_token_id" in cfg else None


def _pos_rows(mp: str) -> int:
    from kyojin_core.weights.gguf import GgufFile
    g = GgufFile(mp, header_only=True)
    try:
        t = g.tensors.get("v.position_embd.weight")
        return int(t.shape[0]) if t is not None else 0
    finally:
        g.close()


class MmprojTable:
    """lazy HF key -> tensor view of the tower prefix of an mmproj GGUF. `conv(np.ndarray) -> framework array` (torch.from_numpy / mx.array)."""

    def __init__(self, pack_dir: str, prefix: str, conv):
        from kyojin_core.weights.gguf import GgufFile
        cfg = pack_config(pack_dir)
        self.prefix, self.conv, self._rules = prefix + ".", conv, []
        self.g = GgufFile(cfg["_mmproj"]) if cfg else None
        if self.g is None:
            self.where = {}
            return
        rules = PROJECTORS[cfg["_mmproj_row"]][1]
        self._rules = [(re.compile(p), t) for p, t in rules]
        self.where = {}                                     # HF key -> gguf name (or the stacked patch pair)
        for n in self.g.tensors:
            hk = self._hf_of(n)
            if hk:
                self.where[self.prefix + hk] = n

    def stored_bytes(self) -> int:
        names = [n for v in self.where.values() for n in (v if isinstance(v, (tuple, list)) else (v,))]
        return sum(int(self.g.tensors[n].nbytes) for n in names)

    def _hf_of(self, name: str) -> str | None:
        for rx, tpl in self._rules:
            m = rx.fullmatch(name)
            if m:
                return tpl.format(*m.groups())
        return None

    def _read(self, name: str) -> np.ndarray:
        ti = self.g.tensors[name]
        raw = self.g.raw(name)
        if ti.fmt == "f32":
            return np.ascontiguousarray(raw.reshape(-1).view(np.float32).reshape(ti.shape))
        if ti.fmt == "f16":
            return np.ascontiguousarray(raw.reshape(-1).view(np.float16).reshape(ti.shape))
        from kyojin_core.weights import ggml_dequant as FG
        tn = ti.fmt.upper()
        if tn not in FG.DEQUANT:
            raise NotImplementedError(f"mmproj tensor {name}: ggml type {ti.fmt} has no decoder")
        rows = int(np.prod(ti.shape[:-1])) if len(ti.shape) > 1 else 1
        return np.ascontiguousarray(FG.dequant(tn, raw.reshape(rows, -1), int(ti.shape[-1])), np.float32).reshape(ti.shape)

    def get(self, key, default=None):
        name = self.where.get(key)
        if name is None:
            return default
        a = self._read(name)
        if name == "v.patch_embd.weight" and "v.patch_embd.weight.1" in self.g.tensors:      # Conv3d(t=2) stored as two Conv2d slices
            a = np.stack([a, self._read("v.patch_embd.weight.1")], axis=2)
        return self.conv(a)

    def __getitem__(self, key):
        v = self.get(key)
        if v is None:
            raise KeyError(key)
        return v

    def __len__(self):
        return len(self.where)
