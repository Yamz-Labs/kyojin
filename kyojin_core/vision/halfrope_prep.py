# SPDX-License-Identifier: MIT
"""Half-split-RoPE tower with a downsample aligner (vision_config.model_type "deepseek_v41_vision"): config, image grid planning, patch
layout, rope angles and weight-file discovery. Framework-free (numpy / PIL); the forward is graph/vision_towers.HalfRopeTower."""
from __future__ import annotations

import json
import math
import os
import struct
from dataclasses import dataclass

import numpy as np

WEIGHT_KEYS = ("vision.patch_embed.proj.weight", "aligner.w1.weight", "image_start", "image_newline", "image_end")


@dataclass(frozen=True)
class VisionConfig:
    hidden: int                     # language hidden size (aligner output)
    image_token_id: int
    layers: int = 32
    dim: int = 1024
    heads: int = 16
    inter: int = 2816
    patch: int = 14
    rope_theta: float = 10000.0
    down: int = 3
    min_pixels: int = 295936
    max_image_tokens: int = 1024
    max_wh_ratio: float | None = None

    @classmethod
    def from_config(cls, cfg: dict) -> "VisionConfig | None":
        v = cfg.get("vision_config") or {}
        text = cfg.get("text_config") or {}
        if not v.get("num_hidden_layers"):
            return None
        g = lambda k, d=None: cfg.get(k, text.get(k, d))                # noqa: E731
        return cls(hidden=int(g("hidden_size")), image_token_id=int(g("image_token_id", 129264)), layers=int(v["num_hidden_layers"]),
                   dim=int(v.get("hidden_size", 1024)), heads=int(v.get("num_attention_heads", 16)), inter=int(v.get("intermediate_size", 2816)),
                   patch=int(v.get("patch_size", 14)), rope_theta=float(v.get("rope_theta", 10000.0)), down=int(v.get("downsample_ratio", 3)),
                   min_pixels=int(v.get("min_pixels", 295936)), max_image_tokens=int(v.get("max_image_tokens", 1024)),
                   max_wh_ratio=v.get("max_wh_ratio"))


# ---------------------------------------------------------------------------------------------------------------- image grid (numpy / PIL)
def num_image_tokens(n_llm_h: int, n_llm_w: int) -> int:
    return n_llm_h * (n_llm_w + 1) + 2


def _llm_grid(bh: int, bw: int, p: int, r: int):
    return math.ceil((bh // p) / r), math.ceil((bw // p) / r)


def _solve_resize_ratio(height: int, width: int, p: int, r: int, max_n: int):
    ratio = height / width
    max_w = math.sqrt((max_n - 2) / ratio + 0.25) - 0.5
    max_h = max_w * ratio
    cell = p * r
    if max_w < 1.0:
        return (max_n - 2) // 2 * cell, cell
    if max_h < 1.0:
        return cell, (max_n - 3) * cell
    beta = min(math.floor(max_w) * cell / width, math.floor(max_h) * cell / height)
    return math.floor(height * beta / p) * p, math.floor(width * beta / p) * p


def plan_image_grid(width: int, height: int, c: VisionConfig):
    """(n_llm_h, n_llm_w, best_height, best_width) for an image of this size: a pure function (mlx-vlm deepseek_v41 plan_image_grid)."""
    p = c.patch
    if c.max_wh_ratio is not None and width > height * c.max_wh_ratio:
        width = int(height * c.max_wh_ratio)
    if 0 < width * height < c.min_pixels:
        k = (c.min_pixels / (width * height)) ** 0.5
        width, height = int(width * k), int(height * k)
    bw, bh = math.ceil(width / p) * p, math.ceil(height / p) * p
    nh, nw = _llm_grid(bh, bw, p, c.down)
    if num_image_tokens(nh, nw) > c.max_image_tokens:
        bh, bw = _solve_resize_ratio(height, width, p, c.down, c.max_image_tokens)
        nh, nw = _llm_grid(bh, bw, p, c.down)
        assert num_image_tokens(nh, nw) <= c.max_image_tokens
    return nh, nw, bh, bw


def patches_of(img, c: VisionConfig):
    """RGB PIL image -> (patches [n_vit_h * n_vit_w, 3, p, p] float32 numpy, n_vit_h, n_vit_w, n_llm_h, n_llm_w) (mlx-vlm deepseek_v41 load_image)."""
    from PIL import ImageOps
    p = c.patch
    nh, nw, bh, bw = plan_image_grid(img.width, img.height, c)
    vh, vw = bh // p, bw // p
    if c.max_wh_ratio is not None and img.width >= c.max_wh_ratio * img.height:
        img = img.resize((bw, bh))
    else:
        img = ImageOps.pad(img, (bw, bh), color=(127, 127, 127))
    x = np.asarray(img, dtype=np.float32).transpose(2, 0, 1) / 255
    x = (x - 0.5) / 0.5
    x = x.reshape(3, vh, p, vw, p).transpose(1, 3, 0, 2, 4).reshape(vh * vw, 3, p, p)
    return x, vh, vw, nh, nw


def find_weights(model_dir: str, keys=WEIGHT_KEYS) -> str | None:
    """The safetensors file of the pack that holds every key (headers only)."""
    try:
        names = sorted(n for n in os.listdir(model_dir) if n.endswith(".safetensors"))
    except OSError:
        return None
    idx = os.path.join(model_dir, "model.safetensors.index.json")
    if os.path.isfile(idx):
        try:
            wm = json.load(open(idx)).get("weight_map") or {}
            f = {wm.get(k) for k in keys}
            if len(f) == 1 and None not in f:
                return os.path.join(model_dir, f.pop())
        except (OSError, ValueError):
            pass
    for n in names:
        try:
            with open(os.path.join(model_dir, n), "rb") as fh:
                h = json.loads(fh.read(struct.unpack("<Q", fh.read(8))[0]))
        except (OSError, ValueError, struct.error):
            continue
        if all(k in h for k in keys):
            return os.path.join(model_dir, n)
    return None


def rope_angles_np(n_h: int, n_w: int, dim: int, theta: float) -> np.ndarray:
    """[n_h * n_w, dim] float32: the row angles (dim / 2) then the column angles of each patch, raster order"""
    inv = (1.0 / (np.float32(theta) ** (np.arange(0, dim, 2, dtype=np.float32) / np.float32(dim)))).astype(np.float32)
    pos = np.stack([np.repeat(np.arange(n_h), n_w), np.tile(np.arange(n_w), n_h)], -1).astype(np.float32)
    return (pos[:, :, None] * inv).reshape(n_h * n_w, -1).astype(np.float32)
