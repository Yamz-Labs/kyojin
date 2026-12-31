# SPDX-License-Identifier: MIT
"""A tiny numpy tower that follows the CONTRACT (vision/base.py), for CPU tests of the server / engine / runner path. Not a model.

config.json: {"image_token_id": N, "vision_config": {"model_type": "kyojin_toy", "out_hidden_size": H, "patch_size": p, "spatial_merge_size": m,
"temporal_patch_size": t, "deepstack_visual_indexes": [trunk layer, ...] (optional; for the toy these ARE trunk layers, rows added after each; a real Qwen3-VL lists vision blocks and maps tap k to trunk layer k), "kyojin_mrope": true (optional: mrope ids)}}; no weight file: the projection is a fixed seeded matrix.
prepare() takes an RGB uint8 array (or a PIL image): it is cut to a multiple of patch * merge (no resize), scaled to [-1, 1] and patchified in
the Qwen2-VL order (grid t, h / m, w / m, m, m, then C, t, p, p). encode(): mean over each merged group, projected to H; DeepStack rows are
the projected rows times (k + 2) for the k-th listed layer."""
from __future__ import annotations

import hashlib
import json
import os

import numpy as np

from .base import Prepared, VisionOut, register, vision_config


@register("kyojin_toy")
class ToyTower:
    def __init__(self, cfg: dict, vc: dict):
        self.image_token_id = int(cfg["image_token_id"])
        self.hidden = int(vc.get("out_hidden_size", 8))
        self.p = int(vc.get("patch_size", 2))
        self.m = int(vc.get("spatial_merge_size", 2))
        self.t = int(vc.get("temporal_patch_size", 2))
        self.layers = tuple(int(x) for x in vc.get("deepstack_visual_indexes", ()))
        self.mrope = bool(vc.get("kyojin_mrope", False))                          # tests: 3-axis positions (vision/mrope.rope_index)
        d_in = 3 * self.t * self.p * self.p
        self.w = np.random.default_rng(0).standard_normal((d_in, self.hidden)).astype(np.float32) / np.sqrt(d_in)
        self.released = 0

    @classmethod
    def from_pack(cls, pack_dir: str, device: str):
        vc = vision_config(pack_dir)
        if not vc or vc.get("model_type") != "kyojin_toy":
            return None
        base = os.path.dirname(pack_dir) if os.path.isfile(pack_dir) else pack_dir
        with open(os.path.join(base, "config.json"), encoding="utf-8") as fh:
            return cls(json.load(fh), vc)

    def prepare(self, image) -> Prepared:
        a = np.asarray(image, dtype=np.uint8)
        u = self.p * self.m
        H, W = (a.shape[0] // u) * u, (a.shape[1] // u) * u
        if H == 0 or W == 0:
            from .base import VisionError
            raise VisionError(f"image smaller than {u}x{u}")
        x = a[:H, :W].astype(np.float32) / 127.5 - 1.0                          # [H, W, C]
        x = np.repeat(x.transpose(2, 0, 1)[None], self.t, axis=0)               # [t, C, H, W]
        gh, gw = H // self.p, W // self.p
        x = x.reshape(1, self.t, 3, gh // self.m, self.m, self.p, gw // self.m, self.m, self.p)
        x = x.transpose(0, 3, 6, 4, 7, 2, 1, 5, 8)                               # grid_t, h/m, w/m, m, m, C, t, p, p
        pixels = np.ascontiguousarray(x.reshape(gh * gw, 3 * self.t * self.p * self.p))
        dig = hashlib.sha256(b"kyojin_toy-1" + a.tobytes() + str(a.shape).encode()).digest()
        return Prepared(pixels, (1, gh, gw), gh * gw // (self.m * self.m), dig)

    def encode(self, prepared: Prepared) -> VisionOut:
        g = self.m * self.m
        x = prepared.pixels.reshape(-1, g, prepared.pixels.shape[1]).mean(axis=1)
        rows = (x @ self.w).astype(np.float32)
        ds = [rows * (k + 2) for k in range(len(self.layers))] if self.layers else None
        return VisionOut(rows, ds, self.layers)

    def positions(self, ids, spans):
        if not self.mrope:
            return None
        from .mrope import rope_index
        return rope_index(len(ids), spans, self.m)

    def release(self):
        self.released += 1
