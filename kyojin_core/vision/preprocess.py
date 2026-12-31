# SPDX-License-Identifier: MIT
"""Generic image preprocessing for patch towers (Qwen2-VL family processors: Qwen2-VL / 2.5-VL / 3-VL / 3.5, GLM-4V, MiMo ...), driven by the
pack's preprocessor_config.json (+ vision_config for what it leaves out). No model name: every number comes from the files.

    cfg = PreprocessConfig.from_pack(pack_dir, vision_config)
    prepared = preprocess(image, cfg)          # -> vision.base.Prepared(pixels f32 [n_patches, C * t * p * p], (t, h, w), n_tokens, digest)

Steps (V1: exllamav3 qwen3_vl.preprocess and tools/mimo/vision.py, same arithmetic): RGB (alpha on white), smart_resize to multiples of
patch * merge with the pixel count in [min_pixels, max_pixels] (an image under the factor is scaled up first), PIL resize (resample 3 =
bicubic), * rescale_factor, (x - mean) / std, a still image repeated temporal_patch_size times, patches in the merge-group-major order
(grid_t, h / m, w / m, m, m, C, t, p, p).

Token-budget processors (min_image_tokens / max_image_tokens in the processor config, e.g. Glm5NextImageProcessor): max_tokens > 0 replaces
smart_resize by canvas_resize (vision/token_canvas.py, V1 glm5_vision_canvas): an aligned canvas within the token budget, the image scaled
into it (aspect kept, no upscale once it meets the min budget) and pasted top-left on black BEFORE rescale / normalize."""
from __future__ import annotations

import dataclasses
import hashlib
import json
import math
import os
from dataclasses import asdict, dataclass

import numpy as np

from .base import Prepared, VisionError

CLIP_MEAN = (0.48145466, 0.4578275, 0.40821073)
CLIP_STD = (0.26862954, 0.26130258, 0.27577711)


@dataclass(frozen=True)
class PreprocessConfig:
    patch_size: int = 14
    temporal_patch_size: int = 2
    merge_size: int = 2
    image_mean: tuple = CLIP_MEAN
    image_std: tuple = CLIP_STD
    min_pixels: int = 56 * 56
    max_pixels: int = 28 * 28 * 1280
    resample: int = 3
    rescale_factor: float = 1 / 255
    do_rescale: bool = True
    do_normalize: bool = True
    min_tokens: int = 0                      # token-budget canvas (min_image_tokens / max_image_tokens); max_tokens 0 = off (smart_resize)
    max_tokens: int = 0
    resize: str = "smart"                    # "smart" (smart_resize / token canvas) | "aspect": aspect-ratio grid under a max token cap
                                             # (max_image_tokens without min_image_tokens) | "pad": no resize (a picture over max_pixels is
                                             # scaled down to fit first), padded right / bottom to multiples of patch * merge with pad_fill
    patch_order: str = "ct"                  # the per-patch vector layout: "ct" = (channel, temporal, ph, pw), "tc" = (temporal, channel, ph, pw)
    raster_order: bool = False               # False: rows in merge-group-major order (h/m, w/m, m, m); True: plain raster (gh, gw)
    pad_fill: float = 0.0
    row_newline: bool = False                # the tower ends every merged row with a newline token

    def tokens(self, gh: int, gw: int) -> int:
        """LLM rows of a patch grid"""
        m = self.merge_size
        return (gh // m) * (gw // m + 1) if self.row_newline else gh * gw // (m * m)

    @property
    def factor(self) -> int:
        return self.patch_size * self.merge_size

    def identity(self) -> bytes:
        d = asdict(self)
        if not self.max_tokens:                                                  # pixel-bound configs keep the identity they had before the fields
            d.pop("min_tokens"), d.pop("max_tokens")
        if self.resize == "smart":
            d.pop("resize"), d.pop("pad_fill")
        if self.patch_order == "ct":
            d.pop("patch_order")
        if not self.raster_order:
            d.pop("raster_order")
        if not self.row_newline:
            d.pop("row_newline")
        return json.dumps(d, sort_keys=True).encode()

    @classmethod
    def from_dicts(cls, pp: dict | None, vc: dict | None = None) -> "PreprocessConfig":
        pp, vc = pp or {}, vc or {}
        size = pp.get("size") if isinstance(pp.get("size"), dict) else {}

        def first(*vals):
            return next((v for v in vals if v is not None), None)
        d = cls()
        mn = first(size.get("shortest_edge"), pp.get("min_pixels"), d.min_pixels)       # Qwen2-VL names the pixel bounds shortest / longest edge
        mx = first(size.get("longest_edge"), pp.get("max_pixels"), d.max_pixels)
        cap_only = pp.get("max_image_tokens") is not None and pp.get("min_image_tokens") is None     # aspect grid under a token cap
        return cls(
            patch_size=int(first(pp.get("patch_size"), vc.get("patch_size"), d.patch_size)),
            temporal_patch_size=int(first(pp.get("temporal_patch_size"), vc.get("temporal_patch_size"), d.temporal_patch_size)),
            merge_size=int(first(pp.get("merge_size"), vc.get("spatial_merge_size"), d.merge_size)),
            image_mean=tuple(float(x) for x in first(pp.get("image_mean"), d.image_mean)),
            image_std=tuple(float(x) for x in first(pp.get("image_std"), d.image_std)),
            min_pixels=int(mn), max_pixels=int(mx),
            resample=int(first(pp.get("resample"), d.resample)),
            rescale_factor=float(first(pp.get("rescale_factor"), d.rescale_factor)),
            do_rescale=bool(first(pp.get("do_rescale"), True)),
            do_normalize=bool(first(pp.get("do_normalize"), True)),
            min_tokens=int(first(pp.get("min_image_tokens"), 0)) if (pp.get("max_image_tokens") and not cap_only) else 0,
            max_tokens=int(first(pp.get("max_image_tokens"), 0)),
            resize="aspect" if cap_only else d.resize)

    @classmethod
    def from_pack(cls, pack_dir: str, vision_config: dict | None = None) -> "PreprocessConfig":
        base = os.path.dirname(pack_dir) if os.path.isfile(pack_dir) else pack_dir
        pp = None
        from .base import pack_config
        if "_pp" in pack_config(pack_dir):                                       # a GGUF model: the processor numbers are in its mmproj
            return cls.from_dicts(pack_config(pack_dir)["_pp"], vision_config)
        for name in ("preprocessor_config.json", "processor_config.json"):
            try:
                with open(os.path.join(base, name), encoding="utf-8") as fh:
                    d = json.load(fh)
            except (OSError, ValueError):
                continue
            pp = d.get("image_processor", d) if isinstance(d, dict) else None
            break
        return cls.from_dicts(pp, vision_config)

    @classmethod
    def for_tower(cls, pack_dir: str, vision_config: dict, vcfg) -> "PreprocessConfig":
        """from_pack + the image rule of the tower kind (vit_config.VitConfig pp_resize / pp_pad_fill / temporal_patch), both backends"""
        from .vit_config import canonical
        pp = cls.from_pack(pack_dir, canonical(vision_config))
        if vcfg.pp_raster or vcfg.pp_row_newline or vcfg.pp_resample:
            pp = dataclasses.replace(pp, raster_order=vcfg.pp_raster, row_newline=vcfg.pp_row_newline, resample=vcfg.pp_resample or pp.resample)
        if vcfg.pp_resize == "smart":
            return pp
        return dataclasses.replace(pp, resize=vcfg.pp_resize, pad_fill=vcfg.pp_pad_fill, temporal_patch_size=vcfg.temporal_patch,
                                   max_pixels=vcfg.pp_max_pixels or pp.max_pixels)


def smart_resize(height: int, width: int, factor: int, min_pixels: int, max_pixels: int) -> tuple:
    """(height, width): multiples of factor, pixel count in [min_pixels, max_pixels], aspect kept (Qwen2-VL rule; a side under the factor is
    scaled up first)"""
    if height <= 0 or width <= 0:
        raise VisionError("empty image")
    if height < factor or width < factor:
        s = factor / min(height, width)
        height, width = math.ceil(height * s), math.ceil(width * s)
    if max(height, width) / min(height, width) > 200:
        raise VisionError(f"image aspect ratio must be smaller than 200, got {max(height, width) / min(height, width):.0f}")
    h = round(height / factor) * factor
    w = round(width / factor) * factor
    if h * w > max_pixels:
        beta = math.sqrt(height * width / max_pixels)
        h = max(factor, math.floor(height / beta / factor) * factor)
        w = max(factor, math.floor(width / beta / factor) * factor)
    elif h * w < min_pixels:
        beta = math.sqrt(min_pixels / (height * width))
        h = math.ceil(height * beta / factor) * factor
        w = math.ceil(width * beta / factor) * factor
    return h, w


def _rgb(image):
    """PIL (any mode, alpha on white) or uint8 array [H, W, 3|4] -> PIL RGB"""
    from PIL import Image
    if isinstance(image, np.ndarray):
        if image.ndim != 3 or image.shape[2] not in (3, 4):
            raise VisionError(f"image array must be [H, W, 3|4], got {image.shape}")
        image = Image.fromarray(np.ascontiguousarray(image.astype(np.uint8)))
    if image.mode == "RGB":
        return image
    rgba = image.convert("RGBA")
    bg = Image.new("RGBA", rgba.size, "WHITE")
    bg.paste(rgba, (0, 0), rgba)
    return bg.convert("RGB")


def canvas_resize(height: int, width: int, cfg: PreprocessConfig) -> tuple:
    """token-budget configs: ((H, W) canvas, (ch, cw) content) of an image of this size"""
    from . import token_canvas as TC
    if height <= 0 or width <= 0:
        raise VisionError("empty image")
    return TC.plan(height, width, cfg.temporal_patch_size, cfg.factor, cfg.min_tokens, cfg.max_tokens)


def pad_target(height: int, width: int, cfg: PreprocessConfig) -> tuple:
    """resize="pad": ((H, W) padded canvas, (ch, cw) the picture inside it). No resize while the PADDED canvas fits max_pixels; over it the
    picture is scaled down (aspect kept) to factor multiples, then shrunk one factor step on its longer side until it fits (the V1 rule)"""
    if height <= 0 or width <= 0:
        raise VisionError("empty image")
    f = cfg.factor
    up = lambda n: math.ceil(n / f) * f                                          # noqa: E731
    if up(height) * up(width) <= cfg.max_pixels:
        return (up(height), up(width)), (height, width)
    s = math.sqrt(cfg.max_pixels / (height * width))
    ch, cw = max(f, int(height * s) // f * f), max(f, int(width * s) // f * f)
    while ch * cw > cfg.max_pixels and max(ch, cw) > f:
        if cw >= ch:
            cw -= f
        else:
            ch -= f
    return (ch, cw), (ch, cw)


def _target(height: int, width: int, cfg: PreprocessConfig) -> tuple:
    """((h, w) the model sees, (ch, cw) the image inside it, == (h, w) without a canvas)"""
    if cfg.resize == "pad":
        return pad_target(height, width, cfg)
    if cfg.resize == "aspect":
        hw = aspect_resize(height, width, cfg.patch_size * cfg.merge_size, cfg.max_tokens)
        return hw, hw
    if cfg.max_tokens > 0:
        return canvas_resize(height, width, cfg)
    hw = smart_resize(height, width, cfg.factor, cfg.min_pixels, cfg.max_pixels)
    return hw, hw


def aspect_resize(height: int, width: int, patch_hw: int, max_tokens: int) -> tuple:
    """(H, W): the integer patch grid closest to the input aspect ratio under `max_tokens` merged tokens, in pixels (dims multiples of
    patch_hw = patch * merge; a stretch resize, no padding). Same rule as the pack processors' get_aspect_ratio_preserving_size."""
    if height <= 0 or width <= 0:
        raise VisionError("empty image")
    i_nph, i_npw = height / patch_hw, width / patch_hw
    ratio = i_npw / i_nph if i_nph > 0 else 1.0
    if i_nph * i_npw > max_tokens:
        i_nph = math.sqrt(max_tokens / ratio)
        i_npw = i_nph * ratio
    hs = (math.ceil(i_nph), math.floor(i_nph))
    ws = (math.ceil(i_npw), math.floor(i_npw))
    best, best_d = None, 0.0
    for nph in hs:
        for npw in ws:
            if nph < 1 or npw < 1 or nph * npw > max_tokens:
                continue
            d = abs(nph / npw - height / width)
            if best is None or d < best_d or (d == best_d and nph * npw > best[0] * best[1]):
                best, best_d = (nph, npw), d
    if best is None:
        best = (max(1, round(i_nph)), max(1, round(i_npw)))
    return best[0] * patch_hw, best[1] * patch_hw


def grid(height: int, width: int, cfg: PreprocessConfig) -> tuple:
    """(t, h, w) in patches and the LLM token count of an image of this size, without touching pixels"""
    (h, w), _ = _target(height, width, cfg)
    gh, gw = h // cfg.patch_size, w // cfg.patch_size
    return (1, gh, gw), cfg.tokens(gh, gw)


def preprocess(image, cfg: PreprocessConfig) -> Prepared:
    from PIL import Image
    img = _rgb(image)
    (h, w), (ch, cw) = _target(img.height, img.width, cfg)
    src = np.asarray(img)
    if (cw, ch) != img.size:
        img = img.resize((cw, ch), resample=Image.Resampling(cfg.resample))
    if cfg.resize == "pad":                                                       # raw pixels padded with pad_fill, then rescale / normalize
        a = np.full((h, w, 3), np.float32(cfg.pad_fill), np.float32)
        a[:ch, :cw] = np.asarray(img).astype(np.float32)
    else:
        if (cw, ch) != (w, h):                                                    # token-budget canvas: pasted top-left on black (zero RGB)
            bg = Image.new("RGB", (w, h), (0, 0, 0))
            bg.paste(img, (0, 0))
            img = bg
        a = np.asarray(img).astype(np.float32)
    if cfg.do_rescale:
        a = a * np.float32(cfg.rescale_factor)
    if cfg.do_normalize:
        a = (a - np.array(cfg.image_mean, np.float32)) / np.array(cfg.image_std, np.float32)
    p, t, m = cfg.patch_size, cfg.temporal_patch_size, cfg.merge_size
    a = np.tile(a.transpose(2, 0, 1)[None], (t, 1, 1, 1))                         # [t, C, H, W]: a still image repeated
    gh, gw = h // p, w // p
    if cfg.raster_order:
        b = a.reshape(t, 3, gh, p, gw, p)
        # (gh, gw, t, C, p, p) for "tc", (gh, gw, C, t, p, p) for "ct"
        b = b.transpose(2, 4, 0, 1, 3, 5) if cfg.patch_order == "tc" else b.transpose(2, 4, 1, 0, 3, 5)
        pixels = np.ascontiguousarray(b.reshape(gh * gw, 3 * t * p * p), dtype=np.float32)
    else:
        b = a.reshape(t, 3, gh // m, m, p, gw // m, m, p)
        # (gh/m, gw/m, m, m, t, C, p, p) for "tc", (gh/m, gw/m, m, m, C, t, p, p) for "ct"
        b = b.transpose(2, 5, 3, 6, 0, 1, 4, 7) if cfg.patch_order == "tc" else b.transpose(2, 5, 3, 6, 1, 0, 4, 7)
        pixels = np.ascontiguousarray(b.reshape(gh * gw, 3 * t * p * p), dtype=np.float32)
    digest = hashlib.sha256(b"kyojin-pre-1" + cfg.identity() + str(src.shape).encode() + src.tobytes()).digest()
    return Prepared(pixels, (1, gh, gw), cfg.tokens(gh, gw), digest)
