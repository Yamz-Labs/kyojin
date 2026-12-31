# SPDX-License-Identifier: MIT
"""Pixtral-style image preprocessing (numpy only: no PIL / cv2 needed for arrays; PIL only to open an image that is not an array yet).

Same arithmetic as mistral_common ImageEncoder: cap the longest side at max_image_size (round(side / ratio)), tokens per side =
(side - 1) // (patch * merge) + 1, resize to tokens * patch * merge with cv2 INTER_CUBIC (re-implemented here, float32, a = -0.75,
border replicate, no antialias), (x / 255 - mean) / std with the CLIP statistics, CHW. Patches are row-major per image, each flattened
in the (C, ph, pw) order of the patch conv weight. The LLM sees, per image row, `w` image tokens + one break token (the last row:
the end token), so n_tokens = rows * (cols + 1).
"""
from __future__ import annotations

import hashlib
import json

import numpy as np

MEAN = np.asarray((0.48145466, 0.4578275, 0.40821073), dtype=np.float32)
STD = np.asarray((0.26862954, 0.26130258, 0.27577711), dtype=np.float32)


def token_grid(width: int, height: int, max_size: int, patch: int, merge: int) -> tuple:
    """(cols, rows) of merged image tokens (mistral_common ImageEncoder._image_to_num_tokens)"""
    w, h = width, height
    ratio = max(h / max_size, w / max_size)
    if ratio > 1:
        w, h = max(round(w / ratio), 1), max(round(h / ratio), 1)
    u = patch * merge
    return (w - 1) // u + 1, (h - 1) // u + 1


def _cubic_axis(n_in: int, n_out: int):
    """cv2 INTER_CUBIC taps of one axis: (index [n_out, 4] clamped, weight [n_out, 4] float32)"""
    A = -0.75
    scale = n_in / n_out
    f = (np.arange(n_out, dtype=np.float64) + 0.5) * scale - 0.5
    s = np.floor(f).astype(np.int64)
    t = (f - s).astype(np.float32)
    w0 = ((A * (t + 1) - 5 * A) * (t + 1) + 8 * A) * (t + 1) - 4 * A
    w1 = ((A + 2) * t - (A + 3)) * t * t + 1
    u = 1 - t
    w2 = ((A + 2) * u - (A + 3)) * u * u + 1
    w3 = 1 - w0 - w1 - w2
    idx = np.clip(s[:, None] + np.arange(-1, 3)[None, :], 0, n_in - 1)
    return idx, np.stack([w0, w1, w2, w3], axis=1).astype(np.float32)


def resize_cubic(a: np.ndarray, new_w: int, new_h: int) -> np.ndarray:
    """a [H, W, C] float32 -> [new_h, new_w, C] float32, cv2.resize(INTER_CUBIC)"""
    H, W = a.shape[:2]
    if (H, W) == (new_h, new_w):
        return a
    ix, wx = _cubic_axis(W, new_w)
    iy, wy = _cubic_axis(H, new_h)
    t = np.sum([a[:, ix[:, k], :] * wx[None, :, k, None] for k in range(4)], axis=0)          # [H, new_w, C]
    return np.sum([t[iy[:, k], :, :] * wy[:, k, None, None] for k in range(4)], axis=0).astype(np.float32)


def to_rgb_array(image) -> np.ndarray:
    """PIL image (any mode; alpha on white) or uint8 array [H, W, 1|3|4] -> uint8 [H, W, 3]"""
    if hasattr(image, "convert"):
        if image.mode == "RGBA" or "transparency" in getattr(image, "info", {}):
            from PIL import Image
            bg = Image.new("RGBA", image.size, "WHITE")
            bg.paste(image.convert("RGBA"), (0, 0), image.convert("RGBA"))
            image = bg
        return np.asarray(image.convert("RGB"), dtype=np.uint8)
    a = np.asarray(image)
    if a.ndim == 2:
        a = a[:, :, None]
    if a.shape[2] == 1:
        a = np.repeat(a, 3, axis=2)
    if a.shape[2] == 4:
        al = a[:, :, 3:4].astype(np.float32) / 255.0
        a = np.rint(a[:, :, :3].astype(np.float32) * al + 255.0 * (1 - al))
    return np.ascontiguousarray(a[:, :, :3]).astype(np.uint8)


def preprocess(image, patch: int, merge: int, max_size: int) -> tuple:
    """-> (pixels float32 [h * w, 3 * patch * patch] (patch grid h x w, row-major), (h, w) patches, (rows, cols) merged tokens)"""
    rgb = to_rgb_array(image)
    cols, rows = token_grid(rgb.shape[1], rgb.shape[0], max_size, patch, merge)
    u = patch * merge
    x = resize_cubic(rgb.astype(np.float32), cols * u, rows * u)
    x = ((x / np.float32(255.0) - MEAN) / STD).transpose(2, 0, 1)                 # [3, H, W]
    h, w = rows * merge, cols * merge
    p = x.reshape(3, h, patch, w, patch).transpose(1, 3, 0, 2, 4)                 # [h, w, 3, ph, pw]
    return np.ascontiguousarray(p.reshape(h * w, 3 * patch * patch), dtype=np.float32), (h, w), (rows, cols)


def prepare(image, vc_identity: bytes, patch: int, merge: int, max_size: int):
    """-> (pixels, (h, w) patches, n_tokens, sha256 digest of the identity + the decoded RGB image) for Prepared(pixels, (1, h, w), n_tokens, digest)"""
    pix, (h, w), (rows, cols) = preprocess(image, patch, merge, max_size)
    raw_img = np.ascontiguousarray(to_rgb_array(image))
    dig = hashlib.sha256(b"pixtral-1" + vc_identity + str(raw_img.shape).encode() + raw_img.tobytes()).digest()
    return pix, (h, w), rows * (cols + 1), dig


def identity(vc: dict) -> bytes:
    return json.dumps({k: vc[k] for k in sorted(vc) if k != "out_hidden_size"}, sort_keys=True, default=str).encode()
