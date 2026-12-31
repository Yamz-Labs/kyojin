# SPDX-License-Identifier: MIT
"""Token-budget canvas resize for patch towers whose processor config bounds the image in LLM TOKENS (min_image_tokens / max_image_tokens,
e.g. Glm5NextImageProcessor) instead of pixels (smart_resize). Pure config: no model name. Port of the Kyojin 1.x rule
(exllamav3 mm_processing/glm5_next.glm5_vision_canvas + the content scale of its preprocess):

    (H, W) = canvas(h, w, t, factor, min_tokens, max_tokens)    H, W multiples of factor = patch * merge; one token = t * factor^2 pixels
    (ch, cw) = content(h, w, H, W, t, factor, min_tokens)       the image is scaled by min(H / h, W / w), never up once it meets the min budget
    img = to_canvas(img, (H, W), (ch, cw), resample)            PIL resize to (cw, ch), pasted at (0, 0) on a black (H, W) canvas

The black margin is zero RGB BEFORE rescale / normalize (as V1 and the reference processor)."""
from __future__ import annotations

import math


def _align(v, f):
    return math.ceil(v / f) * f


def canvas(h: int, w: int, t: int, factor: int, min_tokens: int, max_tokens: int, frames: int | None = None) -> tuple:
    """(H, W) of the aligned canvas within the token budget. frames: the frame count (a still image counts t frames, as the reference
    processor resizes with num_frames = temporal_patch_size)."""
    nf = t if frames is None else frames
    per_tok = t * factor ** 2
    lo, hi = min_tokens * per_tok, max_tokens * per_tok
    af = max(t, round(nf / t) * t)
    H, W = _align(h, factor), _align(w, factor)
    if af * H * W < lo:
        s = math.sqrt(lo / (nf * h * w))
        H, W = _align(max(1, math.ceil(h * s)), factor), _align(max(1, math.ceil(w * s)), factor)
    if af * H * W > hi:
        a, b = 1, h
        bh = bw = factor
        while a <= b:
            ch = (a + b) // 2
            cw = max(1, math.floor(w * ch / h))
            ah, aw = _align(ch, factor), _align(cw, factor)
            if af * ah * aw <= hi:
                bh, bw = ah, aw
                a = ch + 1
            else:
                b = ch - 1
        H, W = bh, bw
    return H, W


def content(h: int, w: int, H: int, W: int, t: int, factor: int, min_tokens: int) -> tuple:
    """(ch, cw): the image size inside the canvas (aspect kept; no upscale once t * h * w meets the min budget)"""
    s = min(H / h, W / w)
    if t * h * w >= t * factor ** 2 * min_tokens:
        s = min(1.0, s)
    return max(1, min(H, math.floor(h * s))), max(1, min(W, math.floor(w * s)))


def to_canvas(img, size: tuple, inner: tuple, resample: int = 3):
    """PIL RGB image -> the (H, W) canvas: resized to inner (ch, cw) when it differs, pasted at the top-left on black"""
    from PIL import Image
    (H, W), (ch, cw) = size, inner
    if (cw, ch) != img.size:
        img = img.resize((cw, ch), resample=Image.Resampling(resample))
    if (cw, ch) != (W, H):
        bg = Image.new("RGB", (W, H), (0, 0, 0))
        bg.paste(img, (0, 0))
        img = bg
    return img


def plan(h: int, w: int, t: int, factor: int, min_tokens: int, max_tokens: int) -> tuple:
    """((H, W), (ch, cw)) for a still image"""
    H, W = canvas(h, w, t, factor, min_tokens, max_tokens)
    return (H, W), content(h, w, H, W, t, factor, min_tokens)
