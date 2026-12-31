"""vision/token_canvas.py (token-budget canvas resize): canvas() against the Kyojin 1.x rule copied verbatim below (exllamav3
mm_processing/glm5_next.glm5_vision_canvas, the oracle), content() against the 1.x preprocess content scale, and the pasted canvas."""
import math

import numpy as np
import pytest

from kyojin_core.vision import token_canvas as TC


def v1_canvas(num_frames, height, width, temporal_factor, factor, min_tokens, max_tokens):
    pixels_per_token = temporal_factor * factor ** 2
    min_pixels = min_tokens * pixels_per_token
    max_pixels = max_tokens * pixels_per_token

    def align(value, f):
        return math.ceil(value / f) * f

    aligned_frames = max(temporal_factor, round(num_frames / temporal_factor) * temporal_factor)
    aligned_height = align(height, factor)
    aligned_width = align(width, factor)
    budget = aligned_frames * aligned_height * aligned_width
    if budget < min_pixels:
        scale = math.sqrt(min_pixels / (num_frames * height * width))
        aligned_height = align(max(1, math.ceil(height * scale)), factor)
        aligned_width = align(max(1, math.ceil(width * scale)), factor)
        budget = aligned_frames * aligned_height * aligned_width
    if budget > max_pixels:
        low, high = 1, height
        best_h = best_w = factor
        while low <= high:
            ch = (low + high) // 2
            cw = max(1, math.floor(width * ch / height))
            cand_h, cand_w = align(ch, factor), align(cw, factor)
            if aligned_frames * cand_h * cand_w <= max_pixels:
                best_h, best_w = cand_h, cand_w
                low = ch + 1
            else:
                high = ch - 1
        aligned_height, aligned_width = best_h, best_w
    return aligned_height, aligned_width


def v1_content(h, w, target_h, target_w, tps, factor, min_tokens):
    scale = min(target_h / h, target_w / w)
    if tps * h * w >= tps * factor ** 2 * min_tokens:
        scale = min(1.0, scale)
    return max(1, min(target_h, math.floor(h * scale))), max(1, min(target_w, math.floor(w * scale)))


SIZES = [(1, 1), (5, 300), (28, 28), (56, 57), (100, 40), (480, 640), (517, 333), (768, 1024), (1080, 1920), (3000, 4000), (4000, 30), (12000, 9000)]


@pytest.mark.parametrize("h,w", SIZES)
@pytest.mark.parametrize("lo,hi", [(16, 8000), (4, 256), (64, 64)])
def test_canvas_and_content_match_v1(h, w, lo, hi):
    (H, W), (ch, cw) = TC.plan(h, w, 2, 28, lo, hi)
    assert (H, W) == v1_canvas(2, h, w, 2, 28, lo, hi)
    assert (ch, cw) == v1_content(h, w, H, W, 2, 28, lo)
    assert H % 28 == 0 and W % 28 == 0 and ch <= H and cw <= W
    assert 2 * H * W <= hi * 2 * 28 ** 2 or (H, W) == (28, 28)


def test_video_frames_follow_v1():
    assert TC.canvas(720, 1280, 2, 28, 16, 8000, frames=9) == v1_canvas(9, 720, 1280, 2, 28, 16, 8000)


def test_to_canvas_pastes_top_left_on_black():
    Image = pytest.importorskip("PIL.Image")
    img = Image.fromarray(np.full((40, 100, 3), 200, np.uint8), "RGB")
    (H, W), inner = TC.plan(40, 100, 2, 28, 16, 8000)
    out = np.asarray(TC.to_canvas(img, (H, W), inner))
    ch, cw = inner
    assert out.shape == (H, W, 3) and (out[:ch, :cw] > 150).all()
    assert (out[ch:] == 0).all() and (out[:, cw:] == 0).all()
    assert TC.to_canvas(img, (40, 100), (40, 100)) is img                         # nothing to do: the same object
