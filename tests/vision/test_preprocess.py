"""WS-V0 step 2: vision/preprocess.py, generic from preprocessor_config.json. Parity with the V1 preprocessing on 3 real images, CPU: the V1
functions (exllamav3 qwen3_vl.preprocess + mm_processing qwen2_smart_resize / common.normalize_image, and tools/mimo/vision.py) are taken
from the V1 source tree unchanged (ast, no import of the V1 package: it compiles its extension) and run next to V2 on the same PIL image.
The V1-tree tests skip without KYOJIN_V1_TREE (CI); the config / resize tests always run."""
import ast
import math
import os
import types

import numpy as np
import pytest

from kyojin_core.vision import VisionError
from kyojin_core.vision import preprocess as P

PIL = pytest.importorskip("PIL.Image")
V1 = os.environ.get("KYOJIN_V1_TREE", "")                                          # a V1 checkout (exllamav3/, tools/mimo/); unset: skip
IMAGES = ["examples/media/cat.png", "examples/media/strawberry.png", "doc/humaneval.png"]
QWEN3VL_PP = {"size": {"longest_edge": 16777216, "shortest_edge": 65536}, "patch_size": 16, "temporal_patch_size": 2, "merge_size": 2,
              "image_mean": [0.5, 0.5, 0.5], "image_std": [0.5, 0.5, 0.5], "image_processor_type": "Qwen2VLImageProcessorFast"}
CAPPED_PP = {**QWEN3VL_PP, "size": {"longest_edge": 200_000, "shortest_edge": 3136}, "patch_size": 14,
             "image_mean": list(P.CLIP_MEAN), "image_std": list(P.CLIP_STD)}


def v1_functions(path, names, ns):
    tree = ast.parse(open(path).read())
    found = {}
    for node in ast.walk(tree):
        if isinstance(node, ast.FunctionDef) and node.name in names and node.name not in found:
            found[node.name] = node
    assert set(found) == set(names), set(names) - set(found)
    mod = ast.Module(body=[found[n] for n in names], type_ignores=[])
    flags = __import__("__future__").annotations.compiler_flag if "from __future__ import annotations" in open(path).read() else 0
    exec(compile(mod, path, "exec", flags=flags, dont_inherit=True), ns)
    return ns


@pytest.fixture(scope="module")
def v1():
    if not V1 or not os.path.isdir(V1):
        pytest.skip("KYOJIN_V1_TREE not set (a V1 source checkout)")
    torch = pytest.importorskip("torch")
    ns = {"np": np, "math": math, "torch": torch, "F": None, "Image": PIL}
    v1_functions(f"{V1}/exllamav3/architecture/mm_processing/common.py", ["convert_to_rgb", "normalize_image"], ns)
    v1_functions(f"{V1}/exllamav3/architecture/mm_processing/qwen2.py", ["qwen2_smart_resize"], ns)
    v1_functions(f"{V1}/exllamav3/architecture/qwen3_vl.py", ["preprocess"], ns)
    mimo = {"np": np, "math": math, "torch": torch, "os": os, "F": None, "IMAGE_MEAN": P.CLIP_MEAN, "IMAGE_STD": P.CLIP_STD,
            "PATCH": 16, "TEMPORAL": 2, "MERGE": 2, "FACTOR": 32, "DEFAULT_MAX_PIXELS": 2_097_152}
    v1_functions(f"{V1}/tools/mimo/vision.py", ["max_pixels", "smart_resize", "preprocess"], mimo)
    return ns, mimo


def v1_qwen3vl(ns, image, pp):
    pp_ns = types.SimpleNamespace(**pp, resample=3, rescale_factor=1 / 255, min_pixels=pp["size"]["shortest_edge"], max_pixels=pp["size"]["longest_edge"])
    self = types.SimpleNamespace(config=types.SimpleNamespace(vision=types.SimpleNamespace(spatial_merge_size=pp["merge_size"]), vision_pp=pp_ns))
    return ns["preprocess"](self, image)


def test_config_from_the_pack_files(tmp_path, monkeypatch):
    c = P.PreprocessConfig.from_dicts(QWEN3VL_PP)
    assert (c.patch_size, c.temporal_patch_size, c.merge_size, c.min_pixels, c.max_pixels, c.factor) == (16, 2, 2, 65536, 16777216, 32)
    assert c.image_mean == (0.5, 0.5, 0.5)
    d = P.PreprocessConfig.from_dicts({"min_pixels": 3136, "max_pixels": 11289600, "temporal_patch_size": 1}, {"patch_size": 14, "spatial_merge_size": 4})
    assert (d.min_pixels, d.max_pixels, d.temporal_patch_size, d.patch_size, d.merge_size) == (3136, 11289600, 1, 14, 4)
    assert d.image_mean == P.CLIP_MEAN                                                  # not in the file: the CLIP default
    (tmp_path / "preprocessor_config.json").write_text(__import__("json").dumps(QWEN3VL_PP))
    assert P.PreprocessConfig.from_pack(str(tmp_path)) == c
    assert P.PreprocessConfig.from_pack(str(tmp_path / "none"), {"patch_size": 16}).patch_size == 16


def test_smart_resize_matches_v1(v1):
    ns, mimo = v1
    for h in (32, 33, 100, 479, 1080, 4000):
        for w in (32, 57, 640, 1920, 3000):
            for mn, mx in ((65536, 16777216), (3136, 200_000), (8192, 2_097_152)):
                assert P.smart_resize(h, w, 32, mn, mx) == ns["qwen2_smart_resize"]((h, w), 32, mn, mx), (h, w, mn, mx)
    for h, w in ((10, 300), (31, 31), (5, 5)):                                        # under the factor: scaled up first (V1 MiMo rule)
        assert P.smart_resize(h, w, 32, 8192, 2_097_152) == mimo["smart_resize"](h, w, 8192, 2_097_152)
    with pytest.raises(VisionError, match="aspect"):
        P.smart_resize(32, 32 * 201, 32, 8192, 10 ** 9)


@pytest.mark.parametrize("name", IMAGES)
@pytest.mark.parametrize("pp", [QWEN3VL_PP, CAPPED_PP], ids=["qwen3vl", "capped"])
def test_pixels_equal_v1_qwen3vl(v1, name, pp):
    ns, _ = v1
    import torch
    img = PIL.open(f"{V1}/{name}")
    ref, size, thw = v1_qwen3vl(ns, img, pp)
    got = P.preprocess(img, P.PreprocessConfig.from_dicts(pp))
    assert got.grid_thw == thw and got.pixels.shape == tuple(ref.shape)
    assert got.n_tokens == thw[0] * thw[1] * thw[2] // 4
    assert torch.equal(torch.from_numpy(got.pixels).half(), ref)                      # V1 hands the tower fp16: bit-equal there


@pytest.mark.parametrize("name", IMAGES)
def test_pixels_equal_v1_mimo(v1, name):
    _, mimo = v1
    img = PIL.open(f"{V1}/{name}")
    ref, thw = mimo["preprocess"](img, 8192, 2_097_152)
    cfg = P.PreprocessConfig(patch_size=16, temporal_patch_size=2, merge_size=2, min_pixels=8192, max_pixels=2_097_152)
    got = P.preprocess(img, cfg)
    assert got.grid_thw == thw
    r = ref.numpy()                                                                    # V1 MiMo divides by 255.0, V1 Qwen and HF multiply by 1/255:
    np.testing.assert_allclose(got.pixels, r, rtol=0, atol=1e-6)                       # at most 1 ulp of float32 apart
    assert np.max(np.abs(got.pixels - r)) <= 2 * np.spacing(np.float32(np.max(np.abs(r))))


def test_alpha_on_white_digest_and_grid():
    a = np.zeros((40, 70, 4), np.uint8)                                                # fully transparent black: white after the alpha rule
    cfg = P.PreprocessConfig(patch_size=2, merge_size=2, min_pixels=16, max_pixels=10 ** 6, do_normalize=False)
    p = P.preprocess(a, cfg)
    np.testing.assert_allclose(p.pixels, 1.0)
    assert p.grid_thw == (1, 20, 36) and p.n_tokens == 20 * 36 // 4 and P.grid(40, 70, cfg) == ((1, 20, 36), 180)
    assert p.digest == P.preprocess(a, cfg).digest
    assert p.digest != P.preprocess(a, P.PreprocessConfig(patch_size=2, merge_size=2, min_pixels=16, max_pixels=10 ** 6)).digest   # config is in the key
    with pytest.raises(VisionError):
        P.preprocess(np.zeros((4, 4)), cfg)


# ---------------------------------------------------------------------------------------------------------- token-budget canvas (GLM-5.x)
GLM_PP = {"image_processor_type": "Glm5NextImageProcessor", "patch_size": 14, "temporal_patch_size": 2, "merge_size": 2,
          "image_mean": list(P.CLIP_MEAN), "image_std": list(P.CLIP_STD), "min_image_tokens": 16, "max_image_tokens": 8000}
# (h, w, min_tokens, max_tokens) -> ((H, W) canvas, (ch, cw) content). The first three are the V1 tower reference grids measured on box
# (V1 a4845bc2, glm_v1_ref.npz: 640x480 -> 644x504, 333x517 -> 336x532, 1024x768 -> 1036x784); the rest from glm5_vision_canvas.
CANVAS = [((480, 640, 16, 8000), ((504, 644), (480, 640))), ((517, 333, 16, 8000), ((532, 336), (517, 333))),
          ((768, 1024, 16, 8000), ((784, 1036), (768, 1024))), ((3000, 4000, 16, 8000), ((2156, 2884), (2156, 2874))),
          ((40, 100, 16, 8000), ((84, 196), (78, 196))), ((5, 300, 16, 8000), ((28, 868), (14, 868))),
          ((1080, 1920, 4, 256), ((336, 588), (330, 588)))]


def _glm(lo=16, hi=8000):
    return P.PreprocessConfig.from_dicts({**GLM_PP, "min_image_tokens": lo, "max_image_tokens": hi})


def test_token_config_and_identity():
    g, q = _glm(), P.PreprocessConfig.from_dicts(QWEN3VL_PP)
    assert (g.min_tokens, g.max_tokens) == (16, 8000) and (q.min_tokens, q.max_tokens) == (0, 0)
    assert b"max_tokens" in g.identity() and _glm(16, 4000).identity() != g.identity() != _glm(8, 8000).identity()
    assert b"tokens" not in q.identity()                                              # pixel-bound configs: identity (and digests) unchanged
    assert P.PreprocessConfig.from_dicts({**GLM_PP, "max_image_tokens": None}).max_tokens == 0


@pytest.mark.parametrize("case,want", CANVAS)
def test_canvas_resize_frozen(case, want):
    h, w, lo, hi = case
    cfg = _glm(lo, hi)
    assert P.canvas_resize(h, w, cfg) == want
    (H, W), _ = want
    assert P.grid(h, w, cfg) == ((1, H // 14, W // 14), (H // 14) * (W // 14) // 4)


def test_canvas_resize_matches_v1(tmp_path):
    if not V1 or not os.path.isdir(V1):
        pytest.skip("KYOJIN_V1_TREE not set (a V1 source checkout)")
    ns = v1_functions(f"{V1}/exllamav3/architecture/mm_processing/glm5_next.py", ["glm5_vision_canvas"], {"math": math})
    for (h, w, lo, hi), _ in CANVAS:
        for hh, ww in ((h, w), (w, h), (h + 13, w + 1)):
            assert P.canvas_resize(hh, ww, _glm(lo, hi))[0] == ns["glm5_vision_canvas"](2, hh, ww, 2, 28, lo, hi)


def test_canvas_resize_matches_transformers():
    """the reference processor's canvas (transformers glm5_next smart_resize, read from its source: the module needs torchvision) and its
    content scale (Glm5NextImageProcessor.resize)"""
    import importlib.util
    spec = importlib.util.find_spec("transformers")
    if spec is None:
        pytest.skip("transformers not installed")
    path = os.path.join(os.path.dirname(spec.origin), "models", "glm5_next", "image_processing_glm5_next.py")
    if not os.path.isfile(path):
        pytest.skip("this transformers has no glm5_next image processor")
    hf = v1_functions(path, ["smart_resize"], {"math": math})["smart_resize"]
    for (h, w, lo, hi), _ in CANVAS:
        for hh, ww in ((h, w), (w, h), (h + 13, w + 1)):
            th, tw = hf(num_frames=2, height=hh, width=ww, temporal_factor=2, factor=28, min_pixels=lo, max_pixels=hi)
            s = min(th / hh, tw / ww)
            if 2 * hh * ww >= 2 * 28 ** 2 * lo:
                s = min(1.0, s)
            assert P.canvas_resize(hh, ww, _glm(lo, hi)) == ((th, tw), (max(1, min(th, math.floor(hh * s))), max(1, min(tw, math.floor(ww * s)))))


def test_canvas_pixels_paste_top_left_on_black_then_normalize():
    rng = np.random.default_rng(0)
    a = rng.integers(0, 256, (40, 100, 3), dtype=np.uint8)
    cfg = _glm()
    p = P.preprocess(a, cfg)
    (H, W), (ch, cw) = P.canvas_resize(40, 100, cfg)
    assert p.grid_thw == (1, H // 14, W // 14) and (H, W, ch, cw) == (84, 196, 78, 196)
    m, gh, gw = 2, H // 14, W // 14                                                      # undo the merge-major patch order -> [H, W, C] frame 0
    img = p.pixels.reshape(gh // m, gw // m, m, m, 3, 2, 14, 14)[..., 0, :, :].transpose(0, 2, 5, 1, 3, 6, 4).reshape(H, W, 3)
    black = (0 - np.array(P.CLIP_MEAN, np.float32)) / np.array(P.CLIP_STD, np.float32)
    np.testing.assert_allclose(img[ch:], np.broadcast_to(black, img[ch:].shape), atol=1e-6)   # the pad is black BEFORE normalize
    ref = np.asarray(PIL.fromarray(a).resize((cw, ch), resample=PIL.Resampling.BICUBIC)).astype(np.float32) / 255
    np.testing.assert_allclose(img[:ch, :cw], (ref - np.array(P.CLIP_MEAN, np.float32)) / np.array(P.CLIP_STD, np.float32), atol=1e-5)
    assert p.digest != P.preprocess(a, _glm(16, 4000)).digest


def test_pixel_bound_config_unchanged():
    """max_tokens 0: the smart_resize path, bit for bit, and the pre-field digest"""
    import hashlib
    import json
    from dataclasses import asdict
    cfg = P.PreprocessConfig(patch_size=2, merge_size=2, min_pixels=16, max_pixels=10 ** 6)
    a = np.random.default_rng(3).integers(0, 256, (37, 61, 3), dtype=np.uint8)
    p = P.preprocess(a, cfg)
    h, w = P.smart_resize(37, 61, 4, 16, 10 ** 6)
    old = {k: v for k, v in asdict(cfg).items()
           if k not in ("min_tokens", "max_tokens", "resize", "pad_fill", "patch_order", "raster_order", "row_newline")}
    src = np.asarray(PIL.fromarray(a))
    assert p.grid_thw == (1, h // 2, w // 2)
    assert p.digest == hashlib.sha256(b"kyojin-pre-1" + json.dumps(old, sort_keys=True).encode() + str(src.shape).encode() + src.tobytes()).digest()
    x = np.asarray(PIL.fromarray(a).resize((w, h), resample=PIL.Resampling.BICUBIC)).astype(np.float32) * np.float32(1 / 255)
    x = (x - np.array(P.CLIP_MEAN, np.float32)) / np.array(P.CLIP_STD, np.float32)
    gh, gw = h // 2, w // 2
    x = np.tile(x.transpose(2, 0, 1)[None], (2, 1, 1, 1)).reshape(1, 2, 3, gh // 2, 2, 2, gw // 2, 2, 2).transpose(0, 3, 6, 4, 7, 2, 1, 5, 8)
    assert np.array_equal(p.pixels, x.reshape(gh * gw, -1))


def test_glm_pack_from_files(tmp_path):
    import json
    (tmp_path / "processor_config.json").write_text(json.dumps({"image_processor": GLM_PP}))
    cfg = P.PreprocessConfig.from_pack(str(tmp_path), {"patch_size": 14, "spatial_merge_size": 2})
    assert (cfg.min_tokens, cfg.max_tokens, cfg.factor) == (16, 8000, 28)
