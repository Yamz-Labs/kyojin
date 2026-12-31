"""The CLIP-style vit_kind (cls_layerscale_pairrope_pad: class row, layer scale, interleaved-pair axial rope, half-pixel pos grid, no-norm
merger, pad preprocess) of the generic ViT on BOTH backends (backends/*_vision/towers.py) against the transformers reference model (the
MODEL is the truth source): a tiny seeded tower (tests/vision/cls_vit_tiny.py) saved as a pack under its checkpoint key names, loaded through
vision.load, its pixels and merged rows compared to tests/data/cls_vit_tiny_golden.npz (tools/gen_cls_vit_golden.py: transformers on CPU).
torch and MLX each meet the same oracle at cos >= 0.9999, so they agree with each other. Plus the backend-free pieces: config aliases,
traits, image token lookup, preprocess identity, rope / pos-grid helpers."""
import json
import os
import struct

import numpy as np
import pytest

from tests.vision import cls_vit_tiny as T

GOLD = os.path.join(os.path.dirname(os.path.dirname(__file__)), "data", "cls_vit_tiny_golden.npz")
BACKENDS = {"mlx": ("mlx.core", "mlx"), "torch": ("torch", "cpu")}
COS_MIN = 0.9999
ATOL = {"torch": 1e-4, "mlx": 1e-4}                                  # the kind computes exact fp32 (VitConfig.compute): max |row - reference|.
                                                                      # The exact vs tanh GELU gap is ~1e-3 here, under what the cos bound sees


def _save_safetensors(path, arrays):
    """f32 safetensors without a framework (the test runs in torch-only and mlx-only venvs)"""
    head, off, blobs = {}, 0, []
    for k, v in arrays.items():
        b = np.ascontiguousarray(v, np.float32).tobytes()
        head[k] = {"dtype": "F32", "shape": list(v.shape), "data_offsets": [off, off + len(b)]}
        off += len(b)
        blobs.append(b)
    h = json.dumps(head).encode()
    h += b" " * (-len(h) % 8)
    with open(path, "wb") as fh:
        fh.write(struct.pack("<Q", len(h)) + h + b"".join(blobs))


def _pack(tmp_path):
    (tmp_path / "config.json").write_text(json.dumps({"model_type": "inkling2", "vision_config": T.VC, "text_config": {"hidden_size": 20}}))
    (tmp_path / "processor_config.json").write_text(json.dumps({"image_processor": T.PP, "image_token": T.IMAGE_TOKEN}))
    (tmp_path / "tokenizer.json").write_text(json.dumps({"added_tokens": [{"id": T.IMAGE_TOKEN_ID, "content": T.IMAGE_TOKEN}],
                                                         "model": {"vocab": {}}}))
    _save_safetensors(str(tmp_path / "model.safetensors"), T.weights())
    return str(tmp_path)


def _load(tmp_path, backend):
    mod, device = BACKENDS[backend]
    pytest.importorskip(mod)
    from kyojin_core import vision
    pack = _pack(tmp_path)
    v = vision.load(pack, device, log=lambda m: None)
    assert v is not None and v.image_token_id == T.IMAGE_TOKEN_ID
    return v, pack


def _rows(x):
    if hasattr(x, "detach"):                                          # torch
        return x.detach().float().cpu().numpy()
    return np.asarray(x, np.float32)


def _hf_to_patches(px):
    """HF pixel_values [tokens, m*p, m*p, C] -> the contract's patches [tokens * m * m, C * p * p] (merge-group order, channels first)"""
    m, p = T.VC["adapter_merge_size"], T.VC["native_patch_size"]
    return px.reshape(-1, m, p, m, p, 3).transpose(0, 1, 3, 5, 2, 4).reshape(-1, 3 * p * p)


def _cos(a, b):
    a, b = np.asarray(a, np.float64), np.asarray(b, np.float64)
    return (a * b).sum(-1) / (np.linalg.norm(a, axis=-1) * np.linalg.norm(b, axis=-1))


@pytest.fixture(scope="module")
def gold():
    return np.load(GOLD)


@pytest.mark.parametrize("backend", list(BACKENDS))
def test_pixels_and_rows_match_transformers(tmp_path, gold, backend):
    Image = pytest.importorskip("PIL.Image")
    v, _ = _load(tmp_path, backend)
    for i, img in enumerate(T.images()):
        prep = v.tower.prepare(Image.fromarray(img))
        hp = gold[f"pixels{i}"]
        np.testing.assert_allclose(prep.pixels, _hf_to_patches(hp), atol=1e-6)
        assert prep.n_tokens == hp.shape[0] == gold[f"rows{i}"].shape[0]
        rows = _rows(v.tower.encode(prep).rows)
        assert rows.shape == gold[f"rows{i}"].shape
        c = _cos(rows, gold[f"rows{i}"])
        assert c.min() >= COS_MIN, (backend, i, c.min())
        if backend in ATOL:
            assert np.abs(rows - gold[f"rows{i}"]).max() <= ATOL[backend], (backend, i)
    # the reference over both images in one call == each image alone: every image has its own class row and attention span
    np.testing.assert_allclose(gold["rows_both"], np.concatenate([gold["rows0"], gold["rows1"]]), atol=1e-5)


@pytest.mark.parametrize("backend", list(BACKENDS))
def test_variant_points_are_live(tmp_path, gold, backend):
    """turning any variant point back to the Qwen default moves the rows away from the reference (the test above is not vacuous)"""
    Image = pytest.importorskip("PIL.Image")

    from kyojin_core.vision.vit_config import VitConfig
    v, pack = _load(tmp_path, backend)
    prep = v.tower.prepare(Image.fromarray(T.images()[0]))
    if backend == "mlx":
        from kyojin_core.backends.mlx_vision import towers as M
        tbl, make, px = M.MlxVitTower.table(pack, "model.visual"), M.MlxVitTower, prep.pixels
    else:
        import torch

        from kyojin_core.backends.torch_vision import towers as M
        tbl, make, px = M.VitTower.table(pack, "model.visual"), M.VitTower, torch.as_tensor(prep.pixels)
    for over in (dict(k_cls=""), dict(k_ls1="", k_ls2=""), dict(rope_style="halves_hw"), dict(pos_interp="linspace")):
        rows, _ = make(VitConfig.from_hf(T.VC, **over), tbl).encode(px, prep.grid_thw)
        assert _cos(_rows(rows), gold["rows0"]).min() < COS_MIN, (backend, over)
    if backend in ATOL:                                               # tanh GELU instead of the exact one: caught by the tight bound
        rows, _ = make(VitConfig.from_hf(T.VC, act="gelu_pytorch_tanh"), tbl).encode(px, prep.grid_thw)
        assert np.abs(_rows(rows) - gold["rows0"]).max() > ATOL[backend]


def test_mm_split_is_exact_fp32():
    """mlx_vision/towers._mm_split: fp32 products to ~1e-6 even where the matrix unit truncates fp32 operands (plain fp32 there: ~1e-3)"""
    mx = pytest.importorskip("mlx.core")
    from kyojin_core.backends.mlx_vision import towers as M
    r = np.random.default_rng(0)
    a, b = r.standard_normal((37, 256)).astype(np.float32), r.standard_normal((96, 256)).astype(np.float32)
    ref = a.astype(np.float64) @ b.T.astype(np.float64)
    got = np.asarray(M._mm_split(mx.array(a), mx.array(b)))
    assert np.abs(got - ref).max() / np.abs(ref).max() < 1e-5
    h = np.asarray(M._hi(mx.array(a))).view(np.uint32)
    assert not (h & 0x1FFF).any()                                     # hi keeps <= 10 mantissa bits: exact in the matrix unit


def test_split_attention_tiles_do_not_change_rows(tmp_path, monkeypatch):
    """f32_split attention runs in query tiles bounded by graph.vision._SCORE_ELEMS: forcing one-row tiles gives the same rows"""
    pytest.importorskip("mlx.core")
    Image = pytest.importorskip("PIL.Image")

    from kyojin_core.backends.mlx_vision import towers as M
    from kyojin_core.vision.vit_config import VitConfig
    v, pack = _load(tmp_path, "mlx")
    prep = v.tower.prepare(Image.fromarray(T.images()[1]))
    tw = M.MlxVitTower(VitConfig.from_hf(T.VC), M.MlxVitTower.table(pack, "model.visual"))
    whole = _rows(tw.encode(prep.pixels, prep.grid_thw)[0])
    monkeypatch.setattr("kyojin_core.graph.vision._SCORE_ELEMS", 1)
    np.testing.assert_allclose(_rows(tw.encode(prep.pixels, prep.grid_thw)[0]), whole, atol=1e-5)


def test_config_from_aliases_and_traits():
    from kyojin_core.vision.vit_config import VitConfig, canonical
    c = VitConfig.from_hf(T.VC)
    assert (c.hidden, c.heads, c.depth, c.intermediate, c.out_hidden) == (32, 2, 2, 64, 20)
    assert (c.patch, c.spatial_merge, c.temporal_patch, c.num_pos_emb, c.eps) == (2, 2, 1, 16, 1e-5)
    assert (c.act, c.merger_act, c.rope_style, c.rope_pos_base, c.pp_resize, c.pp_pad_fill) == ("gelu_exact", "", "pairs_wh", 1, "pad", -1.0)
    assert (c.compute, c.pp_max_pixels) == ("f32_split", 2560 * 2560)
    assert VitConfig.from_hf({**T.VC, "hidden_act": "quick_gelu"}).act == "quick_gelu"   # the config's hidden_act wins over the traits row
    qwen = {"hidden_size": 8, "num_heads": 2, "depth": 1, "intermediate_size": 16, "out_hidden_size": 8, "patch_size": 2,
            "temporal_patch_size": 2, "spatial_merge_size": 2}
    assert canonical(qwen) is qwen                                    # the Qwen spellings are already canonical: nothing added


def test_image_token_from_processor_config(tmp_path):
    from kyojin_core.vision.base import image_token_id
    (tmp_path / "processor_config.json").write_text(json.dumps({"image_token": T.IMAGE_TOKEN}))
    (tmp_path / "tokenizer.json").write_text(json.dumps({"added_tokens": [{"id": 3, "content": "<x>"}], "model": {"vocab": {T.IMAGE_TOKEN: 9}}}))
    assert image_token_id(str(tmp_path), {}) == 9                     # vocab entry
    assert image_token_id(str(tmp_path), {"image_token_id": 5}) == 5  # config.json wins
    assert image_token_id(str(tmp_path), {"text_config": {"image_token_id": 6}}) == 6
    (tmp_path / "processor_config.json").write_text("{}")
    assert image_token_id(str(tmp_path), {}) is None


def test_preprocess_identity_unchanged_for_smart_resize():
    """the pad fields stay out of the identity of every smart-resize config: prefix-cache keys of the other packs do not move"""
    from kyojin_core.vision.preprocess import PreprocessConfig
    d = json.loads(PreprocessConfig().identity())
    assert "resize" not in d and "pad_fill" not in d
    assert "resize" in json.loads(PreprocessConfig(resize="pad", pad_fill=-1.0).identity())


def _v1_capped(h, w, align, cap):
    """V1 kyojin_mlx ink2_vision.capped (the shipped MLX port), verbatim arithmetic"""
    import math
    if -(-w // align) * align * (-(-h // align) * align) <= cap:
        return h, w
    s = math.sqrt(cap / (w * h))
    nw, nh = max(align, int(w * s) // align * align), max(align, int(h * s) // align * align)
    while nw * nh > cap:
        if nw >= nh:
            nw -= align
        else:
            nh -= align
    return nh, nw


@pytest.mark.parametrize("h,w", [(9, 13), (40, 40), (3000, 2000), (2600, 2600), (5000, 300), (300, 9000), (1, 1)])
def test_pad_preprocess_cap_is_v1(h, w):
    from kyojin_core.vision.preprocess import PreprocessConfig, pad_target
    c = PreprocessConfig(patch_size=20, merge_size=2, resize="pad", max_pixels=2560 * 2560)
    (H, W), (ch, cw) = pad_target(h, w, c)
    assert (ch, cw) == _v1_capped(h, w, 40, 2560 * 2560)
    assert H % 40 == 0 and W % 40 == 0 and H * W <= 2560 * 2560 and (H - ch) < 40 and (W - cw) < 40


def test_rope_rows_pairs_layout():
    from kyojin_core.vision.vit_math import rope_rows_np
    D, th = 16, 10000.0
    r = rope_rows_np((1, 2, 4), D, 2, th, "pairs_wh", base=1, cls=True)
    assert r.shape == (1 + 8, D)
    assert not r[0].any()                                              # the class row sits at (0, 0)
    inv = 1.0 / th ** (np.arange(0, D // 2, 2, dtype=np.float32) / (D // 2))
    row, col = 0 + 1, 1 + 1                                            # 2nd patch in merge-group order = (0, 1), 1-based
    np.testing.assert_allclose(r[2], np.repeat(np.concatenate([col * inv, row * inv]), 2), rtol=1e-6)


def test_rope_rows_halves_is_the_old_layout():
    """the default style reproduces the Qwen angles both towers used before (bit for bit)"""
    from kyojin_core.vision.vit_math import rope_rows_np
    got = rope_rows_np((2, 4, 6), 16, 2, 10000.0)
    from kyojin_core.vision.vit_common import rope_angles_merge_np
    a = rope_angles_merge_np((2, 4, 6), 16, 2, 10000.0)
    np.testing.assert_array_equal(got, np.concatenate([a, a], -1))


def _interp_ref(tab, side, h, w):
    """F.interpolate(mode="bilinear", align_corners=False) of a [side, side, D] table to [h, w, D], written out"""
    def axis(n):
        s = np.maximum((np.arange(n) + 0.5) * side / n - 0.5, 0)
        i0 = np.minimum(np.floor(s).astype(int), side - 1)
        return i0, np.minimum(i0 + 1, side - 1), s - i0
    h0, h1, dh = axis(h)
    w0, w1, dw = axis(w)
    return ((1 - dh)[:, None, None] * ((1 - dw)[None, :, None] * tab[h0][:, w0] + dw[None, :, None] * tab[h0][:, w1])
            + dh[:, None, None] * ((1 - dw)[None, :, None] * tab[h1][:, w0] + dw[None, :, None] * tab[h1][:, w1]))


@pytest.mark.parametrize("h,w", [(6, 8), (16, 4), (2, 2)])
def test_half_pixel_pos_grid_is_f_interpolate(h, w):
    side, D, m = 4, 3, 2
    tab = np.random.default_rng(0).standard_normal((side * side, D)).astype(np.float32)
    ref = _interp_ref(tab.reshape(side, side, D), side, h, w)
    ref = ref.reshape(h // m, m, w // m, m, D).transpose(0, 2, 1, 3, 4).reshape(-1, D)   # merge-group order
    from kyojin_core.graph import vision as GV
    from kyojin_core.graph.ops import get_ops
    got = {}
    for fw, mod in (("mlx", "mlx.core"), ("torch", "torch")):
        try:
            lib = __import__(mod, fromlist=["x"])
        except ImportError:
            continue
        arr = lib.array(tab) if fw == "mlx" else lib.from_numpy(tab)
        got[fw] = np.asarray(GV.pos_interp(get_ops(fw), arr, (1, h, w), m, "half_pixel"))
    if not got:
        pytest.skip("neither torch nor mlx")
    for k, g in got.items():
        np.testing.assert_allclose(g, ref, rtol=1e-5, atol=1e-6, err_msg=k)
