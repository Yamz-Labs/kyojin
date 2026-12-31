"""backends/mlx_vision/towers.Rope2dVitTower: the DS4.1 MLX tower behind the contract (grid plan = kyojin-mac's, registry, span rows layout on a tiny random pack)."""
import json

import numpy as np
import pytest

pytest.importorskip("mlx.core")
from kyojin_core.backends.mlx_vision import towers as M  # noqa: E402
from kyojin_core.vision import halfrope_prep as D  # noqa: E402


CFG = D.VisionConfig(hidden=5120, image_token_id=129264)


@pytest.mark.parametrize("size,grid", [((1024, 768), (19, 25)), ((1300, 410), (10, 31)), ((260, 180), (11, 16))])
def test_grid_plan_matches_kyojin_mac(size, grid):
    # (n_llm_h, n_llm_w) kyojin-mac ds41_vision.plan printed for the same three images (kyo_mac/vis, mlx-vlm deepseek_v41 plan_image_grid)
    nh, nw, bh, bw = D.plan_image_grid(size[0], size[1], CFG)
    assert (nh, nw) == grid
    assert D.num_image_tokens(nh, nw) <= CFG.max_image_tokens and bh % CFG.patch == 0 and bw % CFG.patch == 0


def _pack(tmp_path):
    mx = pytest.importorskip("mlx.core")
    dim, heads, inter, hid, p, r = 8, 2, 12, 6, 2, 3
    rng = np.random.default_rng(0)
    w = lambda *s: mx.array(rng.standard_normal(s).astype(np.float32) * 0.2)        # noqa: E731
    t = {"vision.patch_embed.proj.weight": w(dim, 3 * p * p), "vision.patch_embed.proj.bias": w(dim), "vision.norm.weight": w(dim) + 1,
         "aligner.w1.weight": w(hid, dim * r * r), "aligner.w1.bias": w(hid), "aligner.w2.weight": w(hid, hid), "aligner.w2.bias": w(hid),
         "image_start": w(hid), "image_newline": w(hid), "image_end": w(hid), "embed.weight": w(4, hid)}
    pre = "vision.blocks.0."
    t.update({pre + "norm1.weight": w(dim) + 1, pre + "norm2.weight": w(dim) + 1, pre + "attn.wqkv.weight": w(3 * dim, dim), pre + "attn.wqkv.bias": w(3 * dim),
              pre + "attn.wo.weight": w(dim, dim), pre + "attn.wo.bias": w(dim), pre + "mlp.w1.weight": w(2 * inter, dim), pre + "mlp.w2.weight": w(dim, inter)})
    mx.save_safetensors(str(tmp_path / "global.safetensors"), t)
    mx.save_safetensors(str(tmp_path / "layers.0.safetensors"), {"layers.0.x": w(2)})
    cfg = {"hidden_size": hid, "image_token_id": 3, "vision_config": {"model_type": "deepseek_v41_vision", "num_hidden_layers": 1, "hidden_size": dim,
           "num_attention_heads": heads, "intermediate_size": inter, "patch_size": p, "downsample_ratio": r, "min_pixels": 16, "max_image_tokens": 64}}
    (tmp_path / "config.json").write_text(json.dumps(cfg))
    return tmp_path


def test_registry_and_span_rows(tmp_path):
    mx = pytest.importorskip("mlx.core")
    pytest.importorskip("PIL")                                       # the tower's prepare() resizes with PIL
    from kyojin_core import vision as V
    pack = _pack(tmp_path)
    vis = V.load(str(pack), "mlx", log=lambda *a: None)
    assert V.towers().get(("deepseek_v41_vision", "mlx")) is M.Rope2dVitTower
    assert vis is not None and vis.image_token_id == 3 and isinstance(vis.tower, M.Rope2dVitTower)
    assert vis.tower.weights.endswith("global.safetensors")
    img = (np.indices((10, 14)).sum(0)[..., None] * np.array([9, 5, 3]) % 255).astype(np.uint8)   # 14 x 10 px -> vit 5 x 7 -> aligner 2 x 3 (padded)
    plan = vis.plan(img)
    assert plan.prepared.grid_thw == (1, 5, 7) and plan.n_tokens == D.num_image_tokens(2, 3) == 10
    assert plan.prepared.pixels.shape == (35, 12) and plan.prepared.pixels.dtype == np.float32
    rows = vis.rows(plan)
    assert rows.shape == (10, 6)
    t = vis.tower._load()
    r = np.array(rows)
    for i, name in ((0, "image_start"), (4, "image_newline"), (8, "image_newline"), (9, "image_end")):
        assert np.array_equal(r[i], np.array(t[name])), name
    assert np.isfinite(r).all() and not np.allclose(r[1], r[2])
    again = vis.tower.encode(plan.prepared).rows                       # deterministic
    assert np.array_equal(np.array(again), r)
    assert plan.prepared.digest != vis.plan(img[:, ::-1].copy()).prepared.digest
    vis.release()
    assert vis.tower._tower is None


def test_no_tower_without_weights(tmp_path):
    (tmp_path / "config.json").write_text(json.dumps({"hidden_size": 8, "vision_config": {"model_type": "deepseek_v41_vision", "num_hidden_layers": 1}}))
    assert M.Rope2dVitTower.from_pack(str(tmp_path)) is None


def test_torch_leaves_run_the_same_tower(tmp_path, request):
    """the tower is written once (graph/vision_towers.HalfRopeTower): both registered classes give the same rows"""
    pytest.importorskip("torch")
    pytest.importorskip("PIL")
    mx = pytest.importorskip("mlx.core")
    request.addfinalizer(lambda dev=mx.default_device(): mx.set_default_device(dev))
    mx.set_default_device(mx.cpu)                                     # exact fp32 (the Apple GPU matrix unit truncates operands, ~1e-3)
    from kyojin_core import vision as V
    from kyojin_core.backends.torch_vision import towers as TT

    assert V.towers().get(("deepseek_v41_vision", "torch")) is TT.Rope2dVitTower
    pack = str(_pack(tmp_path))
    a, b = M.Rope2dVitTower.from_pack(pack, "mlx"), TT.Rope2dVitTower.from_pack(pack, "cpu")
    img = np.random.default_rng(1).integers(0, 256, (20, 28, 3), dtype=np.uint8)
    pa, pb = a.prepare(img), b.prepare(img)
    assert pa.digest == pb.digest and pa.grid_thw == pb.grid_thw
    x, y = np.asarray(a.encode(pa).rows), b.encode(pb).rows.numpy()
    assert x.shape == y.shape and np.abs(x - y).max() / np.abs(x).max() < 1e-5

