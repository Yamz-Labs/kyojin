"""backends/mlx_vision/towers.MlxVitTower (the Mac twin of the torch VitTower): index math in numpy, a random tiny pack end to end on mlx (Qwen layout with
DeepStack taps, non-square grid), and, where torch is installed, row-for-row agreement with the torch tower on the same weights (only runs where both mlx and torch import)."""
import json

import numpy as np
import pytest

mx = pytest.importorskip("mlx.core")

from kyojin_core.vision import base, vit_common as VC_  # noqa: E402
from kyojin_core.vision.vit_config import VitConfig  # noqa: E402
from kyojin_core.backends.mlx_vision import towers as M  # noqa: E402

VC = dict(depth=3, hidden_size=64, intermediate_size=96, num_heads=4, out_hidden_size=80, patch_size=4, temporal_patch_size=2,
          spatial_merge_size=2, num_position_embeddings=16, deepstack_visual_indexes=[0, 2], in_channels=3,
          hidden_act="gelu_pytorch_tanh", model_type="qwen3_vl")


def _pack(tmp_path, vc=VC, seed=0):
    rng = np.random.RandomState(seed)
    H, I, O, P = vc["hidden_size"], vc["intermediate_size"], vc["out_hidden_size"], "model.visual"
    k = vc["in_channels"] * vc["temporal_patch_size"] * vc["patch_size"] ** 2
    w = {}

    def lin(key, o, i):
        w[f"{key}.weight"] = rng.randn(o, i).astype(np.float32) * 0.08
        w[f"{key}.bias"] = rng.randn(o).astype(np.float32) * 0.1

    def norm(key, d):
        w[f"{key}.weight"] = 1.0 + rng.randn(d).astype(np.float32) * 0.1
        w[f"{key}.bias"] = rng.randn(d).astype(np.float32) * 0.1
    w[f"{P}.patch_embed.proj.weight"] = rng.randn(H, vc["in_channels"], vc["temporal_patch_size"], vc["patch_size"], vc["patch_size"]).astype(np.float32) * 0.08
    w[f"{P}.patch_embed.proj.bias"] = rng.randn(H).astype(np.float32) * 0.1
    w[f"{P}.pos_embed.weight"] = rng.randn(vc["num_position_embeddings"], H).astype(np.float32) * 0.1
    for i in range(vc["depth"]):
        b = f"{P}.blocks.{i}"
        norm(f"{b}.norm1", H), norm(f"{b}.norm2", H)
        lin(f"{b}.attn.qkv", 3 * H, H), lin(f"{b}.attn.proj", H, H)
        lin(f"{b}.mlp.linear_fc1", I, H), lin(f"{b}.mlp.linear_fc2", H, I)
    m = vc["spatial_merge_size"] ** 2
    for key, post in [(f"{P}.merger", False)] + [(f"{P}.deepstack_merger_list.{j}", True) for j in range(len(vc["deepstack_visual_indexes"]))]:
        norm(f"{key}.norm", H * m if post else H)
        lin(f"{key}.linear_fc1", H * m, H * m), lin(f"{key}.linear_fc2", O, H * m)
    mx.save_safetensors(str(tmp_path / "model.safetensors"), {k_: mx.array(v) for k_, v in w.items()})
    json.dump({"model_type": "qwen3_vl", "image_token_id": 7, "vision_config": vc, "text_config": {"hidden_size": O}},
              open(tmp_path / "config.json", "w"))
    return k


def test_registered_for_mlx_and_torch_names():
    base.import_towers()
    for kind in ("qwen3_vl", "qwen3_5_vision", "qwen4_exp"):
        assert base.towers()[(kind, "mlx")] is M.MlxVitContractTower


def test_pos_embed_idx_is_a_partition_of_unity_and_exact_on_the_table_grid():
    idx, wts = VC_.pos_embed_idx_np(16, (1, 4, 4), 2)
    assert np.allclose(sum(wts), 1.0)
    table = np.arange(16, dtype=np.float32)[:, None]
    pe = sum(table[i] * w[:, None] for i, w in zip(idx, wts))[:, 0]
    # a grid equal to the table side reproduces the table, only reordered into merge groups
    assert sorted(pe.tolist()) == list(range(16))
    assert pe[:4].tolist() == [0, 1, 4, 5]


def test_rope_angles_shape_and_origin():
    a = VC_.rope_angles_merge_np((1, 4, 6), 16, 2, 10000.0)
    assert a.shape == (24, 8)
    assert np.allclose(a[0], 0.0)                       # patch (0, 0)


def test_tiny_tower_end_to_end(tmp_path):
    k = _pack(tmp_path)
    base.import_towers()
    tw = base.towers()[("qwen3_vl", "mlx")].from_pack(str(tmp_path), "mlx")
    assert tw is not None and tw.image_token_id == 7 and tw.deepstack_layers == (0, 1)
    grid = (1, 6, 4)
    x = np.random.RandomState(1).randn(24, k).astype(np.float32)
    rows, deep = tw._load().encode(x, grid)
    assert rows.shape == (6, 80) and len(deep) == 2 and all(d.shape == (6, 80) for d in deep)
    assert np.isfinite(np.array(rows)).all()
    torch = pytest.importorskip("torch")
    from kyojin_core.backends.torch_vision import towers as V
    cfg = VitConfig.from_hf(json.loads((tmp_path / "config.json").read_text())["vision_config"])
    tt = V.VitTower(cfg, V.VitTower.table(str(tmp_path), cfg.prefix), "cpu")
    r2, d2 = tt.encode(torch.tensor(x), grid)
    a, b = np.array(rows), r2.numpy()
    assert np.linalg.norm(a - b) / np.linalg.norm(b) < 5e-3
    for u, v in zip(deep, d2):
        assert np.linalg.norm(np.array(u) - v.numpy()) / np.linalg.norm(v.numpy()) < 5e-3
