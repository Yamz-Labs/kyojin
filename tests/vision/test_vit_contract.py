"""backends/torch_vision/towers.TorchVitTower on the vision CONTRACT (vision/base.py, the owner): registry, prepare / encode vs transformers, mrope positions
vs transformers get_rope_index. Skipped while the contract is not on this branch."""
import json
import types

import pytest

torch = pytest.importorskip("torch")

pytest.importorskip("transformers")
base = pytest.importorskip("kyojin_core.vision.base")
from transformers.models.qwen3_vl import modeling_qwen3_vl as HF   # noqa: E402

from kyojin_core.backends.torch_vision import towers as V              # noqa: E402
from test_vit_tower import VC, cos_rows, hf_tower, run_hf, table   # noqa: E402



def contract_pack(tmp_path, vc=VC, mrope=True):
    from safetensors.torch import save_file
    m = hf_tower(vc)
    save_file({k: v.contiguous() for k, v in table(m).items()}, str(tmp_path / "model.safetensors"))
    tc = {"rope_parameters": {"mrope_section": [2, 1, 1], "mrope_interleaved": True}} if mrope else {"rope_theta": 1e6}
    (tmp_path / "config.json").write_text(json.dumps({"vision_config": vc, "image_token_id": 9, "text_config": tc}))
    (tmp_path / "preprocessor_config.json").write_text(json.dumps({
        "size": {"shortest_edge": 16 * 16, "longest_edge": 48 * 48}, "patch_size": 4, "temporal_patch_size": 2, "merge_size": 2,
        "image_mean": [0.5, 0.5, 0.5], "image_std": [0.5, 0.5, 0.5], "image_processor_type": "Qwen2VLImageProcessorFast"}))
    return m


def test_contract_tower_prepare_encode_positions(tmp_path):
    import numpy as np
    m = contract_pack(tmp_path)
    assert isinstance(base.towers().get(("qwen3_vl", "torch")), type) and base.towers()[("qwen3_vl", "torch")] is V.TorchVitTower
    tw = V.TorchVitTower.from_pack(str(tmp_path), "cpu")
    assert isinstance(tw, base.VisionTower) and tw.image_token_id == 9 and tw.deepstack_layers == (0, 1)
    img = (np.random.default_rng(3).random((24, 40, 3)) * 255).astype(np.uint8)
    pr = tw.prepare(img)
    t, h, w = pr.grid_thw
    assert t == 1 and pr.n_tokens == h * w // 4 and pr.pixels.shape == (h * w, 96)
    out = tw.encode(pr)
    ref, ref_ds = run_hf(m, torch.as_tensor(pr.pixels), pr.grid_thw)
    assert out.rows.shape == (pr.n_tokens, 80) and cos_rows(out.rows, ref).min() > 0.99999
    assert out.deepstack_layers == (0, 1) and len(out.deepstack) == 2 and cos_rows(out.deepstack[1], ref_ds[1]).min() > 0.99999
    plan = types.SimpleNamespace(grid_thw=pr.grid_thw, n_tokens=pr.n_tokens)
    spans = [types.SimpleNamespace(start=4, plan=plan, end=4 + pr.n_tokens)]
    pos, delta = tw.positions([0] * (4 + pr.n_tokens + 3), spans)
    lh, lw = h // 2, w // 2
    assert pos.shape == (3, 4 + pr.n_tokens + 3) and pos[:, 3].tolist() == [3, 3, 3]
    assert pos[:, 4].tolist() == [4, 4, 4] and pos[:, 4 + pr.n_tokens - 1].tolist() == [4, 4 + lh - 1, 4 + lw - 1]
    assert pos[0, -1] == 4 + max(lh, lw) + 2 and delta == int(pos.max()) + 1 - pos.shape[1]


def test_contract_no_mrope_no_weights(tmp_path):
    contract_pack(tmp_path, mrope=False)
    tw = V.TorchVitTower.from_pack(str(tmp_path), "cpu")
    assert tw.positions([1, 2, 3], []) is None
    (tmp_path / "model.safetensors").unlink()
    from safetensors.torch import save_file
    save_file({"model.language_model.x": torch.zeros(2)}, str(tmp_path / "model.safetensors"))
    assert V.TorchVitTower.from_pack(str(tmp_path), "cpu") is None             # vision_config but no tower weights


def test_mrope_positions_match_transformers_get_rope_index():
    fake = types.SimpleNamespace(config=types.SimpleNamespace(vision_config=types.SimpleNamespace(spatial_merge_size=2), image_token_id=9,
                                                              video_token_id=8, vision_start_token_id=7))
    fake.get_vision_position_ids = types.MethodType(HF.Qwen3VLModel.get_vision_position_ids, fake)
    ids = [1, 2, 3, 7] + [9] * 6 + [6, 1, 2, 7] + [9] * 6 + [6, 1, 2, 3, 4]
    tt = [1 if t == 9 else 0 for t in ids]
    pos, delta = HF.Qwen3VLModel.get_rope_index(fake, torch.tensor([ids]), torch.tensor([tt]), image_grid_thw=torch.tensor([[1, 4, 6], [1, 6, 4]]))
    from kyojin_core.vision.mrope import rope_index
    mine, d2 = rope_index(len(ids), [(4, (1, 4, 6)), (14, (1, 6, 4))], 2)
    assert (pos[:, 0].numpy() == mine).all() and int(delta) == d2
