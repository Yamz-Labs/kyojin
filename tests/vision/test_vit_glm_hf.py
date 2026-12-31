"""GLM-5.x-Next vision kind of the shared ViT (vision/vit.py) against the transformers reference Glm5NextVisionModel (the MODEL is the truth
source, not V1): a tiny random tower with every bias set (fused qkv + bias, attn proj bias, MLP biases, patch / downsample bias) is saved
as a pack, loaded through vision.load, and its rows compared to the HF pooler_output on the same patches. Per-row cos >= 0.99999."""
import json

import numpy as np
import pytest

torch = pytest.importorskip("torch")
pytest.importorskip("safetensors")
Image = pytest.importorskip("PIL.Image")
glm = pytest.importorskip("transformers.models.glm5_next.modeling_glm5_next")
cfgmod = pytest.importorskip("transformers.models.glm5_next.configuration_glm5_next")
import torch.nn.functional as F  # noqa: E402

from kyojin_core import vision  # noqa: E402

VC = dict(depth=2, hidden_size=32, num_heads=4, intermediate_size=48, out_hidden_size=40, projection_intermediate_size=56, patch_size=2,
          temporal_patch_size=2, spatial_merge_size=2, in_channels=3, swiglu_limit=0.5, hidden_act="silu", rms_norm_eps=1e-5,
          attention_bias=True, rope_parameters={"rope_type": "axial", "rope_theta": 10000.0})
MEAN, STD = [0.48145466, 0.4578275, 0.40821073], [0.26862954, 0.26130258, 0.27577711]


def _hf_pack(tmp_path, seed=0):
    from safetensors.torch import save_file
    torch.manual_seed(seed)
    c = cfgmod.Glm5NextVisionConfig(**VC)
    c._attn_implementation = "eager"
    m = glm.Glm5NextVisionModel(c).eval()
    with torch.no_grad():
        for n, p in m.named_parameters():
            p.copy_(torch.randn_like(p) * (0.1 if p.dim() == 1 else 0.3) + (1.0 if "norm" in n and n.endswith("weight") else 0.0))
    sd = {f"model.visual.{k}": v.detach().contiguous() for k, v in m.state_dict().items()}
    save_file(sd, str(tmp_path / "model.safetensors"))
    vc = dict(VC, model_type="glm5_next_vision")
    vc.pop("rope_parameters")
    (tmp_path / "config.json").write_text(json.dumps({"model_type": "glm5_next", "image_token_id": 77, "vision_config": vc}))
    (tmp_path / "processor_config.json").write_text(json.dumps({"image_processor": {
        "image_processor_type": "Glm5NextImageProcessor", "patch_size": 2, "temporal_patch_size": 2, "merge_size": 2, "image_mean": MEAN,
        "image_std": STD, "min_image_tokens": 4, "max_image_tokens": 40}}))
    return m


@pytest.mark.parametrize("hw", [(9, 13), (30, 18), (40, 64)])
def test_glm_tower_matches_transformers(tmp_path, hw):
    m = _hf_pack(tmp_path)
    tw = vision.load(str(tmp_path), "cpu", log=lambda *a: None).tower
    img = Image.fromarray(np.random.default_rng(1).integers(0, 256, (*hw, 3), dtype=np.uint8), "RGB")
    prep = tw.prepare(img)
    with torch.no_grad():
        ref = m(torch.as_tensor(prep.pixels), torch.tensor([prep.grid_thw])).pooler_output.float()
    rows = tw.encode(prep).rows
    assert rows.shape == ref.shape == (prep.n_tokens, VC["out_hidden_size"])
    cos = F.cosine_similarity(rows, ref, -1)
    assert float(cos.min()) > 0.99999, float(cos.min())
    assert float((rows - ref).abs().max()) < 1e-4 * float(ref.abs().max())
