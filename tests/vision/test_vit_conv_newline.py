# SPDX-License-Identifier: MIT
"""The `nope_conv_newline` tower row on CPU: grid resample as F.interpolate with the (n + 0.1) / side scale, conv merger + newline rows,
token counts, and the hy4 chat family keeping image parts when a tower is served."""
import dataclasses

import numpy as np
import pytest

torch = pytest.importorskip("torch")

from kyojin_core.vision.preprocess import PreprocessConfig, grid, preprocess
from kyojin_core.vision.vit_config import VitConfig
from kyojin_core.vision.vit_math import src_coords

VC = {"model_type": "hy_v4_flash", "hidden_size": 8, "num_attention_heads": 2, "num_hidden_layers": 0, "intermediate_size": 12,
      "out_hidden_size": 10, "patch_size": 16, "temporal_patch_size": 1, "spatial_merge_size": 2, "rms_norm_eps": 1e-5, "hidden_act": "gelu"}


def test_the_model_type_names_the_tower_row():
    cfg = VitConfig.from_hf(VC)
    assert (cfg.merger, cfg.rope_style, cfg.act, cfg.pos_skip, cfg.prefix) == ("conv_newline", "none", "gelu_exact", 1, "vit")


@pytest.mark.parametrize("n", [2, 26, 40, 126])
def test_resample_coordinates_match_interpolate(n):
    x = torch.arange(128.0).reshape(1, 1, 128, 1)
    ref = torch.nn.functional.interpolate(x, scale_factor=((n + 0.1) / 128, 1.0), mode="bilinear", align_corners=False)[0, 0, :, 0]
    np.testing.assert_allclose(np.minimum(src_coords(n, 128, "half_pixel_offset"), 127), ref.numpy(), atol=2e-5)


def test_rows_end_with_a_newline_token():
    cfg = VitConfig.from_hf(VC)
    pp = PreprocessConfig.for_tower(".", VC, cfg)
    assert pp.raster_order and pp.row_newline
    (t, h, w), n = grid(416, 640, pp)
    assert (h, w, n) == (26, 40, 13 * 21)
    from PIL import Image
    assert preprocess(Image.new("RGB", (640, 416)), pp).n_tokens == n


def test_tower_forward_matches_torch_reference():
    from kyojin_core.backends.torch_vision.towers import VitTower
    g = torch.Generator().manual_seed(0)
    r = lambda *s: torch.randn(*s, generator=g) * 0.2
    w = {"vit.embeddings.patch_embedding.weight": r(8, 3, 16, 16), "vit.embeddings.patch_embedding.bias": r(8),
         "vit.embeddings.position_embedding.weight": r(17, 8), "vit.perceive.norm.weight": torch.ones(8),
         "vit.perceive.proj.0.weight": r(32, 8, 2, 2), "vit.perceive.proj.0.bias": r(32), "vit.perceive.proj.2.weight": r(10, 32, 1, 1),
         "vit.perceive.proj.2.bias": r(10), "vit.perceive.image_newline": r(10)}
    tw = VitTower(dataclasses.replace(VitConfig.from_hf(VC), compute="f32"), w, "cpu")
    px = r(2 * 6, 768)
    got, _ = tw.encode(px, (1, 2, 6))
    F = torch.nn.functional
    x = F.conv2d(px.reshape(-1, 3, 16, 16), w["vit.embeddings.patch_embedding.weight"], w["vit.embeddings.patch_embedding.bias"], stride=16)
    table = w["vit.embeddings.position_embedding.weight"][1:].reshape(1, 4, 4, 8).permute(0, 3, 1, 2)
    pos = F.interpolate(table, scale_factor=(2.1 / 4, 6.1 / 4), mode="bilinear", align_corners=False)
    x = x.reshape(12, 8) + pos.permute(0, 2, 3, 1).reshape(12, 8)
    x = F.rms_norm(x, (8,), w["vit.perceive.norm.weight"], 1e-5) if hasattr(F, "rms_norm") else x * (x.pow(2).mean(-1, keepdim=True) + 1e-5).sqrt().reciprocal()
    y = x.reshape(1, 2, 6, 8).permute(0, 3, 1, 2)
    y = F.gelu(F.conv2d(y, w["vit.perceive.proj.0.weight"], w["vit.perceive.proj.0.bias"], stride=2))
    y = F.conv2d(y, w["vit.perceive.proj.2.weight"], w["vit.perceive.proj.2.bias"])
    y = torch.cat((y, w["vit.perceive.image_newline"].reshape(1, 10, 1, 1).expand(1, 10, 1, 1)), -1).flatten(2)[0].t()
    torch.testing.assert_close(torch.as_tensor(np.asarray(got)).float(), y, atol=1e-4, rtol=1e-4)


def test_hy4_family_keeps_images_only_with_a_tower(tmp_path):
    from kyojin_core.chat.glm import Hy4Family
    tpl = ("{% for m in messages %}{% if m.content is string %}{{ m.content }}{% else %}{% for p in m.content %}"
           "{% if p.type in ['image', 'image_url'] %}<img>{% else %}{{ p.text }}{% endif %}{% endfor %}{% endif %}{% endfor %}")
    fam = Hy4Family(None, str(tmp_path), template=tpl)
    body = {"messages": [{"role": "user", "content": [{"type": "image_url", "image_url": {"url": "data:,"}}, {"type": "text", "text": "hi"}]}]}
    assert "<img>" not in fam.render(body).prompt
    fam.vision = object()
    r = fam.render(body)
    assert "<img>hi" in r.prompt and len(r.images) == 1


def test_image_rows_take_no_ngram_residual():
    from types import SimpleNamespace

    from kyojin_core.vision.graph_hook import ngram_wraps
    ex = SimpleNamespace(g=SimpleNamespace(nodes=[SimpleNamespace(id="l1.engram", block="engram"), SimpleNamespace(id="embed", block="embed")]))
    wraps = ngram_wraps(ex, [SimpleNamespace(start=11, end=13)], 10, 4)
    assert list(wraps) == ["l1.engram"]
    x = torch.zeros(4, 2)
    y = wraps["l1.engram"](lambda t: t.add_(1), [x], {})          # an in-place block
    assert y[:, 0].tolist() == [1.0, 0.0, 0.0, 1.0]
    tail = wraps["l1.engram"](lambda t: t + 1, [torch.zeros(2, 2)], {})     # a node that sees the last rows of the chunk only
    assert tail[:, 0].tolist() == [0.0, 1.0]
