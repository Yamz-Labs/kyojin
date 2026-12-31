"""graph/vision_towers.py, the GLM-5.x-Next kind (VitConfig fields from KINDS["rms_qknorm_swiglu_downsample"], the kind its vision model_type implies): the shared config-driven ViT against an independent spatial reference on a tiny
random pack (CPU): real conv3d patch embed on the canvas image, row-major tokens with explicit (h, w) rope, explicit softmax attention,
real k = s = merge conv2d, then the merger. Checks the merge-major order, the conv-as-linear layouts, the 2D rope, both clamp modes,
the split qkv bias and the token-budget canvas; plus the contract plumbing (vision.load, Prepared, digest)."""
import json
import math

import numpy as np
import pytest

torch = pytest.importorskip("torch")
pytest.importorskip("safetensors")
Image = pytest.importorskip("PIL.Image")
import torch.nn.functional as F  # noqa: E402

from kyojin_core import vision  # noqa: E402
from kyojin_core.vision import token_canvas as TC  # noqa: E402
from kyojin_core.backends.torch_vision.towers import VitTower  # noqa: E402
from kyojin_core.vision.vit_config import KINDS  # noqa: E402

HID, HEADS, DEPTH, INTER, OUT, MINTER, P, T, M, LIM = 32, 4, 2, 48, 40, 56, 2, 2, 2, 0.5
MEAN, STD = [0.48145466, 0.4578275, 0.40821073], [0.26862954, 0.26130258, 0.27577711]


def _pack(tmp_path, fused_qkv=False, seed=0):
    from safetensors.torch import save_file
    g = torch.Generator().manual_seed(seed)

    def r(*s, sc=0.3):
        return (torch.randn(*s, generator=g) * sc)
    V = "model.visual"
    w = {f"{V}.patch_embed.proj.weight": r(HID, 3, T, P, P, sc=0.2), f"{V}.patch_embed.proj.bias": r(HID, sc=0.1),
         f"{V}.post_layernorm.weight": 1 + r(HID, sc=0.1), f"{V}.downsample.weight": r(OUT, HID, M, M, sc=0.1), f"{V}.downsample.bias": r(OUT, sc=0.1),
         f"{V}.merger.proj.weight": r(OUT, OUT, sc=0.2), f"{V}.merger.post_projection_norm.weight": 1 + r(OUT, sc=0.1),
         f"{V}.merger.post_projection_norm.bias": r(OUT, sc=0.1), f"{V}.merger.gate_proj.weight": r(MINTER, OUT),
         f"{V}.merger.up_proj.weight": r(MINTER, OUT), f"{V}.merger.down_proj.weight": r(OUT, MINTER, sc=0.2)}
    for i in range(DEPTH):
        b = f"{V}.blocks.{i}"
        w.update({f"{b}.norm1.weight": 1 + r(HID, sc=0.1), f"{b}.norm2.weight": 1 + r(HID, sc=0.1),
                  f"{b}.attn.q_norm.weight": 1 + r(HID // HEADS, sc=0.1), f"{b}.attn.k_norm.weight": 1 + r(HID // HEADS, sc=0.1),
                  f"{b}.attn.qkv.bias": r(3 * HID, sc=0.5), f"{b}.attn.proj.weight": r(HID, HID, sc=0.2),
                  f"{b}.mlp.gate_proj.weight": r(INTER, HID, sc=0.5), f"{b}.mlp.up_proj.weight": r(INTER, HID, sc=0.5),
                  f"{b}.mlp.down_proj.weight": r(HID, INTER, sc=0.2)})
        qkv = r(3 * HID, HID, sc=0.3)
        if fused_qkv:
            w[f"{b}.attn.qkv.weight"] = qkv
        else:
            for j, n in enumerate("qkv"):
                w[f"{b}.attn.{n}_proj.weight"] = qkv[j * HID:(j + 1) * HID]
    w = {k: v.to(torch.bfloat16 if "norm" in k else torch.float16).contiguous() for k, v in w.items()}
    save_file(w, str(tmp_path / "model.safetensors"))
    (tmp_path / "config.json").write_text(json.dumps({"model_type": "glm5_next", "image_token_id": 77, "vision_config": {
        "model_type": "glm5_next_vision", "depth": DEPTH, "hidden_size": HID, "num_heads": HEADS, "intermediate_size": INTER,
        "out_hidden_size": OUT, "projection_intermediate_size": MINTER, "patch_size": P, "temporal_patch_size": T, "spatial_merge_size": M,
        "rms_norm_eps": 1e-5, "swiglu_limit": LIM, "in_channels": 3, "hidden_act": "silu"}}))
    (tmp_path / "processor_config.json").write_text(json.dumps({"image_processor": {
        "image_processor_type": "Glm5NextImageProcessor", "patch_size": P, "temporal_patch_size": T, "merge_size": M, "image_mean": MEAN,
        "image_std": STD, "min_image_tokens": 4, "max_image_tokens": 12, "do_rescale": True, "do_normalize": True}}))
    return {k: v.float() for k, v in w.items()}


def _rms(x, w, eps=1e-5):
    return x * torch.rsqrt(x.pow(2).mean(-1, keepdim=True) + eps) * w


def _ref(w, img, fused=False):
    """spatial reference: canvas image -> conv3d -> row-major tokens -> blocks -> conv2d merge -> merger"""
    V = "model.visual"
    a = (np.asarray(img).astype(np.float32) / 255 - np.array(MEAN, np.float32)) / np.array(STD, np.float32)
    x = torch.tensor(a).permute(2, 0, 1)[:, None].repeat(1, T, 1, 1)[None]          # [1, C, T, H, W]
    f = F.conv3d(x, w[f"{V}.patch_embed.proj.weight"], w[f"{V}.patch_embed.proj.bias"], stride=(T, P, P))[0, :, 0]   # [hid, gh, gw]
    gh, gw = f.shape[1:]
    h = f.permute(1, 2, 0).reshape(gh * gw, HID)
    hp, wp = torch.arange(gh).repeat_interleave(gw), torch.arange(gw).repeat(gh)
    d = HID // HEADS
    inv = 1.0 / (1e4 ** (torch.arange(0, d // 2, 2, dtype=torch.float32) / (d // 2)))
    ang = torch.cat((hp[:, None] * inv, wp[:, None] * inv), -1)
    cos, sin = torch.cat((ang, ang), -1).cos()[:, None], torch.cat((ang, ang), -1).sin()[:, None]

    def rope(t):
        return t * cos + torch.cat((-t[..., d // 2:], t[..., :d // 2]), -1) * sin
    for i in range(DEPTH):
        b = f"{V}.blocks.{i}"
        y = _rms(h, w[f"{b}.norm1.weight"])
        Wqkv = w[f"{b}.attn.qkv.weight"] if fused else torch.cat([w[f"{b}.attn.{n}_proj.weight"] for n in "qkv"])
        qkv = y @ Wqkv.T + w[f"{b}.attn.qkv.bias"]
        q, k, v = (qkv[:, j * HID:(j + 1) * HID].view(-1, HEADS, d) for j in range(3))
        q, k = rope(_rms(q, w[f"{b}.attn.q_norm.weight"])), rope(_rms(k, w[f"{b}.attn.k_norm.weight"]))
        s = torch.einsum("qhd,khd->hqk", q, k) / math.sqrt(d)
        o = torch.einsum("hqk,khd->qhd", s.softmax(-1), v).reshape(-1, HID)
        h = h + o @ w[f"{b}.attn.proj.weight"].T
        y = _rms(h, w[f"{b}.norm2.weight"])
        g, u = y @ w[f"{b}.mlp.gate_proj.weight"].T, y @ w[f"{b}.mlp.up_proj.weight"].T
        h = h + (F.silu(g.clamp(max=LIM)) * u.clamp(-LIM, LIM)) @ w[f"{b}.mlp.down_proj.weight"].T           # the model's (pre) clamp
    h = _rms(h, w[f"{V}.post_layernorm.weight"])
    grid = h.reshape(gh, gw, HID).permute(2, 0, 1)[None]
    z = F.conv2d(grid, w[f"{V}.downsample.weight"], w[f"{V}.downsample.bias"], stride=M)[0]             # [out, gh/m, gw/m]
    z = z.permute(1, 2, 0).reshape(-1, OUT)
    y = z @ w[f"{V}.merger.proj.weight"].T
    y = F.gelu(F.layer_norm(y, (OUT,), w[f"{V}.merger.post_projection_norm.weight"], w[f"{V}.merger.post_projection_norm.bias"], 1e-6))
    g, u = y @ w[f"{V}.merger.gate_proj.weight"].T, y @ w[f"{V}.merger.up_proj.weight"].T
    return (F.silu(g.clamp(max=LIM)) * u.clamp(-LIM, LIM)) @ w[f"{V}.merger.down_proj.weight"].T              # merger (pre) clamp


def _img(h, w, seed=1):
    return Image.fromarray(np.random.default_rng(seed).integers(0, 256, (h, w, 3), dtype=np.uint8), "RGB")


@pytest.mark.parametrize("fused", [False, True])
@pytest.mark.parametrize("hw", [(9, 13), (30, 18), (8, 8)])
def test_tower_matches_spatial_reference(tmp_path, fused, hw):
    w = _pack(tmp_path, fused_qkv=fused)
    vis = vision.load(str(tmp_path), "cpu", log=lambda *a: None)
    assert vis is not None and vis.image_token_id == 77
    tw = vis.tower
    img = _img(*hw)
    prep = tw.prepare(img)
    (H, W), inner = TC.plan(hw[0], hw[1], T, P * M, 4, 12)
    assert prep.grid_thw == (1, H // P, W // P) and prep.n_tokens == H * W // (P * M) ** 2 and 4 <= prep.n_tokens <= 12
    ref = _ref(w, TC.to_canvas(img, (H, W), inner), fused)
    rows = tw.encode(prep).rows
    assert tw.tower.fallbacks() == 0 and rows.shape == (prep.n_tokens, OUT)
    cos = F.cosine_similarity(rows, ref, -1)
    assert float(cos.min()) > 0.99999 and float((rows - ref).abs().max()) < 1e-5 * float(ref.abs().max())


def test_bias_and_clamps_matter(tmp_path):
    """mutation guards: dropping the qkv bias or swapping a clamp mode moves the rows"""
    import dataclasses
    w = _pack(tmp_path)
    tw = vision.load(str(tmp_path), "cpu", log=lambda *a: None).tower
    img = _img(30, 18)
    prep = tw.prepare(img)
    ref = _ref(w, TC.to_canvas(img, *TC.plan(30, 18, T, P * M, 4, 12)))
    base = tw.tower.cfg
    for ch in ({"qkv_bias_from_fused": False}, {"mlp_clamp": "post"}, {"merger_clamp": "post"}, {"mlp_limit": 0.0}, {"merger_limit": 0.0},
               {"qk_norm": False}, {"merger_act": "gelu"}, {"k_post_norm": ""}):
        tw.tower = VitTower(dataclasses.replace(base, **ch), VitTower.table(str(tmp_path), base.prefix), "cpu")
        r = tw.encode(prep).rows
        assert float((r - ref).abs().max()) > 1e-4 * float(ref.abs().max()), ch


def test_prepare_digest_and_kind_registry(tmp_path):
    _pack(tmp_path)
    tw = vision.load(str(tmp_path), "cpu", log=lambda *a: None).tower
    a, b = _img(30, 18), _img(30, 18, seed=2)
    assert tw.prepare(a).digest == tw.prepare(np.asarray(a)).digest != tw.prepare(b).digest
    import dataclasses
    d0 = tw.prepare(a).digest
    tw.pp = dataclasses.replace(tw.pp, min_tokens=4, max_tokens=11)
    assert tw.prepare(a).digest != d0                                              # the token budget is in the preprocess identity
    assert "rms_qknorm_swiglu_downsample" in KINDS and ("glm5_next_vision", "torch") in vision.towers()
    assert tw.positions([1, 2], []) is None


def test_no_vision_weights_is_none(tmp_path):
    _pack(tmp_path)
    from safetensors.torch import save_file
    save_file({"x": torch.zeros(2)}, str(tmp_path / "model.safetensors"))
    assert vision.load(str(tmp_path), "cpu", log=lambda *a: None) is None


def test_attention_query_blocks_are_exact(tmp_path):
    import dataclasses
    _pack(tmp_path)
    tw = vision.load(str(tmp_path), "cpu", log=lambda *a: None).tower
    prep = tw.prepare(_img(30, 18))
    full = tw.encode(prep).rows
    tw.tower = VitTower(dataclasses.replace(tw.tower.cfg, attn_block=5), VitTower.table(str(tmp_path), tw.tower.cfg.prefix), "cpu")
    assert torch.allclose(tw.encode(prep).rows, full, atol=1e-6)
