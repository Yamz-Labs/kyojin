"""Pixtral tower (Mistral 5 / NemoChonk image input): CPU oracle = a direct transcription of the reference vision code (complex 2D rope,
F.unfold patch merge, VisionLanguageAdapter) on random weights, vs the tower; Mistral-format pack config; contract plumbing."""
import json
import math

import numpy as np
import pytest

torch = pytest.importorskip("torch")
import torch.nn.functional as F  # noqa: E402

from kyojin_core import vision  # noqa: E402
from kyojin_core.vision import params_json, pixtral_prep  # noqa: E402
from kyojin_core.backends.torch_vision.towers import PixtralTower  # noqa: E402

D, L, HEADS, INTER, PATCH, MERGE, MAXSZ, DIM, VOCAB = 32, 2, 2, 48, 4, 2, 64, 24, 40
IMG, BRK, END = 10, 12, 13

VENC = {"image_token_id": IMG, "image_break_token_id": BRK, "image_end_token_id": END, "intermediate_size": INTER, "num_hidden_layers": L,
        "num_attention_heads": HEADS, "mm_projector_id": "patch_merge", "spatial_merge_size": MERGE, "hidden_size": D, "num_channels": 3,
        "image_size": MAXSZ, "max_image_size": MAXSZ, "patch_size": PATCH, "rope_theta": 10000.0, "add_pre_mm_projector_layer_norm": True,
        "adapter_bias": False, "projector_gelu_tanh_approximate": True}


def _weights(seed=0):
    g = torch.Generator().manual_seed(seed)

    def r(*s, scale=0.1):
        return torch.randn(*s, generator=g) * scale

    w = {"vision_encoder.patch_conv.weight": r(D, 3, PATCH, PATCH), "vision_encoder.ln_pre.weight": 1 + r(D),
         "pre_mm_projector_norm.weight": 1 + r(D), "patch_merger.merging_layer.weight": r(D, D * MERGE * MERGE),
         "vision_language_adapter.w_in.weight": r(DIM, D), "vision_language_adapter.w_out.weight": r(DIM, DIM),
         "tok_embeddings.weight": r(VOCAB, DIM, scale=1.0)}
    for i in range(L):
        b = f"vision_encoder.transformer.layers.{i}."
        for n in ("wq", "wk", "wv", "wo"):
            w[b + f"attention.{n}.weight"] = r(D, D)
        w[b + "attention_norm.weight"], w[b + "ffn_norm.weight"] = 1 + r(D), 1 + r(D)
        w[b + "feed_forward.w1.weight"], w[b + "feed_forward.w3.weight"] = r(INTER, D), r(INTER, D)
        w[b + "feed_forward.w2.weight"] = r(D, INTER)
    return w


def _pack(tmp_path, w=None, prefix=""):
    from safetensors.torch import save_file
    w = _weights() if w is None else w
    save_file({prefix + k: v.to(torch.bfloat16).contiguous() for k, v in w.items()}, str(tmp_path / "consolidated-00001-of-00001.safetensors"))
    (tmp_path / "consolidated.safetensors.index.json").write_text(json.dumps(
        {"weight_map": {prefix + k: "consolidated-00001-of-00001.safetensors" for k in w}}))
    (tmp_path / "params.json").write_text(json.dumps({"dim": DIM, "norm_eps": 1e-5, "vision_encoder": VENC}))
    return str(tmp_path)


# ---- direct transcription of the reference (vLLM pixtral.py) ---------------------------------------------------------------------
def _ref_rms(x, w, eps=1e-5):
    xf = x.float()
    return (xf * torch.rsqrt(xf.pow(2).mean(-1, keepdim=True) + eps)).to(x.dtype) * w


def _ref_freqs_cis_2d(dim, height, width, theta):
    freqs = 1.0 / (theta ** (torch.arange(0, dim, 2).float() / dim))
    h, w = torch.arange(height), torch.arange(width)
    fh, fw = torch.outer(h, freqs[::2]).float(), torch.outer(w, freqs[1::2]).float()
    f2 = torch.cat([fh[:, None, :].repeat(1, width, 1), fw[None, :, :].repeat(height, 1, 1)], dim=-1)
    return torch.polar(torch.ones_like(f2), f2)


def _ref_encode(w, patches, gh, gw):
    """patches [N, 3*p*p] float32, grid gh x gw -> [N / m^2, DIM]"""
    hd = D // HEADS
    x = _ref_rms(patches @ w["vision_encoder.patch_conv.weight"].reshape(D, -1).T, w["vision_encoder.ln_pre.weight"])[None]
    fc = _ref_freqs_cis_2d(hd, MAXSZ // PATCH, MAXSZ // PATCH, 10000.0)
    pos = np.indices((gh, gw)).reshape(2, -1).T
    freqs = fc[pos[:, 0], pos[:, 1]][None, :, None, :]
    for i in range(L):
        b = f"vision_encoder.transformer.layers.{i}."
        h = _ref_rms(x, w[b + "attention_norm.weight"])
        q, k, v = (h @ w[b + f"attention.{n}.weight"].T for n in ("wq", "wk", "wv"))
        q, k, v = (t.reshape(1, -1, HEADS, hd) for t in (q, k, v))
        q = torch.view_as_real(torch.view_as_complex(q.float().reshape(*q.shape[:-1], -1, 2)) * freqs).flatten(3)
        k = torch.view_as_real(torch.view_as_complex(k.float().reshape(*k.shape[:-1], -1, 2)) * freqs).flatten(3)
        att = F.scaled_dot_product_attention(q.transpose(1, 2), k.transpose(1, 2), v.transpose(1, 2))
        x = x + att.transpose(1, 2).reshape(1, -1, D) @ w[b + "attention.wo.weight"].T
        h = _ref_rms(x, w[b + "ffn_norm.weight"])
        x = x + (F.silu(h @ w[b + "feed_forward.w1.weight"].T) * (h @ w[b + "feed_forward.w3.weight"].T)) @ w[b + "feed_forward.w2.weight"].T
    x = _ref_rms(x[0], w["pre_mm_projector_norm.weight"])
    grid = x.view(gh, gw, D).permute(2, 0, 1)[None]                                  # 1 x d x h x w
    sub = F.unfold(grid, kernel_size=MERGE, stride=MERGE).view(1, D, MERGE, MERGE, -1)[0]
    x = sub.reshape(-1, sub.shape[-1]).t() @ w["patch_merger.merging_layer.weight"].T
    return F.gelu(x @ w["vision_language_adapter.w_in.weight"].T, approximate="tanh") @ w["vision_language_adapter.w_out.weight"].T


def _bf16(w):
    return {k: v.to(torch.bfloat16).float() for k, v in w.items()}


def _image(h, w, seed=1):
    return (np.random.default_rng(seed).random((h, w, 3)) * 255).astype(np.uint8)


@pytest.mark.parametrize("hw", [(16, 16), (24, 40), (64, 8), (30, 50)])
def test_tower_matches_reference(tmp_path, hw):
    w = _bf16(_weights())
    tower = PixtralTower.from_pack(_pack(tmp_path), "cpu")
    assert tower is not None and tower.image_token_id == IMG
    prep = tower.prepare(_image(*hw))
    _, gh, gw = prep.grid_thw
    ref = _ref_encode(w, torch.as_tensor(prep.pixels), gh, gw)
    got = tower.encode(prep).rows
    rows, cols = gh // MERGE, gw // MERGE
    assert got.shape == (rows * (cols + 1), DIM) == (prep.n_tokens, DIM)
    g = got.reshape(rows, cols + 1, DIM)
    assert torch.allclose(g[:, :cols].reshape(-1, DIM), ref, atol=2e-4, rtol=2e-4), float((g[:, :cols].reshape(-1, DIM) - ref).abs().max())
    emb = w["tok_embeddings.weight"]
    assert torch.equal(g[:-1, cols], emb[BRK].expand(rows - 1, DIM)) and torch.equal(g[-1, cols], emb[END])


def test_prefixed_names_and_projection_aliases(tmp_path):
    w = _weights()
    alias = {k.replace("vision_language_adapter.w_in.", "vision_language_projection.0.").replace("vision_language_adapter.w_out.", "vision_language_projection.2."): v
             for k, v in w.items()}
    t = PixtralTower.from_pack(_pack(tmp_path, alias, prefix="mm_embeddings."), "cpu")
    assert t is not None
    assert t.encode(t.prepare(_image(16, 16))).rows.shape[0] == 2 * 3


def test_pack_config_from_params(tmp_path):
    _pack(tmp_path)
    cfg = vision.base.pack_config(str(tmp_path))
    vc = cfg["vision_config"]
    assert cfg["image_token_id"] == IMG and vc["model_type"] == "pixtral_mistral" and vc["out_hidden_size"] == DIM
    assert vision.base.image_token_id(str(tmp_path)) == IMG


def test_pack_without_image_tower_has_none(tmp_path):
    (tmp_path / "params.json").write_text(json.dumps({"dim": 8}))
    assert params_json.pack_config(str(tmp_path)) == {}
    assert vision.load(str(tmp_path), "cpu") is None


def test_unfinished_shard_is_no_tower(tmp_path):
    _pack(tmp_path)
    (tmp_path / "consolidated-00001-of-00001.safetensors").write_bytes(b"\0" * 64)         # preallocated, no header yet
    assert PixtralTower.from_pack(str(tmp_path), "cpu") is None


def test_contract_plan_expand_overlay(tmp_path):
    v = vision.load(_pack(tmp_path), "cpu")
    assert v is not None and v.image_token_id == IMG
    plan = v.plan(_image(24, 40))
    assert plan.n_tokens == 3 * (5 + 1)
    ids, spans = v.expand([1, IMG, 2, IMG, 3], [plan, v.plan(_image(16, 16))])
    assert len(ids) == 3 + plan.n_tokens + v.plan(_image(16, 16)).n_tokens and spans[0].start == 1
    assert v.real_ids(ids)[1] == IMG and ids[1] >= vision.VID_BASE
    rows = v.rows(plan)
    assert rows.shape == (plan.n_tokens, DIM)
    h = torch.zeros(len(ids), DIM)
    out = vision.overlay(h, spans, 0)
    assert torch.equal(out[1:1 + plan.n_tokens], rows) and float(out[0].abs().sum()) == 0.0


# ---- preprocessing ---------------------------------------------------------------------------------------------------------------
@pytest.mark.parametrize("wh,grid", [((100, 60), (4, 3)), ((28, 28), (1, 1)), ((1541, 700), (55, 25)), ((2000, 3000), (37, 55)), ((29, 1), (2, 1))])
def test_token_grid_mistral_common(wh, grid):
    assert pixtral_prep.token_grid(*wh, 1540, 14, 2) == grid


def test_preprocess_layout_and_normalisation():
    a = np.zeros((28, 56, 3), np.uint8)
    a[:, :, 0] = 255
    pix, (h, w), (rows, cols) = pixtral_prep.preprocess(a, 14, 2, 1540)
    assert (h, w, rows, cols) == (2, 4, 1, 2) and pix.shape == (8, 3 * 14 * 14)
    c0 = pix.reshape(8, 3, 14, 14)
    assert np.allclose(c0[:, 0], (1 - pixtral_prep.MEAN[0]) / pixtral_prep.STD[0], atol=1e-5)
    assert np.allclose(c0[:, 1], (0 - pixtral_prep.MEAN[1]) / pixtral_prep.STD[1], atol=1e-5)


def test_preprocess_patch_order():
    a = np.arange(28 * 28 * 3).reshape(28, 28, 3).astype(np.uint8)
    pix, (h, w), _ = pixtral_prep.preprocess(a, 14, 2, 1540)
    x = ((a.astype(np.float32) / 255 - pixtral_prep.MEAN) / pixtral_prep.STD)
    assert (h, w) == (2, 2) and np.allclose(pix[1].reshape(3, 14, 14), x[:14, 14:].transpose(2, 0, 1), atol=1e-6)         # patch 1 = row 0, col 1
    assert np.allclose(pix[2].reshape(3, 14, 14), x[14:, :14].transpose(2, 0, 1), atol=1e-6)


def test_rgba_composites_on_white():
    a = np.zeros((14, 14, 4), np.uint8)
    rgb = pixtral_prep.to_rgb_array(a)
    assert rgb.shape == (14, 14, 3) and (rgb == 255).all()


def test_wire_sets_family_vision(tmp_path):
    class Fam: vision = None
    class Eng: pass
    fam, eng = Fam(), Eng()
    assert vision.wire(fam, eng, _pack(tmp_path), "cpu", log=lambda m: None) is None
    assert fam.vision is not None and eng.vision_ok and fam.vision.image_token_id == IMG


def test_plan_from_png_bytes(tmp_path):
    Image = pytest.importorskip("PIL.Image")
    import io
    v = vision.load(_pack(tmp_path), "cpu")
    buf = io.BytesIO()
    Image.fromarray(_image(24, 40)).save(buf, format="PNG")
    p = v.plan(buf.getvalue())
    assert p.n_tokens == 3 * (5 + 1) and p.grid_thw == (1, 6, 10)
    assert v.plan(buf.getvalue()) is p                                                  # the plan LRU
