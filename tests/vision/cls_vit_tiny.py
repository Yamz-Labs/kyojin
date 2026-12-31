"""Tiny CLIP-style vision tower (vision_config.model_type "inkling2_vision", vit_kind cls_layerscale_pairrope_pad) for the HF-golden test:
config, seeded random weights under the PACK key names (as stored in a checkpoint, before transformers' renames), test images, and the
HF processor's pixel layout. Pure numpy: tools/gen_cls_vit_golden.py (torch + transformers) and tests/vision/test_vit_cls_pairrope_hf.py
(mlx) both build the same tower from it."""
from typing import Any

import numpy as np

VC: dict[str, Any] = dict(model_type="inkling2_vision", hidden_size=32, num_hidden_layers=2, num_attention_heads=2, mlp_ratio=2.0, native_patch_size=2,
          adapter_merge_size=2, posemb_grid_size=4, projection_hidden_dim=24, projector_bias=False, text_hidden_size=20, layer_norm_eps=1e-5,
          temporal_patch_size=2)
PP: dict[str, Any] = {"do_convert_rgb": True, "do_normalize": True, "do_rescale": True, "image_mean": [0.5, 0.5, 0.5], "image_std": [0.5, 0.5, 0.5],
      "rescale_factor": 1 / 255, "size": {"height": 4, "width": 4}}
IMAGE_TOKEN, IMAGE_TOKEN_ID = "<|unused_7|>", 7
P = "model.visual"


def weights(seed: int = 0) -> dict:
    """pack key -> float32 array"""
    r = np.random.default_rng(seed)
    H, L, I = VC["hidden_size"], VC["num_hidden_layers"], int(VC["hidden_size"] * VC["mlp_ratio"])
    p, m, g = VC["native_patch_size"], VC["adapter_merge_size"], VC["posemb_grid_size"]
    n = lambda *s, sd=0.2: (r.standard_normal(s) * sd).astype(np.float32)          # noqa: E731
    w = {f"{P}.backbone.embeddings.patch_embedding.weight": n(H, p * p * 3, sd=0.3),
         f"{P}.backbone.embeddings.position_embedding": n(g * g, H, sd=0.5),
         f"{P}.backbone.embeddings.class_embedding": n(H, sd=0.5),
         f"{P}.backbone.embeddings.cls_position_embedding": n(H, sd=0.5),
         f"{P}.backbone.ln_pre.weight": 1 + n(H, sd=0.1), f"{P}.backbone.ln_pre.bias": n(H, sd=0.1),
         f"{P}.proj_in.weight": n(VC["projection_hidden_dim"], m * m * H), f"{P}.proj_out.weight": n(VC["text_hidden_size"], VC["projection_hidden_dim"])}
    for i in range(L):
        b = f"{P}.backbone.layers.{i}"
        for k in ("q_proj", "k_proj", "v_proj", "out_proj"):
            w[f"{b}.self_attn.{k}.weight"], w[f"{b}.self_attn.{k}.bias"] = n(H, H), n(H, sd=0.1)
        w[f"{b}.mlp.c_fc.weight"], w[f"{b}.mlp.c_fc.bias"] = n(I, H), n(I, sd=0.1)
        w[f"{b}.mlp.c_proj.weight"], w[f"{b}.mlp.c_proj.bias"] = n(H, I), n(H, sd=0.1)
        for k in ("ln_1", "ln_2"):
            w[f"{b}.{k}.weight"], w[f"{b}.{k}.bias"] = 1 + n(H, sd=0.1), n(H, sd=0.1)
        w[f"{b}.ls_1.gamma"], w[f"{b}.ls_2.gamma"] = 0.5 + n(H, sd=0.2), 0.5 + n(H, sd=0.2)
    return w


def images(seed: int = 1) -> list:
    """uint8 RGB [H, W, 3]: one padded on both axes and upsampled pos grid, one tall (downsampled pos grid on h)"""
    r = np.random.default_rng(seed)
    return [r.integers(0, 256, (9, 13, 3), dtype=np.uint8), r.integers(0, 256, (30, 7, 3), dtype=np.uint8)]


def hf_pixels(img: np.ndarray) -> tuple:
    """the transformers Inkling2ImageProcessor._preprocess arithmetic (no resize; pad right / bottom with -1 on raw pixels; rescale; normalize;
    one [tile, tile, C] block per LLM token in raster order) -> (pixel_values [tokens, tile, tile, C], (1, rows, cols))"""
    th, tw = PP["size"]["height"], PP["size"]["width"]
    h, w, c = img.shape
    rows, cols = -(-h // th), -(-w // tw)
    a = np.full((c, rows * th, cols * tw), -1.0, np.float32)
    a[:, :h, :w] = img.transpose(2, 0, 1).astype(np.float32)
    mean, std = np.array(PP["image_mean"], np.float32)[:, None, None], np.array(PP["image_std"], np.float32)[:, None, None]
    a = (a * np.float32(PP["rescale_factor"]) - mean) / std
    a = a.reshape(c, rows, th, cols, tw).transpose(1, 3, 2, 4, 0).reshape(rows * cols, th, tw, c)
    return np.ascontiguousarray(a), (1, rows, cols)
