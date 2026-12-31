# SPDX-License-Identifier: MIT
"""A GGUF model whose CLIP-style tower (vit_kind cls_layerscale_pairrope_pad) sits in a llama.cpp mmproj file (clip.vision.projector_type
"inkling2v": class row, split q / k / v, layer scale, conv-shaped patch weight, 2-linear merger mm.1 / mm.2) serves images through
vision/mmproj.py: the tiny seeded tower of tests/vision/cls_vit_tiny.py written in the mmproj layout gives the same pixels and rows as the
same tower read from a safetensors pack (bitwise) and meets the transformers golden."""
import numpy as np
import pytest

from tests.vision import cls_vit_tiny as T
from tests.vision.test_vit_cls_pairrope_hf import BACKENDS, COS_MIN, GOLD, _cos, _hf_to_patches, _pack, _rows
from tests.weights.synth import write_gguf

IMG_ID = 7
P = T.P + "."


def _gguf_name(key):
    """pack key -> the llama.cpp mmproj tensor name (the converter's layout, written independently of mmproj_names.py)"""
    k = key[len(P):]
    fixed = {"backbone.embeddings.patch_embedding.weight": "v.patch_embd.weight", "backbone.embeddings.position_embedding": "v.position_embd.weight",
             "backbone.embeddings.class_embedding": "v.class_embd", "backbone.embeddings.cls_position_embedding": "v.class_position_embd.weight",
             "backbone.ln_pre.weight": "v.pre_ln.weight", "backbone.ln_pre.bias": "v.pre_ln.bias", "proj_in.weight": "mm.1.weight",
             "proj_out.weight": "mm.2.weight"}
    if k in fixed:
        return fixed[k]
    _, _, i, rest = k.split(".", 3)
    sub = {"self_attn.q_proj": "attn_q", "self_attn.k_proj": "attn_k", "self_attn.v_proj": "attn_v", "self_attn.out_proj": "attn_out",
           "mlp.c_fc": "ffn_up", "mlp.c_proj": "ffn_down", "ln_1": "ln1", "ln_2": "ln2", "ls_1.gamma": "ls1.weight", "ls_2.gamma": "ls2.weight"}
    for a, b in sub.items():
        if rest == a or rest.startswith(a + "."):
            return f"v.blk.{i}.{b}{rest[len(a):]}"
    raise KeyError(key)


def _gguf_pack(d):
    vc, p = T.VC, T.VC["native_patch_size"]
    H = vc["hidden_size"]
    tensors = []
    for k, a in T.weights().items():
        if k.endswith("patch_embedding.weight"):                     # Linear over [p, p, C] -> Conv2d [out, C, p, p], as llama.cpp stores it
            a = a.reshape(H, p, p, 3).transpose(0, 3, 1, 2)
        a = np.ascontiguousarray(a, np.float32)
        tensors.append((_gguf_name(k), list(reversed(a.shape)), 0, a.tobytes()))
    kv = {"general.architecture": "clip", "general.type": "mmproj", "clip.has_vision_encoder": True, "clip.vision.projector_type": "inkling2v",
          "clip.vision.projection_dim": vc["text_hidden_size"], "clip.vision.patch_size": p, "clip.vision.embedding_length": H,
          "clip.vision.feed_forward_length": int(H * vc["mlp_ratio"]), "clip.vision.block_count": vc["num_hidden_layers"],
          "clip.vision.attention.head_count": vc["num_attention_heads"], "clip.vision.image_mean": T.PP["image_mean"],
          "clip.vision.image_std": T.PP["image_std"], "clip.vision.attention.layer_norm_epsilon": vc["layer_norm_eps"],
          "clip.vision.spatial_merge_size": vc["adapter_merge_size"]}
    write_gguf(str(d / "mmproj-F16.gguf"), kv, tensors)
    toks = [f"<|unused_{i}|>" for i in range(16)]
    toks[IMG_ID] = "<|content_image|>"
    write_gguf(str(d / "model-Q8_0.gguf"), {"general.architecture": "inkling2", "tokenizer.ggml.tokens": toks}, [])
    return str(d)


def _towers(tmp_path, backend):
    mod, device = BACKENDS[backend]
    pytest.importorskip(mod)
    from kyojin_core import vision
    (tmp_path / "st").mkdir()
    (tmp_path / "gg").mkdir()
    st = vision.load(_pack(tmp_path / "st"), device, log=lambda m: None)
    gg = vision.load(_gguf_pack(tmp_path / "gg"), device, log=lambda m: None)
    assert st is not None and gg is not None
    return st, gg


def test_config_and_names(tmp_path):
    from kyojin_core.vision import mmproj
    pack = _gguf_pack(tmp_path)
    cfg = mmproj.pack_config(pack)
    vc = cfg["vision_config"]
    assert cfg["image_token_id"] == IMG_ID and "text_config" not in cfg
    assert vc["model_type"] == vc["vit_kind"] == "cls_layerscale_pairrope_pad" and vc["hidden_act"] == "gelu_exact" and vc["temporal_patch_size"] == 1
    assert (vc["depth"], vc["num_heads"], vc["out_hidden_size"], vc["num_position_embeddings"]) == (2, 2, 20, 16)
    tbl = mmproj.MmprojTable(pack, T.P, lambda a: a)
    assert sorted(tbl.where) == sorted(T.weights())                  # every mmproj tensor lands on the pack key the tower reads, none left over


@pytest.mark.parametrize("backend", list(BACKENDS))
def test_rows_match_safetensors_and_transformers(tmp_path, backend):
    Image = pytest.importorskip("PIL.Image")
    gold = np.load(GOLD)
    st, gg = _towers(tmp_path, backend)
    assert gg.image_token_id == IMG_ID
    for i, img in enumerate(T.images()):
        a, b = st.tower.prepare(Image.fromarray(img)), gg.tower.prepare(Image.fromarray(img))
        np.testing.assert_array_equal(b.pixels, a.pixels)
        np.testing.assert_allclose(b.pixels, _hf_to_patches(gold[f"pixels{i}"]), atol=1e-6)
        ra, rb = _rows(st.tower.encode(a).rows), _rows(gg.tower.encode(b).rows)
        np.testing.assert_array_equal(rb, ra)                         # same weights, same tower: bitwise
        assert _cos(rb, gold[f"rows{i}"]).min() >= COS_MIN
