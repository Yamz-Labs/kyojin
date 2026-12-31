# SPDX-License-Identifier: MIT
import json
import struct

import pytest

from kyojin_core.add import wire
from kyojin_core.graph import builders
from kyojin_core.server import graph_engine as GE


def _write_fake_st(path, keys):
    hdr = json.dumps({k: {"dtype": "F16", "shape": [1], "data_offsets": [0, 2]} for k in keys}).encode()
    path.write_bytes(struct.pack("<Q", len(hdr)) + hdr + b"\x00\x00")


def test_hf_llama_dense_gqa_builder_and_tensors_none():
    cfg = {
        "model_type": "llama",
        "hidden_size": 7168,
        "intermediate_size": 22016,
        "num_hidden_layers": 2,
        "num_attention_heads": 56,
        "num_key_value_heads": None,
        "head_dim": 128,
        "rms_norm_eps": None,
        "num_experts_per_tok": None,
        "vocab_size": 166912,
        "tie_word_embeddings": True,
    }
    g = builders.build(cfg)
    assert g.model_type == "llama"
    # Llama with tensors=None must NOT emit unweighted q_norm/k_norm, must default rope_theta=10000, and tie head to embed
    assert not any(n.id.endswith(".qn") for n in g.nodes)
    qr = next(n for n in g.nodes if n.id == "l0.qr")
    assert qr.params["dims"] == 128 and qr.params["base"] == 10000.0
    head = next(n for n in g.nodes if n.id == "head")
    assert head.weights["weight"] == "embed.weight"

    # Mistral sliding_window propagated
    mcfg = dict(cfg, model_type="mistral", sliding_window=4096)
    gm = builders.build(mcfg)
    assert gm.states["kv0"]["window"] == 4096
    assert next(n for n in gm.nodes if n.id == "l0.attn").params["window"] == 4096

    # Nested text_config with llama routes to HF builder cleanly
    nested = {"model_type": "llama", "text_config": dict(cfg, rope_theta=120000000)}
    gn = builders.build(nested)
    assert next(n for n in gn.nodes if n.id == "l0.qr").params["base"] == 120000000.0


def test_gguf_llama_still_uses_gguf_builder():
    cfg = {
        "model_type": "llama",
        "block_count": 1,
        "embedding_length": 256,
        "attention.layer_norm_rms_epsilon": 1e-5,
        "attention.head_count": 4,
        "attention.head_count_kv": 2,
        "vocab_size": 1000,
    }
    g = builders.build(cfg, tensors={"token_embd.weight", "output_norm.weight", "output.weight"})
    assert any(n.weights.get("table") == "token_embd.weight" for n in g.nodes)


def test_family_for_maps_qwen3_qwen2_mistral_to_llama():
    assert wire.family_for("qwen3") == "llama"
    assert wire.family_for("qwen2") == "llama"
    assert wire.family_for("mistral") == "llama"
    assert wire.family_for("llama") == "llama"
    assert wire.family_for("qwen3_moe") == "qwen3moe"
    assert wire.family_for("qwen3_5") == "qwen3_5"


def test_backend_row_exl3_detection_and_no_false_positives(tmp_path, monkeypatch):
    torch = pytest.importorskip("torch")
    monkeypatch.setattr(torch.version, "hip", None, raising=False)         # a CUDA build behind the cuda device
    # qwen3_5 matches qwen3_5 (norm_bias=1.0), including hyphen/dot spelling
    r35 = GE.backend_row("qwen3.5", "cuda", config={"format": "safetensors", "raw": {}})
    assert r35 is not None and r35[0] == "exl3_gdn_gqa" and r35[3]["norm_bias"] == 1.0

    # Non-EXL3 quant_method with "bits" must NOT match EXL3-only row
    (tmp_path / "quantization_config.json").write_text(json.dumps({"quant_method": "gptq", "bits": 4}))
    assert GE.backend_row("llama", "cuda", config={"format": "safetensors", "raw": {}}, pack=str(tmp_path)) is None
    assert GE.backend_row("llama", "cuda") is None  # config=None rejected for EXL3-only rows

    # Single-shard EXL3 safetensors (no index, no quantization_config.json) detected via header
    d2 = tmp_path / "single_exl3"
    d2.mkdir()
    st = d2 / "model.safetensors"
    _write_fake_st(st, ["model.layers.0.self_attn.q_proj.trellis"])
    r_dir = GE.backend_row("qwen3", "cuda", config={"format": "safetensors", "raw": {}}, pack=str(d2))
    r_file = GE.backend_row("qwen3", "cuda", config={"format": "safetensors", "raw": {}}, pack=str(st))
    assert r_dir is not None and r_dir[0] == "exl3_gdn_gqa" and r_dir[3]["norm_bias"] == 0.0
    assert r_file is not None and r_file[0] == "exl3_gdn_gqa"
