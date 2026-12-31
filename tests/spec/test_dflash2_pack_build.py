"""CPU tests for tools/dflash2_pack_build.py (Q8_0 DF2P pack writer)."""
import hashlib
import importlib.util
import json
import struct
from pathlib import Path

import numpy as np
import pytest

from kyojin_core.spec.dflash2_pack import DFlash2Pack, dequant_block

ROOT = Path(__file__).resolve().parents[2]


def _tool():
    spec = importlib.util.spec_from_file_location("dflash2_pack_build", ROOT / "tools" / "dflash2_pack_build.py")
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


CFG = {
    "hidden_size": 64,
    "vocab_size": 32,
    "num_hidden_layers": 1,
    "intermediate_size": 128,
    "num_attention_heads": 2,
    "num_key_value_heads": 1,
    "head_dim": 32,
    "sliding_window": 16,
    "rope_theta": 10000,
    "rms_norm_eps": 1e-6,
    "dflash_config": {
        "block_size": 4,
        "target_layer_ids": [0],
        "mask_token_id": 1,
        "conv_kernel_size": 2,
        "conv_group_size": 16,
        "selector_rank": 8,
        "selector_top_k": 2,
    },
}


def _shapes():
    s = {
        "fc.weight": (64, 64),
        "hidden_norm.weight": (64,),
        "norm.weight": (64,),
        "layers.0.self_attn.q_proj.weight": (64, 64),
        "layers.0.self_attn.k_proj.weight": (32, 64),
        "layers.0.self_attn.v_proj.weight": (32, 64),
        "layers.0.self_attn.o_proj.weight": (64, 64),
        "layers.0.mlp.gate_proj.weight": (128, 64),
        "layers.0.mlp.up_proj.weight": (128, 64),
        "layers.0.mlp.down_proj.weight": (64, 128),
        "layers.0.attention_conv.kernel_projection.weight": (16, 64),
        "layers.0.mlp_conv.kernel_projection.weight": (16, 64),
        "layers.0.input_layernorm.weight": (64,),
        "layers.0.post_attention_layernorm.weight": (64,),
        "layers.0.self_attn.q_norm.weight": (32,),
        "layers.0.self_attn.k_norm.weight": (32,),
        "layers.0.attention_conv.base_kernel": (2, 2, 64),
        "layers.0.mlp_conv.base_kernel": (2, 2, 64),
        "candidate_selector.hidden_projection.weight": (8, 64),
        "candidate_selector.predecessor_codebook": (32, 8),
        "candidate_selector.successor_codebook": (32, 8),
    }
    return s


def _write_bf16_safetensors(path, seed=7):
    rng = np.random.default_rng(seed)
    header, chunks, offset, source = {}, [], 0, {}
    for name, shape in _shapes().items():
        vals = rng.standard_normal(shape).astype(np.float32) * 0.1
        bf = (vals.view(np.uint32) >> 16).astype(np.uint16)
        raw = bf.tobytes()
        header[name] = {"dtype": "BF16", "shape": list(shape), "data_offsets": [offset, offset + len(raw)]}
        chunks.append(raw)
        offset += len(raw)
        source[name] = (bf.astype(np.uint32) << 16).view(np.float32)
    data = json.dumps(header, separators=(",", ":")).encode("utf-8")
    with open(path, "wb") as f:
        f.write(struct.pack("<Q", len(data)))
        f.write(data)
        for raw in chunks:
            f.write(raw)
    return source


def _make_checkpoint(tmp_path):
    src = tmp_path / "checkpoint"
    src.mkdir()
    (src / "config.json").write_text(json.dumps(CFG))
    source = _write_bf16_safetensors(src / "model.safetensors")
    return src, source


def test_quantize_q8_0_roundtrip_and_edges():
    tool = _tool()
    rng = np.random.default_rng(3)
    x = (rng.standard_normal((4, 32 * 3)) * 0.7).astype(np.float32)
    x[0, :32] = 0.0
    raw = tool.quantize_q8_0(x)
    assert len(raw) == (x.size // 32) * 34
    got = dequant_block("q8_0", raw, x.shape)
    num = float(np.sum(x.astype(np.float64) * got.astype(np.float64)))
    den = float(np.sqrt(np.sum(x.astype(np.float64) ** 2) * np.sum(got.astype(np.float64) ** 2)))
    assert num / den > 0.9999
    assert np.array_equal(got[0, :32], np.zeros(32, dtype=np.float32))
    with pytest.raises(tool.PackBuildError):
        tool.quantize_q8_0(np.ones(33, dtype=np.float32))
    with pytest.raises(tool.PackBuildError):
        tool.quantize_q8_0(np.array([np.nan] * 32, dtype=np.float32))


def test_build_pack_schema_roundtrip_and_numeric_accuracy(tmp_path):
    tool = _tool()
    src, source = _make_checkpoint(tmp_path)
    out = tmp_path / "tiny-q8_0.pack"
    rc = tool.main([str(src), str(out), "--source", "unit/source"])
    assert rc == 0 and out.is_file()
    pack = DFlash2Pack(str(out))
    try:
        assert pack.data_offset == 8192
        assert pack.config["hidden"] == "64" and pack.config["taps"] == "0"
        assert pack.config["rope_theta"] == "10000" and pack.config["eps"] == "1e-06"
        assert pack.config["source"] == "unit/source"
        assert len(pack.tensors) == 21
        q8 = [t for t in pack.tensors.values() if t.quant == "q8_0"]
        f32 = [t for t in pack.tensors.values() if t.quant == "f32"]
        assert len(q8) == 13 and len(f32) == 8
        for name, info in pack.tensors.items():
            assert info.quant in ("q8_0", "f32")
            want = _shapes()[name]
            got = pack.tensor(name)
            if info.quant == "f32":
                assert got.reshape(-1).size == source[name].size
                exp = source[name].reshape(want if len(want) == 1 else info.shape)
                np.testing.assert_array_equal(got.reshape(-1), exp.reshape(-1))
            else:
                exp = source[name].reshape(-1)
                got = got.reshape(-1)
                num = float(np.sum(exp.astype(np.float64) * got.astype(np.float64)))
                den = float(np.sqrt(np.sum(exp.astype(np.float64) ** 2) * np.sum(got.astype(np.float64) ** 2)))
                assert num / den > 0.999, (name, num / den)
                np.testing.assert_allclose(pack.tensor(name, info.shape), got.reshape(info.shape))
    finally:
        pack.close()
    # no overwrite without --force
    assert tool.main([str(src), str(out)]) == 2
    assert tool.main([str(src), str(out), "--force", "--source", "unit/source"]) == 0
    # deterministic bytes
    h1 = hashlib.sha256(out.read_bytes()).hexdigest()
    assert tool.main([str(src), str(out), "--force", "--source", "unit/source"]) == 0
    assert hashlib.sha256(out.read_bytes()).hexdigest() == h1


def test_build_pack_rejects_unexpected_and_non_bf16_checks(tmp_path):
    tool = _tool()
    src, _ = _make_checkpoint(tmp_path)
    cfg = json.loads((src / "config.json").read_text())
    cfg["num_hidden_layers"] = 2
    (src / "config.json").write_text(json.dumps(cfg))
    out = tmp_path / "bad.pack"
    assert tool.main([str(src), str(out)]) == 2
    assert not out.exists()
    assert not list(tmp_path.glob("bad.pack.tmp.*"))
