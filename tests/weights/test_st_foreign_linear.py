"""Quantised safetensors linears on the V2 generic MLX provider (weights/pack_bind.py): every V1 kind (compressed-tensors NVFP4, modelopt NVFP4, MXFP4,
FP8 per-channel / per-tensor / block) binds as the V1 ForeignLinear Pack, never as raw bytes. Golden: the Pack equals the one the V1 loader path
builds (vendor_input.Checkpoint + foreign_linear.st_linear_pack) and its decode equals the independent V1 numpy reference (vendor_input.load_linear)."""
import json
import os

import numpy as np
import pytest

mx = pytest.importorskip("mlx.core")

from kyojin_core.ext.mlx import foreign_linear as FL  # noqa: E402
from kyojin_core.weights import vendor_input as VI  # noqa: E402
from kyojin_core.backends.mlx_pack_backend import MlxPackWeights  # noqa: E402
from kyojin_core.weights.source import open_weights  # noqa: E402
from tests.weights.synth import write_st  # noqa: E402
from tests import pack_ref  # noqa: E402

N, K = 64, 256


def _e4m3_bytes(rs, shape, lo=0x28, hi=0x48):
    """finite positive E4M3 bytes (scales) in a sane range"""
    return rs.randint(lo, hi, size=shape).astype(np.uint8)


def _fp8_weight(rs, shape):
    b = rs.randint(0, 256, size=shape).astype(np.uint8)
    b[(b & 0x7F) == 0x7F] = 0x30                                  # no NaN codes
    return b


def _f32(a):
    return np.asarray(a, np.float32).tobytes()


def _bf16(a):
    return (np.asarray(a, np.float32).view(np.uint32) >> 16).astype(np.uint16).tobytes()


def _pack_dir(tmp_path):
    rs = np.random.RandomState(7)
    t = {}
    # compressed-tensors NVFP4 (llm-compressor nvfp4-pack-quantized): weight_packed + F8 weight_scale [n, k/16] + weight_global_scale (inverse)
    t["model.layers.0.mlp.gate_proj.weight_packed"] = ("U8", (N, K // 2), rs.randint(0, 256, (N, K // 2)).astype(np.uint8).tobytes())
    t["model.layers.0.mlp.gate_proj.weight_scale"] = ("F8_E4M3", (N, K // 16), _e4m3_bytes(rs, (N, K // 16)).tobytes())
    t["model.layers.0.mlp.gate_proj.weight_global_scale"] = ("F32", (1,), _f32([448.0 * 6.0 / 3.5]))
    t["model.layers.0.mlp.gate_proj.input_global_scale"] = ("F32", (1,), _f32([100.0]))
    # modelopt NVFP4: weight U8 + F8 weight_scale + weight_scale_2 (direct)
    t["model.layers.0.mlp.up_proj.weight"] = ("U8", (N, K // 2), rs.randint(0, 256, (N, K // 2)).astype(np.uint8).tobytes())
    t["model.layers.0.mlp.up_proj.weight_scale"] = ("F8_E4M3", (N, K // 16), _e4m3_bytes(rs, (N, K // 16)).tobytes())
    t["model.layers.0.mlp.up_proj.weight_scale_2"] = ("F32", (1,), _f32([0.0037]))
    # MXFP4: weight U8 + E8M0 weight_scale [n, k/32]
    t["model.layers.0.mlp.down_proj.weight"] = ("U8", (N, K // 2), rs.randint(0, 256, (N, K // 2)).astype(np.uint8).tobytes())
    t["model.layers.0.mlp.down_proj.weight_scale"] = ("U8", (N, K // 32), rs.randint(118, 130, (N, K // 32)).astype(np.uint8).tobytes())
    # FP8 per-channel (compressed-tensors float-quantized, strategy channel): F8 weight + BF16 weight_scale [n, 1]
    t["model.layers.0.self_attn.q_proj.weight"] = ("F8_E4M3", (N, K), _fp8_weight(rs, (N, K)).tobytes())
    t["model.layers.0.self_attn.q_proj.weight_scale"] = ("BF16", (N, 1), _bf16(rs.uniform(0.001, 0.01, (N, 1))))
    # FP8 per-tensor
    t["model.layers.0.self_attn.k_proj.weight"] = ("F8_E4M3", (N, K), _fp8_weight(rs, (N, K)).tobytes())
    t["model.layers.0.self_attn.k_proj.weight_scale"] = ("F32", (1,), _f32([0.0042]))
    # FP8 block 128x128 (HF fp8 / Qwen-FP8: weight_scale_inv)
    t["model.layers.0.self_attn.o_proj.weight"] = ("F8_E4M3", (256, K), _fp8_weight(rs, (256, K)).tobytes())
    t["model.layers.0.self_attn.o_proj.weight_scale_inv"] = ("F32", (2, 2), _f32(rs.uniform(0.001, 0.01, (2, 2))))
    # dense bf16 linear and a norm: untouched
    t["model.layers.0.self_attn.v_proj.weight"] = ("BF16", (N, K), _bf16(rs.normal(0, 0.02, (N, K))))
    t["model.layers.0.input_layernorm.weight"] = ("BF16", (K,), _bf16(np.ones(K)))
    write_st(str(tmp_path / "model.safetensors"), t)
    (tmp_path / "config.json").write_text(json.dumps({"model_type": "toy", "quantization_config": {"weight_block_size": [128, 128]}}))
    return str(tmp_path)


KINDS = {  # canonical (= native without a table) weight name -> (classify fmt, Pack fmt)
    "model.layers.0.mlp.gate_proj.weight": ("nvfp4", "nvfp4"),
    "model.layers.0.mlp.up_proj.weight": ("nvfp4", "nvfp4"),
    "model.layers.0.mlp.down_proj.weight": ("mxfp4", "mxfp4"),
    "model.layers.0.self_attn.q_proj.weight": ("fp8_channel", "fp8"),
    "model.layers.0.self_attn.k_proj.weight": ("fp8_tensor", "fp8"),
    "model.layers.0.self_attn.o_proj.weight": ("fp8_block", "fp8b"),
}


@pytest.fixture()
def pack(tmp_path, monkeypatch):
    monkeypatch.setenv("KYOJIN_FP8STORED", "1")
    FL._FP8B_CACHE.clear()
    return _pack_dir(tmp_path)


def test_weight_packed_is_the_canonical_weight(pack):
    ws = open_weights(os.path.join(pack, "model.safetensors"))
    assert "model.layers.0.mlp.gate_proj.weight" in ws.names()
    assert ws.get("model.layers.0.mlp.gate_proj.weight").native == "model.layers.0.mlp.gate_proj.weight_packed"
    assert "model.layers.0.mlp.gate_proj.weight_packed" in ws                     # native name still resolves


@pytest.mark.parametrize("name", sorted(KINDS))
def test_v2_pack_equals_v1_loader_pack_and_reference_decode(pack, name):
    W = MlxPackWeights(pack)
    c, pk = W.st_linear_pack(W.ws.get(name))
    assert (c["fmt"], pk.fmt) == KINDS[name]
    ck = VI.Checkpoint(pack)                                                       # the V1 loader's own reader
    pre = c["weight"].rsplit(".", 1)[0]
    c1 = VI.classify_linear(ck.info(), pre)
    FL._FP8B_CACHE.clear()
    p1 = FL.st_linear_pack(ck, c1, VI._config_block(ck.config), pre)
    assert c == c1
    assert (pk.fmt, pk.n, pk.k) == (p1.fmt, p1.n, p1.k)
    assert np.array_equal(np.asarray(pk.qs), np.asarray(p1.qs))
    assert (pk.meta is None) == (p1.meta is None) and (pk.meta is None or np.array_equal(pk.meta, p1.meta))
    assert np.array_equal(np.asarray(pk.gscale, np.float32), np.asarray(p1.gscale, np.float32))
    ref = VI.load_linear(ck, pre)                                                  # independent numpy decode of the stored tensors
    got = pack_ref.dequant(pk)
    assert got.shape == ref.shape
    np.testing.assert_allclose(got, ref, rtol=2e-3, atol=1e-6)


def test_bind_serves_every_kind_as_a_foreign_linear_never_raw_bytes(pack):
    W = MlxPackWeights(pack)
    for name, (cf, pf) in KINDS.items():
        lin = W(name)
        assert W.bound[name] == f"foreign-st-{cf}-{pf}", (name, W.bound[name])
        assert lin.pack_fmt == pf
    W("model.layers.0.self_attn.v_proj.weight")
    assert W.bound["model.layers.0.self_attn.v_proj.weight"] == "dense-bf16"
    W.close()


@pytest.mark.parametrize("name", sorted(KINDS))
def test_bound_linear_output_equals_v1_foreign_linear_and_reference(pack, name):
    """the served op: W(name)(x) == the V1 ForeignLinear of the V1 loader's Pack (same rows, bitwise), and == x @ W_ref.T (V1 numpy decode) within fp16"""
    W = MlxPackWeights(pack)
    lin = W(name)
    ck = VI.Checkpoint(pack)
    pre = W.ws.get(name).native.rsplit(".", 1)[0]
    FL._FP8B_CACHE.clear()
    v1 = FL.make_linear(FL.st_linear_pack(ck, VI.classify_linear(ck.info(), pre), VI._config_block(ck.config), pre), None, mx.float16)
    x = mx.array(np.random.RandomState(1).normal(0, 1, (5, K)).astype(np.float16))
    y, y1 = np.asarray(lin(x).astype(mx.float32)), np.asarray(v1(x).astype(mx.float32))
    assert np.array_equal(y, y1)
    ref = np.asarray(x.astype(mx.float32)) @ VI.load_linear(ck, pre).T
    np.testing.assert_allclose(y, ref, rtol=2e-2, atol=2e-2 * float(np.abs(ref).max()))


def test_bind_keeps_no_host_copy_of_the_payload(pack):
    """one resident copy: once bound, the host Pack payload is released (the device linear holds the weights)"""
    import gc
    import weakref
    from kyojin_core.weights import pack_bind as MP
    seen = []
    real = MP._make_foreign_linear

    def spy(fl, pk, dt):
        seen.append(weakref.ref(pk.qs))
        return real(fl, pk, dt)
    MP._make_foreign_linear = spy
    try:
        W = MlxPackWeights(pack)
        lin = [W(n) for n in ("model.layers.0.mlp.gate_proj.weight", "model.layers.0.self_attn.o_proj.weight", "model.layers.0.self_attn.q_proj.weight")]
    finally:
        MP._make_foreign_linear = real
    gc.collect()
    assert len(seen) == 3 and all(r() is None for r in seen) and all(x is not None for x in lin)     # NVFP4, fp8b (memoised in V1), fp8


def test_unscaled_u8_payload_is_not_a_linear(tmp_path):
    """an integer payload no V1 reader understands (GPTQ-like) is not turned into a Pack: it stays a dense u8 tensor (the graph then refuses it)"""
    write_st(str(tmp_path / "model.safetensors"), {"m.x.weight": ("U8", (4, 64), bytes(256))})
    W = MlxPackWeights(str(tmp_path))
    assert W.st_linear_pack(W.ws.get("m.x.weight")) is None


def test_nvfp4_global_scale_is_one_finite_value_for_every_reader():
    import types

    from kyojin_core.weights import nvfp4
    part = lambda a: types.SimpleNamespace(view=lambda: np.ascontiguousarray(a).view(np.uint8))
    comp = lambda g: types.SimpleNamespace(name="w", shape=(2, 32), parts={"weight": part(np.zeros((2, 16), np.uint8)), "scale": part(np.zeros((2, 2), np.uint8)),
                                                                           "weight_scale_2": part(np.asarray(g, np.float32))})
    assert nvfp4.stored_parts(comp([0.5]))[2] == 0.5
    for bad in ([0.5, 0.25], [np.nan], [np.inf]):
        with pytest.raises(ValueError, match="global scale"):
            nvfp4.stored_parts(comp(bad))
    assert nvfp4.global_scale([0.0], "w") == 0.0                        # an all-zero matrix
    with pytest.raises(ValueError, match="not usable"):
        nvfp4.global_scale([0.0], "w", inverse=True)
