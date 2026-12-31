"""FP8 e4m3 block-128 (ue8m0 scales) and MXFP4 readers vs SGLang's own dequant, on REAL ERNIE-5.5-Flash-Preview shard tensors.
Skipped when ~/models/ernie55-flash (or the needed shard) is absent. Oracle = tests/ernie55/sglang_oracle.py (verbatim SGLang code)."""
import glob
import os

import numpy as np
import pytest

torch = pytest.importorskip("torch")
from kyojin_core.weights import formats as F  # noqa: E402
from kyojin_core.weights.safetensors import SafetensorsFile, raw  # noqa: E402
import sglang_oracle as O  # noqa: E402

ROOT = os.environ.get("ERNIE55_DIR", os.path.expanduser("~/models/ernie55-flash"))
_cache = {}


def real(name):
    """(raw bytes ndarray, StInfo) of a tensor of any COMPLETE local shard; skips the test when it is not on disk"""
    if not _cache:
        for p in sorted(glob.glob(os.path.join(ROOT, "model-*.safetensors"))):
            try:
                sf = SafetensorsFile(p)
            except Exception:
                continue                                   # shard still downloading
            for k, i in sf.infos.items():
                _cache[k] = i
    if name not in _cache:
        pytest.skip(f"{name} not on disk")
    return raw(_cache[name]), _cache[name]


def f32(name):
    a, i = real(name)
    assert i.fmt == "f32"
    return np.frombuffer(a.tobytes(), np.float32).reshape(i.shape)


def test_e4m3_lut_matches_torch_all_256_codes():
    ref = torch.arange(256, dtype=torch.uint8).view(torch.float8_e4m3fn).float().numpy()
    got = F.e4m3_lut()
    assert np.array_equal(np.isnan(ref), np.isnan(got))
    assert np.array_equal(ref[~np.isnan(ref)], got[~np.isnan(got)])


@pytest.mark.parametrize("w,s", [
    ("model.layers.0.mlp.gate_proj.weight", "model.layers.0.mlp.gate_proj.weight_scale_inv"),             # [14336, 4096] / [112, 32]
    ("model.layers.0.mlp.down_proj.weight", "model.layers.0.mlp.down_proj.weight_scale_inv"),             # [4096, 14336] / [32, 112]
    ("model.layers.0.self_attn.linear_o_group_proj", "model.layers.0.self_attn.linear_o_group_proj_scale_inv"),   # [8192, 4096] / [64, 32] (no .weight)
    ("model.layers.0.self_attn.linear_kv_proj.weight", "model.layers.0.self_attn.linear_kv_proj.weight_scale_inv"),   # [512, 4096] / [4, 32]
    ("model.layers.7.self_attn.kv_a_proj_with_mqa.weight", "model.layers.7.self_attn.kv_a_proj_with_mqa.weight_scale_inv"),  # [576, 4096] / [5, 32]: ragged last block row
])
def test_fp8_block128_real_tensor_equals_sglang_block_quant_dequant(w, s):
    qa, qi = real(w)
    assert qi.fmt == "f8_e4m3"
    sc = f32(s)
    assert np.all(sc > 0) and np.all(np.frexp(sc)[0] == 0.5), "stored scales are not exact powers of two"
    ref = O.block_quant_dequant(torch.from_numpy(qa.copy()).view(torch.float8_e4m3fn), torch.from_numpy(sc.copy()), [128, 128], torch.float32).numpy()
    got = F.dequant_fp8_block(qa, sc)
    nan = np.isnan(ref)
    assert np.array_equal(nan, np.isnan(got)) and not nan.any()
    assert np.array_equal(ref, got), f"max abs diff {np.abs(ref - got).max()}"              # exact equality


@pytest.mark.parametrize("name", [
    "model.layers.1.block_sparse_moe.experts.0.w1", "model.layers.1.block_sparse_moe.experts.0.w2",
    "model.layers.1.block_sparse_moe.experts.0.w3",
])
def test_mxfp4_real_expert_equals_sglang_dequant(name):
    qa, qi = real(name + ".weight")
    sa, si = real(name + ".weight_scale_inv")
    assert qi.fmt == "i8" and si.fmt == "f8_e8m0" and qi.shape == (2048, 1024) and si.shape == (2048, 64)
    assert sa.min() > 0 and sa.max() < 255, "e8m0 NaN code in a real tensor"
    ref = O.dequant_mxfp4(torch.from_numpy(qa.copy()).reshape(1, 2048, 64, 16), torch.from_numpy(sa.copy()).reshape(1, 2048, 64), torch.float32)[0].numpy()
    got = F.dequant_mxfp4(qa, sa)
    assert got.shape == (2048, 2048)
    assert np.array_equal(ref, got), f"max abs diff {np.abs(ref - got).max()}"
    assert np.abs(got).max() > 0 and np.isfinite(got).all()


def test_mxfp4_all_codes_nibble_order_and_scale_TRANSCRIBED():
    """TRANSCRIBED from the OCP MX spec: every (low, high) nibble pair, low nibble = even element, scale 2**(e - 127)"""
    lo, hi = np.meshgrid(np.arange(16), np.arange(16), indexing="ij")
    byte = (lo | (hi << 4)).astype(np.uint8).reshape(256, 1)
    mag = np.array([0, .5, 1, 1.5, 2, 3, 4, 6])
    val = np.concatenate([mag, -mag])
    g1 = F.dequant_mxfp4(np.repeat(byte, 16, 1), np.full((256, 1), 127, np.uint8))     # one 32-element group per row, scale 1
    assert np.array_equal(g1[:, 0::2], np.repeat(val[lo.ravel()][:, None], 16, 1))
    assert np.array_equal(g1[:, 1::2], np.repeat(val[hi.ravel()][:, None], 16, 1))
    g2 = F.dequant_mxfp4(np.repeat(byte, 16, 1), np.full((256, 1), 129, np.uint8))     # scale 4
    assert np.array_equal(g2, g1 * 4)


def test_shape_mismatch_is_an_error():
    with pytest.raises(ValueError):
        F.dequant_mxfp4(np.zeros((4, 16), np.uint8), np.zeros((4, 2), np.uint8))
    with pytest.raises(ValueError):
        F.dequant_fp8_block(np.zeros((256, 256), np.uint8), np.ones((3, 2), np.float32))
