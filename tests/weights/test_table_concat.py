"""Fused tensors a file stores in parts (table `concat` rules, weights/source._add_concats + MlxPackWeights._bind_concat), e.g. GLM-5.3-Flash-FP4-Local's KDA
layers: q_proj / k_proj / v_proj (MXFP8) and q_conv1d / k_conv1d / v_conv1d (bf16) where the graph reads `kda.qkv` / `kda.conv`. V1 Mac: mlx-vlm's sanitize
concatenates the parts' rows (weights and scales) and load_foreign merges the quantised ones with foreign_linear._concat_rows_exact.
Golden: the fused linear == V1's _concat_rows_exact Pack as a ForeignLinear (bitwise) == the parts bound alone, outputs concatenated (bitwise) == a numpy dequant;
dense parts: the stored rows concatenated. Also: an index naming a subdirectory shard is followed; `glm5_next` resolves to the glm table on MLX."""
import json
import os

import numpy as np
import pytest

mx = pytest.importorskip("mlx.core")

from kyojin_core.ext.mlx import foreign_linear as FL  # noqa: E402
from kyojin_core.backends.mlx_pack_backend import MlxPackWeights  # noqa: E402
from kyojin_core.weights.source import open_weights  # noqa: E402
from tests.weights.synth import write_st  # noqa: E402

H, NQ, NK, NV = 256, 256, 128, 128
PRE = "model.language_model.layers.0.self_attn"
PARTS = (("q_proj", NQ), ("k_proj", NK), ("v_proj", NV))


def _f32(a):
    return np.asarray(a, np.float32).tobytes()


def _e4m3(rs, n, k):
    b = rs.randint(0, 256, (n, k)).astype(np.uint8)
    b[(b & 0x7F) >= 0x60] = 0x30                                              # moderate magnitudes, no NaN codes
    return b


def _write(tmp_path, kind, sub=False, gs2=None):
    rs = np.random.RandomState(4)
    t, ql = {}, {}
    for role, n in PARTS:
        name = f"{PRE}.{role}"
        if kind == "mxfp8":
            t[name + ".weight"] = ("F8_E4M3", (n, H), _e4m3(rs, n, H).tobytes())
            t[name + ".weight_scale"] = ("U8", (n, H // 32), rs.randint(118, 126, (n, H // 32)).astype(np.uint8).tobytes())
            ql[name] = {"quant_algo": "MXFP8", "weight_block_size": [1, 32]}
        elif kind == "fp8_block":
            t[name + ".weight"] = ("F8_E4M3", (n, H), _e4m3(rs, n, H).tobytes())
            t[name + ".weight_scale_inv"] = ("F32", (n // 128, H // 128), _f32(rs.uniform(0.001, 0.004, (n // 128, H // 128))))
        else:                                                                 # nvfp4, one global scale per part (equal unless gs2)
            t[name + ".weight"] = ("U8", (n, H // 2), rs.randint(0, 256, (n, H // 2)).astype(np.uint8).tobytes())
            t[name + ".weight_scale"] = ("F8_E4M3", (n, H // 16), rs.randint(0x28, 0x40, (n, H // 16)).astype(np.uint8).tobytes())
            t[name + ".weight_scale_2"] = ("F32", (1,), _f32([(gs2 or {}).get(role, 0.003)]))
            ql[name] = {"quant_algo": "NVFP4", "group_size": 16}
    dense = {f"{PRE}.{c}.weight": ("BF16", (n, 1, 4), (rs.normal(0, 0.3, (n, 1, 4)).astype(np.float32).view(np.uint32) >> 16).astype(np.uint16).tobytes())
             for c, n in (("q_conv1d", NQ), ("k_conv1d", NK), ("v_conv1d", NV))}
    if sub:                                                                   # the bf16 tensors in a subdirectory shard named by the index
        os.makedirs(tmp_path / "tensors")
        write_st(str(tmp_path / "model-00001-of-00001.safetensors"), t)
        write_st(str(tmp_path / "tensors" / "native-QB.safetensors"), dense)
        wm = {k: "model-00001-of-00001.safetensors" for k in t} | {k: "tensors/native-QB.safetensors" for k in dense}
        (tmp_path / "model.safetensors.index.json").write_text(json.dumps({"metadata": {}, "weight_map": wm}))
    else:
        write_st(str(tmp_path / "model.safetensors"), t | dense)
    cfg = {"model_type": "glm5_next"}
    if kind == "fp8_block":
        cfg["quantization_config"] = {"weight_block_size": [128, 128]}
    else:
        cfg["quantization_config"] = {"quant_method": "modelopt", "quant_algo": "MIXED_PRECISION", "quantized_layers": ql}
    (tmp_path / "config.json").write_text(json.dumps(cfg))
    return str(tmp_path)


@pytest.fixture(autouse=True)
def _cpu(monkeypatch):
    monkeypatch.setenv("KYOJIN_FP8STORED", "1")
    dev0 = mx.default_device()
    mx.set_default_device(mx.cpu)
    FL._FP8B_CACHE.clear()
    yield
    mx.set_default_device(dev0)


def _x(R, seed=1):
    return mx.array(np.random.RandomState(seed).normal(0, 1, (R, H)).astype(np.float16))


@pytest.mark.parametrize("kind", ["mxfp8", "fp8_block", "nvfp4"])
def test_fused_qkv_equals_v1_merge_and_parts(tmp_path, kind):
    W = MlxPackWeights(_write(tmp_path, kind), family="glm")
    assert "layers.0.kda.qkv.weight" in W and "layers.0.kda.conv.weight" in W
    q = W("layers.0.kda.qkv.weight")
    assert type(q) is FL.ForeignLinear and q.out_features == NQ + NK + NV and W.bound["layers.0.kda.qkv.weight"].startswith("foreign-st-concat3-")
    parts = [W.ws.get(f"{PRE}.{r}.weight") for r, _ in PARTS]
    alone = [W._bind(p.name, p) for p in parts]
    v1 = FL.make_linear(FL._concat_rows_exact([W.st_linear_pack(p)[1] for p in parts]), None, mx.float16)
    for R in (1, 4, 33):
        x = _x(R)
        y = np.asarray(q(x))
        assert np.array_equal(y, np.asarray(v1(x))), R
        assert np.array_equal(y, np.asarray(mx.concatenate([a(x) for a in alone], axis=-1))), R
    from kyojin_core.weights import vendor_input as VI                        # V1's numpy decode of each part (independent of the kernels)
    ck = W._st_checkpoint()
    Wd = np.concatenate([np.asarray(VI.load_linear(ck, f"{PRE}.{r}"), np.float32) for r, _ in PARTS], 0)
    x = _x(4, 2)
    ref = np.asarray(x.astype(mx.float32)) @ Wd.T
    y = np.asarray(q(x).astype(mx.float32))
    assert np.abs(y - ref).max() <= 2e-3 * np.abs(ref).max()
    assert W.bound["layers.0.kda.qkv.weight"] == {"mxfp8": "foreign-st-concat3-fp8_block-fp8b", "fp8_block": "foreign-st-concat3-fp8_block-fp8b",
                                                  "nvfp4": "foreign-st-concat3-nvfp4-nvfp4"}[kind]


def test_dense_parts_concatenate_rows(tmp_path):
    W = MlxPackWeights(_write(tmp_path, "mxfp8"), family="glm")
    c = W("layers.0.kda.conv.weight")
    assert tuple(c.shape) == (NQ + NK + NV, 1, 4) and c.dtype == mx.bfloat16
    ref = np.concatenate([np.asarray(W(f"{PRE}.{p}.weight").astype(mx.float32)) for p in ("q_conv1d", "k_conv1d", "v_conv1d")], 0)
    assert np.array_equal(np.asarray(c.astype(mx.float32)), ref)


def test_nvfp4_parts_with_different_global_scales_refuse(tmp_path):
    W = MlxPackWeights(_write(tmp_path, "nvfp4", gs2={"k_proj": 0.005}), family="glm")
    with pytest.raises(ValueError, match="different global scales"):
        W("layers.0.kda.qkv.weight")


def test_concat_rule_only_fills_a_missing_fused_name(tmp_path):
    """the composite exists only when every part does and the file has no tensor under the fused name (EXL3 / HF packs with qkv_proj keep theirs)"""
    path = _write(tmp_path, "mxfp8")
    ws = open_weights(path, family="glm")
    t = ws.get("layers.0.kda.qkv.weight")
    assert t.meta["concat"] == [f"{PRE}.{r}.weight" for r, _ in PARTS] and t.fmt == "f8_e4m3" and tuple(t.shape) == (NQ + NK + NV, H)
    assert np.array_equal(t.view(), np.concatenate([ws.get(f"{PRE}.{r}.weight").view() for r, _ in PARTS], 0))
    rs = np.random.RandomState(0)
    p2 = tmp_path / "fused"
    os.makedirs(p2)
    write_st(str(p2 / "model.safetensors"), {f"{PRE}.qkv_proj.weight": ("BF16", (8, H), rs.randint(0, 2 ** 15, (8, H)).astype(np.uint16).tobytes()),
                                             f"{PRE}.q_proj.weight": ("BF16", (4, H), rs.randint(0, 2 ** 15, (4, H)).astype(np.uint16).tobytes()),
                                             f"{PRE}.k_proj.weight": ("BF16", (2, H), rs.randint(0, 2 ** 15, (2, H)).astype(np.uint16).tobytes()),
                                             f"{PRE}.v_proj.weight": ("BF16", (2, H), rs.randint(0, 2 ** 15, (2, H)).astype(np.uint16).tobytes())})
    ws2 = open_weights(str(p2), family="glm")
    assert ws2.get("layers.0.kda.qkv.weight").native == f"{PRE}.qkv_proj.weight"
    p3 = tmp_path / "partial"
    os.makedirs(p3)
    write_st(str(p3 / "model.safetensors"), {f"{PRE}.q_proj.weight": ("BF16", (4, H), rs.randint(0, 2 ** 15, (4, H)).astype(np.uint16).tobytes())})
    assert "layers.0.kda.qkv.weight" not in open_weights(str(p3), family="glm")


def test_index_subdirectory_shards_are_opened(tmp_path):
    ws = open_weights(_write(tmp_path, "mxfp8", sub=True), family="glm")
    assert all(f"{PRE}.{c}.weight" in ws for c in ("q_conv1d", "k_conv1d", "v_conv1d")) and "layers.0.kda.conv.weight" in ws


def test_glm5_next_resolves_to_the_glm_table():
    from kyojin_core.weights.names import family_for
    assert family_for("glm5_next") == "glm" and family_for("glm5_next_text") == "glm"
    assert family_for("qwen3_moe") == "qwen3moe"


@pytest.mark.parametrize("biases", [True, False], ids=["affine4", "mxfp4"])
def test_mlx_community_parts_become_one_quantized_linear(tmp_path, biases):
    """mlx-lm / mlx-community parts (u32 weight + scales [+ biases]): ONE MlxQuantLinear over the parts' rows == the parts bound alone, outputs concatenated
    (bitwise), and == mlx's own quantized_matmul on the concatenated stored arrays"""
    rs = np.random.RandomState(6)
    t, q = {}, {}
    mode, kw = ("affine", {"group_size": 64, "bits": 4}) if biases else ("mxfp4", {"group_size": 32, "bits": 4, "mode": "mxfp4"})
    for role, n in PARTS:
        w = mx.array(rs.normal(0, 0.05, (n, H)).astype(np.float32)).astype(mx.float16)
        out = mx.quantize(w, **kw)
        wq, sc = np.asarray(out[0]), np.asarray(out[1])
        t[f"{PRE}.{role}.weight"] = ("U32", wq.shape, wq.tobytes())
        t[f"{PRE}.{role}.scales"] = ("F16" if biases else "U8", sc.shape, sc.tobytes())
        if biases:
            b = np.asarray(out[2])
            t[f"{PRE}.{role}.biases"] = ("F16", b.shape, b.tobytes())
    write_st(str(tmp_path / "model.safetensors"), t)
    (tmp_path / "config.json").write_text(json.dumps({"model_type": "glm5_next", "quantization": dict(kw, mode=mode)}))
    W = MlxPackWeights(str(tmp_path), family="glm")
    ql = W("layers.0.kda.qkv.weight")
    assert type(ql).__name__ == "MlxQuantLinear" and ql.out_features == NQ + NK + NV and W.bound["layers.0.kda.qkv.weight"].startswith("mlx-concat3-")
    alone = [W._bind_mlx_quant(f"{PRE}.{r}.weight", W.ws.get(f"{PRE}.{r}.weight")) for r, _ in PARTS]
    for R in (1, 5):
        x = _x(R)
        y = np.asarray(ql(x))
        assert np.array_equal(y, np.asarray(mx.concatenate([a(x) for a in alone], axis=-1))), R
        ref = mx.quantized_matmul(x, mx.concatenate([a.w for a in alone]), mx.concatenate([a.scales for a in alone]),
                                  mx.concatenate([a.biases for a in alone]) if biases else None, transpose=True, **kw)
        assert np.array_equal(y, np.asarray(ref)), R


def test_mixed_quantisations_refuse(tmp_path):
    rs = np.random.RandomState(7)
    t = {}
    for (role, n), bits in zip(PARTS, (4, 4, 8)):
        out = mx.quantize(mx.array(rs.normal(0, 0.05, (n, H)).astype(np.float32)).astype(mx.float16), group_size=64, bits=bits)
        for sfx, a in zip(("weight", "scales", "biases"), out):
            a = np.asarray(a)
            t[f"{PRE}.{role}.{sfx}"] = ("U32" if sfx == "weight" else "F16", a.shape, a.tobytes())
    write_st(str(tmp_path / "model.safetensors"), t)
    (tmp_path / "config.json").write_text(json.dumps({"model_type": "glm5_next", "quantization": {"group_size": 64, "bits": 4,
                                                      f"{PRE}.v_proj": {"group_size": 64, "bits": 8}}}))
    W = MlxPackWeights(str(tmp_path), family="glm")
    with pytest.raises(ValueError, match="different mlx quantisations"):
        W("layers.0.kda.qkv.weight")
