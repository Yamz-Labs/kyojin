"""Name tables: declared model_types (data, both engines) and the table concat on the torch binder and on mlx-lm affine parts. Complements
tests/weights/test_table_concat.py (MLX foreign and mlx-lm formats, partial parts, index subdirectories)."""
import json
import os

import numpy as np
import pytest

from kyojin_core.weights.names import family_for_model_type, load_table
from tests.weights.synth import write_st

PRE = "model.language_model.layers.0.self_attn"


def _bf16(a):
    b = (np.asarray(a, np.float32).view(np.uint32) >> 16).astype(np.uint16)
    return b, (b.astype(np.uint32) << 16).view(np.float32)


def test_glm_table_declares_its_model_types_and_both_engines_read_them():
    from kyojin_core.add.wire import family_for
    assert load_table("glm").model_types == ["glm5_next", "glm5_next_text"]
    assert family_for_model_type("glm5_next") == "glm" and family_for_model_type("glm4moe") is None
    assert family_for("glm5_next") == "glm" == family_for("glm5_next_text")
    from kyojin_core.server import mlx_engine as ME
    assert not hasattr(ME, "_TABLE_ALIAS")                                         # data (tables' model_types), not code


@pytest.mark.parametrize("mt", ["glm4moe", "glm4_moe"])
def test_glm4_moe_is_not_sent_to_the_glm5_table(mt):
    """GLM-4 MoE is another architecture: the torch prefix guess used to map it to glm.json"""
    from kyojin_core.weights.names import family_for
    assert family_for(mt) is None


@pytest.mark.parametrize("mt, fam", [("qwen3_5_moe_text", "qwen3_5_moe"), ("qwen3_text", "llama"), ("glm5-next", "glm"), ("inkling2_loop", "inkling2")])
def test_one_resolver_reads_text_and_hyphen_variants(mt, fam):
    """the `_text` half of a multimodal config has its own table: the torch resolver used to guess qwen3_5 for qwen3_5_moe_text and nothing for qwen3_text"""
    from kyojin_core.weights.names import family_for
    assert family_for(mt) == fam


def test_prefix_guess_skips_only_tables_that_declare_model_types(tmp_path):
    from kyojin_core.add.wire import family_for
    for fam, mts in (("foo", []), ("bar", ["bar_next"])):
        (tmp_path / f"{fam}.json").write_text(json.dumps({"family": fam, "model_types": mts, "hf": []}))
    d = str(tmp_path)
    assert family_for("foo_moe", d) == "foo"                                       # undeclared table: the prefix guess as before (lfm2_moe -> lfm2)
    assert family_for("bar_next", d) == "bar" and family_for("bar4_moe", d) is None
    assert family_for("lfm2_moe") == "lfm2" and family_for("qwen3_moe") == "qwen3moe"


def _qkv_pack(d, rng, H=64, C=32):
    t, ref = {}, {}
    for x in "qkv":
        b, f = _bf16(rng.standard_normal((C, H)))
        t[f"{PRE}.{x}_proj.weight"] = ("BF16", (C, H), b.tobytes())
        ref[x] = f
    os.makedirs(d, exist_ok=True)
    write_st(os.path.join(d, "model.safetensors"), t)
    with open(os.path.join(d, "config.json"), "w") as fh:
        json.dump({"model_type": "glm5_next"}, fh)
    return np.concatenate([ref[x] for x in "qkv"], 0)


def test_torch_binder_reads_a_table_concat_as_one_weight(tmp_path):
    torch = pytest.importorskip("torch")
    from kyojin_core.add import wire
    from kyojin_core.weights.source import open_weights
    want = _qkv_pack(str(tmp_path), np.random.default_rng(2))
    W = wire.torch_weights(open_weights(str(tmp_path), family="glm"), "cpu")
    got = W("layers.0.kda.qkv.weight")
    assert isinstance(got, torch.Tensor) and tuple(got.shape) == want.shape
    np.testing.assert_array_equal(got.float().numpy(), want)
    assert W("layers.0.kda.conv.weight") is None                                   # its parts are absent: nothing assembled


def test_mlx_affine_parts_concat_is_one_quantised_linear_bitwise_equal_to_the_parts(tmp_path):
    """mlx-lm / mlx-community 4-bit q / k / v (weight u32 + scales + biases each): the fused qkv = ONE MlxQuantLinear (one matmul) whose output is,
    bitwise, the three parts bound alone, in order"""
    mx = pytest.importorskip("mlx.core")
    mx.set_default_device(mx.cpu)
    from kyojin_core.backends.mlx_pack_backend import MlxPackWeights, MlxQuantLinear
    rng = np.random.default_rng(4)
    H, C, t = 128, 64, {}
    for x in "qkv":
        wq, s, b = mx.quantize(mx.array(rng.standard_normal((C, H)).astype(np.float32)).astype(mx.bfloat16), group_size=64, bits=4)
        n = f"{PRE}.{x}_proj."
        t[n + "weight"] = ("U32", tuple(wq.shape), np.array(wq).tobytes())
        for k, v in (("scales", s), ("biases", b)):
            t[n + k] = ("BF16", tuple(v.shape), _bf16(np.array(v.astype(mx.float32)))[0].tobytes())
    write_st(str(tmp_path / "model.safetensors"), t)
    (tmp_path / "config.json").write_text(json.dumps({"model_type": "glm5_next", "quantization": {"group_size": 64, "bits": 4}}))
    W = MlxPackWeights(str(tmp_path), family="glm")
    lin = W("layers.0.kda.qkv.weight")
    assert type(lin) is MlxQuantLinear and lin.out_features == 3 * C
    alone = [W._bind_mlx_quant(f"alone.{x}", W.ws.get(n)) for x in "qkv" for n in W.ws.names() if W.ws.get(n).native == f"{PRE}.{x}_proj.weight"]
    assert len(alone) == 3 and all(type(a) is MlxQuantLinear for a in alone)
    for R in (1, 3, 17):
        xin = mx.array(rng.standard_normal((R, H)).astype(np.float32)).astype(mx.float16)
        assert np.array_equal(np.array(lin(xin)), np.array(mx.concatenate([a(xin) for a in alone], axis=-1))), R
