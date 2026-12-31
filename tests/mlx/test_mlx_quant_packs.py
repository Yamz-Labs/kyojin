"""mlx-lm / mlx-community quantised packs (V1 Mac served them through mlx-lm): `weight` u32 + `scales` [+ `biases`] per module, modes affine 4 / 8,
mxfp4, nvfp4, mxfp8, per-path entries in config["quantization"]. Golden: a tiny mlx-lm model quantised by mlx_lm.utils.quantize_model and saved as a
pack, served by the V2 chain (read_config -> MlxPackWeights -> build -> MLXBackend) == the mlx-lm model's own logits, prefill and decode."""
import os

import numpy as np
import pytest

mx = pytest.importorskip("mlx.core")
pytest.importorskip("mlx_lm")

from mlx.utils import tree_map  # noqa: E402
from mlx_lm.models import qwen3, qwen3_moe  # noqa: E402
from mlx_lm.models.cache import make_prompt_cache  # noqa: E402
from mlx_lm.utils import quantize_model, save_config, save_model  # noqa: E402

from kyojin_core.add import wire  # noqa: E402
from kyojin_core.backends.mlx import MLXBackend  # noqa: E402
from kyojin_core.backends.mlx_mla import new_state  # noqa: E402
from kyojin_core.graph import Executor  # noqa: E402
from kyojin_core.graph.builders import build  # noqa: E402
from kyojin_core.weights.names import family_for
from kyojin_core.backends.mlx_pack_backend import MlxPackWeights  # noqa: E402
from kyojin_core.weights.pack_bind import _mlx_quant_params  # noqa: E402


@pytest.fixture(autouse=True)
def _fp32_stream(monkeypatch):
    """The default residual stream is fp16 (V1 numerics); these goldens compare to the fp32 mlx-lm reference at 1e-5, so pin the fp32 arm."""
    monkeypatch.setenv("KYOJIN_MLX_STREAM", "fp32")


BASE = dict(hidden_size=128, num_hidden_layers=2, intermediate_size=256, num_attention_heads=4, num_key_value_heads=2, head_dim=32, rms_norm_eps=1e-6,
            vocab_size=256, max_position_embeddings=4096, rope_theta=1e6, tie_word_embeddings=False)
MOE = dict(BASE, num_experts=8, num_experts_per_tok=2, moe_intermediate_size=64, decoder_sparse_step=1, mlp_only_layers=[], norm_topk_prob=True)
TOKS = [int(x) for x in np.random.RandomState(1).randint(0, 256, 9)]


def _pack(tmp_path, kind, cfg, mode, bits, gs, pred=None):
    mod = qwen3 if kind == "qwen3" else qwen3_moe
    mx.random.seed(0)
    m = mod.Model(mod.ModelArgs.from_dict(dict(cfg, model_type=kind)))
    m.update(tree_map(lambda a: a * 4 if a.ndim >= 2 else a, m.parameters()))          # wider weights: the quantisation grid matters
    c = dict(cfg, model_type=kind)
    m, c = quantize_model(m, c, group_size=gs, bits=bits, mode=mode, quant_predicate=pred)
    mx.eval(m.parameters())
    save_model(str(tmp_path), m)
    save_config(c, os.path.join(str(tmp_path), "config.json"))
    return m


def _v2(path, chunks):
    import json
    raw = json.load(open(os.path.join(path, "config.json")))
    bc = dict(wire.flatten_config(raw), model_type=raw["model_type"])                       # mlx_engine.load_meta, config.json packs
    W = MlxPackWeights(path, family=family_for(raw["model_type"]))
    ex = Executor(build(bc, W.names()), MLXBackend(), lambda n: W(n) if n in W else None, new_state)
    outs, p = [], 0
    for n in chunks:
        o = ex.run(tokens=mx.array(np.array(TOKS[p:p + n], np.int32)), pos=mx.array(np.arange(p, p + n, dtype=np.int32)), head_rows="all")["logits"]
        outs.append(np.asarray(o.astype(mx.float32)).reshape(n, -1))
        p += n
    return np.concatenate(outs), W


def _ref(m, chunks):
    c, outs, p = make_prompt_cache(m), [], 0
    for n in chunks:
        outs.append(np.asarray(m(mx.array([TOKS[p:p + n]]), cache=c)[0].astype(mx.float32)))
        p += n
    return np.concatenate(outs)


def _mixed(path, module):
    return {"bits": 8, "group_size": 64} if "mlp" in path else True


CASES = [("affine", 4, 64, None, "mlx-affine4-g64"), ("affine", 8, 32, None, "mlx-affine8-g32"), ("mxfp4", 4, 32, None, "mlx-mxfp4-g32"),
         ("nvfp4", 4, 16, None, "mlx-nvfp4-g16"), ("mxfp8", 8, 32, None, "mlx-mxfp8-g32"), ("affine", 4, 64, _mixed, "mlx-affine8-g64")]


@pytest.mark.parametrize("kind,cfg", [("qwen3", BASE), ("qwen3", dict(BASE, tie_word_embeddings=True)), ("qwen3_moe", MOE)], ids=["dense", "tied", "moe"])
@pytest.mark.parametrize("mode,bits,gs,pred,tag", CASES, ids=["affine4", "affine8", "mxfp4", "nvfp4", "mxfp8", "mixed"])
def test_mlx_quant_pack_serves_as_mlx_lm(tmp_path, kind, cfg, mode, bits, gs, pred, tag):
    mx.set_default_device(mx.cpu)
    m = _pack(tmp_path, kind, cfg, mode, bits, gs, pred)
    for chunks in ((9,), (6, 1, 1, 1)):
        ref = _ref(m, chunks)
        got, W = _v2(str(tmp_path), chunks)
        rel = np.max(np.abs(got - ref), -1) / np.max(np.abs(ref), -1)
        assert rel.max() < 1e-5 and (got.argmax(-1) == ref.argmax(-1)).all(), (chunks, float(rel.max()))
    tags = set(W.bound.values())
    assert tag in tags, tags                                                                  # the quantised linears were bound by the mlx-quant binder
    assert not any(t.startswith("dense-") and t != "dense-f32" for t in tags), tags          # nothing dequantised to a dense copy (norms stay f32)
    if kind == "qwen3_moe":
        assert any(t.startswith("mlx-stack-") for t in tags), tags                            # switch_mlp experts as one stacked quantised tensor


def test_quant_params_per_path_and_shape_check():
    cfg = {"quantization": {"group_size": 64, "bits": 4, "mode": "affine", "model.layers.0.mlp.gate": {"group_size": 64, "bits": 8}}}
    assert _mlx_quant_params(cfg, "model.layers.0.self_attn.q_proj", (128, 16), (128, 2), True)[:3] == (64, 4, "affine")
    assert _mlx_quant_params(cfg, "model.layers.0.mlp.gate", (8, 32), (8, 2), True)[:3] == (64, 8, "affine")
    with pytest.raises(ValueError, match="does not match the stored shapes"):
        _mlx_quant_params(cfg, "model.layers.0.self_attn.q_proj", (128, 16), (128, 4), True)       # scales of another group size
    with pytest.raises(ValueError, match="biases"):
        _mlx_quant_params({"quantization": {"mode": "mxfp4", "group_size": 32, "bits": 4}}, "p", (128, 16), (128, 4), True)
