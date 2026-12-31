"""The draft layer of an EXL3 pack whose experts are stored one by one (`mtp.layers.0.mlp.experts.E.*`): the MLX provider answers for the stacked names its graph
asks for, so the head is found, and its experts bind as one stack (CPU)."""
import json

import numpy as np
import pytest

mx = pytest.importorskip("mlx.core")

from kyojin_core.backends.mlx_pack_backend import MlxPackWeights  # noqa: E402
from kyojin_core.spec.heads.mtp_head import mtp_graph  # noqa: E402
from kyojin_core.weights.source import open_weights  # noqa: E402
from tests.weights.synth import write_st  # noqa: E402

H, HC, HD, NH, FF, E, V, RK = 32, 4, 16, 2, 16, 2, 48, 16
CFG = {"model_type": "qwen4_moe", "text_config": {
    "model_type": "qwen4_moe_text", "num_hidden_layers": 1, "layer_types": ["full_attention"], "hidden_size": H, "head_dim": HD, "num_attention_heads": NH,
    "num_key_value_heads": 1, "num_experts": E, "num_experts_per_tok": 1, "vocab_size": V, "rms_norm_eps": 1e-6, "mtp_num_hidden_layers": 1,
    "rope_parameters": {"rope_theta": 1e7, "partial_rotary_factor": 0.25, "rope_type": "default"}}}
L = "mtp.layers.0."
EXPERTS = "mtp.layers.0.moe.experts"


@pytest.fixture(autouse=True)
def _cpu():
    old = mx.default_device()
    mx.set_default_device(mx.cpu)
    yield
    mx.set_default_device(old)


def _pack(root, drop=()):
    r, ts = np.random.default_rng(0), {}

    def dense(n, *shape):
        ts[n + ".weight"] = ("F16", shape, r.normal(size=shape).astype(np.float16).tobytes())

    def exl3(n, k, out):
        ts[n + ".trellis"] = ("I16", (k // 16, out // 16, 64), r.integers(-3000, 3000, (k // 16, out // 16, 64), dtype=np.int16).tobytes())
        ts[n + ".suh"], ts[n + ".svh"] = (("F16", (w,), np.ones(w, np.float16).tobytes()) for w in (k, out))
        ts[n + ".mul1"] = ("I32", (), np.int32(1).tobytes())
    dense("model.language_model.embed_tokens", V, H)
    dense("lm_head", V, H)
    dense("mtp.pre_fc_norm_embedding", H)
    dense("mtp.pre_fc_norm_hidden", HC * H)
    for n in ("mtp.fc_embedding", "mtp.fc_hidden"):
        exl3(n, H, H)
    for n in ("mtp.hyper_connection_mixer", L + "attn_hyper_connection", L + "mlp_hyper_connection"):
        dense(n + ".hc_norm", HC * H)
        dense(n + ".input_mix_weight_down", RK, HC * H)
        dense(n + ".input_mix_weight_up", HC * H, RK)
        if n.startswith(L):
            dense(n + ".block_inject_weight", HC, HC * H)
    for n, k, out in (("q_proj", H, 2 * NH * HD), ("k_proj", H, HD), ("v_proj", H, HD), ("o_proj", NH * HD, H), ("indexer.index_qk_proj", H, 5 * 128)):
        exl3(L + "self_attn." + n, k, out)
    for n, w in (("q_norm", HD), ("k_norm", HD), ("indexer.q_layernorm", 128), ("indexer.k_layernorm", 128)):
        dense(L + "self_attn." + n, w)
    dense(L + "mlp.gate", E, H)
    dense(L + "mlp.shared_expert_gate", 1, H)
    for m in [f"mlp.experts.{e}" for e in range(E)] + ["mlp.shared_expert"]:
        for n, k, out in (("gate_proj", H, FF), ("up_proj", H, FF), ("down_proj", FF, H)):
            exl3(f"{L}{m}.{n}", k, out)
    (root / "config.json").write_text(json.dumps(CFG))
    write_st(str(root / "model.safetensors"), {n: t for n, t in ts.items() if not n.startswith(tuple(drop) or ("-",))})
    return open_weights(str(root), family="qwen38_flash")


def test_the_draft_layer_is_found_and_its_experts_bind_as_one_stack(tmp_path):
    ws = _pack(tmp_path)
    W = MlxPackWeights(ws)
    g = mtp_graph(CFG, W)
    assert g is not None and g.config["mtp_input"]["tap"] == "l0.out"
    stack = W(EXPERTS + ".gate.weight")
    assert stack is not None and W.bound[EXPERTS] == f"exl3-moe-{E}"
    assert W(EXPERTS + ".up.weight") is stack and W(EXPERTS + ".down.weight") is stack
    W.release_source()
    W.close()
    ws.close()


@pytest.mark.parametrize("gone", ["mtp.", "mtp.fc_hidden", L + "mlp.experts."])
def test_a_pack_without_the_whole_draft_layer_has_no_head(tmp_path, gone):
    ws = _pack(tmp_path, drop=(gone,))
    assert mtp_graph(CFG, MlxPackWeights(ws)) is None
    ws.close()
