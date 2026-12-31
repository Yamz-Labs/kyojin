"""Shared tiny qwen3_5_moe config (TC) and random-weights fixture of the MLX CPU graph tests (test_mlx_batch_decode, test_mlx_pipelined_decode, test_mlx_rowtable_compile)."""
import numpy as np
import pytest

mx = pytest.importorskip("mlx.core")

from kyojin_core.weights.names import load_table  # noqa: E402

TC = dict(model_type="qwen3_5_moe", hidden_size=64, num_hidden_layers=4, num_attention_heads=4, num_key_value_heads=2, head_dim=16, rms_norm_eps=1e-6,
          vocab_size=97, max_position_embeddings=4096, linear_num_value_heads=4, linear_num_key_heads=2, linear_key_head_dim=16, linear_value_head_dim=16,
          linear_conv_kernel_dim=4, tie_word_embeddings=False, full_attention_interval=4, num_experts=8, num_experts_per_tok=3, shared_expert_intermediate_size=48,
          moe_intermediate_size=32, norm_topk_prob=True, intermediate_size=48, attn_output_gate=True,
          rope_parameters={"type": "default", "mrope_section": [2, 1, 1], "rope_theta": 10000.0, "partial_rotary_factor": 0.5})


@pytest.fixture(autouse=True)
def _cpu():
    old = mx.default_device()
    mx.set_default_device(mx.cpu)
    try:
        yield
    finally:
        mx.set_default_device(old)


@pytest.fixture(scope="module")
def weights():
    """random weights under the canonical qwen3_5_moe names (the mlx-lm class's parameter list mapped through the table, as tests/mlx/test_qwen3_5_moe_builder)"""
    mlm = pytest.importorskip("mlx_lm.models.qwen3_5_moe")
    from mlx.utils import tree_flatten
    mx.set_default_device(mx.cpu)
    m = mlm.Model(mlm.ModelArgs.from_dict({"model_type": "qwen3_5_moe", "text_config": dict(TC, model_type="qwen3_5_moe_text")}))
    rs, tab, W = np.random.RandomState(5), load_table("qwen3_5_moe"), {}
    for k, v in tree_flatten(m.parameters()):
        a = rs.normal(0, 0.08, v.shape).astype(np.float32)
        if k.endswith("A_log"):
            a = np.log(rs.uniform(1, 8, v.shape)).astype(np.float32)
        if k.endswith("embed_tokens.weight"):
            a = rs.normal(0, 1.0, v.shape).astype(np.float32)
        k = k.replace("language_model.model.", "model.language_model.").replace("language_model.lm_head", "lm_head")
        if "conv1d.weight" in k:
            a = np.moveaxis(a, 2, 1)
        c = tab.map("hf", k)
        assert c, k
        W[c] = mx.array(a)
    return W
