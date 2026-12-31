"""The tiny ERNIE-5.5 config of the engine-level tests (no torch: the MLX venv imports it too)."""
import json
import os

BASE = json.load(open(os.path.join(os.path.dirname(__file__), "data", "config.json")))
SMALL = dict(num_hidden_layers=6, hidden_size=64, head_dim=32, qk_rope_head_dim=8, num_attention_heads=4, o_groups=2, o_lora_rank=16, q_lora_rank=16,
             sliding_window=16, hybrid_mla_num_attention_heads=4, hybrid_mla_kv_lora_rank=16, hybrid_mla_qk_rope_head_dim=8, hybrid_mla_qk_nope_head_dim=8,
             hybrid_mla_v_head_dim=8, hybrid_mla_q_lora_rank=16, n_routed_experts=8, num_experts_per_tok=2, moe_latent_size=16, moe_intermediate_size=16,
             intermediate_size=32, vocab_size=96, compress_ratios=[128, 128, -2, 128, 128, -2], quantization_config=None)


def config():
    c = dict(BASE)
    c.update(SMALL)
    c.pop("quantization_config")
    return c
