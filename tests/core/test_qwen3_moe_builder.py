# SPDX-License-Identifier: MIT
from kyojin_core.add import wire
from kyojin_core.graph import builders


def test_family_for_underscore_normalization():
    assert wire.family_for("qwen3_moe") == "qwen3moe"
    assert wire.family_for("qwen3moe") == "qwen3moe"
    assert wire.family_for("qwen3_5") == "qwen3_5"


def test_build_qwen3_moe_graph_and_mlp_only_layers():
    cfg = {
        "model_type": "qwen3_moe",
        "num_hidden_layers": 2,
        "hidden_size": 2048,
        "rms_norm_eps": 1e-6,
        "num_attention_heads": 32,
        "num_key_value_heads": 4,
        "head_dim": 128,
        "rope_theta": 1000000.0,
        "num_experts": 128,
        "num_experts_per_tok": 8,
        "norm_topk_prob": True,
        "mlp_only_layers": [0],
        "vocab_size": 151936,
    }
    tensors = {
        "embed.weight", "final_norm.weight", "head.weight",
        "layers.0.attn_norm.weight", "layers.0.ffn_norm.weight",
        "layers.0.attn.q.weight", "layers.0.attn.k.weight", "layers.0.attn.v.weight", "layers.0.attn.o.weight",
        "layers.0.attn.q_norm.weight", "layers.0.attn.k_norm.weight",
        "layers.0.mlp.gate.weight", "layers.0.mlp.up.weight", "layers.0.mlp.down.weight",
        "layers.1.attn_norm.weight", "layers.1.ffn_norm.weight",
        "layers.1.attn.q.weight", "layers.1.attn.k.weight", "layers.1.attn.v.weight", "layers.1.attn.o.weight",
        "layers.1.attn.q_norm.weight", "layers.1.attn.k_norm.weight",
        "layers.1.moe.router.weight",
    }
    g = builders.build(cfg, tensors)
    assert g.model_type == "qwen3_moe"
    blocks = {n.block for n in g.nodes}
    assert {"embed", "rmsnorm", "linear", "rope_heads", "attn_gqa", "dense_mlp", "moe_route", "moe_experts", "lm_head"} <= blocks
    assert set(g.states) == {"kv0", "kv1"}
    route_nodes = [n for n in g.nodes if n.block == "moe_route"]
    assert len(route_nodes) == 1 and route_nodes[0].params["score"] == "softmax" and route_nodes[0].params["norm"] is True


def test_raw_weights_per_expert_stack():
    class _FakeWS:
        def __init__(self, d):
            self._d = d
        def __contains__(self, k):
            return k in self._d
        def get(self, k):
            return self._d[k]

    ws = _FakeWS({
        "layers.0.moe.experts.0.gate.weight": "g0",
        "layers.0.moe.experts.1.gate.weight": "g1",
        "layers.0.moe.experts.2.gate.weight": "g2",
    })
    rw = wire.raw_weights(ws)
    st = rw("layers.0.moe.experts.gate.weight")
    assert st is not None and st.n_experts == 3
    assert [st[0], st[1], st[2]] == ["g0", "g1", "g2"]
    assert rw("layers.0.moe.experts.missing.weight") is None


def test_build_qwen3_moe_null_edge_cases_and_tensors_none():
    cfg = {
        "model_type": "qwen3_moe",
        "num_hidden_layers": 2,
        "hidden_size": 1024,
        "rms_norm_eps": 1e-6,
        "num_attention_heads": 16,
        "num_key_value_heads": 4,
        "rope_parameters": {"rope_theta": None, "partial_rotary_factor": None},
        "num_experts": 8,
        "num_experts_per_tok": 2,
        "decoder_sparse_step": 0,
        "tie_word_embeddings": True,
        "vocab_size": 32000,
    }
    g = builders.build(cfg, None)
    assert all(n.block != "moe_route" for n in g.nodes)
    head = [n for n in g.nodes if n.block == "lm_head"][0]
    assert head.weights["weight"] == "embed.weight"
    # No shared expert or attention bias emitted when tensors=None and attention_bias=False
    assert not any("shared" in n.id for n in g.nodes)
    assert all("bias" not in n.weights for n in g.nodes if n.block == "linear")
