"""Unit tests for M21B-2: HF inkling2_loop builder, shape-driven short_conv/rel_bias_table, and incremental kpool_indexer."""
from __future__ import annotations

import pytest

torch = pytest.importorskip("torch")


def test_build_inkling2_hf_config_and_canonical_names():
    from kyojin_core.graph import builders

    cfg = {
        "model_type": "inkling2_loop",
        "text_config": {
            "model_type": "inkling2_loop_text",
            "hidden_size": 256,
            "num_hidden_layers": 6,
            "vocab_size": 1024,
            "unpadded_vocab_size": 1000,
            "num_attention_heads": 4,
            "num_key_value_heads": 2,
            "head_dim": 64,
            "d_rel": 8,
            "rel_extent": 32,
            "log_scaling_n_floor": 64,
            "log_scaling_alpha": 0.1,
            "rms_norm_eps": 1e-6,
            "qk_l2_clip_threshold": 16.0,
            "rel_l2_clip_threshold": 8.0,
            "local_layer_ids": [0, 1, 2, 4],
            "sconv_kernel_size": 4,
            "final_logit_softcapping": 30.0,
            "sliding_window_size": 16,
            "n_layers_per_attn_res_block": 2,
            "n_routed_experts": 16,
            "num_experts_per_tok": 4,
            "mlp_gate_softcap": 4.0,
            "mlp_up_softcap": 25.0,
            "route_scale": 8.0,
            "loop_config": {"core_start": 2, "core_end": 4, "num_passes": 3},
        },
    }
    g = builders.build(cfg)
    # 6 physical layers + (3 - 1) * (4 - 2) = 10 applications
    assert g.config["block_count"] == 10
    assert g.config["vocab_size_unpadded"] == 1000
    assert g.nodes[0].weights["table"] == "embed.weight"
    assert g.nodes[-1].weights["weight"] == "head.weight"
    assert g.nodes[-1].params["vocab"] == 1000
    # Layer 0 has no prior attn_res_query
    assert not any(n.id == "a0.mix" for n in g.nodes)
    # Local layers use sliding_window_size (16), global layers use rel_extent (32)
    tab0 = next(n for n in g.nodes if n.id == "a0.tab")
    tab3 = next(n for n in g.nodes if n.id == "a3.tab")
    assert tab0.params["extent"] == 16
    assert tab3.params["extent"] == 32
    assert g.states["kv0"].get("bias_sink") is True
    exp_nodes = [n for n in g.nodes if n.block == "moe_experts"]
    assert len(exp_nodes) == 10
    assert exp_nodes[0].weights["gate_up"] == "layers.0.moe.experts.gate_up.weight"
    assert exp_nodes[0].weights["down"] == "layers.0.moe.experts.down.weight"
    assert any(n.block == "loop_control" for n in g.nodes)


def test_torch_ref_shape_driven_conv_and_rel_bias():
    from kyojin_core.backends.torch_ref import TorchRef

    be = TorchRef("cpu")
    torch.manual_seed(0)
    # rel_bias_table accepts both [ext, d_rel] (GGUF) and [d_rel, ext] (HF)
    R = torch.randn(3, 4, 8)
    t_gguf = torch.randn(32, 8)
    t_hf = t_gguf.T.contiguous()
    y_gguf = be.rel_bias_table(R, extent=32, table=t_gguf)
    y_hf = be.rel_bias_table(R, extent=32, table=t_hf)
    assert torch.allclose(y_gguf, y_hf, atol=1e-6)

    # short_conv accepts [C, 4], [C, 1, 4], and HF dynamic static_w [4, C] (reversed lag order)
    x = torch.randn(5, 16)
    taps_ck = torch.randn(16, 4)
    st1 = {"spec": {"channels": 16}}
    st2 = {"spec": {"channels": 16}}
    st3 = {"spec": {"channels": 16}}
    y1 = be.short_conv(x, k=4, channels=16, dynamic=False, off=0, heads=1, taps=taps_ck, state=st1)
    y2 = be.short_conv(x, k=4, channels=16, dynamic=False, off=0, heads=1, taps=taps_ck[:, None, :], state=st2)
    y3 = be.short_conv(x, k=4, channels=16, dynamic=False, off=0, heads=1, taps=taps_ck.T.flip(0).contiguous(), state=st3)
    assert torch.allclose(y1, y2, atol=1e-6)
    assert torch.allclose(y1, y3, atol=1e-6)


def test_incremental_kpool_indexer_matches_full_recompute():
    from kyojin_core.backends.torch_ref import TorchRef

    be = TorchRef("cpu")
    torch.manual_seed(42)
    D, H, d, k = 32, 4, 16, 4
    w = {
        "attn_k": torch.randn(d, D) * 0.1,
        "attn_q_b": torch.randn(H * d, D) * 0.1,
        "k_norm": torch.ones(d),
        "k_norm_bias": torch.zeros(d),
        "proj": torch.randn(H, D) * 0.1,
        "ape": torch.randn(k, d) * 0.1,
        "gate": torch.randn(d, D) * 0.1,
    }
    xs = torch.randn(14, D)
    qas = torch.randn(14, D)
    # Full pass (one chunk of 14)
    st_full = {}
    allow_full = be.kpool_indexer(xs, qas, n_head=H, head_dim=d, top_k=8, kpool=k, select_tail=True, rope_dim=0, rope_base=1e4, eps=1e-6, state=st_full, **w)
    # Prefill 6 + 8 single-token decode steps (exercises incremental pk cache across pool boundaries)
    st_inc = {}
    be.kpool_indexer(xs[:6], qas[:6], n_head=H, head_dim=d, top_k=8, kpool=k, select_tail=True, rope_dim=0, rope_base=1e4, eps=1e-6, state=st_inc, **w)
    last_allow = None
    for t in range(6, 14):
        last_allow = be.kpool_indexer(xs[t:t + 1], qas[t:t + 1], n_head=H, head_dim=d, top_k=8, kpool=k, select_tail=True, rope_dim=0, rope_base=1e4, eps=1e-6, state=st_inc, **w)
    assert torch.allclose(st_inc["pk"][:14 // k], st_full["pk"][:14 // k], atol=1e-5)
    assert st_inc["n"] == 14 and st_inc["gt_buf"].shape[0] == k and st_inc["ik_buf"].shape[0] == k
    assert torch.allclose(st_inc["gt_buf"][:14 % k], st_full["gt_buf"][:14 % k], atol=1e-5)
    assert torch.allclose(st_inc["ik_buf"][:14 % k], st_full["ik_buf"][:14 % k], atol=1e-5)
    assert torch.equal(last_allow[0], allow_full[-1])
