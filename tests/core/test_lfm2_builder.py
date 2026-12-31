# SPDX-License-Identifier: MIT
import pytest
pytest.importorskip("torch")                                       # the torch-less venv skips this module, it does not error
import torch

from kyojin_core.add import wire
from kyojin_core.backends.torch_ref import TorchRef
from kyojin_core.graph import builders


def test_lfm2_moe_builder_and_table():
    assert wire.family_for("lfm2_moe") == "lfm2"
    assert wire.family_for("lfm2") == "lfm2"
    cfg = {
        "model_type": "lfm2_moe",
        "hidden_size": 2048,
        "intermediate_size": 7168,
        "moe_intermediate_size": 1792,
        "num_hidden_layers": 4,
        "num_dense_layers": 2,
        "num_attention_heads": 32,
        "num_key_value_heads": 8,
        "conv_L_cache": 3,
        "norm_eps": 1e-5,
        "num_experts": 32,
        "num_experts_per_tok": 4,
        "norm_topk_prob": True,
        "routed_scaling_factor": 1.0,
        "use_expert_bias": True,
        "layer_types": ["conv", "conv", "full_attention", "conv"],
        "rope_parameters": {"rope_theta": 5000000},
        "vocab_size": 128000,
    }
    g = builders.build(cfg)
    assert g.model_type == "lfm2_moe"
    blocks = [n.block for n in g.nodes]
    assert blocks.count("gated_short_conv") == 3
    assert blocks.count("attn_gqa") == 1
    assert blocks.count("dense_mlp") == 2
    assert blocks.count("moe_experts") == 2
    r2 = next(n for n in g.nodes if n.id == "l2.route")
    assert r2.params["score"] == "sigmoid" and "bias" in r2.weights
    qr = next(n for n in g.nodes if n.id == "l2.qr")
    assert qr.params["base"] == 5000000.0
    assert g.states["conv0"]["kind"] == "conv"

    # full_attn_idxs schedule + use_expert_bias=False + conv_bias=True
    cfg2 = dict(cfg, layer_types=None, full_attn_idxs=[1, 3], use_expert_bias=False, conv_bias=True)
    g2 = builders.build(cfg2)
    b2 = [n.block for n in g2.nodes]
    assert b2.count("gated_short_conv") == 2 and b2.count("attn_gqa") == 2
    assert "conv_bias" in next(n for n in g2.nodes if n.id == "l0.conv").weights
    assert "bias" not in next(n for n in g2.nodes if n.id == "l2.route").weights


def test_gated_short_conv_step_equals_prefill_and_snapshot_safe():
    torch.manual_seed(0)
    be = TorchRef("cpu")
    D, T, K = 8, 5, 3
    in_proj = torch.randn(3 * D, D)
    conv = torch.randn(D, 1, K)
    out_proj = torch.randn(D, D)
    x = torch.randn(T, D)

    # Full prefill
    st_full = {}
    y_full = be.gated_short_conv(x, k=K, in_proj=in_proj, conv=conv, out_proj=out_proj, state=st_full)

    # Token-by-token decode + snapshot/restore mid-sequence
    st_step = {}
    ys = []
    snap = None
    for t in range(T):
        if t == 2:
            snap = dict(st_step)
        ys.append(be.gated_short_conv(x[t:t + 1], k=K, in_proj=in_proj, conv=conv, out_proj=out_proj, state=st_step))
    y_step = torch.cat(ys, dim=0)
    assert torch.allclose(y_full, y_step, atol=1e-5, rtol=1e-5)

    # Restore snapshot at t=2 and replay t=2..4 -> must match exactly (snapshot was NOT mutated in place!)
    st_step.clear()
    st_step.update(snap)
    ys_replay = [be.gated_short_conv(x[t:t + 1], k=K, in_proj=in_proj, conv=conv, out_proj=out_proj, state=st_step) for t in range(2, T)]
    assert torch.allclose(y_full[2:], torch.cat(ys_replay, dim=0), atol=1e-5, rtol=1e-5)
