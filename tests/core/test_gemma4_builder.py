"""Tests for native Gemma 4 (dense & MoE) weight mapping, graph builder, and exact TorchRef numerical parity."""
from __future__ import annotations

import math

import pytest
pytest.importorskip("torch")                                       # the torch-less venv skips this module, it does not error
import torch
import torch.nn.functional as F

from kyojin_core.graph import Executor, build
from kyojin_core.backends.torch_ref import TorchRef, new_state
from kyojin_core.weights.names import family_for_gguf_arch, load_table


def _rms(x: torch.Tensor, eps: float) -> torch.Tensor:
    return x * torch.rsqrt(x.float().pow(2).mean(-1, keepdim=True) + eps).to(x.dtype)


def _rope_proportional(x: torch.Tensor, pos: torch.Tensor, head_dim: int, prf: float, base: float, proportional: bool) -> torch.Tensor:
    T = x.shape[0]
    xh = x.reshape(T, -1, head_dim).float()
    rd = int(head_dim * prf)
    if proportional and rd < head_dim:
        # Exact HF Gemma 4 proportional RoPE: zero-padded inv_freq of length head_dim // 2 + full head_dim rotate_half
        hr = rd // 2
        inv_rot = 1.0 / (base ** (torch.arange(0, rd, 2, dtype=torch.float32) / head_dim))
        inv = torch.cat([inv_rot, torch.zeros(head_dim // 2 - hr, dtype=torch.float32)])
        emb = torch.cat([pos.float()[:, None] * inv[None, :], pos.float()[:, None] * inv[None, :]], -1)
        c, s = emb.cos()[:, None, :], emb.sin()[:, None, :]
        rot_half = torch.cat([-xh[..., head_dim // 2 :], xh[..., : head_dim // 2]], -1)
        return (xh * c + rot_half * s).reshape(x.shape)
    inv = 1.0 / (base ** (torch.arange(0, rd, 2, dtype=torch.float32) / rd))
    ang = pos.float()[:, None] * inv[None, :]
    c, s = ang.cos()[:, None, :], ang.sin()[:, None, :]
    x1, x2 = xh[..., : rd // 2], xh[..., rd // 2 : rd]
    rot = torch.cat([x1 * c - x2 * s, x2 * c + x1 * s], -1)
    if rd < head_dim:
        rot = torch.cat([rot, xh[..., rd:]], -1)
    return rot.reshape(x.shape)


class _MatStack:
    def __init__(self, mats):
        self.mats = mats
        self.n_experts = len(mats)
        self.n_in = mats[0].shape[1]

    def mm(self, e: int, x: torch.Tensor) -> torch.Tensor:
        return x @ self.mats[e].T


def test_gemma4_weight_table_mapping():
    assert family_for_gguf_arch("gemma4") == "gemma4"
    assert family_for_gguf_arch("gemma4_text") == "gemma4"
    tbl = load_table("gemma4")
    assert tbl.map("hf", "model.language_model.embed_tokens.weight") == "embed.weight"
    assert tbl.map("hf", "model.embed_tokens.weight") == "embed.weight"
    assert tbl.map("hf", "lm_head.weight") == "head.weight"
    assert tbl.map("hf", "model.language_model.layers.3.input_layernorm.weight") == "layers.3.attn_norm.weight"
    assert tbl.map("hf", "model.language_model.layers.3.post_attention_layernorm.weight") == "layers.3.attn_post_norm.weight"
    assert tbl.map("hf", "model.language_model.layers.3.post_feedforward_layernorm_1.weight") == "layers.3.ffn_post_norm_1.weight"
    assert tbl.map("hf", "model.language_model.layers.3.pre_feedforward_layernorm_2.weight") == "layers.3.ffn_norm_2.weight"
    assert tbl.map("hf", "model.language_model.layers.3.post_feedforward_layernorm_2.weight") == "layers.3.ffn_post_norm_2.weight"
    assert tbl.map("hf", "model.language_model.layers.3.router.proj.weight") == "layers.3.moe.router.weight"
    assert tbl.map("hf", "model.language_model.layers.3.router.scale") == "layers.3.moe.router_scale"
    assert tbl.map("hf", "model.language_model.layers.3.router.per_expert_scale") == "layers.3.moe.per_expert_scale"
    assert tbl.map("hf", "model.language_model.layers.3.experts.7.gate_proj.weight") == "layers.3.moe.experts.7.gate.weight"
    assert tbl.map("hf", "model.language_model.layers.3.layer_scalar") == "layers.3.layer_scalar"


def test_gemma4_builder_and_torchref_exact_parity():
    torch.manual_seed(42)
    D, V = 32, 48
    nh, nkv_loc, nkv_glob = 4, 2, 1
    hd_loc, hd_glob = 8, 16
    I_dense, I_moe, E, K = 24, 12, 4, 2
    eps = 1e-6
    swa = 3
    softcap = 30.0
    cfg = {
        "model_type": "gemma4",
        "text_config": {
            "model_type": "gemma4_text",
            "hidden_size": D,
            "vocab_size": V,
            "num_hidden_layers": 2,
            "num_attention_heads": nh,
            "num_key_value_heads": nkv_loc,
            "num_global_key_value_heads": nkv_glob,
            "head_dim": hd_loc,
            "global_head_dim": hd_glob,
            "attention_k_eq_v": True,
            "layer_types": ["sliding_attention", "full_attention"],
            "sliding_window": swa,
            "rms_norm_eps": eps,
            "rope_parameters": {
                "sliding_attention": {"rope_theta": 10000.0, "rope_type": "default"},
                "full_attention": {"rope_theta": 1000000.0, "rope_type": "proportional", "partial_rotary_factor": 0.25},
            },
            "enable_moe_block": True,
            "num_experts": E,
            "top_k_experts": K,
            "intermediate_size": I_dense,
            "moe_intermediate_size": I_moe,
            "final_logit_softcapping": softcap,
        },
    }

    W = {
        "embed.weight": torch.randn(V, D) * 0.1,
        "final_norm.weight": torch.ones(D) + torch.randn(D) * 0.05,
        "head.weight": torch.randn(V, D) * 0.1,
    }
    for i, is_full in enumerate((False, True)):
        L = f"layers.{i}"
        hd = hd_glob if is_full else hd_loc
        nkv = nkv_glob if is_full else nkv_loc
        W[f"{L}.attn_norm.weight"] = torch.ones(D) + torch.randn(D) * 0.05
        W[f"{L}.attn_post_norm.weight"] = torch.ones(D) + torch.randn(D) * 0.05
        W[f"{L}.attn.q.weight"] = torch.randn(nh * hd, D) * 0.1
        W[f"{L}.attn.k.weight"] = torch.randn(nkv * hd, D) * 0.1
        if not is_full:
            W[f"{L}.attn.v.weight"] = torch.randn(nkv * hd, D) * 0.1
        W[f"{L}.attn.o.weight"] = torch.randn(D, nh * hd) * 0.1
        W[f"{L}.attn.q_norm.weight"] = torch.ones(hd) + torch.randn(hd) * 0.05
        W[f"{L}.attn.k_norm.weight"] = torch.ones(hd) + torch.randn(hd) * 0.05
        W[f"{L}.ffn_norm.weight"] = torch.ones(D) + torch.randn(D) * 0.05
        W[f"{L}.ffn_post_norm.weight"] = torch.ones(D) + torch.randn(D) * 0.05
        W[f"{L}.ffn_post_norm_1.weight"] = torch.ones(D) + torch.randn(D) * 0.05
        W[f"{L}.ffn_norm_2.weight"] = torch.ones(D) + torch.randn(D) * 0.05
        W[f"{L}.ffn_post_norm_2.weight"] = torch.ones(D) + torch.randn(D) * 0.05
        W[f"{L}.mlp.gate.weight"] = torch.randn(I_dense, D) * 0.1
        W[f"{L}.mlp.up.weight"] = torch.randn(I_dense, D) * 0.1
        W[f"{L}.mlp.down.weight"] = torch.randn(D, I_dense) * 0.1
        W[f"{L}.moe.router.weight"] = torch.randn(E, D) * 0.1
        W[f"{L}.moe.router_scale"] = torch.ones(D) + torch.randn(D) * 0.05
        W[f"{L}.moe.per_expert_scale"] = torch.ones(E) + torch.randn(E) * 0.1
        W[f"{L}.moe.experts.gate.weight"] = _MatStack([torch.randn(I_moe, D) * 0.1 for _ in range(E)])
        W[f"{L}.moe.experts.up.weight"] = _MatStack([torch.randn(I_moe, D) * 0.1 for _ in range(E)])
        W[f"{L}.moe.experts.down.weight"] = _MatStack([torch.randn(D, I_moe) * 0.1 for _ in range(E)])
        W[f"{L}.layer_scalar"] = torch.tensor([0.85 + 0.1 * i])

    g = build(cfg, set(W.keys()))
    g.validate()
    assert g.states["kv0"]["window"] == swa
    assert g.states["kv1"]["window"] == 0
    assert "layers.1.attn.v.weight" not in g.weight_names(optional=True)

    # Hand-written reference Gemma 4 forward pass
    ids = [2, 5, 11, 17, 23]
    pos = torch.arange(len(ids))
    h = W["embed.weight"][ids] * torch.tensor(D ** 0.5, dtype=torch.bfloat16).float().item()
    for i, is_full in enumerate((False, True)):
        L = f"layers.{i}"
        hd = hd_glob if is_full else hd_loc
        nkv = nkv_glob if is_full else nkv_loc
        x = _rms(h, eps) * W[f"{L}.attn_norm.weight"]
        q = x @ W[f"{L}.attn.q.weight"].T
        k_raw = x @ W[f"{L}.attn.k.weight"].T
        v_raw = k_raw if is_full else (x @ W[f"{L}.attn.v.weight"].T)
        q = (_rms(q.reshape(-1, nh, hd), eps) * W[f"{L}.attn.q_norm.weight"]).reshape(len(ids), -1)
        k = (_rms(k_raw.reshape(-1, nkv, hd), eps) * W[f"{L}.attn.k_norm.weight"]).reshape(len(ids), -1)
        v = _rms(v_raw.reshape(-1, nkv, hd), eps).reshape(len(ids), -1)
        if is_full:
            q = _rope_proportional(q, pos, hd, 0.25, 1000000.0, True)
            k = _rope_proportional(k, pos, hd, 0.25, 1000000.0, True)
        else:
            q = _rope_proportional(q, pos, hd, 1.0, 10000.0, False)
            k = _rope_proportional(k, pos, hd, 1.0, 10000.0, False)
        qh = q.reshape(len(ids), nh, hd)
        kh = k.reshape(len(ids), nkv, hd).repeat_interleave(nh // nkv, 1)
        vh = v.reshape(len(ids), nkv, hd).repeat_interleave(nh // nkv, 1)
        sc = torch.einsum("thd,nhd->htn", qh, kh)  # sm_scale = 1.0!
        vis = pos[None, :] <= pos[:, None]
        if not is_full:
            vis = vis & ((pos[:, None] - pos[None, :]) < swa)
        sc = sc.masked_fill(~vis[None], float("-inf"))
        a = torch.einsum("htn,nhd->thd", torch.softmax(sc, -1), vh).reshape(len(ids), -1)
        o = _rms(a @ W[f"{L}.attn.o.weight"].T, eps) * W[f"{L}.attn_post_norm.weight"]
        r1 = h + o
        xm = _rms(r1, eps) * W[f"{L}.ffn_norm.weight"]
        fd = (F.gelu(xm @ W[f"{L}.mlp.gate.weight"].T, approximate="tanh") * (xm @ W[f"{L}.mlp.up.weight"].T)) @ W[f"{L}.mlp.down.weight"].T
        fd = _rms(fd, eps) * W[f"{L}.ffn_post_norm_1.weight"]
        rin = (_rms(r1, eps) * W[f"{L}.moe.router_scale"]) * (D ** -0.5)
        probs = torch.softmax(rin @ W[f"{L}.moe.router.weight"].T, -1)
        w_top, sel = torch.topk(probs, K, dim=-1)
        w_top = (w_top / (w_top.sum(-1, keepdim=True) + 1e-20)) * W[f"{L}.moe.per_expert_scale"][sel]
        xmoe = _rms(r1, eps) * W[f"{L}.ffn_norm_2.weight"]
        fm = torch.zeros_like(xmoe)
        for ti in range(len(ids)):
            for si in range(K):
                ei = int(sel[ti, si])
                gg = xmoe[ti : ti + 1] @ W[f"{L}.moe.experts.gate.weight"].mats[ei].T
                uu = xmoe[ti : ti + 1] @ W[f"{L}.moe.experts.up.weight"].mats[ei].T
                fm[ti] += ((F.gelu(gg, approximate="tanh") * uu) @ W[f"{L}.moe.experts.down.weight"].mats[ei].T).squeeze(0) * w_top[ti, si]
        fm = _rms(fm, eps) * W[f"{L}.ffn_post_norm_2.weight"]
        ff = _rms(fd + fm, eps) * W[f"{L}.ffn_post_norm.weight"]
        h = (r1 + ff) * W[f"{L}.layer_scalar"]
    hn = _rms(h, eps) * W["final_norm.weight"]
    ref_logits = softcap * torch.tanh((hn @ W["head.weight"].T) / softcap)

    ex = Executor(g, TorchRef("cpu"), W.__getitem__, new_state)
    got_logits = ex.run(tokens=ids, pos=pos)["logits"]
    max_diff = (got_logits - ref_logits).abs().max().item()
    assert max_diff < 1e-5, f"max_diff={max_diff}"

    # Verify incremental prefill + decode matches full prefill
    ex2 = Executor(g, TorchRef("cpu"), W.__getitem__, new_state)
    ex2.run(tokens=ids[:3], pos=pos[:3])
    lg_step = ex2.run(tokens=ids[3:4], pos=pos[3:4])["logits"]
    lg_last = ex2.run(tokens=ids[4:5], pos=pos[4:5])["logits"]
    assert (lg_step[0] - ref_logits[3]).abs().max().item() < 1e-5
    assert (lg_last[0] - ref_logits[4]).abs().max().item() < 1e-5


def test_gemma4_proportional_rope_channel_pairing_and_config_guards():
    # Verify exact HF Gemma 4 proportional RoPE channel pairing:
    # head_dim=16, dims=4 -> (0,1) paired with (8,9); channels (2..7) and (10..15) strictly untouched!
    ref = TorchRef("cpu")
    x = torch.arange(1, 17, dtype=torch.float32).reshape(1, 16)
    pos = torch.tensor([5])
    out = ref.rope_heads(x, pos, dims=4, base=1000000.0, head_dim=16, mode="proportional")
    exp = _rope_proportional(x, pos, head_dim=16, prf=0.25, base=1000000.0, proportional=True)
    assert (out - exp).abs().max().item() < 1e-6
    assert torch.equal(out[0, 2:8], x[0, 2:8])
    assert torch.equal(out[0, 10:16], x[0, 10:16])
    assert not torch.equal(out[0, 0:2], x[0, 0:2])
    assert not torch.equal(out[0, 8:10], x[0, 8:10])

    # Verify JSON null optional fields do not crash dense Gemma 4 builder
    dense_cfg = {
        "model_type": "gemma4_text",
        "hidden_size": 32,
        "vocab_size": 64,
        "num_hidden_layers": 1,
        "num_attention_heads": 4,
        "num_key_value_heads": None,
        "num_global_key_value_heads": None,
        "head_dim": 8,
        "global_head_dim": None,
        "layer_types": ["full_attention"],
        "rope_parameters": {"full_attention": {"rope_theta": None, "partial_rotary_factor": None, "rope_type": "default"}},
        "enable_moe_block": False,
        "num_kv_shared_layers": 0,
        "hidden_size_per_layer_input": 0,
    }
    gd = build(dense_cfg)
    gd.validate()
    assert gd.nodes[-1].weights["weight"] == "embed.weight"  # Gemma 4 defaults tie_word_embeddings=True

    # Verify unsupported PLE and KV-shared layers fail explicitly
    with pytest.raises(NotImplementedError):
        build(dict(dense_cfg, hidden_size_per_layer_input=256))
    with pytest.raises(NotImplementedError):
        build(dict(dense_cfg, num_kv_shared_layers=4))

