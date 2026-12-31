"""A tiny ERNIE-5.5 pack in the SERVED layout (HF tensor names, EXL3 trellis linears, FP8 block-128 tensors with their scale grids, f32
hyper-connection tensors, the DSpark stages under model.mtp.N (3, the builder's default) + the DSpark head), numpy only (the MLX venv has no torch). Shapes follow
tests/ernie55/synth.config(). Used to check that the generic table path (weights/tables/ernie5_5_moe.json) binds what the family resolver binds."""
import json
import os

import numpy as np

from tests.ernie55.toy_config import config as synth_cfg
from tests.weights.synth import write_st


def _bf16(a):
    u = np.ascontiguousarray(a, np.float32).view(np.uint32)
    return ((u + 0x7FFF + ((u >> 16) & 1)) >> 16).astype(np.uint16)


class _W:
    def __init__(self, seed):
        self.rs = np.random.RandomState(seed)
        self.t = {}

    def bf16(self, n, *shape, sc=0.15):
        self.t[n] = ("BF16", shape, _bf16(self.rs.randn(*shape) * sc).tobytes())

    def f32(self, n, *shape, sc=0.1):
        self.t[n] = ("F32", shape, (self.rs.randn(*shape) * sc).astype(np.float32).tobytes())

    def fp8(self, n, scale_name, R, C):
        q = self.rs.randint(0, 256, (R, C)).astype(np.uint8)
        q[(q & 0x7F) == 0x7F] = 0x3C                                       # no e4m3 NaN codes
        self.t[n] = ("U8", (R, C), q.tobytes())
        s = (self.rs.rand(-(-R // 128), -(-C // 128)) * 0.02 + 0.001).astype(np.float32)
        self.t[scale_name] = ("F32", s.shape, s.tobytes())

    def exl3(self, stem, nout, kin, bits=2):
        self.t[stem + ".trellis"] = ("I16", (kin // 16, nout // 16, 16 * bits), self.rs.randint(-2 ** 15, 2 ** 15, (kin // 16, nout // 16, 16 * bits)).astype(np.int16).tobytes())
        self.t[stem + ".suh"] = ("F16", (kin,), (self.rs.rand(kin) + 0.5).astype(np.float16).tobytes())
        self.t[stem + ".svh"] = ("F16", (nout,), (self.rs.rand(nout) + 0.5).astype(np.float16).tobytes())
        self.t[stem + ".mul1"] = ("I32", (), np.array(1, np.int32).tobytes())

    def lin(self, stem, nout, kin, exl3):
        if exl3:
            self.exl3(stem, nout, kin)
        else:
            self.bf16(stem + ".weight", nout, kin)


def write_pack(d, seed=0, n_stage=3):
    """write config.json + model.safetensors under d; returns the config"""
    c = synth_cfg()
    D, H, hd, V, hc = c["hidden_size"], c["num_attention_heads"], c["head_dim"], c["vocab_size"], c["hc_mult"]
    G, OL, QL, E, LAT, FF = c["o_groups"], c["o_lora_rank"], c["q_lora_rank"], c["n_routed_experts"], c["moe_latent_size"], c["moe_intermediate_size"]
    R, P, NO, VD = c["hybrid_mla_kv_lora_rank"], c["hybrid_mla_qk_rope_head_dim"], c["hybrid_mla_qk_nope_head_dim"], c["hybrid_mla_v_head_dim"]
    nl, ratios, kd = c["num_hidden_layers"], c["compress_ratios"], int(c["first_k_dense_replace"])
    w = _W(seed)
    w.bf16("model.embed_tokens.weight", V, D, sc=1.0)
    w.exl3("lm_head", V, D)
    w.bf16("model.norm.weight", D)
    w.f32("model.mhc_contract.hc_head_fn", hc * D, hc, sc=0.05)
    w.f32("model.mhc_contract.hc_head_base", hc)
    w.f32("model.mhc_contract.hc_head_scale", 1)
    w.bf16("model.lm_head.multimax_ranges", 4, sc=8.0)
    w.bf16("model.lm_head.multimax_ts", 4, sc=0.1)

    def layer(p, i, mla, stage):
        q = not stage                                                          # served pack: main-layer linears in EXL3, DSpark stage linears in bf16
        w.bf16(p + "input_layernorm.weight", D)
        w.bf16(p + "post_attention_layernorm.weight", D)
        for h in ("self_attention_hyper_connection", "mlp_hyper_connection"):
            w.f32(f"{p}{h}.mapping_proj.weight", hc * D, (2 + hc) * hc, sc=0.05)
            w.f32(f"{p}{h}.bias", (2 + hc) * hc)
            for a in ("alpha_pre", "alpha_post", "alpha_res"):
                w.f32(f"{p}{h}.{a}", 1, sc=1.0)
        a = p + "self_attn."
        if mla:
            w.lin(a + "q_a_proj", QL, D, q)
            w.bf16(a + "q_a_layernorm.weight", QL)
            w.lin(a + "q_b_proj", H * (NO + P), QL, q)
            w.lin(a + "gate_proj", H * VD, QL, q)
            w.fp8(a + "kv_a_proj_with_mqa.weight", a + "kv_a_proj_with_mqa.weight_scale_inv", R + P, D)
            w.bf16(a + "kv_a_layernorm.weight", R)
            w.fp8(a + "kv_b_proj.weight", a + "kv_b_proj.weight_scale_inv", H * (NO + VD), R)
            w.lin(a + "o_proj", D, H * VD, q)
            w.bf16(a + "core_attention.softmax_offset", H)
        else:
            w.lin(a + "linear_q_down_proj", QL, D, q)
            w.bf16(a + "q_layernorm.weight", QL)
            w.lin(a + "linear_q_up_proj", H * hd, QL, q)
            w.lin(a + "gate_proj", G * OL, QL, q)
            w.lin(a + "linear_kv_proj", hd, D, q)
            w.bf16(a + "kv_layernorm.weight", hd)
            if stage:
                w.bf16(a + "linear_o_group_proj", G * OL, H * hd // G)
            else:
                w.fp8(a + "linear_o_group_proj", a + "linear_o_group_proj_scale_inv", G * OL, H * hd // G)
            w.lin(a + "o_proj", D, G * OL, q)
            w.f32(a + "core_attention.attn_sink", H)
            if not stage and ratios[i]:
                cp = a + "core_attention.compressor."
                w.bf16(cp + "linear_wkv.weight", hd, D)
                w.bf16(cp + "linear_wgate.weight", hd, D)
                w.f32(cp + "ape", 128, hd)
                w.bf16(cp + "norm.weight", hd)
        w.bf16(a + "vha_postmix_U", H, 2, sc=0.3)
        w.bf16(a + "vha_postmix_V", H, 2, sc=0.3)
        m = p + "block_sparse_moe."
        if not stage and i < kd:
            w.lin(p + "mlp.gate_proj", FF * 2, D, q)
            w.lin(p + "mlp.up_proj", FF * 2, D, q)
            w.lin(p + "mlp.down_proj", D, FF * 2, q)
            return
        w.bf16(m + "gate.weight", E, D)
        w.bf16(m + "gate.weight_1", E, D)
        w.f32(m + "e_score_correction_bias", E)
        w.f32(m + "gate.routed_scaling_factor_param", E)
        w.lin(m + "fc1_latent_proj", LAT, D, q)
        w.lin(m + "fc2_latent_proj", D, LAT, q)
        w.bf16(m + "latent_norm.weight", LAT)
        w.lin(m + "shared_experts.w1", FF * 2, D, q)
        w.lin(m + "shared_experts.w3", FF * 2, D, q)
        w.lin(m + "shared_experts.w2", D, FF * 2, q)
        for e in range(E):
            w.exl3(f"{m}experts.{e}.w1", FF, LAT)
            w.exl3(f"{m}experts.{e}.w3", FF, LAT)
            w.exl3(f"{m}experts.{e}.w2", LAT, FF)

    for i in range(nl):
        layer(f"model.layers.{i}.", i, ratios[i] == -2, False)
    for s in range(n_stage):
        layer(f"model.mtp.{s}.", nl + s, False, True)
    M = "model.mtp."
    nf = len(c["dspark_target_layer_ids"])
    w.bf16(M + "feature_projection.weight", D, nf * D)
    w.bf16(M + "feature_norm.weight", D)
    w.bf16(M + "norm.weight", D)
    w.f32(M + "mhc_contract.hc_head_fn", hc * D, hc, sc=0.05)
    w.f32(M + "mhc_contract.hc_head_base", hc)
    w.f32(M + "mhc_contract.hc_head_scale", 1)
    w.bf16(M + "markov_head.markov_w1.weight", 16, V)
    w.bf16(M + "markov_head.markov_w2.weight", V, 16)
    w.bf16(M + "confidence_head.projection.weight", 1, D + 16)
    os.makedirs(d, exist_ok=True)
    write_st(os.path.join(d, "model.safetensors"), w.t)
    json.dump({"weight_map": {k: "model.safetensors" for k in w.t}}, open(os.path.join(d, "model.safetensors.index.json"), "w"))
    json.dump(c, open(os.path.join(d, "config.json"), "w"))
    return c
