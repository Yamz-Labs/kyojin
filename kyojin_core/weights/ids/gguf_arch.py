# SPDX-License-Identifier: MIT
"""GGUF (llama.cpp) tensor names -> Hugging Face names of the architectures the engine runs, and the config.json a bare GGUF file can stand in for (numpy-free, mlx-free)."""
from __future__ import annotations

import json
import os
import re
from dataclasses import dataclass, field

from kyojin_core.ext.mlx import foreign_gguf as GF

# ---------------------------------------------------------------------------------------------------------- one table per architecture
# Source of every name below: llama.cpp gguf-py/gguf/tensor_mapping.py + constants.py (MODEL_TENSORS) at LLAMA_CPP_COMMIT, checked against the HF names of
# the mlx-lm class by tests/test_gguf_arch.py (which also replays the converter's transforms in the other direction). A GGUF kind is the tensor name
# after `blk.N.` without its `.weight` / `.bias`; the HF side is the module path under `model.layers.N.` (the suffix is put back). `exact` keys carry
# their suffix (or have none: `ssm_a`) and give the whole HF tensor path.
LLAMA_CPP_COMMIT = "29c720eaf72fcf8e4e61a56a88b994d92668261d"

_TOP = {"token_embd.weight": "model.embed_tokens.weight", "output_norm.weight": "model.norm.weight", "output.weight": "lm_head.weight"}
_BLK0 = {   # llama.cpp llama / qwen2 / qwen3 attention block: pre-attention norm, q k v o, pre-ffn norm
    "attn_norm": "input_layernorm", "ffn_norm": "post_attention_layernorm", "attn_q": "self_attn.q_proj", "attn_k": "self_attn.k_proj",
    "attn_v": "self_attn.v_proj", "attn_output": "self_attn.o_proj",
}
_BLK = {**_BLK0, "attn_q_norm": "self_attn.q_norm", "attn_k_norm": "self_attn.k_norm"}
_MLP = {"ffn_gate": "mlp.gate_proj", "ffn_up": "mlp.up_proj", "ffn_down": "mlp.down_proj"}
_MOE = {"ffn_gate_inp": "mlp.gate", "ffn_gate_exps": "mlp.experts.gate_proj", "ffn_up_exps": "mlp.experts.up_proj", "ffn_down_exps": "mlp.experts.down_proj"}
# Qwen3.5 (gated delta net trunk): llama.cpp src/models/qwen35.cpp load_arch_tensors; no ffn_norm (post_attention_norm), no MoE here
_BLK35 = {
    "attn_norm": "input_layernorm", "post_attention_norm": "post_attention_layernorm", "attn_q": "self_attn.q_proj", "attn_k": "self_attn.k_proj",
    "attn_v": "self_attn.v_proj", "attn_output": "self_attn.o_proj", "attn_q_norm": "self_attn.q_norm", "attn_k_norm": "self_attn.k_norm",
    "ffn_gate": "mlp.gate_proj", "ffn_up": "mlp.up_proj", "ffn_down": "mlp.down_proj",
    "attn_qkv": "linear_attn.in_proj_qkv", "attn_gate": "linear_attn.in_proj_z", "ssm_alpha": "linear_attn.in_proj_a", "ssm_beta": "linear_attn.in_proj_b",
    "ssm_out": "linear_attn.out_proj", "ssm_norm": "linear_attn.norm", "ssm_conv1d": "linear_attn.conv1d",
}
_EXACT35 = {"ssm_a": "linear_attn.A_log", "ssm_dt.bias": "linear_attn.dt_bias"}
# the MTP block (blk.<n_trunk>): conversion/qwen.py _QwenMtpMixin.filter_tensors renames mtp.fc / pre_fc_norm_embedding / pre_fc_norm_hidden / norm to
# eh_proj / enorm / hnorm / shared_head.norm of block n_trunk; tensor_mapping.py gives their nextn.* names. Target: the mtp.* names of the q35 backend.
_MTP35 = {"nextn.eh_proj.weight": "mtp.fc.weight", "nextn.enorm.weight": "mtp.pre_fc_norm_embedding.weight", "nextn.hnorm.weight": "mtp.pre_fc_norm_hidden.weight",
          "nextn.shared_head_norm.weight": "mtp.norm.weight"}


@dataclass(frozen=True)
class Arch:
    model_type: str                       # config["model_type"]: picks the mlx-lm class and the serving backend
    architectures: tuple
    blk: dict = field(default_factory=lambda: dict(_BLK))
    exact: dict = field(default_factory=dict)
    top: dict = field(default_factory=lambda: dict(_TOP))
    mtp: dict | None = None               # nextn tensors of the draft block -> mtp.* names (None: the architecture has no draft head here)
    dense: tuple = ()                     # HF suffixes that are never a linear (kept as stored tensors)
    skip_nextn: bool = False              # blocks past the trunk exist in the file (llama.cpp loads them with TENSOR_SKIP) and the mlx-lm class has no use for them
    xform: str = ""                       # name of the converter's transform set (foreign_xform.py)
    config: str = "qwen3"                 # config builder (_CONFIG)
    layer_prefix: str = "model.layers."   # HF prefix of a trunk block (a class whose sanitize wants `model.language_model.layers.`: GLM-5.3 in mlx-vlm)
    concat: dict = field(default_factory=dict)    # HF suffix of a tensor the class holds fused -> HF suffixes of the file's parts, row-concatenated in this order (empty: none)
    unfuse: dict = field(default_factory=dict)    # GGUF kind of a tensor the file stores fused -> (axis, ((GGUF kind of a part, size: a kv key under `<arch>.` or None = the rest), ...)): axis 0 = rows, 1 = columns, in order (weights/gguf_foreign.unfuse)
    unserved: tuple = ()                  # GGUF names the file carries that no loader path serves yet: reading one raises (a tensor is never dropped silently)

    post: dict = field(default_factory=dict)          # block tensor name after `blk.N.` -> POST fix (foreign_xform.POST) of a row with no transform set of its own (xform "")


_SHEXP = {"ffn_gate_shexp": "mlp.shared_expert.gate_proj", "ffn_up_shexp": "mlp.shared_expert.up_proj", "ffn_down_shexp": "mlp.shared_expert.down_proj",
          "ffn_gate_inp_shexp": "mlp.shared_expert_gate"}
# GLM-4-0414 (llama.cpp src/models/glm4.cpp): ffn_up holds the fused gate+up projection [n_embd, 2 * n_ff] = HF mlp.gate_up_proj; two extra post norms
_GLM4 = {**_BLK0, "ffn_up": "mlp.gate_up_proj", "ffn_down": "mlp.down_proj", "post_attention_norm": "post_self_attn_layernorm", "post_ffw_norm": "post_mlp_layernorm"}
# Gemma 3 (src/models/gemma3.cpp): ffn_norm is the PRE-ffn norm here, post_attention_norm the HF post_attention_layernorm
_GEMMA3 = {**_BLK, "ffn_norm": "pre_feedforward_layernorm", "post_attention_norm": "post_attention_layernorm", "post_ffw_norm": "post_feedforward_layernorm", **_MLP}

# Qwen3.5 MoE (src/models/qwen35moe.cpp load_arch_tensors): the qwen35 trunk with routed + shared experts in place of the dense ffn. A file that stores the experts fused
# (`ffn_gate_up_exps`, create_tensor_gate_up_exps) is refused by name. The MoE draft block is skipped (the q35 draft head is the dense block).
_BLK35MOE = {**{k: v for k, v in _BLK35.items() if not k.startswith("ffn_")}, **_MOE, **_SHEXP}

# GLM-4.5 / 4.6 (src/models/glm4-moe.cpp load_arch_tensors): attn_post_norm (post_attention_norm) is the norm BEFORE the ffn (the graph norms ffn_inp with it), optional q / k
# norms, q / k / v bias, dense ffn on the first leading_dense_block_count blocks, routed experts + `ffn_exp_probs_b` (conversion/base.py:763 renames e_score_correction_bias
# to e_score_correction.bias) + a shared expert of n_ff_exp * n_expert_shared; nextn blocks follow the trunk (TENSOR_SKIP when not loaded).
_GLM4MOE = {**_BLK, **_MLP, "post_attention_norm": "post_attention_layernorm", **_MOE, "ffn_gate_shexp": "mlp.shared_experts.gate_proj",
            "ffn_up_shexp": "mlp.shared_experts.up_proj", "ffn_down_shexp": "mlp.shared_experts.down_proj"}
del _GLM4MOE["ffn_norm"]

# DeepSeek V2 / V3 family (src/models/deepseek2.cpp load_arch_tensors, MLA): conversion/deepseek.py DeepseekV2Model.modify_tensors splits kv_b_proj into `attn_k_b` (transposed to
# [H, kv_lora, nope]) and `attn_v_b` ([H, v_dim, kv_lora]); mlx-lm deepseek_v3 sanitize makes embed_q / unembed_out of kv_b_proj with exactly those two shapes, so the tensors map
# one to one and stay 3-D dense (Arch.dense). The legacy unsplit `attn_kv_b` (non-MLA files) is refused by name. Sigmoid router + exp_probs_b only (see _cfg_deepseek2).
_DEEPSEEK2 = {"attn_norm": "input_layernorm", "ffn_norm": "post_attention_layernorm", "attn_q_a_norm": "self_attn.q_a_layernorm", "attn_kv_a_norm": "self_attn.kv_a_layernorm",
              "attn_q_a": "self_attn.q_a_proj", "attn_q_b": "self_attn.q_b_proj", "attn_q": "self_attn.q_proj", "attn_kv_a_mqa": "self_attn.kv_a_proj_with_mqa",
              "attn_k_b": "self_attn.embed_q", "attn_v_b": "self_attn.unembed_out", "attn_output": "self_attn.o_proj", **_MLP, **_MOE,
              "ffn_gate_shexp": "mlp.shared_experts.gate_proj", "ffn_up_shexp": "mlp.shared_experts.up_proj", "ffn_down_shexp": "mlp.shared_experts.down_proj"}

# GLM-5.3-Flash (llama.cpp arch `glm5-next`): port of V1 kyojin-mac v1.10.3 kyojin_mlx/foreign_glm_gguf.py (rows only). conversion/glm.py Glm5NextModel:
# experts stay stacked [E, I, H] (mlp.experts.<proj>.weight); kv_b_proj split into attn_k_b [H, kv_lora, nope] / attn_v_b [H, v, kv_lora] (= embed_q / unembed_out, 3-D
# dense, as deepseek2); KDA q / k / v projections and their conv1d stored apart (the class holds them fused: Arch.concat, row order q, k, v); A_log stored as
# ssm_a = -exp(A_log) (Arch.post a_log); hc_* / indexer compressor tensors get `.weight` (exact names). No norm shift, no q / k permute (nope-only MLA, rope dim 0).
# The nextn block (blk.block_count - 1) is skipped: no draft head is read from this format yet (V1 v1.10.3 skips it by default too).
_GLM5N = {
    "attn_norm": "input_layernorm", "ffn_norm": "post_attention_layernorm", "attn_output": "self_attn.o_proj",
    "attn_q": "self_attn.q_proj", "attn_k": "self_attn.k_proj", "attn_v": "self_attn.v_proj",
    "ssm_beta": "self_attn.b_proj", "ssm_f_a": "self_attn.f_a_proj", "ssm_f_b": "self_attn.f_b_proj", "ssm_g_a": "self_attn.g_a_proj", "ssm_g_b": "self_attn.g_b_proj",
    "ssm_norm": "self_attn.o_norm", "ssm_conv1d_q": "self_attn.q_conv1d", "ssm_conv1d_k": "self_attn.k_conv1d", "ssm_conv1d_v": "self_attn.v_conv1d",
    "attn_q_a": "self_attn.q_a_proj", "attn_q_b": "self_attn.q_b_proj", "attn_kv_a_mqa": "self_attn.kv_a_proj_with_mqa",
    "attn_q_a_norm": "self_attn.q_a_layernorm", "attn_kv_a_norm": "self_attn.kv_a_layernorm",
    "attn_k_b": "self_attn.embed_q", "attn_v_b": "self_attn.unembed_out",
    "indexer.attn_k": "self_attn.indexer.wk", "indexer.attn_q_b": "self_attn.indexer.wq_b", "indexer.proj": "self_attn.indexer.weights_proj",
    "indexer.k_norm": "self_attn.indexer.k_norm",
    **_MLP, **_MOE,
    "ffn_gate_shexp": "mlp.shared_experts.gate_proj", "ffn_up_shexp": "mlp.shared_experts.up_proj", "ffn_down_shexp": "mlp.shared_experts.down_proj",
}
_EXACT_GLM5N = {
    "ssm_a": "self_attn.A_log", "ssm_dt.bias": "self_attn.dt_bias", "exp_probs_b.bias": "mlp.gate.e_score_correction_bias",
    **{f"hc_{g}_{r}.weight": f"hc_{g}_{r}" for g in ("attn", "ffn") for r in ("fn", "base", "scale")},
    "indexer_compressor_ape.weight": "self_attn.indexer.index_kpool_compress_ape", "indexer_compressor_gate.weight": "self_attn.indexer.index_kpool_compress_gate",
}
_LM5 = "model.language_model."
_TOP_GLM5N = {"token_embd.weight": _LM5 + "embed_tokens.weight", "output_norm.weight": _LM5 + "norm.weight", "output.weight": "lm_head.weight"}

# Qwen3.8 Flash-Next (`qwen4exp`, Unsloth / llama.cpp preview; no upstream converter at LLAMA_CPP_COMMIT): names from V1 loader/gguf_config.name_map_qwen4exp. The qwen35moe trunk
# (GDN with V heads tiled, softmax MoE + gated shared expert) without input / post norms: two gated hyper-connection sites per block (hc_attn_* / hc_ffn_*, and output_hc_* before
# the head instead of a final norm), QSA full attention with a block indexer (indexer.q_proj + indexer.k_proj = the class's fused index_qk_proj, row-concatenated), and a PLE
# hashed n-gram layer on `ple.layers` (per_layer_token_embd = its IQ4_NL row table, served by row id; head offsets / vocab sizes / multipliers are metadata, kv `ple.*`).
_BLK4EXP = {**{k: v for k, v in _BLK35MOE.items() if k not in ("attn_norm", "post_attention_norm")},
            **{f"hc_{g}_{r}": f"{h}.{t}" for g, h in (("attn", "attn_hyper_connection"), ("ffn", "mlp_hyper_connection"))
               for r, t in (("down", "input_mix_weight_down"), ("up", "input_mix_weight_up"), ("inject", "block_inject_weight"), ("norm", "hc_norm"))},
            "indexer.q_proj": "self_attn.indexer.q_proj", "indexer.k_proj": "self_attn.indexer.k_proj",
            "indexer.q_norm": "self_attn.indexer.q_layernorm", "indexer.k_norm": "self_attn.indexer.k_layernorm",
            "ple_key": "ple.key_proj", "ple_value": "ple.value_proj", "ple_conv1d": "ple.conv1d", "ple_norm_conv": "ple.norm_conv",
            "ple_norm_key": "ple.norm_key", "ple_norm_query": "ple.norm_query"}
# Files that store the GDN input projections, the hyper-connection down / inject matrices and the draft head's eh_proj fused (llama.cpp qwen4exp: wqkv_z = [wqkv | wqkv_gate],
# ssm_beta_alpha = [ssm_beta | ssm_alpha], hc_*_down_inject = [down | inject] rows, nextn.eh_proj = [embedding | hidden] columns): cut back into the unfused tensors, whose names and
# converter transforms are the ones above. The draft block's head tensors map to the class's mtp.* names (hnorm / hc_head_* are per hyper-connection stream, 8192).
_UNFUSE4EXP = {"attn_qkv_gate": (0, (("attn_qkv", None), ("attn_gate", "ssm.inner_size"))),
               "ssm_beta_alpha": (0, (("ssm_beta", "ssm.time_step_rank"), ("ssm_alpha", "ssm.time_step_rank"))),
               "hc_attn_down_inject": (0, (("hc_attn_down", "hyper_connection.low_rank"), ("hc_attn_inject", None))),
               "hc_ffn_down_inject": (0, (("hc_ffn_down", "hyper_connection.low_rank"), ("hc_ffn_inject", None))),
               "nextn.eh_proj": (1, (("nextn.eh_embedding", "embedding_length"), ("nextn.eh_hidden", None)))}
_MTP4EXP = {"nextn.eh_embedding.weight": "mtp.fc_embedding.weight", "nextn.eh_hidden.weight": "mtp.fc_hidden.weight",
            "nextn.enorm.weight": "mtp.pre_fc_norm_embedding.weight", "nextn.hnorm.weight": "mtp.pre_fc_norm_hidden.weight",
            "nextn.hc_head_norm.weight": "mtp.hyper_connection_mixer.hc_norm.weight",
            "nextn.hc_head_down.weight": "mtp.hyper_connection_mixer.input_mix_weight_down.weight",
            "nextn.hc_head_up.weight": "mtp.hyper_connection_mixer.input_mix_weight_up.weight"}
_TOP4EXP = {"token_embd.weight": "model.embed_tokens.weight", "output.weight": "lm_head.weight",
            "output_hc_down.weight": "model.hyper_connection_mixer.input_mix_weight_down.weight",
            "output_hc_up.weight": "model.hyper_connection_mixer.input_mix_weight_up.weight", "output_hc_norm.weight": "model.hyper_connection_mixer.hc_norm.weight",
            "per_layer_token_embd.weight": "model.ple_ngram_table.weight"}       # placed on its PLE layer by weights/gguf_foreign (the layer is metadata)

# Muse Glimmer (llama.cpp arch `muse-glimmer`, src/models/muse-glimmer.cpp): plain dense GQA with a norm sandwich. The HF class
# (transformers MuseGlimmerTextModel) is `input_layernorm` / `post_attention_layernorm` / `pre_feedforward_layernorm` /
# `post_feedforward_layernorm` + `self_attn.{q,k,v,gate,o}_proj` + `mlp.{gate,up,down}_proj`. The GGUF file stores every centered norm weight as
# `w + 1` (attn_norm, ffn_norm = pre_feedforward, post_attention_norm, post_ffw_norm), q / k norm weights synthesized like llama.cpp
# (`q_norm` = qk_scale * ones, `k_norm` = ones); output_norm is the plain weighted final norm. Config: layer_types from
# attention.sliding_window_pattern, per-layer rope theta from rope.freq_base_swa on the sliding layers and 0 (NoPE) on the full ones.
_BLK_GLIMMER = {"attn_norm": "input_layernorm", "ffn_norm": "pre_feedforward_layernorm",
                "post_attention_norm": "post_attention_layernorm", "post_ffw_norm": "post_feedforward_layernorm",
                "attn_q": "self_attn.q_proj", "attn_k": "self_attn.k_proj", "attn_v": "self_attn.v_proj", "attn_gate": "self_attn.gate_proj",
                "attn_output": "self_attn.o_proj", "attn_q_norm": "self_attn.q_norm", "attn_k_norm": "self_attn.k_norm",
                "ffn_gate": "mlp.gate_proj", "ffn_up": "mlp.up_proj", "ffn_down": "mlp.down_proj"}
_POST_GLIMMER = {f"{k}.weight": "minus1" for k in ("attn_norm", "ffn_norm", "post_attention_norm", "post_ffw_norm")}

ARCHS: dict[str, Arch] = {
    "muse-glimmer": Arch("muse_glimmer_text", ("MuseGlimmerForConditionalGeneration",), blk=dict(_BLK_GLIMMER), post=dict(_POST_GLIMMER),
                         xform="muse-glimmer", config="glimmer"),
    "qwen3": Arch("qwen3", ("Qwen3ForCausalLM",), blk={**_BLK, **_MLP}),
    "qwen2": Arch("qwen2", ("Qwen2ForCausalLM",), blk={**_BLK0, **_MLP}, config="dense"),
    "llama": Arch("llama", ("LlamaForCausalLM",), blk={**_BLK0, **_MLP}, xform="llama", config="dense"),
    # mistral3 (src/models/mistral3.cpp; conversion/mistral3.py Ministral3Model(LlamaModel), undo_permute = True): the llama blocks and the same q / k permute undone. Served as the
    # llama class when the file has no rope scaling and no attention temperature (Mistral-Small-3.1 text); Ministral-3 files carry yarn + llama-4 scaling: refused (their config.json has another model_type, so they stay unmapped).
    "mistral3": Arch("llama", ("LlamaForCausalLM",), blk={**_BLK0, **_MLP}, xform="mistral3", config="dense"),
    "qwen2moe": Arch("qwen2_moe", ("Qwen2MoeForCausalLM",), blk={**_BLK0, **_MOE, **_SHEXP}, xform="qwen2moe", config="qwen2moe"),
    "glm4": Arch("glm4", ("Glm4ForCausalLM",), blk=dict(_GLM4), skip_nextn=True, config="glm4"),
    "gemma3": Arch("gemma3_text", ("Gemma3ForCausalLM",), blk=dict(_GEMMA3), xform="gemma3", config="gemma3"),
    "qwen3moe": Arch("qwen3_moe", ("Qwen3MoeForCausalLM",), blk={**_BLK, **_MOE}, config="qwen3moe"),
    "qwen35": Arch("qwen3_5", ("Qwen3_5ForConditionalGeneration",), blk=dict(_BLK35), exact=dict(_EXACT35), mtp=dict(_MTP35),
                   dense=("conv1d.weight",), xform="qwen35", config="qwen35"),
    "qwen35moe": Arch("qwen3_5_moe", ("Qwen3_5MoeForConditionalGeneration",), blk=dict(_BLK35MOE), exact=dict(_EXACT35), dense=("conv1d.weight",), skip_nextn=True,
                      xform="qwen35moe", config="qwen35moe"),
    "glm4moe": Arch("glm4_moe", ("Glm4MoeForCausalLM",), blk=dict(_GLM4MOE), exact={"exp_probs_b.bias": "mlp.gate.e_score_correction_bias"}, skip_nextn=True,
                    config="glm4moe"),
    "deepseek2": Arch("deepseek_v3", ("DeepseekV3ForCausalLM",), blk=dict(_DEEPSEEK2), exact={"exp_probs_b.bias": "mlp.gate.e_score_correction_bias"},
                      dense=("embed_q.weight", "unembed_out.weight"), skip_nextn=True, config="deepseek2"),
    "glm5-next": Arch("glm5_next", ("Glm5NextForConditionalGeneration",), blk=dict(_GLM5N), exact=dict(_EXACT_GLM5N), top=dict(_TOP_GLM5N),
                      dense=("conv1d.weight", "embed_q.weight", "unembed_out.weight"), skip_nextn=True, post={"ssm_a": "a_log"}, config="glm5next",
                      layer_prefix=_LM5 + "layers.",
                      concat={"self_attn.qkv_proj.weight": ("self_attn.q_proj.weight", "self_attn.k_proj.weight", "self_attn.v_proj.weight"),
                              "self_attn.conv1d.weight": ("self_attn.q_conv1d.weight", "self_attn.k_conv1d.weight", "self_attn.v_conv1d.weight")}),
    "qwen4exp": Arch("qwen4_exp", ("Qwen4ExpForConditionalGeneration",), blk=dict(_BLK4EXP), exact=dict(_EXACT35), top=dict(_TOP4EXP), dense=("conv1d.weight",),
                     xform="qwen4exp", config="qwen4exp", mtp=dict(_MTP4EXP), unfuse=dict(_UNFUSE4EXP),
                     concat={"self_attn.indexer.index_qk_proj.weight": ("self_attn.indexer.q_proj.weight", "self_attn.indexer.k_proj.weight")}),
}


def _arch(arch: str) -> Arch:
    if arch not in ARCHS:
        raise GF.GgufError(f"GGUF architecture {arch!r}: no tensor map in kyojin_core.weights.ids.gguf_arch (mapped: {', '.join(ARCHS)}). "
                           f"DeepSeek V4 GGUF files are not mapped")
    return ARCHS[arch]


def gguf_name(name: str, arch: str, n_trunk: int | None = None) -> str | None:
    """llama.cpp tensor name -> HF name of the same model. Unknown names raise: a tensor is never dropped silently. n_trunk (block_count minus
    nextn_predict_layers): blocks from there on are the draft head and come back as `mtp.*` (mtp.fc.weight, mtp.layers.0.<hf>, ...), or None
    for an architecture whose mlx-lm class has no draft head (llama.cpp loads those blocks with TENSOR_SKIP too)."""
    A = _arch(arch)
    if name in A.top:
        return A.top[name]
    m = re.fullmatch(r"blk\.(\d+)\.(.+)", name)
    if not m:
        raise GF.GgufError(f"GGUF tensor {name!r}: no mapping to the {arch} architecture")
    i, rest = int(m[1]), m[2]
    head = n_trunk is not None and i >= n_trunk
    if head and A.skip_nextn:
        return None
    if head:
        if A.mtp is None:
            raise GF.GgufError(f"GGUF tensor {name!r}: block {i} is past the {n_trunk} trunk blocks and {arch} has no draft head mapping")
        if rest in A.mtp:
            return A.mtp[rest]
    pre = f"mtp.layers.{i - n_trunk}." if head else f"{A.layer_prefix}{i}."
    if rest in A.exact:
        return pre + A.exact[rest]
    kind, _, sfx = rest.rpartition(".")
    if kind not in A.blk or sfx not in ("weight", "bias"):
        raise GF.GgufError(f"GGUF tensor {name!r}: no mapping to the {arch} architecture")
    return f"{pre}{A.blk[kind]}.{sfx}"


def is_lookup_table(hf: str) -> bool:
    """A table indexed by token id, never a matrix product: the token embedding and gemma4's per-layer embedding (`embed_tokens_per_layer`, one row of n_layer x hidden_per_layer per token)."""
    return hf.endswith("embed_tokens.weight") or hf.endswith("embed_tokens_per_layer.weight")


def is_linear(hf: str, ndim: int, arch: str) -> bool:
    """A weight matrix the loader may hand to a quantised kernel (not a norm, a router, a convolution or the embedding table)."""
    A = _arch(arch)
    return (hf.endswith(".weight") and ndim >= 2 and not hf.endswith("norm.weight") and not hf.endswith("mlp.gate.weight") and not hf.endswith(A.dense)
            and not is_lookup_table(hf))


def n_trunk_of(kv: dict, arch: str) -> int | None:
    """Trunk blocks: block_count minus the draft-head blocks (llama_hparams::n_layer() = n_layer_all - n_layer_nextn), for architectures with a draft head."""
    A = _arch(arch)
    if A.mtp is None and not A.skip_nextn:
        return None
    return int(kv[f"{arch}.block_count"]) - int(kv.get(f"{arch}.nextn_predict_layers", 0))


# ---------------------------------------------------------------------------------------------------------- config from metadata
def _hint(arch: str) -> str:
    """The remedy for a refused rope scaling: a config.json next to the file works only where the HF model_type is one the table serves (not Ministral-3 / DeepSeek-V2)."""
    return "; for a DeepSeek-V3 file the model's config.json next to it serves it" if arch == "deepseek2" else "" if arch == "mistral3" else "; put the model's config.json next to the file"


def _kv_getter(kv, arch):
    def get(k, d=None):
        v = kv.get(f"{arch}.{k}", d)
        if k in ("expert_count", "expert_used_count") and isinstance(v, (list, tuple)):
            return GF.kv_count_uniform(v, f"{arch}.{k}")             # array-valued (per-layer) key: one value if uniform, a clear refusal if not
        return v
    return get


def _cfg_qwen3(g: GF.GgufFile, arch: str) -> dict:
    a = _kv_getter(g.kv, arch)
    rs = a("rope.scaling.type")
    if rs not in (None, "none"):                                   # yarn / linear / ...: the config built here has no rope_scaling, the model would run unscaled
        raise GF.GgufError(f"GGUF {arch}.rope.scaling.type={rs!r} is not mapped{_hint(arch)}")
    hd = a("attention.key_length") or (a("embedding_length") // a("attention.head_count"))
    if a("rope.dimension_count", hd) != hd:                        # partial rotary: not what the mapped classes do
        raise GF.GgufError(f"GGUF {arch}.rope.dimension_count={a('rope.dimension_count')} != head size {hd}: partial rotary is not mapped; put config.json next to the file")
    cfg = dict(hidden_size=a("embedding_length"),
               num_hidden_layers=a("block_count"), intermediate_size=a("feed_forward_length", 0), num_attention_heads=a("attention.head_count"),
               num_key_value_heads=a("attention.head_count_kv"), head_dim=a("attention.key_length"), rms_norm_eps=a("attention.layer_norm_rms_epsilon", 1e-6),
               rope_theta=a("rope.freq_base", 1e6), max_position_embeddings=a("context_length"),
               vocab_size=g.tensors["token_embd.weight"].ne[1],
               tie_word_embeddings="output.weight" not in g.tensors, hidden_act="silu", attention_bias=False)
    if arch == "qwen3moe":
        cfg.update(num_experts=a("expert_count"), num_experts_per_tok=a("expert_used_count"), moe_intermediate_size=a("expert_feed_forward_length"),
                   norm_topk_prob=True, decoder_sparse_step=1, mlp_only_layers=[], shared_expert_intermediate_size=0)
    return cfg


def _cfg_qwen35(g: GF.GgufFile, arch: str) -> dict:
    """Qwen3.5 dense text model. Keys read as llama.cpp src/models/qwen35.cpp load_arch_hparams reads them; the HF names are those of the config of the
    same model in safetensors (linear_* = ssm.*, partial_rotary_factor = rope.dimension_count / head size, mrope_section = rope.dimension_sections[:3])."""
    kv = g.kv
    a = _kv_getter(kv, arch)
    bad = sorted(k for k in kv if k.startswith("prism."))
    if bad:
        raise GF.GgufError(f"GGUF {bad[0]}: a Hadamard-folded file keeps the linear-attention out_proj in grouped V order and folds the weights; not mapped")
    rs = a("rope.scaling.type")
    if rs not in (None, "none"):
        raise GF.GgufError(f"GGUF {arch}.rope.scaling.type={rs!r} is not mapped{_hint(arch)}")
    nl, nx = int(a("block_count")), int(a("nextn_predict_layers", 0))
    nt = nl - nx
    nk, nv, ds = int(a("ssm.group_count")), int(a("ssm.time_step_rank")), int(a("ssm.state_size"))
    inner = int(a("ssm.inner_size"))
    if inner % nv or inner // nv != ds or nv % nk:
        raise GF.GgufError(f"GGUF {arch}.ssm: inner_size {inner} / time_step_rank {nv} != state_size {ds} (or {nv} % {nk} heads): llama.cpp assumes equal key / value head size")
    iv = int(a("full_attention_interval", 4))
    rec = a("attention.recurrent_layers")
    if rec is not None and [bool(x) for x in rec[:nt]] != [(i + 1) % iv != 0 for i in range(nt)]:
        raise GF.GgufError(f"GGUF {arch}.attention.recurrent_layers does not follow full_attention_interval={iv}: the mlx-lm class only has that pattern")
    hd = int(a("attention.key_length"))
    if int(a("attention.value_length", hd)) != hd:
        raise GF.GgufError(f"GGUF {arch}: key_length != value_length")
    rd = int(a("rope.dimension_count"))
    sec = list(a("rope.dimension_sections", [11, 11, 10, 0]))
    if len(sec) != 4 or sec[3] != 0 or 2 * sum(sec[:3]) != rd:
        raise GF.GgufError(f"GGUF {arch}.rope.dimension_sections={sec} does not match rope.dimension_count={rd}")
    rope = dict(rope_type="default", rope_theta=a("rope.freq_base", 1e7), partial_rotary_factor=rd / hd, mrope_section=sec[:3], mrope_interleaved=True)
    return dict(hidden_size=a("embedding_length"), num_hidden_layers=nt, intermediate_size=a("feed_forward_length"), num_attention_heads=a("attention.head_count"),
                num_key_value_heads=a("attention.head_count_kv"), head_dim=hd, rms_norm_eps=a("attention.layer_norm_rms_epsilon", 1e-6), rope_theta=rope["rope_theta"],
                partial_rotary_factor=rope["partial_rotary_factor"], rope_parameters=rope, max_position_embeddings=a("context_length"),
                vocab_size=g.tensors["token_embd.weight"].ne[1], tie_word_embeddings="output.weight" not in g.tensors, hidden_act="silu", attention_bias=False,
                attn_output_gate=True, full_attention_interval=iv, linear_conv_kernel_dim=a("ssm.conv_kernel"), linear_key_head_dim=ds, linear_value_head_dim=inner // nv,
                linear_num_key_heads=nk, linear_num_value_heads=nv, mtp_num_hidden_layers=nx)


def _cfg_qwen35moe(g: GF.GgufFile, arch: str) -> dict:
    """qwen35moe = the qwen35 trunk config + routed experts (softmax router, top-k renormalised: build_moe_ffn(.., norm_w = true, SOFTMAX), qwen35moe.cpp:500-502) and the
    shared expert. n_ff_exp falls back to n_ff / n_expert_used as llama.cpp does (qwen35moe.cpp:57-58); the draft block is not loaded (mtp_num_hidden_layers 0)."""
    a = _kv_getter(g.kv, arch)
    if a("expert_weights_scale") not in (None, 0, 0.0, 1, 1.0):
        raise GF.GgufError(f"GGUF {arch}.expert_weights_scale={a('expert_weights_scale')}: the qwen3_5_moe class does not scale the routing weights")
    if a("expert_gating_func") not in (None, 0, 1):                 # LLAMA_EXPERT_GATING_FUNC_TYPE_SOFTMAX = 1 (NONE = 0 resolves to softmax in this graph)
        raise GF.GgufError(f"GGUF {arch}.expert_gating_func={a('expert_gating_func')}: only the softmax router is mapped")
    ne, nu = int(a("expert_count")), int(a("expert_used_count"))
    ff = a("feed_forward_length", 0) or 0
    cfg = _cfg_qwen35(type("G", (), {"kv": {**g.kv, f"{arch}.nextn_predict_layers": 0, f"{arch}.block_count": int(a("block_count")) - int(a("nextn_predict_layers", 0))},
                                     "tensors": g.tensors})(), arch)
    cfg.update(num_experts=ne, num_experts_per_tok=nu, moe_intermediate_size=int(a("expert_feed_forward_length") or (ff // nu if ff else 0)),
               shared_expert_intermediate_size=int(a("expert_shared_feed_forward_length") or ff), norm_topk_prob=True, decoder_sparse_step=1,
               intermediate_size=ff or int(a("expert_shared_feed_forward_length") or 0), mtp_num_hidden_layers=0)
    return cfg


def _cfg_glm4moe(g: GF.GgufFile, arch: str) -> dict:
    """GLM-4.5 family (glm4_moe class): partial NEOX rotary (the converter does not permute q / k, glm.py "unlike GLM4V non-MoE"), sigmoid router with the correction bias,
    optional top-k renormalisation then expert_weights_scale (build_moe_ffn: scale applied when not 0 / 1), shared experts. llama.cpp has no group-limited routing, so n_group = 1
    (mlx-lm then does the same plain top-k)."""
    a = _kv_getter(g.kv, arch)
    _guard_common(a, arch)
    if a("expert_gating_func") not in (None, 0, 2):                # LLAMA_EXPERT_GATING_FUNC_TYPE_SIGMOID = 2; NONE becomes sigmoid (glm4-moe.cpp:16-18)
        raise GF.GgufError(f"GGUF {arch}.expert_gating_func={a('expert_gating_func')}: only the sigmoid router is mapped")
    sec = a("rope.dimension_sections")
    if sec is not None and any(int(x) for x in list(sec)[1:]):
        raise GF.GgufError(f"GGUF {arch}.rope.dimension_sections={list(sec)}: multi-section rope is not mapped")
    nh = int(a("attention.head_count"))
    hd = int(a("attention.key_length") or (a("embedding_length") // nh))
    nx = int(a("nextn_predict_layers", 0))
    nu = int(a("expert_used_count"))
    norm = bool(a("expert_weights_norm", False))
    if nu == 1 and norm:
        raise GF.GgufError(f"GGUF {arch}: expert_used_count 1 with expert_weights_norm is not what the glm4_moe class computes (it skips the norm for one expert)")
    scale = float(a("expert_weights_scale") or 1.0)
    ns = int(a("expert_shared_count", 0) or 0)
    return dict(hidden_size=a("embedding_length"), num_hidden_layers=int(a("block_count")) - nx, intermediate_size=a("feed_forward_length"), num_attention_heads=nh,
                num_key_value_heads=a("attention.head_count_kv", nh), head_dim=hd, rms_norm_eps=a("attention.layer_norm_rms_epsilon", 1e-5),
                rope_theta=a("rope.freq_base", 10000.0), rope_scaling=None, partial_rotary_factor=int(a("rope.dimension_count", hd)) / hd,
                max_position_embeddings=a("context_length"), vocab_size=g.tensors["token_embd.weight"].ne[1],
                attention_bias=any(n.endswith(".attn_q.bias") for n in g.tensors), use_qk_norm=any(n.endswith(".attn_q_norm.weight") for n in g.tensors),
                tie_word_embeddings="output.weight" not in g.tensors, n_routed_experts=int(a("expert_count")), num_experts_per_tok=nu,
                moe_intermediate_size=int(a("expert_feed_forward_length") or (a("feed_forward_length") // nu)), n_shared_experts=ns or None,
                first_k_dense_replace=int(a("leading_dense_block_count", 0) or 0), routed_scaling_factor=scale, norm_topk_prob=norm, n_group=1, topk_group=1,
                scoring_func="sigmoid", topk_method="noaux_tc")


def _cfg_deepseek2(g: GF.GgufFile, arch: str) -> dict:
    """DeepSeek-V3 class MLA model from metadata (conversion/deepseek.py set_gguf_parameters). Refused rather than approximated: yarn / any rope scaling (its mscale enters the
    attention scale and the rotary tables twice, deepseek2.cpp:302-309; for a V3 file the model's config.json next to the file serves it), a softmax router (V2 / V2-Lite need the deepseek_v2
    class, which holds an unsplit kv_b_proj), files without exp_probs_b. llama.cpp has no group-limited routing, so n_group = 1."""
    a = _kv_getter(g.kv, arch)
    _guard_common(a, arch)
    if a("rope.scaling.yarn_log_multiplier") is not None or a("attention.temperature_scale"):
        raise GF.GgufError(f"GGUF {arch}: yarn log multiplier / attention temperature scale are not mapped (a DeepSeek-V3 config.json next to the file does serve it)")
    if a("expert_gating_func") != 2 or not any(n.endswith(".exp_probs_b.bias") for n in g.tensors):
        raise GF.GgufError(f"GGUF {arch}: only the sigmoid router with exp_probs_b (DeepSeek-V3 class) is mapped, not softmax gating (DeepSeek-V2 / V2-Lite need the deepseek_v2 class: not mapped)")
    if not any(n.endswith(".attn_k_b.weight") for n in g.tensors):
        raise GF.GgufError(f"GGUF {arch}: no attn_k_b / attn_v_b tensors (legacy unsplit attn_kv_b file): not mapped")
    rope = int(a("rope.dimension_count"))
    nh = int(a("attention.head_count"))
    nx = int(a("nextn_predict_layers", 0))
    nu = int(a("expert_used_count"))
    ns = int(a("expert_shared_count", 0) or 0)
    return dict(hidden_size=a("embedding_length"), num_hidden_layers=int(a("block_count")) - nx, intermediate_size=a("feed_forward_length"),
                moe_intermediate_size=a("expert_feed_forward_length"), num_attention_heads=nh, num_key_value_heads=nh, n_shared_experts=ns or None,
                n_routed_experts=int(a("expert_count")), routed_scaling_factor=float(a("expert_weights_scale") or 1.0), kv_lora_rank=int(a("attention.kv_lora_rank")),
                q_lora_rank=int(a("attention.q_lora_rank")) if a("attention.q_lora_rank") else None, qk_rope_head_dim=rope,
                v_head_dim=int(a("attention.value_length_mla")), qk_nope_head_dim=int(a("attention.key_length_mla")) - rope, topk_method="noaux_tc", scoring_func="sigmoid",
                norm_topk_prob=bool(a("expert_weights_norm", False)), n_group=1, topk_group=1, num_experts_per_tok=nu, moe_layer_freq=1,
                first_k_dense_replace=int(a("leading_dense_block_count", 0) or 0), max_position_embeddings=a("context_length"), rms_norm_eps=a("attention.layer_norm_rms_epsilon", 1e-6),
                rope_theta=a("rope.freq_base", 10000.0), rope_scaling=None, vocab_size=g.tensors["token_embd.weight"].ne[1],
                attention_bias=any(n.endswith(".attn_q_a.bias") for n in g.tensors), tie_word_embeddings="output.weight" not in g.tensors)


def _guard_common(a, arch, rope=True):
    rs = a("rope.scaling.type")
    if rope and rs not in (None, "none"):
        raise GF.GgufError(f"GGUF {arch}.rope.scaling.type={rs!r} is not mapped{_hint(arch)}")
    if a("attn_logit_softcapping") or a("final_logit_softcapping") or a("logit_scale") or a("residual_scale") or a("embedding_scale"):
        raise GF.GgufError(f"GGUF {arch}: soft-capping / logit, residual or embedding scales are not mapped for this architecture")


def _cfg_dense(g: GF.GgufFile, arch: str) -> dict:
    """qwen2 / llama: the plain decoder (GQA, SwiGLU, full rotary). Anything the mlx-lm class would run differently is refused, not approximated."""
    kv = g.kv
    a = _kv_getter(kv, arch)
    rs = a("rope.scaling.type")
    if rs not in (None, "none"):
        raise GF.GgufError(f"GGUF {arch}.rope.scaling.type={rs!r} is not mapped{_hint(arch)}")
    if a("expert_count"):
        raise GF.GgufError(f"GGUF {arch}.expert_count={a('expert_count')}: a mixture-of-experts file of this architecture is not mapped")
    hd = a("attention.key_length") or (a("embedding_length") // a("attention.head_count"))
    if a("rope.dimension_count", hd) != hd:
        raise GF.GgufError(f"GGUF {arch}.rope.dimension_count={a('rope.dimension_count')} != head size {hd}: partial rotary is not mapped; put config.json next to the file")
    if a("attention.temperature_scale") or a("rope.scaling.yarn_log_multiplier"):
        raise GF.GgufError(f"GGUF {arch}: attention temperature scaling / yarn log multiplier (Ministral-3 class) is not mapped")
    if a("attention.sliding_window") or a("attn_logit_softcapping") or a("final_logit_softcapping") or a("logit_scale") or a("residual_scale") or a("embedding_scale"):
        raise GF.GgufError(f"GGUF {arch}: sliding window / soft-capping / logit, residual or embedding scales are not mapped for this architecture")
    cfg = dict(hidden_size=a("embedding_length"), num_hidden_layers=a("block_count"), intermediate_size=a("feed_forward_length", 0), num_attention_heads=a("attention.head_count"),
               num_key_value_heads=a("attention.head_count_kv", a("attention.head_count")), head_dim=hd, rms_norm_eps=a("attention.layer_norm_rms_epsilon", 1e-6),
               rope_theta=a("rope.freq_base", 10000.0), max_position_embeddings=a("context_length"), vocab_size=g.tensors["token_embd.weight"].ne[1],
               tie_word_embeddings="output.weight" not in g.tensors, hidden_act="silu", mlp_bias=False,
               attention_bias=any(n.endswith(".attn_q.bias") for n in g.tensors))
    return cfg


def _cfg_qwen2moe(g: GF.GgufFile, arch: str) -> dict:
    """qwen2moe = the dense config + the routed experts and the shared expert (mlx-lm qwen2_moe: softmax router, no top-k renormalisation, sigmoid-gated shared expert)."""
    a = _kv_getter(g.kv, arch)
    expert_count = a("expert_count")
    cfg = _cfg_dense(type("G", (), {"kv": {**g.kv, f"{arch}.expert_count": None}, "tensors": g.tensors})(), arch)
    if not expert_count or a("leading_dense_block_count") or a("expert_weights_norm") or a("expert_shared_count", 1) not in (1, None):
        raise GF.GgufError(f"GGUF {arch}: expert_count / leading dense blocks / expert_weights_norm / shared expert count do not match the qwen2_moe class")
    cfg.update(num_experts=expert_count, num_experts_per_tok=a("expert_used_count"), moe_intermediate_size=a("expert_feed_forward_length"),
               shared_expert_intermediate_size=a("expert_shared_feed_forward_length"))
    return cfg


def _cfg_glm4(g: GF.GgufFile, arch: str) -> dict:
    """GLM-4-0414 (glm4): partial interleaved rotary (mlx-lm glm4 rope_traditional=True); a multi-section rope means the converter permuted q / k (Glm4Model.normal_to_neox): not mapped."""
    a = _kv_getter(g.kv, arch)
    _guard_common(a, arch)
    sec = a("rope.dimension_sections")
    if sec is not None and len(sec) >= 2 and sec[0] > 0 and sec[1] > 0:
        raise GF.GgufError(f"GGUF {arch}.rope.dimension_sections={list(sec)}: the converter permuted q / k for M-RoPE (normal_to_neox); not mapped")
    hd = a("attention.key_length") or (a("embedding_length") // a("attention.head_count"))
    nx = int(a("nextn_predict_layers", 0))
    return dict(hidden_size=a("embedding_length"), num_hidden_layers=int(a("block_count")) - nx, intermediate_size=a("feed_forward_length"),
                num_attention_heads=a("attention.head_count"), num_key_value_heads=a("attention.head_count_kv", a("attention.head_count")), head_dim=hd,
                rms_norm_eps=a("attention.layer_norm_rms_epsilon", 1e-5), rope_theta=a("rope.freq_base", 10000.0), partial_rotary_factor=a("rope.dimension_count", hd // 2) / hd,
                max_position_embeddings=a("context_length"), vocab_size=g.tensors["token_embd.weight"].ne[1], attention_bias=any(n.endswith(".attn_q.bias") for n in g.tensors),
                rope_traditional=True)


def _cfg_gemma3(g: GF.GgufFile, arch: str) -> dict:
    """Gemma 3 text (src/models/gemma3.cpp load_arch_hparams): sliding window with a pattern of 6, local rope base from rope.freq_base_swa, linear rope scaling on the
    global layers only, attention scale 1/sqrt(n_embd / n_head) for the 62-layer model else 1/sqrt(head size)."""
    a = _kv_getter(g.kv, arch)
    _guard_common(a, arch, rope=False)
    if a("rope.scaling.type") not in (None, "none", "linear"):
        raise GF.GgufError(f"GGUF {arch}.rope.scaling.type={a('rope.scaling.type')!r} is not mapped (only linear, on the global layers)")
    if a("attention.sliding_window_pattern") is not None and not isinstance(a("attention.sliding_window_pattern"), int):
        raise GF.GgufError(f"GGUF {arch}.attention.sliding_window_pattern is a per-layer array; the mlx-lm class only has the every-N pattern")
    hd = a("attention.key_length")
    nl, nh = int(a("block_count")), int(a("attention.head_count"))
    sw = a("attention.sliding_window") or 0
    cfg = dict(hidden_size=a("embedding_length"), num_hidden_layers=nl, intermediate_size=a("feed_forward_length"), num_attention_heads=nh,
               num_key_value_heads=a("attention.head_count_kv", nh), head_dim=hd, rms_norm_eps=a("attention.layer_norm_rms_epsilon", 1e-6),
               rope_theta=a("rope.freq_base", 10000.0), rope_local_base_freq=a("rope.freq_base_swa", 10000.0), max_position_embeddings=a("context_length"),
               vocab_size=g.tensors["token_embd.weight"].ne[1], sliding_window=sw or 512, sliding_window_pattern=int(a("attention.sliding_window_pattern", 6)) if sw else 1,
               query_pre_attn_scalar=int(a("embedding_length") // nh) if nl == 62 else int(hd))     # int: transformers' Gemma3TextConfig is a strict dataclass (float 256.0 refused at load)
    if a("rope.scaling.type") == "linear":
        cfg["rope_scaling"] = {"type": "linear", "rope_type": "linear", "factor": float(a("rope.scaling.factor"))}
    return cfg


def _cfg_qwen4exp(g: GF.GgufFile, arch: str) -> dict:
    """Port of V1 exllamav3/loader/gguf_config.py:_hf_config_qwen4exp, verbatim (m = the kv; V1 `g.infos["token_embd.weight"][1][1]` = ne[1] of
    token_embd); returns its text_config, the flat config this module returns for every arch."""
    m = g.kv
    p = "qwen4exp."
    L = m[p + "block_count"] - int(m.get(p + "nextn_predict_layers", 0))       # trunk only: a file that carries its draft block (blk.L, nextn.*) counts it in block_count
    fai = m[p + "full_attention_interval"]
    nh_ssm, ng_ssm = m[p + "ssm.time_step_rank"], m[p + "ssm.group_count"]
    hd = m[p + "attention.key_length"]
    heads_ple = len(m[p + "ple.head_offsets"])
    cr = [int(c) for c in m.get(p + "attention.compress_ratios", [4])]
    tc = {
        "model_type": "qwen4_exp_text",
        "hidden_size": m[p + "embedding_length"],
        "num_hidden_layers": L,
        "num_attention_heads": m[p + "attention.head_count"],
        "num_key_value_heads": m[p + "attention.head_count_kv"],
        "head_dim": hd,
        "full_attention_interval": fai,
        "layer_types": ["full_attention" if (i + 1) % fai == 0 else "linear_attention" for i in range(L)],
        "linear_conv_kernel_dim": m[p + "ssm.conv_kernel"],
        "linear_num_key_heads": ng_ssm,
        "linear_num_value_heads": nh_ssm,
        "linear_key_head_dim": m[p + "ssm.state_size"],
        "linear_value_head_dim": m[p + "ssm.inner_size"] // nh_ssm,
        "num_experts": m[p + "expert_count"],
        "num_experts_per_tok": m[p + "expert_used_count"],
        "moe_intermediate_size": m[p + "expert_feed_forward_length"],
        "shared_expert_intermediate_size": m[p + "expert_shared_feed_forward_length"],
        "hidden_act": "silu",
        "rms_norm_eps": m[p + "attention.layer_norm_rms_epsilon"],
        "vocab_size": g.tensors["token_embd.weight"].ne[1],
        "max_position_embeddings": m[p + "context_length"],
        "rope_parameters": {"rope_type": "default", "rope_theta": m[p + "rope.freq_base"],
                            "partial_rotary_factor": m[p + "rope.dimension_count"] / hd,
                            "mrope_section": [int(v) for v in m[p + "rope.dimension_sections"]][:3], "mrope_interleaved": True},
        "partial_rotary_factor": m[p + "rope.dimension_count"] / hd,
        "hc_count": m[p + "hyper_connection.count"],
        "hc_lowrank": m[p + "hyper_connection.low_rank"],
        "indexer_n_heads": m[p + "attention.indexer.head_count"],
        "indexer_kv_heads": 1,
        "indexer_head_dim": m[p + "attention.indexer.key_length"],
        "indexer_budget": m[p + "attention.indexer.top_k"],
        "indexer_compress_ratio": max(cr) if cr else 4,
        "output_gate_type": "sigmoid",
        "ple_layer_ids": [int(v) + 1 for v in m[p + "ple.layers"]],     # GGUF 0-based, engine 1-based
        "ple_embed_dim": m[p + "embedding_length_per_layer_input"] * heads_ple,
        "ple_conv_kernel_size": m[p + "ple.conv_kernel"],
        "ngram_size": m[p + "ple.ngram_size"],
        "heads_per_ngram": m[p + "ple.heads_per_ngram"],
        "eos_token_id": m[p + "ple.eos_token_id"],
        "bos_token_id": m.get("tokenizer.ggml.bos_token_id", m[p + "ple.eos_token_id"]),
        "mtp_num_hidden_layers": 0,
        "tie_word_embeddings": "output.weight" not in g.tensors,
    }
    return tc


def _glm5n_swiglu(a, key: str) -> float:
    v = a(key)
    if v is None:
        return 10.0                                     # mlx-vlm's own default (config.py swiglu_limit); the converter writes the key only when the HF config has the limit
    vs = {float(x) for x in (v if isinstance(v, (list, tuple)) else [v])}
    if len(vs) != 1:
        raise GF.GgufError(f"GGUF glm5-next: per-layer {key} {sorted(vs)} (one limit is mapped)")
    return vs.pop()


def _cfg_glm5next(g: GF.GgufFile, arch: str) -> dict:
    """Port of V1 kyojin-mac v1.10.3 foreign_glm_gguf.config: the glm5_next config (text_config + top level) from the metadata. Refused: another gating
    function than sigmoid (llama.cpp enum 2), expert groups, rope (the class is nope-only MLA)."""
    a = _kv_getter(g.kv, arch)
    if int(a("expert_gating_func", 2)) != 2 or int(a("expert_group_count", 1) or 1) != 1:
        raise GF.GgufError(f"GGUF {arch}: expert_gating_func {a('expert_gating_func')} / expert_group_count {a('expert_group_count')}: only sigmoid without groups is mapped")
    if int(a("rope.dimension_count", 0)) != 0:
        raise GF.GgufError(f"GGUF {arch}: rope.dimension_count != 0 (the class is nope-only MLA)")
    nx = int(a("nextn_predict_layers", 0) or 0)
    n = int(a("block_count")) - nx
    hkv = list(a("attention.head_count_kv"))
    if len(hkv) != n + nx or any(int(x) not in (0, 1) for x in hkv):
        raise GF.GgufError(f"GGUF {arch}: head_count_kv is not a 0 (KDA) / 1 (MLA) list of block_count entries")
    lt = ["linear_attention" if int(x) == 0 else "deepseek_sparse_attention" for x in hkv[:n]]
    nh = int(a("attention.head_count"))
    vocab = int(a("vocab_size", 0) or g.tensors["token_embd.weight"].ne[1])
    tc = dict(
        model_type="glm5_next_text", vocab_size=vocab, hidden_size=int(a("embedding_length")), intermediate_size=int(a("feed_forward_length")),
        moe_intermediate_size=int(a("expert_feed_forward_length")), num_hidden_layers=n, num_nextn_predict_layers=nx, num_attention_heads=nh, num_key_value_heads=nh,
        n_shared_experts=int(a("expert_shared_count", 0) or 0), n_routed_experts=int(a("expert_count")), routed_scaling_factor=float(a("expert_weights_scale", 1.0)),
        kv_lora_rank=int(a("attention.kv_lora_rank")), q_lora_rank=int(a("attention.q_lora_rank")), qk_rope_head_dim=0,
        v_head_dim=int(a("attention.value_length_mla")), qk_nope_head_dim=int(a("attention.key_length_mla")), n_group=1, topk_group=1,
        num_experts_per_tok=int(a("expert_used_count")), norm_topk_prob=bool(a("expert_weights_norm", False)), max_position_embeddings=int(a("context_length")),
        rms_norm_eps=float(a("attention.layer_norm_rms_epsilon")), head_dim=0, qk_head_dim=int(a("attention.key_length_mla")),
        first_k_dense_replace=int(a("leading_dense_block_count", 0) or 0), scoring_func="sigmoid", topk_method="noaux_tc", mla_use_nope=True, mhc=True,
        index_topk=int(a("attention.indexer.top_k")), index_head_dim=int(a("attention.indexer.key_length")), index_n_heads=int(a("attention.indexer.head_count")),
        index_kpool=int(a("attention.indexer.kpool")), index_kpool_always_select_tail=bool(a("attention.indexer.kpool_select_tail", True)),
        indexer_types=["full"] * n,       # the file carries `indexer.types` only when the HF config had indexer_types (V1: the pack of this model has n x "full")
        layer_types=lt, swiglu_limit=_glm5n_swiglu(a, "swiglu_clamp_exp"),
        hc_mult=int(a("hyper_connection.count")), hc_eps=float(a("hyper_connection.epsilon")), hc_sinkhorn_iters=int(a("hyper_connection.sinkhorn_iterations")),
        linear_attn_config=dict(num_heads=nh, head_dim=int(a("kda.head_dim")), short_conv_kernel_size=int(a("ssm.conv_kernel")), gate_lower_bound=float(a("kda.gate_lower_bound")),
                                kda_layers=[i for i, x in enumerate(hkv[:n]) if int(x) == 0], full_attn_layers=[i for i, x in enumerate(hkv[:n]) if int(x) == 1]),
        linear_head_dim=int(a("kda.head_dim")), linear_num_heads=nh, linear_conv_kernel_dim=int(a("ssm.conv_kernel")), linear_lower_bound=float(a("kda.gate_lower_bound")),
        tie_word_embeddings="output.weight" not in g.tensors)
    return dict(text_config=tc, tie_word_embeddings=tc["tie_word_embeddings"], vocab_size=vocab, hidden_size=tc["hidden_size"])


def _cfg_glimmer(g: GF.GgufFile, arch: str) -> dict:
    """Muse Glimmer (src/models/muse-glimmer.cpp load_arch_hparams + MuseGlimmerTextConfig): sliding_window_pattern is a per-layer bool
    array (True = sliding_attention); the rope base is rope.freq_base_swa on the sliding layers, NoPE (0) on the full ones; logit_scale =
    output_multiplier applied before the tanh softcap; post_norm_eps is 1e-8 in the class / graph (not a GGUF key)."""
    a = _kv_getter(g.kv, arch)
    rs = a("rope.scaling.type")
    if rs not in (None, "none"):
        raise GF.GgufError(f"GGUF {arch}.rope.scaling.type={rs!r} is not mapped")
    nl = int(a("block_count"))
    nh = int(a("attention.head_count"))
    pat = a("attention.sliding_window_pattern")
    if isinstance(pat, int):
        pat = [bool(pat)] * nl
    if pat is None or len(pat) != nl:
        raise GF.GgufError(f"GGUF {arch}.attention.sliding_window_pattern: need {nl} per-layer entries, got {None if pat is None else len(pat)}")
    lt = ["sliding_attention" if bool(x) else "full_attention" for x in pat]
    theta_swa = float(a("rope.freq_base_swa", a("rope.freq_base", 10000.0)))
    theta = float(a("rope.freq_base", theta_swa))
    cfg = dict(hidden_size=int(a("embedding_length")), num_hidden_layers=nl, intermediate_size=int(a("feed_forward_length")),
               num_attention_heads=nh, num_key_value_heads=int(a("attention.head_count_kv", nh)),
               head_dim=int(a("attention.key_length") or (int(a("embedding_length")) // nh)),
               hidden_act="silu", hidden_activation="silu",
               rms_norm_eps=float(a("attention.layer_norm_rms_epsilon", 1e-5)), post_norm_eps=1e-8,
               rope_parameters={"rope_theta": theta, "rope_type": "default"},
               layer_types=lt, layer_rope_theta=[theta_swa if t == "sliding_attention" else 0 for t in lt],
               sliding_window=int(a("attention.sliding_window") or 0),
               final_logit_softcapping=float(a("final_logit_softcapping") or 0.0),
               output_multiplier=float(a("logit_scale", 1.0)),
               max_position_embeddings=int(a("context_length") or 0),
               vocab_size=g.tensors["token_embd.weight"].ne[1],
               tie_word_embeddings="output.weight" not in g.tensors, attention_bias=False)
    return cfg


_CONFIG = {"glimmer": _cfg_glimmer, "glm5next": _cfg_glm5next, "qwen4exp": _cfg_qwen4exp, "qwen3": _cfg_qwen3, "qwen3moe": _cfg_qwen3, "qwen35": _cfg_qwen35, "qwen35moe": _cfg_qwen35moe, "glm4moe": _cfg_glm4moe, "deepseek2": _cfg_deepseek2, "dense": _cfg_dense, "qwen2moe": _cfg_qwen2moe, "glm4": _cfg_glm4, "gemma3": _cfg_gemma3}


def gguf_config(g: GF.GgufFile) -> dict:
    """HF-style config from GGUF metadata, used only when the directory has no config.json (the tokenizer / template / lane choices never come from here)."""
    arch = g.kv.get("general.architecture")
    if arch not in ARCHS:
        raise GF.GgufError(f"GGUF architecture {arch!r} is not mapped (mapped: {', '.join(ARCHS)}); put the model's config.json next to the file")
    A = ARCHS[arch]
    return {"model_type": A.model_type, "architectures": list(A.architectures), **_CONFIG[A.config](g, arch)}     # a row's own model_type wins


# ---------------------------------------------------------------------------------------------------------- the tokenizer files of a GGUF (server/tok_dir caches them)
_QWEN2_SPLIT = r"(?i:'s|'t|'re|'ve|'m|'ll|'d)|[^\r\n\p{L}\p{N}]?\p{L}+|\p{N}| ?[^\s\p{L}\p{N}]+[\r\n]*|\s*[\r\n]+|\s+(?!\S)|\s+"


# Qwen's own tokenizer.json normalises NFC; llama.cpp does not normalise at all, so no other pre gets a normalizer.
_NFC_PRES = ("qwen2", "qwen35")
# the pre whose regex this file has always built from the tokenizer.json text ((?i:...) instead of llama.cpp's [sS] spelling): output stays byte-identical
_HF_SPLIT = {"QWEN2": [_QWEN2_SPLIT]}
# pre names llama.cpp gained after the generated table (38eff1303): name -> (pre_type, ignore_merges, add_bos, clean_spaces, bos_is_null) and the split of the
# model's own tokenizer.json, which llama.cpp only approximates (its [^a-z] / [^A-Z] take an accented letter for either case)
_NEW_PRES = {"inkling2": (("GPT4O", True, False, False, True), [
    r"[^\r\n\p{L}\p{N}]?[\p{Lu}\p{Lt}\p{Lm}\p{Lo}\p{M}]*[\p{Ll}\p{Lm}\p{Lo}\p{M}]+(?i:'s|'t|'re|'ve|'m|'ll|'d)?|[^\r\n\p{L}\p{N}]?[\p{Lu}\p{Lt}\p{Lm}\p{Lo}\p{M}]+[\p{Ll}\p{Lm}\p{Lo}\p{M}]*(?i:'s|'t|'re|'ve|'m|'ll|'d)?|\p{N}{1,3}| ?[^\s\p{L}\p{N}]+[\r\n/]*|\s*[\r\n]+|\s+(?!\S)|\s+"])}
_SAMPLING = {"qwen2": {"temperature": 0.6, "top_k": 20, "top_p": 0.95}}      # for the files without general.sampling.*: the Qwen3 card ones, for the pre they were chosen with (no other model gets invented ones)


def _file_sampling(kv: dict) -> dict:
    """the values the model's authors advise, when the file has them (general.sampling.*)"""
    return {k: kv[f"general.sampling.{g}"] for k, g in (("temperature", "temp"), ("top_k", "top_k"), ("top_p", "top_p"), ("min_p", "min_p")) if f"general.sampling.{g}" in kv}


def _spm_merges(vocab: dict, scores: dict) -> list:
    """SentencePiece BPE merges from the pieces and their scores: every split of a piece into two pieces of the vocabulary, ordered by the score of the merged piece (then by length),
    the same construction as transformers' SpmConverter.generate_merges (which is how HF builds llama / gemma tokenizer.json from a .model file). llama.cpp's llm_tokenizer_spm
    (llama-vocab.cpp) merges the adjacent pair whose merged piece has the highest score, which this ordering reproduces; ties between equal scores are broken by the pair's
    token ids here (llama.cpp: by the left position), so a vocabulary with many equal scores is not proven identical."""
    merges = []
    for piece, sc in scores.items():
        local = []
        for i in range(1, len(piece)):
            l, r = piece[:i], piece[i:]
            if l in vocab and r in vocab:
                local.append((l, r, sc))
        local.sort(key=lambda x: (vocab[x[0]], vocab[x[1]]))
        merges.extend(local)
    merges.sort(key=lambda m: (m[2], len(m[0]), len(m[1])), reverse=True)
    return [(l, r) for l, r, _ in merges]


def _write_spm_tokenizer(kv: dict, out: str) -> None:
    """tokenizer.json for `tokenizer.ggml.model = llama` (SentencePiece: llama-2, mistral-7b, gemma): pieces with scores and types, byte fallback tokens <0xNN>, the
    space prefix `tokenizer.ggml.add_space_prefix` (default true; gemma: false), BOS/EOS as the file asks (add_bos defaults to true for this model, llama-vocab.cpp)."""
    from tokenizers import AddedToken, Tokenizer, decoders, models, normalizers, processors
    toks = [str(t) for t in kv["tokenizer.ggml.tokens"]]
    scores = [float(x) for x in kv["tokenizer.ggml.scores"]] if "tokenizer.ggml.scores" in kv else [0.0] * len(toks)
    types = list(kv["tokenizer.ggml.token_type"]) if "tokenizer.ggml.token_type" in kv else [1] * len(toks)
    if not (len(toks) == len(scores) == len(types)):
        raise GF.GgufError("GGUF tokenizer: tokens / scores / token_type lengths differ")
    vocab = {t: i for i, t in enumerate(toks)}
    # llama.cpp token types: 1 normal, 2 unknown, 3 control, 4 user defined, 5 unused, 6 byte
    norm = {t: sc for t, sc, ty in zip(toks, scores, types) if ty in (1, 4)}
    merges = _spm_merges(vocab, norm)
    unk_id = next((i for i, ty in enumerate(types) if ty == 2), kv.get("tokenizer.ggml.unknown_token_id"))
    unk = toks[int(unk_id)] if unk_id is not None else None
    byte_fallback = any(ty == 6 for ty in types)
    tok = Tokenizer(models.BPE(vocab=vocab, merges=merges, unk_token=unk, fuse_unk=True, byte_fallback=byte_fallback))
    prefix = bool(kv.get("tokenizer.ggml.add_space_prefix", True))
    tok.normalizer = normalizers.Sequence(([normalizers.Prepend("\u2581")] if prefix else []) + [normalizers.Replace(" ", "\u2581")])
    tok.decoder = decoders.Sequence([decoders.Replace("\u2581", " "), decoders.ByteFallback(), decoders.Fuse()] + ([decoders.Strip(" ", 1, 0)] if prefix else []))
    tok.add_special_tokens([AddedToken(t, special=ty == 3, normalized=False) for t, ty in zip(toks, types) if ty in (3, 4)])
    bos, eos = kv.get("tokenizer.ggml.bos_token_id"), kv.get("tokenizer.ggml.eos_token_id")
    add_bos = bool(kv.get("tokenizer.ggml.add_bos_token", True)) and bos is not None
    add_eos = bool(kv.get("tokenizer.ggml.add_eos_token", False)) and eos is not None
    if add_bos or add_eos:
        single = (f"{toks[int(bos)]} " if add_bos else "") + "$A" + (f" {toks[int(eos)]}" if add_eos else "")
        sp = ([(toks[int(bos)], int(bos))] if add_bos else []) + ([(toks[int(eos)], int(eos))] if add_eos else [])
        tok.post_processor = processors.TemplateProcessing(single=single, pair=None, special_tokens=sp)
    tok.save(os.path.join(out, "tokenizer.json"))
    tc = {"tokenizer_class": "PreTrainedTokenizerFast", "clean_up_tokenization_spaces": False, "add_bos_token": add_bos, "add_eos_token": add_eos}
    if eos is not None:
        tc["eos_token"] = toks[int(eos)]
    if bos is not None:
        tc["bos_token"] = toks[int(bos)]
    if unk is not None:
        tc["unk_token"] = unk
    if "tokenizer.ggml.padding_token_id" in kv:
        tc["pad_token"] = toks[int(kv["tokenizer.ggml.padding_token_id"])]
    if kv.get("tokenizer.chat_template"):
        tc["chat_template"] = str(kv["tokenizer.chat_template"])
    with open(os.path.join(out, "tokenizer_config.json"), "w") as fh:
        json.dump(tc, fh)
    stops = ([int(eos)] if eos is not None else []) + [int(kv[k]) for k in ("tokenizer.ggml.eot_token_id", "tokenizer.ggml.eom_token_id") if k in kv and int(kv[k]) != eos]
    with open(os.path.join(out, "generation_config.json"), "w") as fh:
        json.dump({"eos_token_id": stops, **_file_sampling(kv)}, fh)


def write_gguf_tokenizer(kv: dict, out: str) -> None:
    """tokenizer.json, tokenizer_config.json and generation_config.json from GGUF metadata, for a `gpt2` (byte-level BPE) vocabulary whose `tokenizer.ggml.pre`
    llama.cpp knows (weights/ids/gguf_pre.PRE_NAMES / PRE_REGEX, generated from src/llama-vocab.cpp): the split regexes in order, the byte-level map, ignore_merges,
    the BOS the model adds. Anything else is refused by name."""
    from tokenizers import AddedToken, Regex, Tokenizer, decoders, models, normalizers, pre_tokenizers, processors
    from kyojin_core.weights.ids import gguf_pre as PRE

    model, pre = kv.get("tokenizer.ggml.model"), kv.get("tokenizer.ggml.pre")
    if model == "llama":
        return _write_spm_tokenizer(kv, out)
    if model != "gpt2":
        raise GF.GgufError(f"GGUF tokenizer {(model, pre)} is not mapped (gpt2 byte-level BPE and llama (SentencePiece) are built; llama.cpp wpm / ugm / rwkv / plamo2 are not); put tokenizer.json next to the file")
    if pre not in PRE.PRE_NAMES and pre not in _NEW_PRES:
        raise GF.GgufError(f"GGUF tokenizer.ggml.pre={pre!r} is not a pre-tokenizer llama.cpp {PRE.LLAMA_CPP_COMMIT[:8]} knows; put tokenizer.json next to the file")
    ptype, ignore_merges, add_bos, _clean, _nobos = _NEW_PRES[pre][0] if pre in _NEW_PRES else PRE.PRE_NAMES[pre]
    byte_encode, exprs = PRE.PRE_REGEX.get(ptype, PRE.PRE_REGEX["DEFAULT"])
    exprs = _NEW_PRES[pre][1] if pre in _NEW_PRES else _HF_SPLIT.get(ptype, exprs) if pre == "qwen2" else exprs
    if not byte_encode:
        raise GF.GgufError(f"GGUF tokenizer.ggml.pre={pre!r} does not use the GPT-2 byte map (llama.cpp byte_encode=false): not built here; put tokenizer.json next to the file")
    try:
        splits = [pre_tokenizers.Split(Regex(e), behavior="isolated") for e in exprs]
    except Exception as e:                                          # e.g. afmoe: a custom \p{...} class the regex engine of `tokenizers` does not have
        raise GF.GgufError(f"GGUF tokenizer.ggml.pre={pre!r}: a split regex of llama.cpp is not supported by the tokenizers library ({e}); put tokenizer.json next to the file")
    toks = [str(t) for t in kv["tokenizer.ggml.tokens"]]
    merges = [tuple(str(m).split(" ", 1)) for m in kv["tokenizer.ggml.merges"]]
    types = list(kv["tokenizer.ggml.token_type"])
    vocab = {t: i for i, t in enumerate(toks)}
    tok = Tokenizer(models.BPE(vocab=vocab, merges=merges, ignore_merges=True) if ignore_merges else models.BPE(vocab=vocab, merges=merges))
    if pre in _NFC_PRES:
        tok.normalizer = normalizers.NFC()
    tok.pre_tokenizer = pre_tokenizers.Sequence(splits + [pre_tokenizers.ByteLevel(add_prefix_space=False, use_regex=False, trim_offsets=False)])
    tok.decoder = decoders.ByteLevel()
    tok.add_special_tokens([AddedToken(t, special=ty == 3, normalized=False) for t, ty in zip(toks, types) if ty in (3, 4)])
    bos = kv.get("tokenizer.ggml.bos_token_id")
    add_bos = bool(kv.get("tokenizer.ggml.add_bos_token", add_bos))
    add_eos = bool(kv.get("tokenizer.ggml.add_eos_token", False))
    eos = int(kv["tokenizer.ggml.eos_token_id"])
    if add_bos and bos is None:
        raise GF.GgufError(f"GGUF tokenizer.ggml.pre={pre!r} adds a BOS but the file has no tokenizer.ggml.bos_token_id")
    if add_bos or add_eos:                                          # llama_vocab::tokenize adds them when the vocab says so (add_bos from the pre default, tokenizer.ggml.add_bos_token overrides)
        single = ("<bos> " if add_bos else "") + "$A" + (" <eos>" if add_eos else "")
        sp = ([("<bos>", int(bos))] if add_bos else []) + ([("<eos>", eos)] if add_eos else [])
        tok.post_processor = processors.TemplateProcessing(single=single.replace("<bos>", toks[int(bos)] if add_bos else "").replace("<eos>", toks[eos]),
                                                           pair=None, special_tokens=[(toks[i], i) for _, i in sp])
    tok.save(os.path.join(out, "tokenizer.json"))
    tc = {"tokenizer_class": "PreTrainedTokenizerFast", "eos_token": toks[eos], "clean_up_tokenization_spaces": False}
    if add_bos:
        tc["bos_token"] = toks[int(bos)]
    if "tokenizer.ggml.padding_token_id" in kv:
        tc["pad_token"] = toks[int(kv["tokenizer.ggml.padding_token_id"])]
    if kv.get("tokenizer.chat_template"):
        tc["chat_template"] = str(kv["tokenizer.chat_template"])
    with open(os.path.join(out, "tokenizer_config.json"), "w") as fh:
        json.dump(tc, fh)
    stops = [eos] + [int(kv[k]) for k in ("tokenizer.ggml.eot_token_id", "tokenizer.ggml.eom_token_id") if k in kv and int(kv[k]) != eos]     # llama_vocab special_eog_ids from metadata
    with open(os.path.join(out, "generation_config.json"), "w") as fh:
        json.dump({"eos_token_id": stops, **(_file_sampling(kv) or _SAMPLING.get(pre, {}))}, fh)
