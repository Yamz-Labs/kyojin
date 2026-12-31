# SPDX-License-Identifier: MIT
"""Block descriptions of backends/mlx.py's own entries (Backend.blocks); each mlx_* block family adds its BLOCKS table, collected by collect()."""
import importlib

_FAMILIES = ("hyper_conn", "sparse_mla", "ngram_engram", "gqa_gdn", "engram", "mla_dsa", "hc_moe_ops", "hc_streams", "mhc_fused", "kda", "hc_qsa_ple",
             "dsa_indexer")

MLX_BLOCKS = {
    "rmsnorm": "mx.fast.rms_norm (one call for every RMSNorm site of the graphs)",
    "rope": "mx.fast.rope (stock; model rope variants stay in the model graph, see C3.md gaps)",
    "dense_mlp": "swiglu / silu MLP on mx ops (quantized weights: pass mx.quantized_matmul wrappers via the weight objects)",
    "attn_gqa_bias_sink": "kyojin_mlx.attn_relbias_sink_vec.attend (Metal, 1..8 rows, HD 128) | attn_flash_pf.attend (NAX flash prefill, T > 8) | graph/bias_sink reference (fused SDPA with an additive mask, else the fp32 math)",
    "attn_mla_absorbed": "kyojin_mlx.mla_decode_vec.attend (Metal, 1..8 rows, latent + rope)",
    "moe_route": "kyojin_mlx.fuse_router.route_ref (rowdot + router_select, Metal, 2 launches)",
    "moe_experts": "kyojin_mlx.moe.MoeGather instance call (fused gather decode)",
    "attn_sparse_dsa_decode": "kyojin_mlx.fuse_attn.attend -> ext/mlx/sparse_attn.attend (fp16 / bf16, heads % 8) (sparse-window decode: window ring + pool top-k + sink + inverse rope)",
    "attn_sparse_dsa_rows": "kyojin_mlx.fuse_attn.attend_rows (sparse-window verify / multi-row, per-row top-k)",
    "attn_mla_prefill": "kyojin_mlx.mla_flash_pf.attend (absorbed MLA prompt flash, per-row id lists) | mla_flash_pf.reference",
    "attn_sparse_prefill": "kyojin_mlx.attn_prefill.sparse_attention (sparse-window chunked prompt attention: window + pool top-k) | mx reference",
    "linear_attn_gdn_pre": "kyojin_mlx.gdn_pf.pre (conv + gates + q/k/v split of a Gated DeltaNet prompt)",
    "linear_attn_gdn_step": "kyojin_mlx.gdn_fuse.fused_step (conv + delta rule + gated norm, S rows, carries conv + recurrent state)",
    "linear_attn_kda": "kyojin_mlx.kda_nax.kda_nax (Kimi Delta Attention chunked scan, state carry)",
    "hc_mixes": "kyojin_mlx.mhc_prefill.mixes (mHC prompt mixes, NAX) | mx reference",
    "hc_partials": "ext/mlx/hc_decode.partials (mHC decode: stream partial sums)",
    "hc_pre": "ext/mlx/hc_decode.pre (mHC decode: sinkhorn + branch input)",
    "hc_expand": "ext/mlx/hc_decode.expand (mHC decode: new streams + next partials)",
    "linear": "weight as stored: foreign_linear.ForeignLinear (Q4_K / Q8_0 / NVFP4 / ... Pack) | kernels.Mul1Gemv (trellis / EXL3) | q4mma (MLX affine 4-bit) | mx.quantized_matmul",
    "attn_sdpa": "mx.fast.scaled_dot_product_attention (dense GQA / sliding window, prompt and decode; full-attention layers of hybrid stacks)",
    "linear_grouped": "kyojin_mlx.grouped.GroupedGemv (grouped output projection wo_a: G group slices in 3 launches, trellis)",
    "kv_cache": "kyojin_mlx classes: tq (TQKVCache) | slot (SlotKV ring or global)",
    "rope_tables": "yarn: the cos/sin table of mlx_mla_dsa | plain: mx.fast.rope freqs",
    "embed": "table rows (mx gather or a table object with .rows) + optional rms norm",
    "depth_mix": "mx.einsum softmax mix over the layer states (depth attention)",
    "short_conv": "mx short causal conv with per-slot history in the state",
    "gated_short_conv": "mx gated short causal depthwise conv",
    "head_norm_clip": "mx per-head l2-clip / rms (qk clip)",
    "pos_scale": "mx log position scale",
    "rel_bias_table": "mx matmul R @ table.T",
    "sigmoid_gate": "mx x * sigmoid(g)",
    "loop_extrapolate": "mx fp32 h + omega (h - h1) (LoopCD-Hidden, opt-in)",
    "lm_head": "weight(x) or matmul, vocab slice, softcap",
    "kv_tq_write": "kyojin_mlx.tq.tq_write (Metal)",
    "kv_tq_read": "kyojin_mlx.tq.tq_dequant (Metal)",
    "attn_tq_decode": "kyojin_mlx.tq.TQKVCache.launch (fused Metal decode / verify over pool + sink + ring; rows layout in, K tiled on the way)",
}


def _family(name):
    return importlib.import_module("kyojin_core.backends.mlx_" + name).BLOCKS


def collect() -> dict:
    out = dict(MLX_BLOCKS)
    for name in _FAMILIES:
        out.update(_family(name))
    out["moe_experts"] += " | " + _family("moe_experts")["moe_experts"]
    return out
