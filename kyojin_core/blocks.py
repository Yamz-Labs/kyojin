"""Block FEATURES (spec v2): the dotted ids a model config needs (ModelConfig.features()) and docs/catalog uses, each mapped to the
blocks of THE executable catalog kyojin_core.graph.spec.CATALOG (block id == Backend method). `kyojin add` checks a new model by
features: a feature whose methods all exist in the catalog is buildable; with `kernels[device]` it is fast on that device.

Block id scheme: `<family>.<variant>[.<modifier>...]` (lowercase, dots). The ids that the owning lane published with a measured
gfx1151 kernel (docs/catalog/inkling_strix.md) are kept as is; every other id follows the same scheme.

Each entry carries:
  weights   canonical weight slots it owns (the right-hand side of the B3 name tables, kyojin_core/weights/tables/*.json,
            with {L} = layer and {E} = expert); the per-model weight loader fills these, nothing else
  params    the ModelConfig fields (kyojin_core/config.py) that parameterise it
  methods   the catalog blocks (graph.spec.CATALOG names = Backend methods) that run it
  kernels   device -> the real kernel behind it today (empty = no kernel yet; the graph builder must stop with MissingBlockError
            unless a reference fallback is accepted)
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Dict, Iterable, Optional, Set, Tuple

DEVICES = ("mlx", "cuda", "rocm", "reference")


@dataclass(frozen=True)
class Feature:
    id: str
    summary: str
    weights: Tuple[str, ...] = ()
    params: Tuple[str, ...] = ()
    methods: Tuple[str, ...] = ()
    kernels: Dict[str, str] = field(default_factory=dict)

    @property
    def family(self) -> str:
        return self.id.split(".", 1)[0]


FEATURES: Dict[str, Feature] = {}


def register_feature(spec: Feature, replace: bool = False) -> Feature:
    if spec.id in FEATURES and not replace:
        raise KeyError("block already in catalog: " + spec.id)
    bad = set(spec.kernels) - set(DEVICES)
    if bad:
        raise ValueError("unknown device(s) %s for %s" % (sorted(bad), spec.id))
    FEATURES[spec.id] = spec
    return spec


def feature_ids() -> Set[str]:
    return set(FEATURES)


def features_with_kernel(device: str) -> Set[str]:
    return {b for b, s in FEATURES.items() if device in s.kernels}


def owner_of(canonical_name: str) -> Optional[str]:
    """Block id owning a canonical weight name ("layers.3.attn.q_a.weight" -> "attention.mla"). Most specific slot wins."""
    import re
    best, best_len = None, -1
    for s in FEATURES.values():
        for pat in s.weights:
            rx = "^" + re.escape(pat).replace(r"\{L\}", r"\d+").replace(r"\{E\}", r"\d+").replace(r"\*", r".+") + "$"
            if re.match(rx, canonical_name) and len(pat) > best_len:
                best, best_len = s.id, len(pat)
    return best


def _b(id, summary, weights=(), params=(), methods=(), **kernels):
    register_feature(Feature(id, summary, tuple(weights), tuple(params), tuple(methods), dict(kernels)))


L = "layers.{L}."
_ST = "docs/catalog/inkling_strix.md"

# ---- embeddings / head -------------------------------------------------------------------------------------------------
_b("embed.tokens", "token embedding lookup", ["embed.weight", "embed.scale"], ["vocab", "hidden"], ["embed"])
_b("embed.rms", "embedding followed by an RMS norm (Inkling)", ["embed.weight", "embed_norm.weight"], ["norm_eps"], ["embed", "rmsnorm"],
   rocm="glue, " + _ST + " #10")
_b("head.lm", "final norm + lm head (tied or not)", ["final_norm.weight", "head.weight", "head.scale"], ["tie_embeddings"], ["lm_head"])
_b("head.logit_softcap", "cap * tanh(logits / cap)", [], ["logit_softcap"], ["lm_head"], rocm="glue, " + _ST + " #9")
_b("linear.proj.dense", "dense projection GEMM / GEMV (any quant format)", [], [], ["linear"], rocm="hipBLASLt / gemv, " + _ST + " #8")

# ---- norms / positions -------------------------------------------------------------------------------------------------
_b("norm.rms", "RMSNorm", [L + "attn_norm.weight", L + "ffn_norm.weight", L + "attn.q_norm.weight", L + "attn.k_norm.weight",
                           L + "attn.q_a_norm.weight", L + "attn.kv_a_norm.weight", L + "post_attn_norm.weight", L + "post_ffn_norm.weight",
                           L + "attn_post_norm.weight", L + "ffn_post_norm.weight", L + "ffn_post_norm_1.weight", L + "ffn_norm_2.weight",
                           L + "ffn_post_norm_2.weight", L + "moe.router_scale"], ["norm_eps"], ["rmsnorm"],
   mlx="mx.fast.rms_norm", reference="torch eager")
_b("norm.layer", "LayerNorm (vision towers, some heads)", [], ["norm_eps"], ["layernorm"])
_b("norm.clip", "norm with clipped output (Inkling)", [], ["norm_eps"], ["head_norm_clip"], rocm="glue, " + _ST + " #4")
_b("rope.default", "rotary embedding, theta base", [], ["rope.base", "rope.dims"], ["rope"], mlx="mx.fast.rope")
_b("rope.partial", "rotary on the first rope.dims of each head only", [], ["rope.base", "rope.dims"], ["rope"], mlx="mx.fast.rope (dims)")
_b("rope.yarn", "YaRN scaled rotary", [], ["rope.base", "rope.scaling"], ["rope"])
_b("rope.llama3", "Llama-3 frequency-scaled rotary", [], ["rope.base", "rope.scaling"], ["rope"])
_b("rope.linear", "position-interpolated rotary", [], ["rope.base", "rope.scaling"], ["rope"], mlx="mx.fast.rope (scale)")
_b("rope.mrope", "multimodal rotary (t / h / w sections)", [], ["rope.base", "rope.scaling"], ["rope"])
_b("attention.pos_scale.tau", "position-dependent query scale tau = 1 + 0.1 ln(max(1, (pos+1)/8192)) on global layers", [], ["extras"], ["pos_scale"],
   rocm="glue_loop_control.py, " + _ST + " #2")

# ---- attention ---------------------------------------------------------------------------------------------------------
_ATT = [L + "attn.q.weight", L + "attn.k.weight", L + "attn.v.weight", L + "attn.o.weight",
        L + "attn.q.bias", L + "attn.k.bias", L + "attn.v.bias", L + "attn.sinks",
        L + "attn.qkv.*", L + "attn.o.scale"]
_b("attention.gqa", "grouped-query softmax attention, global, optional sinks / qk-norm / bias", _ATT,
   ["attn.n_heads", "attn.n_kv_heads", "attn.head_dim", "attn.sinks", "attn.qk_norm"], ["attn_gqa"], reference="torch eager")
_b("attention.gqa.window", "GQA with a sliding / local window (mixed with global layers by layer_types)", _ATT,
   ["attn.window"], ["attn_gqa"], reference="torch eager")
_b("attention.gqa.relbias.window", "GQA + per-head relative position bias table + sink + optional window (Inkling)",
   _ATT + [L + "attn.rel_bias.weight"], ["attn.window", "attn.relbias"], ["attn_gqa_bias_sink", "rel_bias_table"],
   mlx="kyojin_mlx.attn_relbias_sink_vec.attend (1..8 rows, HD 128)", rocm="attn_relbias_sink_pf.attn_prefill (Triton), " + _ST + " #1",
   reference="kyojin_core.backends.reference.attention_relbias_window")
_b("attention.mla", "multi-head latent attention, absorbed decode (q_a / kv_a low rank, rope split)",
   [L + "attn.q.weight", L + "attn.q_a.weight", L + "attn.q_b.weight", L + "attn.kv_a.weight", L + "attn.kv_b.weight",
    L + "attn.k_b.weight", L + "attn.v_b.weight", L + "attn.o.weight",
    L + "attn.kv.*", L + "attn.o_a.*", L + "attn.o_b.*", L + "attn.q_a.scale", L + "attn.q_b.scale"],
   ["attn.q_lora", "attn.kv_lora", "attn.rope_dim", "attn.head_dim", "attn.v_head_dim"],
   ["attn_mla_absorbed"],
   mlx="kyojin_mlx.mla_decode_vec.attend (1..8 rows, latent + rope)")
_b("attention.sparse.dsa", "DeepSeek sparse attention: lightning indexer picks index_topk keys, MLA over them",
   [L + "attn.indexer.q.weight", L + "attn.indexer.k.weight", L + "attn.indexer.k_norm.weight", L + "attn.indexer.w.weight", L + "attn.indexer.k_norm.bias"],
   ["attn.index_topk", "attn.index_heads", "attn.index_head_dim"], ["attn_sparse_dsa"])
_b("attention.linear.gdn", "gated delta-net linear attention (recurrent state, conv1d short state)",
   [L + "attn.linear.qkvz.weight", L + "attn.linear.ba.weight", L + "attn.linear.conv1d.weight", L + "attn.linear.a_log",
    L + "attn.linear.dt_bias", L + "attn.linear.norm.weight", L + "attn.linear.o.weight", L + "gdn.*"],
   ["attn.linear_heads", "attn.linear_head_dim", "attn.conv_kernel"], ["attn_linear"])
_b("attention.linear.kda", "Kimi delta attention (channel-wise gated delta rule)",
   [L + "attn.linear.q.weight", L + "attn.linear.k.weight", L + "attn.linear.v.weight", L + "attn.linear.f.weight",
    L + "attn.linear.b.weight", L + "attn.linear.g.weight", L + "attn.linear.o.weight", L + "kda.*"],
   ["attn.linear_heads", "attn.linear_head_dim", "attn.conv_kernel"], ["attn_linear"])
_b("conv.depthwise_causal.kv", "k-tap depthwise causal conv on K/V or gated token streams (+ per-token taps on global layers), rolled back on speculation",
   [L + "attn.k_conv.weight", L + "attn.v_conv.weight", L + "conv.*"], ["extras"], ["short_conv", "gated_short_conv"], rocm="glue_short_conv: portable decode core + Triton prompt rows, " + _ST + " #3")

# ---- feed-forward ------------------------------------------------------------------------------------------------------
_b("mlp.dense", "dense gated MLP (swiglu / gelu)", [L + "mlp.gate.weight", L + "mlp.up.weight", L + "mlp.down.weight", L + "mlp.*.scale"],
   ["ffn.inter", "ffn.act"], ["dense_mlp"], mlx="mx ops (+ quantized_matmul weights)")
_ROUT = [L + "moe.router.weight", L + "moe.router.bias", L + "moe.router.bias_vl", L + "moe.per_expert_scale"]
_b("moe.softmax_topk", "softmax router, top-k, optional renorm (Qwen MoE, Mixtral, gpt-oss)", _ROUT,
   ["ffn.n_experts", "ffn.top_k", "ffn.norm_topk"], ["moe_route"])
_b("moe.sigmoid_topk", "sigmoid router + selection bias, top-k renorm * routed_scale (DeepSeek V3 / GLM, Inkling)", _ROUT,
   ["ffn.n_experts", "ffn.top_k", "ffn.routed_scale"], ["moe_route"],
   mlx="kyojin_mlx.fuse_router.route_ref (rowdot + router_select)", reference="kyojin_core.backends.reference.moe_sigmoid_topk")
_b("moe.sigmoid_topk.grouped", "sigmoid router with group-limited selection (n_group / topk_group)", _ROUT,
   ["ffn.n_group", "ffn.topk_group"], ["moe_route"], rocm="router glue, " + _ST + " #7")
_b("moe.experts", "routed expert GEMMs (gather decode <= 8 rows, grouped GEMM prefill > 8 rows)",
   [L + "moe.experts.{E}.gate.weight", L + "moe.experts.{E}.up.weight", L + "moe.experts.{E}.down.weight",
    L + "moe.experts.gate.weight", L + "moe.experts.up.weight", L + "moe.experts.down.weight"],
   ["ffn.n_experts", "ffn.expert_inter", "ffn.act"], ["moe_experts"],
   mlx="kyojin_mlx.moe.MoeGather (fused gather decode)", rocm="moe_gguf_experts_pf.GgufMoeExpertsPF (NVFP4 / Q8_0 WMMA, T > 8)",
   reference="kyojin_core.backends.reference.moe_sigmoid_topk")
_b("moe.shared", "shared expert(s) added to the routed output",
   [L + "moe.shared.gate.weight", L + "moe.shared.up.weight", L + "moe.shared.down.weight", L + "moe.shared_gate.weight", L + "moe.shared.gate_scalar.weight", L + "moe.shared.*.scale"],
   ["ffn.n_shared", "ffn.shared_inter"], ["dense_mlp", "sigmoid_gate"])

# ---- residual stream / depth -------------------------------------------------------------------------------------------
_b("residual.depth_mix", "learned mix of earlier layer outputs into the residual (Inkling)", [], ["extras"], ["depth_mix"], rocm="glue, " + _ST + " #5")
_b("residual.add", "residual add (fused with the next norm where the backend can; optional layer_scalar)", [L + "layer_scalar"], [], ["add"])
_b("residual.hyper_connections", "hyper-connections / mHC (Hy4): n parallel residual streams mixed per layer", [L + "hc.weight", L + "hc.*", "head_hc.*", "hc_final.*"],
   ["hyper_connections"], ["hc_mix"])
_b("attention.gate.split", "per-head [q | gate] split of a fused q projection (gated attention, Qwen3.5)", [], [], ["split_gate"])
_b("attention.gate.sigmoid", "sigmoid output gate on the attention output (gated attention)", [L + "attn.gate.weight"], [], ["sigmoid_gate"])
_b("attention.vha", "VHA cross-head low-rank post-mix of the attention output, o <- (I + V U^T) o (ERNIE-5.5)", [L + "attn.vha_u.weight", L + "attn.vha_v.weight"], [], ["vha_postmix"])
_b("head.row_select", "keep only the rows the head needs (last row when serving)", [], [], ["row_select"])
_b("linear.grouped", "grouped low-rank projection (o_a of the grouped-output attentions)", [L + "attn.o_a.weight"], [], ["group_linear"])
_b("head.multimax", "multimax logit transform after the lm head (ERNIE-5.5)", ["head.multimax_ranges", "head.multimax_ts"], [], ["logit_multimax"])
_b("attention.index.kpool", "kpool indexer: pooled keys pick the blocks a query attends (block-sparse long context)",
   [L + "attn.kpool.weight", L + "attn.compressor.*", L + "attn.indexer.*"], ["extras"], ["kpool_index"])
_b("memory.engram", "engram: hashed n-gram memory lookup added to the residual", ["engram.*", L + "engram.*", L + "ple.*"], ["extras"], ["engram_lookup"])
_b("moe.latent", "latent MoE: experts run in a down-projected latent space (shared in / out projections)",
   [L + "moe.latent_in.weight", L + "moe.latent_out.weight", L + "moe.routed_down.weight", L + "moe.routed_up.weight"], ["ffn.latent_dim"], ["moe_latent"])
_b("loop.core", "looped core layers (same weights run n times)", [], ["extras"], ["loop_control", "loop_extrapolate"], rocm="graph, " + _ST + " #6")

# ---- speculation heads -------------------------------------------------------------------------------------------------
_b("mtp.head", "multi-token-prediction layer(s) shipped with the model, used as drafter", ["mtp.{L}.*", "mtp.*", "mtp_*", L + "mtp.*"], ["mtp_layers"], [])
_b("draft.dspark", "draft head shipped with the model (Inkling DSpark)", ["draft*"], ["extras"], [], rocm="graph, " + _ST + " #11")

# ---- vision ------------------------------------------------------------------------------------------------------------
_b("vision.tower", "vision encoder + projector; image tokens enter as virtual ids (server VID_BASE)", ["vision.*", "visual.*"], ["vision"],
   ["vision_encode"])

# ---- KV ----------------------------------------------------------------------------------------------------------------
_b("kv.format", "KV cache storage format: bf16 / fp16 / q8 / int8 / tq (TurboQuant 3-4 bit) write + read", [],
   ["kv_formats"], ["kv_write", "kv_read", "kv_tq_write", "kv_tq_read", "attn_tq_decode"],
   mlx="kyojin_mlx.tq.tq_write / tq_dequant (Metal)", rocm=_ST + " #12")


def _extend(block_id: str, *slots: str) -> None:
    import dataclasses
    s = FEATURES[block_id]
    FEATURES[block_id] = dataclasses.replace(s, weights=s.weights + tuple(slots))


# Inkling 2 slots (weights/tables/inkling2.json, B3) owned by the blocks the owning lane catalogued
_extend("attention.gqa.relbias.window", L + "attn.rel.weight", L + "attn.rel_clip.scale", L + "attn.sink_proj.weight")
_extend("norm.clip", L + "attn.q_clip.scale", L + "attn.q_input_norm.weight", L + "attn.k_input_norm.weight", L + "attn.v_input_norm.weight")
_extend("conv.depthwise_causal.kv", L + "attn.k_conv.*", L + "attn.v_conv.*", L + "attn.post_conv.weight", L + "ffn.post_conv.weight")
_extend("residual.depth_mix", L + "depth.*", "depth.*")
_extend("loop.core", L + "loop.*", "loop.*")
_extend("moe.experts", L + "moe.experts.*")
_extend("draft.dspark", "draft.*")

# ERNIE-5.5 slots (weights/tables/ernie5_5_moe.json): each goes to the block of the backend method that reads it (backend.METHOD_FEATURE;
# the compressed-KV pool of attn_swa_pool belongs to attention.sparse.dsa there). mtp.{L}.* copies are owned by mtp.head already.
_extend("attention.sparse.dsa", L + "attn.ckv", L + "attn.cgate", L + "attn.cape", L + "attn.cnorm")
_extend("attention.mla", L + "attn.k_b", L + "attn.v_b")
_extend("attention.vha", L + "attn.vha_U", L + "attn.vha_V")
_extend("norm.rms", L + "input_norm.weight", L + "post_norm.weight", L + "attn.kv_norm.weight")
_extend("moe.sigmoid_topk", L + "moe.router", L + "moe.bias", L + "moe.scale")
_extend("moe.latent", L + "moe.fc1", L + "moe.fc2", L + "moe.latent_norm.weight")
_extend("moe.shared", L + "moe.shared.gate", L + "moe.shared.up", L + "moe.shared.down")
_extend("head.multimax", "multimax.ranges", "multimax.ts")
# wide-residual hybrid (weights/tables/mistral_large5.json): the graph keeps the Mistral-native names
_extend("embed.tokens", "tok_embeddings.weight")
_extend("head.lm", "norm.weight", "output.weight")
_extend("residual.hyper_connections", "wide_residual_readout.read_logit")
_extend("draft.dspark", "dspark.*")
_extend("draft.dspark", "dfly.*")               # the block drafter over the target's own K/V (spec/heads/shared_kv)


def check_known(ids: Iterable[str]) -> Set[str]:
    """ids not in the catalog (the graph builder reports them as MissingBlockError)."""
    return set(ids) - set(FEATURES)


# compatibility names (pre-v2 drafts)
CATALOG = FEATURES
block_ids = feature_ids
