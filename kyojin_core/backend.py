"""THE per-block Backend interface (spec v2). One backend per device family (mlx / cuda / rocm / torch_ref), one method per
block of THE catalog `kyojin_core.graph.spec.CATALOG` (block id == method name; B1, the owning lane), never one per model.

Calling convention (B1 graph.Executor is the only caller):
    backend.<block>(*inputs, **params, **weights, state=<slot object>)        -> one value or a tuple (n_out)
  inputs = activations, positional; params = the block's shape parameters; weights = role -> tensor (roles of the catalog,
  a role ending with '?' is optional); state = KV / conv / recurrent slot for stateful blocks.
  Signatures below = the torch reference (kyojin_core/backends/torch_ref.py, parity-checked vs the served Inkling forward).
  Blocks B1 has not specified yet keep the C3 signature (real kyojin_mlx kernels): rope, attn_mla_absorbed, kv_tq_*.
  A device wrapper whose signature still differs is listed in tests/core/test_spec_v2.py::KNOWN_DRIFT (can only shrink).

Rows (every compute method): activations are rows, N users x T rows each.
    decode   N >= 1, T = 1          (plain batched step)
    verify   N >= 1, T = 1 + depth  (speculation: [next_tok] + drafts per user, A5 spec_verify_bc)
    prefill  N = 1,  T = chunk      (the engine cuts prompts on the backend's chunk grid: `prefill_chunk`)
  ROW_LIMIT = 8 is measured: the MLX vec kernels (attn_relbias_sink_vec, mla_decode_vec) and the CUDA router / experts take 1..8 rows;
  the gfx1151 expert GEMM (moe_gguf_experts_pf) takes over above 8 rows.
  Invariant (kyojin_mlx.serve): row i of a batch == the solo call of user i, bit for bit; a forked prefix == a full prefill.

Device: `backend.device` is the engine seam (kyojin_core.device: memory, token ids, sampling). KV formats: `kv_write` /
`kv_read` (bf16 / fp16 / q8 / int8 / tq3 / tq4), tq through the C3 kv_tq_* kernels.
A backend without a kernel for a block leaves the base method (raises BlockUnsupported); graph.exec.missing_blocks sees it.
"""
from __future__ import annotations

from typing import Any, Dict, Optional, Set

from kyojin_core.weights.formats import BF16_FP16_FORMATS

ROW_LIMIT = 8
KV_FORMATS = ("bf16", "fp16", "q8", "int8", "tq3", "tq4")

#: Backend method -> feature id (kyojin_core.blocks, the dotted ids of docs/catalog and ModelConfig.features()).
METHOD_FEATURE: Dict[str, str] = {
    "embed": "embed.tokens", "lm_head": "head.lm", "linear": "linear.proj.dense", "add": "residual.add", "add_f32": "residual.add",
    "rmsnorm": "norm.rms", "rmsnorm_f32": "norm.rms", "layernorm": "norm.layer", "head_norm_clip": "norm.clip",
    "rope": "rope.default", "pos_scale": "attention.pos_scale.tau", "rel_bias_table": "attention.gqa.relbias.window",
    "short_conv": "conv.depthwise_causal.kv", "gated_short_conv": "conv.depthwise_causal.kv", "sigmoid_gate": "attention.gate.sigmoid", "vha_postmix": "attention.vha", "hc_gates": "residual.hyper_connections", "hc_collapse": "residual.hyper_connections", "mean_streams": "residual.hyper_connections", "row_select": "head.row_select", "rope_head_norm": "rope.default", "attn_swa_pool": "attention.sparse.dsa", "swa_kv_append": "attention.sparse.dsa", "group_linear": "linear.grouped", "logit_multimax": "head.multimax", "split_gate": "attention.gate.split",
    "attn_gqa": "attention.gqa", "attn_gqa_bias_sink": "attention.gqa.relbias.window",
    "attn_mla_absorbed": "attention.mla",
    "attn_sparse_dsa": "attention.sparse.dsa", "kpool_index": "attention.index.kpool", "attn_linear": "attention.linear.gdn",
    "dense_mlp": "mlp.dense", "moe_route": "moe.sigmoid_topk", "moe_experts": "moe.experts", "moe_latent": "moe.latent", "moe_decode": "moe.experts", "linear_pe": "linear.proj.dense",
    "depth_mix": "residual.depth_mix", "loop_control": "loop.core", "loop_extrapolate": "loop.core", "hc_mix": "residual.hyper_connections",
    "engram_lookup": "memory.engram", "vision_encode": "vision.tower",
    # B1 Hy4 catalog blocks
    "expand_streams": "residual.hyper_connections", "hyper_connection": "residual.hyper_connections",
    "hc_residual": "residual.hyper_connections", "hyper_head": "residual.hyper_connections",
    "engram": "memory.engram", "kpool_indexer": "attention.index.kpool",
    # B1 HF-family hybrids (qwen3_5 / glm5_next / deepseek_v41)
    "rope_heads": "rope.default", "attn_mla": "attention.mla", "gdn": "attention.linear.gdn", "kda": "attention.linear.kda", "attn_mla_dsa": "attention.sparse.dsa", "engram_qk": "memory.engram",
    "hc_gated_mix": "residual.hyper_connections", "qsa_indexer": "attention.index.kpool", "ple_ngram": "memory.engram",
    # mistral_large5 (NemoChonk): wide-residual streams + DSA token indexer
    "stream_read": "residual.hyper_connections", "stream_write": "residual.hyper_connections", "token_indexer": "attention.sparse.dsa",
    "stream_write_read": "residual.hyper_connections",             # graph/fuse_stream
    # C3b MLX-first helpers (no catalog entry yet)
    "attn_sdpa": "attention.gqa", "attn_sparse_dsa_decode": "attention.sparse.dsa",
    "attn_sparse_dsa_rows": "attention.sparse.dsa", "attn_sparse_prefill": "attention.sparse.dsa",
    "attn_mla_prefill": "attention.mla", "linear_attn_gdn_pre": "attention.linear.gdn", "linear_attn_gdn_step": "attention.linear.gdn",
    "linear_attn_kda": "attention.linear.kda", "hc_mixes": "residual.hyper_connections", "hc_partials": "residual.hyper_connections",
    "hc_pre": "residual.hyper_connections", "hc_expand": "residual.hyper_connections", "linear_grouped": "linear.proj.dense",
    "kv_cache": "kv.format", "rope_tables": "rope.default",
    "hc_pre_norm": "residual.hyper_connections", "hc_residual_pre_norm": "residual.hyper_connections",   # graph/fuse_mhc fused sites (opt-in)
    "hc_pre_norm_ext": "residual.hyper_connections", "hc_residual_pre_norm_ext": "residual.hyper_connections",
    "stream_read": "residual.hyper_connections", "stream_write": "residual.hyper_connections", "token_indexer": "attention.index.kpool",   # Mistral 5 wide residual / DSA
    "kv_write": "kv.format", "kv_read": "kv.format", "kv_tq_write": "kv.format", "kv_tq_read": "kv.format", "attn_tq_decode": "kv.format",
}
METHOD_BLOCK = METHOD_FEATURE          # C3 name, kept


class BlockUnsupported(NotImplementedError):
    pass


def shape_class(n: int, t: int) -> str:
    """decode | verify | prefill (see Rows)."""
    if t <= 1:
        return "decode"
    return "verify" if t <= ROW_LIMIT else "prefill"


def _no(name):
    raise BlockUnsupported(name)


_BINDINGS: Dict[tuple, Any] = {}


class WeightBound:
    """a backend class that knows its array framework's weights/binding.WeightBinding (Backend and TorchRef carry it)"""
    WEIGHT_BINDING: Optional[tuple] = None      # (module, class) of this backend's weights/binding.WeightBinding

    @classmethod
    def weight_binding(cls):
        """the WeightBinding of this backend's array framework (one instance per binding class)"""
        if cls.WEIGHT_BINDING is None:
            raise NotImplementedError(f"weights: backend {cls.__name__} has no weight binding")
        import importlib
        mod, name = cls.WEIGHT_BINDING
        k = _BINDINGS.get((mod, name))
        if k is None:
            k = _BINDINGS[(mod, name)] = getattr(importlib.import_module(mod), name)()
        return k


class BackendHooks:
    """what the serving engine reads off the backend it runs (server/graph_engine, batch_engine): defaults for every backend class, Backend
    and the torch reference backends alike; a backend overrides what it supports."""
    device_kind = None                          # mlx | cuda | rocm | cpu; None: the engine reads the backend's `dev`
    prefill_chunk: Optional[int] = None         # chunk grid in tokens (None = engine default); prefix forks are bit-equal on it
    can_spill_experts = False                   # True: spill_experts(nbytes) moves routed experts to pinned host memory (ForeignQuantMixin)

    def plan_graph(self, graph):
        """load-time hook (graph_engine.load_pack): the backend plans capture / layout over the whole graph; the default plans nothing"""
        return None

    def spill_experts(self, nbytes: int) -> int:
        """bytes of device memory released by moving routed experts to host memory (callers check can_spill_experts first); the default moves none"""
        return 0

    def shape_refusals(self, node) -> list:
        """backend-specific shape limits reported once at warm-up (graph/path_report); the default reports none"""
        return []


class Backend(WeightBound, BackendHooks):
    name = "base"
    device_kind = "cpu"                         # mlx | cuda | rocm | cpu
    prefill_chunk: Optional[int] = None         # chunk grid in tokens (None = engine default); prefix forks are bit-equal on it
    kv_formats = ("bf16",)
    dev = None                                  # the torch device a torch backend computes on (set by its __init__); None: not a torch backend

    # ---- inventory ----
    def blocks(self) -> Dict[str, str]:
        """method name -> the kernel behind it."""
        return {}

    def implemented(self) -> Set[str]:
        """methods this class overrides (= has a kernel or a reference for)."""
        return {m for m in METHOD_FEATURE if getattr(type(self), m, None) is not getattr(Backend, m, None)}

    def supports(self, block: str) -> bool:
        """block = a method name (catalog block id) or a feature id."""
        return block in self.blocks() or block in self.implemented() or block in self.feature_ids()

    def feature_ids(self) -> Set[str]:
        return {METHOD_FEATURE[m] for m in set(self.blocks()) | self.implemented() if m in METHOD_FEATURE}

    block_ids = feature_ids

    @property
    def device(self):
        from kyojin_core import device
        return device.get()

    # ---- embeddings / head / projections / residual ----
    def embed(self, ids, *, norm_eps, table, norm=None, scale=1.0, embed_norm=False): _no("embed")
    def lm_head(self, x, *, vocab, softcap, weight, mult=1.0): _no("lm_head")
    def linear(self, x, *, weight, bias=None): _no("linear")
    def linear_cast(self, x, *, weight, xround=None, out_dtype=None):
        """linear() with x rounded to xround first and the result to out_dtype: the default is the two explicit casts; a backend may fold them into its kernels"""
        if xround is not None and x.dtype != xround:
            x = x.to(xround)
        y = self.linear(x, weight=weight)
        return y.to(out_dtype) if (out_dtype is not None and y.dtype != out_dtype) else y
    def add(self, a, b, *, scale=None): _no("add")
    def add_f32(self, a, b): _no("add_f32")                                  # graph/router_fp32 mode 2 shadow, implemented by MLXBackend
    def depth_mix(self, *states, n_query, eps, query, rows=None): _no("depth_mix")
    def loop_control(self, cur, msg, *, eps, down, gain, forget): _no("loop_control")
    def loop_extrapolate(self, h, h1, *, omega): _no("loop_extrapolate")
    def hc_mix(self, *streams, n_streams, weight, state=None): _no("hc_mix")
    def engram_lookup(self, x, ids, *, n_gram, table, proj=None): _no("engram_lookup")
    def vision_encode(self, pixels, *, tower): _no("vision_encode")
    # ---- norms / positions ----
    def rmsnorm(self, x, *, eps, weight=None, split=None, weight_offset=0.0, head_dim=None, scale=1.0): _no("rmsnorm")
    def rmsnorm_f32(self, x, *, eps, weight=None, split=None, weight_offset=0.0, head_dim=None, scale=1.0): _no("rmsnorm_f32")   # graph/router_fp32 twin
    def layernorm(self, x, *, eps, weight=None, bias=None): _no("layernorm")
    def head_norm_clip(self, x, *, heads, dim, mode, clip, scale=None): _no("head_norm_clip")
    def rope(self, x, *, dims: int, base: float, offset: int = 0, traditional: bool = False, scale: float = 1.0) -> Any: _no("rope")
    def pos_scale(self, x, pos, *, alpha, floor): _no("pos_scale")
    def rel_bias_table(self, R, *, extent, table): _no("rel_bias_table")
    def short_conv(self, x, *dyn, k, channels, dynamic, off, heads, taps, state): _no("short_conv")
    def gated_short_conv(self, x, *, k, in_proj, conv, out_proj, conv_bias=None, state=None): _no("gated_short_conv")
    def sigmoid_gate(self, x, g, *, round_sigmoid=False): _no("sigmoid_gate")
    def split_gate(self, x, *, n_head, head_dim): _no("split_gate")
    # ---- attention ----
    def attn_gqa(self, q, k_new, v_new, pos, allow=None, *, n_head, n_kv, head_dim, window, sinks=None, state): _no("attn_gqa")
    def attn_gqa_bias_sink(self, q, k_new, v_new, tab, sinks, pos, *, n_head, n_kv, head_dim, glob, window, ext, state, gate=None): _no("attn_gqa_bias_sink")
    def attn_mla_absorbed(self, qa, q_pe, buf, off, *, kind: int, extra, sinks, scale: float, window: int) -> Any: _no("attn_mla_absorbed")
    def kpool_index(self, q, pos, *, topk, block, wq, wk, state): _no("kpool_index")
    def attn_sparse_dsa(self, q, q_pe, idx, pos, *, n_head, kv_lora, rope_dim, topk, k_b, v_b, state): _no("attn_sparse_dsa")
    def attn_linear(self, q, k, v, g, beta, *, kind, heads, head_dim, state):
        """gdn | kda linear attention; state = per-user recurrent state (+ conv history), rolled back by the engine on rejection."""
        _no("attn_linear")
    # ---- FFN ----
    def dense_mlp(self, x, *, act, gate=None, up, down, beta=0.0, linear_beta=0.0, limit=0.0): _no("dense_mlp")
    def moe_route(self, x, *, top_k, score, norm, scale, router, bias=None, eps=1e-20, n_routers=1): _no("moe_route")
    def moe_experts(self, x, sel, w, *, act, n_expert, down, gate_up=None, gate=None, up=None, gate_up_scale=None, down_scale=None,
                    beta=0.0, linear_beta=0.0): _no("moe_experts")
    def moe_latent(self, x, sel, w, *, act, n_expert, latent_in, latent_out, down, gate_up=None, latent_norm=None, latent_eps=1e-6, **k): _no("moe_latent")
    def moe_decode(self, x, xe=None, **k): _no("moe_decode")                       # fused MoE site (graph/fuse_moe) -> (sel, w, y); a backend overriding it gets the pass
    def linear_pe(self, x, aux=None, *, weight, pro="", epi="", norm=None, eps=1e-6): _no("linear_pe")   # GEMV + folded glue (graph/fuse_gemv); a backend overriding it gets the pass
    def moe_decode_ref(self, x, xe=None, **k):                                      # the composition oracle / fallback (not a block)
        from kyojin_core.graph.fuse_moe import compose
        return compose(self, x, xe, **k)
    def vha_postmix(self, o, *, n_head, U, V): _no("vha_postmix")
    def logit_multimax(self, x, *, ranges, ts, fp32=False): _no("logit_multimax")
    # ---- KV formats ----
    def kv_tq_write(self, y, *, bits: int) -> Any: _no("kv_tq_write")
    def kv_tq_read(self, words, scale, *, bits: int, dim: int, dtype=None) -> Any: _no("kv_tq_read")
    def attn_tq_decode(self, q, kpool, vpool, sink, ring, *, length: int, scale: float, window: int, sink_n: int, kbits: int, vbits: int) -> Any:
        """Fused TurboQuant attention, T = 1 (decode) and T = 2..8 rows (verify). Exact semantics, layouts, tolerances and the order of the softmax partials:
        kyojin_core/kv/tq_format.py (attn_tq_decode_ref) and TQ_COMMON.md. q [B, Hq, T, D] RAW; kpool / vpool = (words uint32 [B, Hk, cap, D/32*bits], scale fp16 [B, Hk, cap])
        in ROWS layout; sink = (sk, sv) fp16 rotated [B, Hk, min(sink_n, length), D]; ring = (rk, rv) fp16 rotated, the last NR = min(length, window + margin) positions, oldest
        first; length = tokens in cache incl. the T query rows. Returns [B, Hq, T, D] RAW, dtype of q."""
        _no("attn_tq_decode")

    def kv_write(self, y, *, fmt: str) -> Any:
        """encode K or V rows into the stored format: bf16 / fp16 = identity; tq3 / tq4 -> (words, scale) via kv_tq_write."""
        if fmt in BF16_FP16_FORMATS:
            return y
        if fmt.startswith("tq"):
            return self.kv_tq_write(y, bits=int(fmt[2:]))
        raise BlockUnsupported("kv_write " + fmt)

    def kv_read(self, stored, *, fmt: str, dim: int, dtype=None) -> Any:
        if fmt in BF16_FP16_FORMATS:
            return stored
        if fmt.startswith("tq"):
            words, scale = stored
            return self.kv_tq_read(words, scale, bits=int(fmt[2:]), dim=dim, dtype=dtype)
        raise BlockUnsupported("kv_read " + fmt)
    # ---- C3b additions (MLX-first blocks; signatures in spec v2 style, no catalog entry yet) ----
    def attn_sdpa(self, q, k, v, *, scale: float, causal: bool = True, window: int = 0): _no("attn_sdpa")
    def attn_sparse_dsa_decode(self, q, ring, pool, idx, sink, rt, it, pos, *, heads: int, rd: int, scale: float): _no("attn_sparse_dsa_decode")
    def attn_sparse_dsa_rows(self, q, ring, kvp, pool, idx, sink, rt_all, it_all, pos, *, heads: int, rd: int, scale: float): _no("attn_sparse_dsa_rows")
    def attn_mla_prefill(self, qa, q_pe, rows, ids, *, scale: float, sinks=None): _no("attn_mla_prefill")
    def attn_sparse_prefill(self, q, window, pool, idxs, sinks, *, scale: float, win: int): _no("attn_sparse_prefill")
    def linear_attn_gdn_pre(self, qkv, conv_state, conv_w, a, b, a_log, dt_bias, *, hk: int, hv: int): _no("linear_attn_gdn_pre")
    def linear_attn_gdn_step(self, qkv, z, a, b, conv_state, state, conv_w, a_log, dt_bias, norm_w, *, norm_eps: float, hk: int, hv: int): _no("linear_attn_gdn_step")
    def linear_attn_kda(self, q, k, v, a, beta, a_log, dt_bias, state, *, lower_bound: float): _no("linear_attn_kda")
    def hc_mixes(self, x, hc_fn, *, norm_eps: float): _no("hc_mixes")
    def hc_partials(self, x, fn): _no("hc_partials")
    def hc_pre(self, x, part, hc, norm_w, *, norm_eps: float): _no("hc_pre")
    def hc_expand(self, out, x, pc, fn_next): _no("hc_expand")
    def hc_pre_norm(self, *a, **k): _no("hc_pre_norm")                     # fused mHC site (graph/fuse_mhc), implemented by MlxMhcFused
    def hc_residual_pre_norm(self, *a, **k): _no("hc_residual_pre_norm")
    def hc_pre_norm_ext(self, *a, **k): _no("hc_pre_norm_ext")
    def hc_residual_pre_norm_ext(self, *a, **k): _no("hc_residual_pre_norm_ext")
    def linear_grouped(self, x, *, weight): _no("linear_grouped")
    # ---- B1 Hy4 blocks (executor convention; torch_ref does not implement them yet) ----
    def expand_streams(self, x, *, hc): _no("expand_streams")
    def stream_read(self, x, *, eps, logit, norm): _no("stream_read")
    def stream_write(self, x, u, *, max_forget, write, retention): _no("stream_write")
    def stream_write_read(self, x, u, u2=None, **k): _no("stream_write_read")      # fused write + reads (graph/fuse_stream); a backend overriding it gets the pass
    def hyper_connection(self, x, *, hc, eps, hc_eps, magnitude, fn, base, scale, norm): _no("hyper_connection")
    def hc_residual(self, x, post, out, comb=None): _no("hc_residual")
    def hc_gates(self, x, *, hc, eps, hc_eps, magnitude, iters, fn, base, scale, eps_mode="inside"): _no("hc_gates")
    def hc_collapse(self, x, pre=None, *, hc): _no("hc_collapse")
    def mean_streams(self, x): _no("mean_streams")
    def row_select(self, x, rows): _no("row_select")
    def rope_head_norm(self, x, pos, *, n_head, head_dim, rope_dim, base, eps=1e-6, norm=False, inverse=False, yarn=None): _no("rope_head_norm")
    def attn_swa_pool(self, q, kv, x, pos, *, n_head, head_dim, rope_dim, window, ratio, eps, base, sinks, ckv=None, cgate=None, cape=None, cnorm=None, yarn=None, state): _no("attn_swa_pool")
    def swa_kv_append(self, kv, pos, *, window, head_dim, state): _no("swa_kv_append")
    def group_linear(self, x, *, groups, weight): _no("group_linear")
    def hyper_head(self, x, *, hc, eps, hc_eps, fn, base, scale, norm, eps_mode="inside"): _no("hyper_head")
    def engram(self, x, tokens, *, ngram, heads, hc, head_dim, mult, primes, offs, token_map, pad_id, kv, kv_b, lookup_norm, gate, hc_scale, pre_gamma, table, eps=1.1920929e-07, state): _no("engram")
    def kpool_indexer(self, cur, qa, *, n_head, head_dim, top_k, kpool, select_tail, rope_dim, rope_base, eps, attn_k, attn_q_b, k_norm, proj, ape, gate, norm=None, value=None, k_norm_bias=None, state): _no("kpool_indexer")
    def gdn(self, x, *, n_k, n_v, dk, dv, conv_k, eps, qkv, z, a, b, conv, A_log, dt_bias, norm, o, gate_act="silu", n_hh=1, gate_first=False, lower_bound=None, state=None): _no("gdn")
    def kda(self, x, *, heads, dk, dv, conv_k, eps, qkv, f_a, f_b, g_a, g_b, b, conv, A_log, dt_bias, o_norm, o, state=None, lower_bound=-5.0): _no("kda")
    def hc_gated_mix(self, x, *, hc, eps, use_combine=True, norm, down, up, inject=None): _no("hc_gated_mix")
    def token_indexer(self, x, pos, *, n_head, head_dim, top_k, eps, q_norm, q_norm_bias, wq, wk, k_norm, k_norm_bias, wts, state=None): _no("token_indexer")
    def qsa_indexer(self, x, pos, *, n_head, head_dim, budget, compress_ratio, rope_dim, rope_base, eps, qk, q_norm, k_norm, state=None): _no("qsa_indexer")
    def ple_ngram(self, x, tokens, *, hc, eps, ngram_size, heads_per_ngram, eos_token_id, conv_k, key, value, norm_key, norm_query, norm_conv, conv1d, head_bias=None, head_offsets=None, head_vocab_sizes=None, layer_multipliers=None, table=None, state=None): _no("ple_ngram")
    def attn_mla_dsa(self, x, pos, *, n_head, head_dim, rope_dim, window, ratio, eps, q_a, q_a_norm, q_b, kv, kv_a_norm, sinks, o_a, o_b,
                  compressor_kv=None, compressor_gate=None, compressor_norm=None, indexer_k=None, indexer_k_norm=None, indexer_proj=None, indexer_q_b=None, state=None): _no("attn_mla_dsa")
    def engram_qk(self, x, tokens, *, layer, eps, q, k, kv, table, state=None): _no("engram_qk")
    def rope_heads(self, x, pos, *, dims, base, head_dim=None, mode="neox"): _no("rope_heads")
    def attn_mla(self, q, kva, pos, allow=None, *, n_head, kv_lora, rope_dim, window, hd=None, vd=None, rope_base=1e4, masked=False, k_b=None, v_b=None, kv_b=None, sinks=None, state): _no("attn_mla")
    def kv_cache(self, kind: str, **kw): _no("kv_cache")
    def rope_tables(self, kind: str, **kw): _no("rope_tables")


_REGISTRY: Dict[str, type] = {}
_LAZY = {"mlx": "kyojin_core.backends.mlx", "rocm": "kyojin_core.backends.torch_rocm", "cuda": "kyojin_core.backends.cuda.backend"}


def register(name: str):
    def deco(cls):
        _REGISTRY[name] = cls
        return cls
    return deco


def get_backend(name: str) -> Backend:
    if name not in _REGISTRY and name in _LAZY:
        import importlib
        importlib.import_module(_LAZY[name])          # registers
    return _REGISTRY[name]()
