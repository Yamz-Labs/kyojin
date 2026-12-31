"""ONE table for decode attention: which kernel serves which attention op on which backend, chosen by op + attrs (never a model name).
The graph ops stay `attn_gqa_bias_sink` (rel-bias + sink + window, Inkling), `attn_swa_pool` (window + pool + sink, DS4.1 / ERNIE SWA), `attn_mla` (latent MLA, ERNIE / GLM / DS4.1),
`attn_gqa` (plain GQA, Qwen); all of them are the same flash-decoding shape: sets of keys (window ring / pool / full) x rows (1..8) x heads, online softmax with an optional
sink and an optional relative bias, split over keys + merge. `attn_impl(op, **attrs)` is the single place where a torch backend's decode kernel is picked (MLX: every op is a Metal kernel of its own
backend, COVERAGE); `COVERAGE` is the matrix the fold
(step 2: one templated WMMA kernel per backend) has to close. Entries: (kernel, attrs it covers) or "N/A: reason"."""
from __future__ import annotations

import os

#: (op, backend kind) -> kernel id. attrs in the comment = what that kernel handles.
COVERAGE = {
    # Inkling-class GQA with rel-bias table + sink + window / global (HD 128, 1..8 rows)
    ("attn_gqa_bias_sink", "rocm"): "triton:attn_relbias_sink_pf (graph path, fp16 KV)",
    ("attn_gqa_bias_sink", "cuda"): "triton:attn_relbias_sink_pf.attn_prefill (rel-bias, sink, window, global)",
    ("attn_gqa_bias_sink", "mlx"):  "metal:attn_relbias_sink_vec.attend (1..8 rows, HD 128) | metal:attn_flash_pf.attend (NAX flash prefill, T > 8), else graph/bias_sink",
    # window + pool + sink (DS4.1-class HCA, ERNIE SWA layers)
    ("attn_swa_pool", "rocm"): "hip:ds41_attn_dec (64 heads x 512, pool <= 1024 rows, output fused with inverse rope) | triton:triton_attn_rows (everything else)",
    ("attn_swa_pool", "cuda"): "triton:triton_attn_rows",
    ("attn_swa_pool", "mlx"):  "metal:mla_decode_vec family (kyojin_mlx)",
    # latent MLA
    ("attn_mla", "rocm"): "triton:triton_attn_rows (long-ctx cfg: BH64 BN64 32 splits above 1024 keys)",
    ("attn_mla", "cuda"): "triton:triton_attn_rows (same file)",
    ("attn_mla", "mlx"):  "metal:mla_decode_vec",
    # plain GQA (Qwen)
    ("attn_gqa", "rocm"): "triton:triton_gqa attn_decode_static + attn_static_splitk (live static fp16 KV)",
    ("attn_gqa", "cuda"): "triton:triton_gqa attn_decode_static + attn_static_splitk (live static fp16 KV)",
    ("attn_gqa", "mlx"):  "metal:fast sdpa",
}


def forced_impl() -> str:
    """KYOJIN_ATTN_IMPL=torch|triton (read per call; anything else = auto): the one reader of that switch"""
    f = os.environ.get("KYOJIN_ATTN_IMPL", "auto")
    return f if f in ("torch", "triton") else "auto"


def attn_impl(op: str, *, heads: int = 64, dim: int = 512, n_pool: int = 0, post_between: bool = True, device: str = "cuda",
              pool_dec_ext: bool = False) -> str:
    """kernel family for one decode-attention op of a torch backend: 'torch' | 'triton' | 'ds41_hip'. pool_dec_ext: the caller's build has the
    fused pool-decode kernel (64 heads x 512, <= 1024 pool rows, output fused with the inverse rope; backends/attn_kernels says when).
    KYOJIN_ATTN_IMPL=torch|triton forces one."""
    f = forced_impl()
    if f != "auto":
        return f
    if str(device).startswith("cpu"):
        return "torch"
    if pool_dec_ext and op == "swa_pool_decode" and heads == 64 and dim == 512 and n_pool <= 1024 and not post_between:
        return "ds41_hip"
    return "triton"


def prefill_flash(T: int) -> bool:
    """attn_prefill: many query rows (T >= 256) want a flash-style kernel (torch SDPA / fused flash), not the decode split-K, whose row loop is serial in the rows
    (Qwen27 RTX 8K prefill: split-K 486 ms vs SDPA 162 ms)."""
    return T >= 256
