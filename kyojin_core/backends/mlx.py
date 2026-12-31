"""MLX backend: array primitives and kernel bindings. Block routing is graph/ (KernelBlocks, SharedBlocks), the MLX compositions are the mlx_*
modules; nothing here re-implements a kernel.

Kernel modules come from the in-tree ext.mlx, else from kyojin_mlx on sys.path or $KYOJIN_MLX_PATH (engine/kernel_load).
"""
from __future__ import annotations

from kyojin_core.backend import Backend, register
from kyojin_core.engine.kernel_load import load_mlx_kernel as _km
from kyojin_core.graph.bias_sink import BiasSinkBlock
from kyojin_core.graph.device_blocks import KernelBlocks
from kyojin_core.graph.ops import get_ops
from kyojin_core.graph.shared_blocks import SharedBlocks
from kyojin_core.graph.token_indexer_batch import TokenIndexerBatch
from . import mlx_block_table, mlx_dense_ops as _DD, mlx_hybrid_ops as _HD, mlx_linear_merge as _MLM, mlx_moe_dispatch as _MD, mlx_relbias_attn as _RA
from .mlx_dsa_indexer import KEYS as _TOKEN_KEYS
from .mlx_mtp_quant import MlxDraftHooks
from .mlx_mla import mla_graph
from .mlx_hyper_conn import HyperConnBlocks
from .mlx_sparse_mla import SparseMlaBlocks
from .mlx_ngram_engram import NgramEngramBlocks
from .mlx_gqa_gdn import GqaGdnBlocks
from .mlx_engram import MlxEngramQk
from .mlx_mla_dsa import MlxAttnMlaDsa
from .mlx_hc_moe_ops import MlxHcMoeOps
from .mlx_hc_streams import MlxHcStreams
from .mlx_mhc_fused import MlxMhcFused
from .mlx_kda import MlxKdaBlocks
from .mlx_hc_qsa_ple import HcQsaPleBlocks


@register("mlx")
class MLXBackend(KernelBlocks, _DD.MlxMlp, _HD.MlxLoopGates, MlxDraftHooks, MlxMhcFused, MlxHcStreams, MlxHcMoeOps, MlxAttnMlaDsa,
                 HyperConnBlocks, SparseMlaBlocks, NgramEngramBlocks, GqaGdnBlocks, MlxEngramQk, MlxKdaBlocks, HcQsaPleBlocks, BiasSinkBlock, TokenIndexerBatch, SharedBlocks,
                 Backend):
    name = "mlx"
    WEIGHT_BINDING = ("kyojin_core.backends.mlx_weights", "MlxWeightBinding")
    OPS = get_ops("mlx")
    STREAM_FLAG = ("mlx_stream", "KYOJIN_MLX_STREAM")
    KV_KINDS = {**KernelBlocks.KV_KINDS, "slot": ("ink2_kv", "SlotKV")}            # ring or global slot store
    km = staticmethod(_km)                                   # kernel loader the MLX compositions reach kernels through

    def index_keys(self, x, state): return _TOKEN_KEYS

    def shape_refusals(self, node) -> list:
        """fused Metal recurrence and DSA indexer shape limits reported by graph/path_report"""
        b, p = node.block, getattr(node, "params", None) or {}
        if b in ("kda", "gdn"):
            dk, dv, ck = int(p.get("dk") or 0), int(p.get("dv") or 0), int(p.get("conv_k") or 0)
            if dk and dv and (dk != 128 or dv != 128 or ck != 4):    # size-ok: fused Metal kernel tile
                return [(f"fused {b}", f"dk={dk}, dv={dv}, conv_k={ck} (fused Metal path requires 128/128/4)")]
        elif b == "attn_mla_dsa":
            inh, ihd = int(p.get("idx_n_heads") or 0), int(p.get("idx_head_dim") or 0)
            if inh and ihd and (inh != 32 or ihd != 128):           # size-ok: fused Metal kernel tile
                return [("fused dsa indexer", f"idx_n_heads={inh}, idx_head_dim={ihd} (fused Metal path requires 32x128)")]
        return []

    def blocks(self):
        return dict(_BLOCKS)

    @property
    def xp(self):
        """the array module the MLX compositions (mlx_*_ops.py, mlx_*_dispatch.py) compute with"""
        import mlx.core as mx
        return mx

    @property
    def nn(self):
        import mlx.nn as nn
        return nn

    def seg_compile(self, fn):
        from kyojin_core.ext.mlx.kernels import traced
        return self.xp.compile(traced(fn))

    def packed_kernels(self, x):
        from .mlx_moe_experts import MlxPacked
        return MlxPacked()

    # ---- array primitives
    def add(self, a, b, *, scale=None):
        return _DD.add_in_stream(self, a, b, scale, super().add)

    def run_after(self, ins, held):
        """graph/launch_order: the inputs of a node, the first array not ready before the arrays of `held` are computed (MLX runs independent launches side by side)"""
        mx = self.xp
        deps, ins = [a for a in (held if isinstance(held, (tuple, list)) else (held,)) if isinstance(a, mx.array)], list(ins)
        i = next((i for i, a in enumerate(ins) if isinstance(a, mx.array)), None)
        if deps and i is not None:
            ins[i] = mx.depends(ins[i], deps)
        return tuple(ins)

    def staged_rows(self, table, ids):
        """compiled step (mlx_stepper): the host-read rows of a table are a program input"""
        return (getattr(self, "_embed_rows", None) or {}).get(id(table))

    def rope(self, x, *, dims, base, offset=0, traditional=False, scale=1.0):
        return self.xp.fast.rope(x, dims, traditional=traditional, base=base, scale=scale, offset=offset)

    def attn_sdpa(self, q, k, v, *, scale, causal=True, window=0):
        import mlx.core as mx                                                       # (self is not read)
        return _DD.attn_sdpa(mx, q, k, v, scale=scale, causal=causal, window=window)

    def head_norm_clip(self, x, *, heads, dim, mode, clip, scale=None):
        return self.km("gpu_port_glue").head_norm_clip(super().head_norm_clip, x, heads=heads, dim=dim, mode=mode, clip=clip, scale=scale)

    def sigmoid_gate(self, x, g, *, round_sigmoid=False):
        from .mlx_hc_moe_ops import sigmoid_gate
        return sigmoid_gate(x, g, round_sigmoid)

    # ---- compositions bound as blocks and as the hooks of graph/KernelBlocks
    _norm_weight, _norm_rows, dense_mlp, lm_head = _DD.norm_weight, _DD.norm_rows, SharedBlocks.dense_mlp, _DD.lm_head
    rope_tables, _cast_shared, _linear_single = _DD.rope_tables, _DD.cast_shared, _DD.linear_single
    depth_mix_f32 = False
    conv_kernel, short_conv_batch, gated_conv_mix = _HD.conv_kernel, _HD.short_conv_batch, _HD.gated_conv_mix
    _plan_aux_caches, _sparse_prefill_reference = _HD.plan_aux_caches, _HD.sparse_prefill_reference
    _plan_concat, _merge_lookup = _MLM.plan_concat, _MLM.lookup
    moe_route, _moe_route, _moe_experts = _MD.route_block, _MD.route_block, _MD.experts
    bias_sink_kern = _RA.MetalBiasSink()
    _attn_mla_graph = staticmethod(mla_graph)               # catalog layout (graph executor): see mlx_mla.py


_BLOCKS = mlx_block_table.collect()
