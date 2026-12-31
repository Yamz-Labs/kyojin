# SPDX-License-Identifier: MIT
"""What differs between CUDA and ROCm, as data: the DeviceTable the one device backend class (backends/torch_device) reads."""
from __future__ import annotations

from dataclasses import dataclass
from typing import Callable

from kyojin_core import settings
from kyojin_core.attn_dispatch import forced_impl


def pf_tile(T: int, window: int = 0, keys: int = 0) -> dict:
    """relbias flash prefill tile for T query rows: 128 x 32 from 2048 rows (sm_86 8K chunk: SWA 3.07 -> 2.54 ms, global 10.5 -> 6.0 ms) and from 256 rows
    of a global layer over 2048 keys or more (512 rows at 32K 4.97 -> 3.20 ms, 256 rows at 8K 0.78 -> 0.46), else 32 x 32"""
    return {"bq": 128 if T >= 2048 or T >= 256 and keys >= 2048 and not window else 32, "bn": 32, "num_warps": 4}


def pf_tile_rocm(T: int, window: int = 0, keys: int = 0) -> dict:
    """64 x 32 from 256 rows of a global layer (gfx1151, 24 x 8 x 128: 512 rows at 8K 4.27 -> 2.99 ms, an 8K chunk 36.0 -> 25.2 ms), else 32 x 32
    (a window of 1024: 64 rows per tile lose 11 to 30 %)"""
    return {"bq": 64 if T >= 256 and not window else 32, "bn": 32, "num_warps": 4}


def tq_off() -> bool:
    """no TQ store, or TQ on its device-length (capturable) decode path"""
    from kyojin_core.kv import tq_static as TQ
    return TQ.config() is None or TQ.dev_enabled()


@dataclass(frozen=True)
class DeviceTable:
    blocks: dict                                        # block -> the kernel(s) serving it (Backend.blocks)
    capture_env: Callable                               # (be) -> the environment allows a whole-step capture, beyond "the device is an accelerator"
    prefill_tile: Callable = lambda T, window=0, keys=0: None   # T query rows, window (0 = global), keys read -> flash tile kwargs; None = the kernel's own defaults
    prefill_fp16: bool = False                          # q and the rel-bias table go to the flash kernel in 16 bits
    # dense ops (graph/device_dense, graph/device_policy)
    block_exp: tuple = (0, 0)                           # graph/block_exp.takes: most rows, least bytes of a matrix read in fewer bits (CUDA, 8.25 bits: 1 and 2 rows win alone, 143 -> 75 and 139 -> 88 us, 4 rows tie; no served pack has the operation there: off)
    block_exp_opt: tuple = (0, 0)                       # ... the limits KYOJIN_DENSE_BITS=8 / 12 turns on where `block_exp` is off (unset: nothing changes)
    block_exp_wide: tuple = (0, 0)                      # (fewest, most) rows of a batched step on the 8.25-bit planes in one launch (wdtype_mm.b8_rows); (0, 0): off
    linear_steps: tuple = ()                            # launches of a dense weight, in order (device_dense.LINEAR_STEPS)
    head_steps: tuple = ()                              # output head: decode (the head kernel) | gemv | wide (bf16 weight read in place, fp32 logits)
    route_launch: str = "route_topk"                    # the one-launch scoring of router logits: route_topk | route_triton
    row_ops: frozenset = frozenset()                    # ops with their own one-launch kernel: rmsnorm, sigmoid_gate, pos_scale, pos_tau, rel_table, mlp
    promote_add: bool = False                           # mixed-dtype adds are promoted before the launch
    sliced_merge: bool = False                          # sibling EXL3 linears share one sliced GEMM instead of a concatenated weight
    # attn_gqa_bias_sink (graph/device_blocks.BiasSinkAttn)
    bias_head_dims: tuple = (64, 128)                   # head widths served by the attention kernels
    packed_gate_rows: int | None = None                 # rows whose output gate the packed-KV op applies itself; None = any
    # fused spans (backends/torch_patterns)
    ctrl_dtype: str | None = None                       # the loop-controller weights are read in this dtype; None = as stored
    segmented_proj: bool = False                        # attention input projections: one segmented launch over the stored bytes, else one joined matmul
    moe_shared: tuple = ()                              # routes of the routed + shared expert span, in order (graph/moe_shared.ROUTES)
    side_queue: bool = False                            # a captured step runs its routed experts on a second queue, beside the mixer and the shared expert (graph/side_queue)


def _cuda_capture(be) -> bool:
    return bool(be.K.available() and be._graph_ok)


def _rocm_capture(be) -> bool:
    return bool(settings.get("KYOJIN_HIP_GRAPH")            # A/B kill switch: 0 = eager launches (measures the hipGraph gain)
                and be._graph_ok
                and tq_off()                                # KYOJIN_TQ: capturable on the device-length path only
                and forced_impl() != "torch")


CUDA = DeviceTable(
    blocks={
        "rmsnorm": "ext.portable_rmsnorm (T <= 8 rows, and prefill rows incl. per-head norms) | torch",
        "attn_gqa_bias_sink": "attn_relbias_sink_pf.attn_prefill (Triton flash: rel-bias table, sink, window, global) over the slot's K/V state",
        "rel_bias_table": "glue_loop_misc.bias_table16 (Triton: fp16 table written once, prefill rows > 8) | torch einsum",
        "moe_route": "librouter_topk_cuda (score + top-k + renorm, one launch, T <= 8) | GEMV + route_triton",
        "moe_experts": "libmoe_gguf_experts_cuda (NVFP4 / Q8_0 raw expert bytes, situ, grouped by expert, T <= 8) | reference per-expert mm",
    },
    capture_env=_cuda_capture, prefill_tile=pf_tile, prefill_fp16=True, bias_head_dims=(128,), packed_gate_rows=8, moe_shared=("coop",),
    block_exp_opt=(2, 8 << 20), linear_steps=("block_exp", "small_gemv"), head_steps=("wide",), route_launch="route_triton", sliced_merge=True,
    row_ops=frozenset({"rmsnorm", "sigmoid_gate", "pos_scale", "pos_tau", "rel_table", "mlp"}))

ROCM = DeviceTable(
    blocks={
        "attn_gqa_bias_sink": "attn_relbias_sink_pf.attn_prefill (Triton flash, rel bias + sink + window), fp16 KV, T >= 1",
        "moe_route": "librouter_topk (score + top-k + renorm + expert plan, one launch, T <= 8) | GEMV + route_topk",
        "moe_experts": "libmoe_gguf_experts decode kernel (T <= 8) | moe_gguf_experts_pf (HIP WMMA, raw NVFP4 / Q8_0 expert bytes, situ), T >= 1; "
                       "Loom hsaco = alternative entry (todo)",
    },
    capture_env=_rocm_capture, prefill_tile=pf_tile_rocm, ctrl_dtype="bfloat16", segmented_proj=True, moe_shared=("fold", "epilogue"), side_queue=True,
    block_exp=(8, 8 << 20), block_exp_wide=(9, 64), linear_steps=("block_exp", "fused_proj", "dense_gemv", "wide_mm"), head_steps=("decode", "gemv", "wide"), promote_add=True, row_ops=frozenset({"pos_tau"}))
