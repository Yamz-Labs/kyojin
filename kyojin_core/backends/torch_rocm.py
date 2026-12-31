"""torch ROCm (gfx1151, Strix Halo) Backend, spec v2: the torch reference (TorchRef, every catalog block in plain torch) with the blocks that have a Strix
kernel overridden by it. Signatures = backend.py / torch_ref.py (the oracle). Kernels: backends/torch_kernels.

  attn_gqa_bias_sink  Triton flash (attn_relbias_sink_pf): rel-bias table + sink + window + far-key path, fp16 K/V in a grow-only buffer (state dict), any T >= 1
  moe_experts         HIP expert-grouped WMMA (moe_gguf_experts_pf) on the raw expert bytes (NVFP4 / Q8_0 as stored): `gate_up` / `down` are B3 `Tensor`s (fmt,
                      view()) or device uint8 [E, N, row_bytes] (with .fmt via the `Raw` wrapper); a reference stack (with .mm) falls back to TorchRef
Everything else is the reference (correct, not yet fused: conv / mix / controller / clip / norms are the next kernels)."""
from __future__ import annotations
from functools import partial

import torch

from kyojin_core.backend import Backend, register
from kyojin_core.backends.exl3_kernels import Exl3Mixin
from kyojin_core.backends.foreign_quant_kernels import ForeignQuantMixin
from kyojin_core.backends.torch_device import DeviceBackend, OpStack
from kyojin_core.backends.torch_kernels import ROCM as K
from kyojin_core.backends.torch_ref import TorchRef
from kyojin_core.backends.torch_tables import ROCM
from kyojin_core.graph import device_dense as DD
from kyojin_core.graph.device_blocks import BiasSinkAttn
from kyojin_core.graph import device_policy as DP
from kyojin_core.graph.moe_block import experts_entry
from kyojin_core.graph.weight_cache import Raw  # noqa: F401


class _RocmStack(OpStack, ForeignQuantMixin, Exl3Mixin, TorchRef, Backend):
    """the op mixins over the reference: what a block of TorchRocmBackend hands over to outside its own kernels' contract"""


@register("rocm")
class TorchRocmBackend(DP.DeviceBlocks, DeviceBackend, BiasSinkAttn, _RocmStack):
    K = K
    DEVICE = ROCM
    PLAN = DP.ROCM_PLAN
    moe_experts = experts_entry(DP.ROCM_EXPERTS)
    node_aware = True                                                                                                                      # plan_graph() returns True: expose self._cur in Executor and fused spans (read by attn_kernels._hm_node)
    name = "rocm"
    device_kind = "rocm"
    decode_rows_fast = 0                     # set to 8 once the ink2 decode experts kernel (T <= 8) serves a step: SessionPool then runs more plain decode
                                             # rows as groups of <= 8 (graph/sessions._row_groups); the EXL3 MoE decode kernels take 16 rows: no split
    stored_dtype_block_roles = {"hc_gated_mix": ("down", "up", "inject")}   # the fused T=1 HIP hc kernel reads the bf16 weights in place (an fp16 copy sent every hc layer to the two-kernel Triton fallback)
    stored_dtype_roles = ("router", "ckv", "cgate")   # stored bf16 whatever KYOJIN_SERVE_DTYPE: the MoE router (decode GEMV, prefill wdtype_mm.hip_mm) and the
                                                      # attn_swa_pool compressor (wdtype_mm.mm_f32 -> hip_mm), read in place
    fp8_native_blocks = ("group_linear",)    # block-128 fp8 weights read in place (fp8 bytes + .fp8_scale), as the old ERNIE K1 loader kept o_group

    _hc_mix = staticmethod(partial(DD.hc_mix_rows, torch, fallback=TorchRef._hc_mix))

    def __init__(self, device=None, so=None):
        super().__init__(device or ("cuda" if torch.cuda.is_available() else "cpu"))
        self.so, self._raw, self._lin, self._ctl = so, {}, {}, {}
        self._graph_ok = False
        self._weights_graph_ok = True

    def _ref_call(self, name, *a, **k):
        return getattr(super(_RocmStack, self), name)(*a, **k)
