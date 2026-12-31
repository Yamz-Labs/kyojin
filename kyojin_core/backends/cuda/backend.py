"""CUDA (torch) Backend, spec v2 signatures (B1 Executor convention). Registered as "cuda": the shared device blocks (graph/device_policy) over the
CUDA DeviceTable. A call outside a kernel's contract (rows, shapes, weight holder) runs the reference on the same device."""
from __future__ import annotations
import importlib

import torch

from kyojin_core.backend import Backend, register
from kyojin_core.backends import dense_rows
from kyojin_core.backends.exl3_kernels import Exl3Mixin
from kyojin_core.backends.torch_device import DeviceBackend, OpStack, shares_run_context
from kyojin_core.backends.torch_kernels import CUDA as KERNELS
from kyojin_core.backends.torch_hc_moe_ops import TorchHcMoeOps
from kyojin_core.backends.torch_fastops import TorchFastOps
from kyojin_core.backends.torch_graph_decode_ops import MEMO_HOLDERS
from kyojin_core.backends.torch_ref import _delta_kernels, TorchEmbed, TorchRef, near16
from kyojin_core.backends.torch_tables import CUDA
from kyojin_core.graph.device_blocks import BiasSinkAttn
from kyojin_core.graph import device_policy as DP
from kyojin_core.graph.moe_block import experts_entry


@shares_run_context
class _FastRef(OpStack, TorchRef):
    """TorchRef + the op mixins (the stack the ROCm backend inherits). A separate object: the products inside a block it serves keep the reference sum
    order (the few-row GEMVs of the backend's own `linear` differ from it by an ulp), except a packed weight (EXL3, NVFP4 ...), which runs on the owner's kernels,
    and decode rows on dense 16-bit weights (backends/dense_rows: the same roundings, casts inside)."""
    owner: object = None

    def linear(self, x, *, weight, bias=None):
        from kyojin_core.backends import exl3_kernels as EK
        if self.owner is not None and EK._is_exl3(weight):
            return Exl3Mixin.linear(self.owner, x, weight=weight, bias=bias)
        if self.owner is not None and not torch.is_tensor(weight):
            return self.owner.linear(x, weight=weight, bias=bias)
        y = dense_rows.linear(x, near16(x, weight), x.dtype) if bias is None else None
        return super().linear(x, weight=weight, bias=bias) if y is None else y

    def linear_multi(self, x, weights):
        """[linear(x, w) for w in weights] in one launch: decode rows on dense weights of one 16-bit type, else None"""
        if x.dim() != 2 or not all(torch.is_tensor(w) for w in weights):
            return None
        return dense_rows.rows_products(x, [near16(x, w) for w in weights], [x.dtype] * len(weights))


@register("cuda")
class CudaBackend(TorchEmbed, DP.DeviceBlocks, DeviceBackend, BiasSinkAttn, Backend):
    K = KERNELS
    DEVICE = CUDA
    PLAN = DP.CUDA_PLAN
    name = "cuda"
    device_kind = "cuda"
    WEIGHT_BINDING = ("kyojin_core.backends.torch_weights", "TorchWeightBinding")
    kv_formats = ("fp16", "bf16")
    # blocks served whole by the op stack; the others outside a kernel's contract go to the plain reference
    gdn_inplace = False                                  # True (a family backend): the layers of graph/gdn_serve, kernel states written in place
    delta_kernels = staticmethod(_delta_kernels)         # asked here (slot arena); the blocks themselves run on self.fast, with the same function
    gdp_kernels = TorchFastOps.gdp_kernels               # the same for gated gdn (it reads no state of its object)
    STACKED = ("stream_read", "stream_write", "stream_write_read", "token_indexer", "gdn", "gdn_batch", "hc_residual", "hc_gates", "hc_pre_norm", "hc_residual_pre_norm",
               "hc_pre_norm_ext", "hc_residual_pre_norm_ext", "hyper_connection", "hyper_head", "hc_collapse", "expand_streams", "split_gate", "rope_heads",
               "rope_head_norm", "attn_gqa", "static_kv_ok", "qsa_indexer", "qsa_indexer_batch", "ple_ngram", "attn_mla", "attn_mla_dsa", "attn_swa_pool", "swa_kv_append", "kpool_indexer",
               "kda", "engram", "mean_streams", "group_linear", "vha_postmix", "logit_multimax",
               # N sessions in one call (graph/batch.run_batch): every hook of the stack, or the walker silently loops over the sessions
               "token_indexer_batch", "attn_gqa_batch", "attn_mla_batch", "attn_mla_dsa_batch", "attn_swa_pool_batch", "kpool_indexer_batch", "kda_batch", "engram_batch", "ple_ngram_batch")

    def __init__(self, device="cuda"):
        self.ref = TorchRef(device)
        self.fast = _FastRef(device)
        self.fast.owner = self
        MEMO_HOLDERS.add(self.fast)
        self.dev = torch.device(device)
        self._ctl, self._raw, self._lin = {}, {}, {}
        self._graph_ok = False
        self._weights_graph_ok = True

    def kern(self, name):
        return importlib.import_module("kyojin_core.backends.cuda." + name)

    def _ref_call(self, name, *a, **k):
        return getattr(self.fast if name in STACK_CALLS else self.ref, name)(*a, **k)

    moe_experts = experts_entry(DP.CUDA_EXPERTS)
    _slot_norm = TorchHcMoeOps._slot_norm
    moe_latent = TorchHcMoeOps.moe_latent                    # the one torch latent-MoE binding, over this backend's moe_experts
    _latent_ops = TorchHcMoeOps._latent_ops

    def _latent_linear(self, a, m):                          # stored-format latent projections
        return self.fast.linear(a, weight=m)

    def loop_extrapolate(self, h, h1, *, omega):
        return self.ref.loop_extrapolate(h, h1, omega=omega)

    def row_select(self, x, rows):
        return x[-1:] if (isinstance(rows, str) and rows == "last") else x


def _stacked(name):
    def block(self, *a, **k):
        return self._ref_call(name, *a, **k)
    block.__name__ = name
    f = getattr(_FastRef, name, None)
    block.arena, block.ragged = False, getattr(f, "ragged", False)
    block.__dict__.update({k: v for k, v in getattr(f, "__dict__", {}).items() if k.startswith("arena")})     # arena, arena_max_pos, ...
    if (packs := getattr(f, "packs", None)) is not None:
        block.packs = lambda be: packs(be.fast)
    return block


STACK_CALLS = frozenset(CudaBackend.STACKED) | {"rmsnorm", "sigmoid_gate"}
for _n in CudaBackend.STACKED:
    setattr(CudaBackend, _n, _stacked(_n))
