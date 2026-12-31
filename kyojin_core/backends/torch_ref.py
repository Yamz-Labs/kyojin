"""Torch REFERENCE backend: the torch op table and hooks behind the neutral graph/ bodies (any device). It is the ORACLE the kernel
backends (CUDA, ROCm, MLX) are checked against, block by block and end to end through graph.Executor. Layer bodies live in graph/;
this file keeps weight / dtype handling, kernel dispatch and host-side row fetches.

Conventions (same as the served Inkling forward, so the oracle is checked against it in tools/parity_inkling.py):
  * weights arrive from the weights callable already dequantised to fp32 tensors, EXCEPT
      - a table with `.rows(ids)`      (embedding tables: only the requested rows are read)
      - an expert stack with `.mm(e, x)` / `.n_in` (routed experts stay packed: one expert is dequantised per call)
  * state objects come from `new_state(slot, spec)` below: a plain dict, filled lazily.
Blocks the reference does not implement raise BlockUnsupported.
"""
from __future__ import annotations
from kyojin_core.graph.ops import get_ops
from kyojin_core.graph import swa_block as SB
from kyojin_core.graph.engram_block import NgramEngramBlocks
from kyojin_core.graph.stream_block import StreamLinearBlocks, WideStreamBlocks


import torch
from kyojin_core.engine.graph_decode_inputs import staged_embed_rows
from kyojin_core.ext.mlx import flags as _flags

from ..graph.exec import BlockUnsupported
from ..graph import block_math as _BM
from ..graph import rec_rows as _RR
from . import torch_tokidx as _TKS
from ..graph import gqa_block as _GQ
from ..graph.bias_sink import BiasSinkBlock
from .torch_gdn_chunk import chunk_marks as _chunk_marks, chunk_rows as _chunk_rows, chunk_sessions as _chunk_sessions
from .torch_block_ops import TorchBlockOps
from ..backend import WeightBound
from ..graph.shared_blocks import EmbedBlocks, SharedBlocks
from ..graph.hc_block import HyperStreamBlocks
from ..backend import BackendHooks
from ..graph.weight_cache import w16_exact
from ..graph.conv_ring import conv_taps  # noqa: F401  (re-export: patterns and tests)
from ..graph.moe_block import experts_entry, stack_loop, fused_experts, indexed_experts
from ..graph.logits_op import HeadOp, RouteOp, head_entry, route_entry
from ..graph.latent_mixer import LatentMixerBlocks
from ..graph.mla_state import CatKV as _CatKV
from .torch_mla_dsa import MlaDsaState as _MlaDsaState, TorchMlaDsa

_O = get_ops("torch")


class TorchRouter(RouteOp):
    OPS = "torch"

    def logits(self, c):
        """fp32 logits of any router; a stored bf16 router is read in place (the fp32 SGEMM of its widened copy took 0.7-1.3 ms per layer and prompt chunk)"""
        x, router = c.x.float() if c.x.dtype == torch.float16 else c.x, c.router          # 16-bit residual stream: routers read an fp32 copy
        if not torch.is_tensor(router):
            return self.be.linear(x, weight=router).float()
        if router.dtype == torch.bfloat16 and (x.is_cuda or c.multi):
            from .wdtype_mm import mm_wdtype
            if (y := mm_wdtype(x, router)) is not None:
                return y
        return x.float() @ router.float().T


class TorchHead(HeadOp):
    OPS = "torch"

    def dense(self, c):
        return c.x @ c.weight[:c.vocab].to(c.x.dtype).T


try:
    from . import glue_triton as _glue
except Exception:                                   # no triton (Mac, CPU box): the loop below is the only path
    _glue = None

from .common import make_state_factory as _make_state_factory, make_stream_dtype as _make_stream_dtype

new_state = _make_state_factory(lambda slot, spec: _MlaDsaState(spec) if "mla_dsa" in spec else {"spec": spec})

stream_dtype = _make_stream_dtype(
    read_flag=lambda: _flags.value("torch_stream"),
    resolve_attr=lambda name: getattr(torch, name),
    mapping={"fp16": "float16", "1": "float16", "half": "float16", "bf16": "bfloat16"},
    default="float32",
    auto_fn=lambda dev: "fp16" if getattr(dev, "type", str(dev)) == "cuda" else "fp32",
    strict=False,
    doc="""KYOJIN_TORCH_STREAM: dtype of the residual stream the embedding emits (fp32 = V2 reference; fp16 / 1 = V1-style 16-bit stream, norms still accumulate in fp32 and
    MoE routers read an fp32 copy). Read per call so an A/B can flip it live.""",
)


from .torch_hc_moe_ops import TorchHcMoeOps  # noqa: E402
from .torch_ref_ple import TorchPleNgram  # noqa: E402
from . import kpool_pf as _kp  # noqa: E402
from .wdtype_mm import same_rows, scaled_mm  # noqa: E402
from ..graph.kpool_block import KpoolIndexerBlocks  # noqa: E402
from kyojin_core.graph.qsa_block import QsaBlocks  # noqa: E402


def _dense3(st):
    """(t [E, N, K], scale [E, N] | None) of a dense device expert stack (_DenseStack, or an int8 Q8DenseStack), else None"""
    if isinstance(st, _DenseStack):
        return st.t, None
    t, s_ = getattr(st, "t", None), getattr(st, "s", None)
    if torch.is_tensor(t) and t.dim() == 3 and t.dtype == torch.int8 and torch.is_tensor(s_):
        return t, s_
    return None


def _delta_kernels(S, dk: int, dv: int):
    """the Triton delta-rule kernel module when the state's device and head shape take it, else None"""
    if not (S.is_cuda and dk > 0 and (dk & (dk - 1)) == 0 and dk <= 256 and dv <= 256):
        return None
    try:
        from kyojin_core.backends import kda_triton
    except ImportError:
        return None
    return kda_triton


class _DenseStack:
    """a dense [E, N, K] torch expert stack (an unquantised expert layer already on the device) with the LazyStack protocol: n_in, [e], mm(e, x)"""
    __slots__ = ("t", "n_experts", "n_out", "n_in")

    def __init__(self, t):
        self.t = t
        self.n_experts, self.n_out, self.n_in = int(t.shape[0]), int(t.shape[1]), int(t.shape[2])

    @staticmethod
    def wrap(t):
        return _DenseStack(t) if (torch.is_tensor(t) and t.dim() == 3) else t

    def __getitem__(self, e):
        return self.t[int(e)]

    def mm(self, e, x):
        w = self.t[int(e)]
        if w.dtype in (torch.bfloat16, torch.float16) and x.dtype == torch.float32:
            return (x.to(w.dtype) @ w.T).float()                    # half GEMM (fp32 accumulate): no per-call fp32 copy of the expert, half the bytes
        return x @ w.to(x.dtype).T

_W16 = {}     # id(small bf16 / fp32 weight) -> (weight, fp16 copy or None when not exact)


class TorchSwaPoolAttn(SB.SwaBlocks, StreamLinearBlocks):
    """the SWA blocks (graph/swa_block over the torch OpTable, no kernel) + the grouped linear / stream collapse beside them"""
    swa_ops, swa_kit, stream_ops = "torch", SB.OpKit("torch"), get_ops("torch")


def _stack_protocol(c):
    """dense [E, N, K] torch stacks (a bf16 expert layer) -> the stack protocol"""
    c.down, c.gate_up, c.gate, c.up = (_DenseStack.wrap(t) for t in (c.down, c.gate_up, c.gate, c.up))
    return c


def _ref_fused(c):
    x, sel, w = c.x, c.sel, c.w
    if not (_glue is not None and c.act == "situ" and c.beta and x.dim() == 2 and sel.dim() == 2 and x.shape[0] <= _glue.MAX_FUSED_ROWS and _glue.on("MOE_EXP", x, sel, w)
            and w.shape == sel.shape and (c.gate_up is not None or (c.gate is not None and c.up is not None))):
        return None
    return fused_experts(_O, c, _glue.situ, _glue.moe_combine)


def _ref_dense_idx(c):
    x, sel = c.x, c.sel
    dn3 = _dense3(c.down) if (x.is_cuda and x.dim() == 2 and sel.dim() == 2 and 0 < x.shape[0] <= 8) else None
    if not (dn3 is not None and dn3[0].is_cuda and (_dense3(c.gate_up) is not None or (c.gate_up is None and (_dense3(c.gate) is not None or (
            c.gate is None and c.act.startswith("relu2_clamp@"))) and _dense3(c.up) is not None))):
        return None
    from kyojin_core.backends.fastops_triton import dense_gemv_indexed
    return indexed_experts(_O, c, dense_gemv_indexed, _dense3)


def _ref_loop(c):
    return stack_loop(_O, c, torch.zeros_like(c.x), torch.unique(c.sel).tolist(), lambda e: torch.where(c.sel == e),
                      lambda out, tok, y: out.index_add_(0, tok, y.to(out.dtype)))


TORCH_EXPERTS = {"*": (("any", _ref_fused), ("any", _ref_dense_idx), ("any", _ref_loop))}


class TorchEmbed(EmbedBlocks):
    """embed over torch tables: a stored table bound once per backend, the rows graph_decode._prepare_embed staged on this backend"""
    OPS = _O

    def embed_table(self, table):
        from kyojin_core.weights.tensor import Tensor as _StoredTensor
        if not isinstance(table, _StoredTensor):
            return table
        cache = self.__dict__.setdefault("_embed_tables", {})                        # rocm / GGUF / exl3 packs: row table or dequantised once
        if id(table) not in cache:
            from kyojin_core.backends import torch_weights_backend
            cache[id(table)] = torch_weights_backend.embed_table(table, self.dev)
        return cache[id(table)]

    def staged_rows(self, table, ids):
        rows = staged_embed_rows(self, _O, table, ids)
        return None if rows is None else rows.reshape(*ids.shape, -1)

    def embed_rows(self, table, ids):
        return super().embed_rows(table, ids).to(self.dev)

    def embed_dtype(self):
        return stream_dtype(self.dev)


def near16(x, weight):
    """a small bf16 / fp32 weight (gates, routers, GDN a / b) under the fp16 stream: its resident fp16 copy when that is exact (every value round-trips, fp16
    subnormals included: the fp16 GEMM keeps them) instead of casting the [T, D] activations on every call (bf16: rounding them to 8 bits; fp32: a 2x wider
    copy); any other weight as it is"""
    if x.dtype != torch.float16 or weight.dtype not in (torch.bfloat16, torch.float32) or not x.is_cuda or weight.dim() != 2 or weight.numel() > (1 << 22):
        return weight
    w16 = w16_exact(_W16, weight, torch.float16)
    return weight if w16 is None else w16


class TorchRef(BiasSinkBlock, LatentMixerBlocks, TorchMlaDsa, WideStreamBlocks, NgramEngramBlocks, KpoolIndexerBlocks, QsaBlocks, TorchSwaPoolAttn, TorchHcMoeOps, TorchPleNgram, HyperStreamBlocks, TorchEmbed, SharedBlocks, WeightBound, BackendHooks):
    name = "torch_ref"
    WEIGHT_BINDING = ("kyojin_core.backends.torch_weights", "TorchWeightBinding")
    OPS = _O

    stream_ops = _O
    def __init__(self, device="cpu"):
        self.dev = torch.device(device)
        if self.dev.type != "cuda":
            self.chunk_sessions = None                  # its kernels run on the card alone
        from kyojin_core import determinism
        if determinism.enabled():                    # KYOJIN_DETERMINISTIC=1: torch deterministic algorithms (rocBLAS / cuBLAS without atomics, det. scatters), every torch backend
            determinism.apply_torch(True)

    # ---- helpers
    def _t(self, w):
        return w.to(self.dev) if hasattr(w, "to") else w

    # ---- k-pool indexer hooks (graph/kpool_block)
    top_blocks3 = staticmethod(_kp.topn)
    prompt_scores = staticmethod(_kp.scores_f32)
    top_set = staticmethod(_kp.top_set)
    stream_set = staticmethod(_kp.stream_set)
    keeps_blocks = staticmethod(_kp.keeps_blocks)
    fused_kernels = staticmethod(_kp.fused_kernels)
    capturing = staticmethod(_kp.capturing)
    has_positions = staticmethod(_kp.has_positions)

    # ---- catalog blocks
    def _norm_rows(self, x, weight, eps, scale):
        y = None
        if x.is_cuda:
            from kyojin_core.ext.portable_glue import try_portable_rmsnorm
            y = try_portable_rmsnorm(x, weight, eps, scale=scale)
        return super()._norm_rows(x, weight, eps, scale) if y is None else y

    def linear_cast(self, x, *, weight, xround=None, out_dtype=None):
        """linear() with x rounded to xround first and the result to out_dtype: the two explicit casts (the spec default; rocm folds them into its kernels)"""
        if xround is not None and x.dtype != xround:
            x = x.to(xround)
        y = self.linear(x, weight=weight)
        return y.to(out_dtype) if (out_dtype is not None and y.dtype != out_dtype) else y

    same_rows = staticmethod(same_rows)

    def linear(self, x, *, weight, bias=None):
        weight = near16(x, weight)
        if x.is_cuda and x.dtype == torch.float16 and weight.dtype == torch.bfloat16:
            y = scaled_mm(x, weight)
            if y is not None:
                return y if bias is None else y + bias
        if weight.dtype != x.dtype and weight.dtype.is_floating_point and x.dtype.is_floating_point:        # a bf16 weight (GGUF / packed dequant) under fp32 activations: matmul in the weight dtype (fp32 accumulate), back to x's
            y = (x.to(weight.dtype) @ weight.T).to(x.dtype)
        else:
            y = x @ weight.T
        return y if bias is None else y + bias

    conv_hist_dtype = "float32"

    def rel_bias_table(self, R, *, extent, table):
        tw = table.to(R.dtype) if table.dtype != R.dtype else table
        return _BM.rel_bias_table(R, extent, tw)                                       # [T, heads, extent]

    def _bias_sink_out(self, y, q): return y.to(q.dtype)

    engram_ops = _O

    def _engram_capturing(self):
        return torch.cuda.is_available() and torch.cuda.is_current_stream_capturing()

    def _engram_weights(self, state, x, weights):
        wc = state.get("_dev_w")
        if wc is None or wc[0].device != x.device:
            wc = state["_dev_w"] = tuple(a.to(x.device) if hasattr(a, "to") else a for a in weights)
        return wc

    def _glue(self):
        from kyojin_core.ext.portable_glue import LAUNCH
        return LAUNCH

    moe_route, lm_head = route_entry(TorchRouter), head_entry(TorchHead)
    moe_experts = experts_entry(TORCH_EXPERTS, _stack_protocol)

    # ---- recurrent mixers (graph/rec_rows): the layer is shared, kernels come through these hooks
    delta_kernels, rec = staticmethod(_delta_kernels), _RR.InPlaceRec
    is_array = staticmethod(torch.is_tensor)
    chunk_rows, chunk_marks = staticmethod(_chunk_rows), staticmethod(_chunk_marks)
    chunk_sessions = staticmethod(_chunk_sessions) if torch.version.cuda else None      # prompt slices of several sessions in one chain

    @staticmethod
    def gdp_kernels(x, norm, *, dk, dv, conv_k, n_hh):
        return None                                     # reference rows; the fast ops bring the Triton kernels

    @staticmethod
    def gate_kernels(x):
        if not x.is_cuda:
            return None
        from kyojin_core.backends import kda_triton
        return kda_triton

    gdn, gdn_batch, kda, kda_batch = _RR.gdn, _RR.gdn_batch, _RR.kda, _RR.kda_batch
    gdn_inplace = False                                 # True: the layers of graph/gdn_serve (kernel states written in place)

    @staticmethod
    def _hc_mix(xr, fn):
        """mHC gate mix [T, n_gates] = xr [T, hc * D] @ fn [n_gates, hc * D]^T (backends may route the few-row case to a GEMV)"""
        return (xr.to(fn.dtype) @ fn.T).float() if xr.dtype != fn.dtype else (xr @ fn.T)

    # ---- rotary, latent attention, token indexer (graph/latent_mixer)
    MLA_OPS, mla_masked = _O, True

    def rope_launch(self, x, pos, *, dims, base, mode, head_major=False):
        """the one rope source of cuda / hip / Metal (portable_rope_heads_core). head_major: the launch writes an [H, T, hd] buffer, returned as a [T, H, hd] view"""
        T, H, hd = x.shape
        if not (x.is_cuda and pos.is_cuda and pos.numel() == T and x.dtype != torch.float64 and dims > 0 and dims % 2 == 0 and hd <= 512
                and mode in ("norm", "neox", "proportional") and (mode != "proportional" or hd % 2 == 0)):
            return None
        from kyojin_core.ext.portable_glue import try_portable_rope_heads
        out = torch.empty(H, T, hd, dtype=x.dtype, device=x.device).transpose(0, 1) if head_major else None
        return try_portable_rope_heads(x.contiguous(), pos.reshape(-1), dims=dims, base=base, mode=mode, rot_first=mode == "neox" and dims < hd, out=out)

    def mla_weights(self, q, H, R, nope, k_b, v_b, kv_b):
        """ONE entry per layer, shared with AttnKernels (backends/mla_absorb.py)"""
        from .mla_absorb import absorb_weights
        return absorb_weights(self.__dict__.setdefault("_kvb_cache", {}), q, H, R, nope, k_b, v_b, kv_b, f16=getattr(self, "_mla_absorb_f16", False))[:2]

    def mla_store(self, state, pos, R):
        return _CatKV(_O, state, pos, R)

    def index_keys(self, x, state):
        from kyojin_core.backends import tokidx_static as _ts
        return _ts.KEYS if x.is_cuda and (_ts.is_static(state) or (_ts.enabled() and "ik" not in state)) else _TKS.KEYS      # KYOJIN_HIP_GRAPH_IDX=1: static keys

    def qsa_ops(self, x): return TorchBlockOps(x.device, self)

    def attn_gqa(self, q, k_new, v_new, pos, allow=None, *, n_head, n_kv, head_dim, window, sinks=None, state):
        """plain causal GQA over a growing cache (graph/gqa_block.cached_store); q [T, H*hd] k, v [T, n_kv*hd], rope already applied"""
        return _GQ.cached_store(_O, q, k_new, v_new, pos, allow, n_head=n_head, n_kv=n_kv, head_dim=head_dim, window=window, sinks=sinks, state=state)

    def kv_tq_write(self, *a, **k): raise BlockUnsupported("kv_tq_write")
    def kv_tq_read(self, *a, **k): raise BlockUnsupported("kv_tq_read")



