"""CUDA / ROCm kernel bindings for the hybrid (EXL3 + GDN / KDA) blocks: served-kernel loading, EXL3 linear, weight cache and the capability
predicates. The gdn / kda layers are composed in `kyojin_core.graph.gdn_serve`; the MLP / attention mixers, the static KV and the fused row ops in
`kyojin_core.backends.torch_*` (mixers, static_store, fused_rows), on top of these.

Served tree: `KYOJIN_SERVED_TREE` (an external exllamav3 tree with its built `exllamav3_ext`; only read when the native `kyojin_core.ext` is not built).
"""
from __future__ import annotations

from collections import defaultdict
from dataclasses import replace
from types import SimpleNamespace

from kyojin_core.graph.logits_op import head_entry, route_entry
from kyojin_core.graph.exl3_block import to_torch
from kyojin_core.ext import load_served
from kyojin_core.backends.fmt_kind import is_exl3
from kyojin_core.graph import capture_plan as _CP
from kyojin_core.graph import device_dense as _DD
from kyojin_core.graph import gdn_layer as _GL
from kyojin_core.graph import gdn_serve as _GS
from kyojin_core.graph import gqa_block as _QB
import torch
from kyojin_core.backends import caps as _caps, plan_verdict
from kyojin_core.backends import dense_rows as _DR
from kyojin_core.backends import torch_fused_rows as _FR
from kyojin_core.backends import torch_static_store as _SS
from kyojin_core.graph import gqa_block as _GB
from kyojin_core.backends import torch_mixers as _MC
from kyojin_core.backends.torch_kernels import DeviceKernels
from kyojin_core.graph.ops import get_ops
from kyojin_core.spec.state_iface import tap_device

_SERVED: dict = {}


def gdn_state_dtype(dk, dv):
    """dtype of the GDN recurrent state S (V1 EXL3_GDN_STATE_BF16): bf16 storage on CUDA for 128 x 128 heads, fp32 elsewhere (ROCm, other head
    dims). The served kernels load it to fp32, update in fp32 and store round-to-nearest bf16 (the chunk prefill runs on an fp32 copy), halving
    the state traffic of every decode / verify step and of each rewind copy. Measured on CUDA vs fp32:
    8 x 16K decode +7.7 %, natural-text PPL -0.21 %, KL 4e-4)."""
    on = bool(torch.version.cuda and not getattr(torch.version, "hip", None))
    return torch.bfloat16 if on and int(dk) == 128 and int(dv) == 128 else torch.float32


def served():
    """Return kernel namespace: native in-tree `kyojin_core.ext` first (`native=true`), else legacy `KYOJIN_SERVED_TREE`."""
    def native():
        from kyojin_core.ext import load_ext
        from kyojin_core.ext.exl3_linear import LinearEXL3
        from kyojin_core.ext.gdn_fn import GatedRMSNorm, causal_conv1d_update, delta_rule_sessions, gated_delta_rule_fn
        # the chunk chain takes several sequences; where one launch does the rule of a sequence (ROCm, linattn_delta) it takes one
        return SimpleNamespace(ext=load_ext(), conv=causal_conv1d_update, rule=gated_delta_rule_fn, rule_sessions=None if torch.version.hip else delta_rule_sessions, GatedRMSNorm=GatedRMSNorm, LinearEXL3=LinearEXL3)

    def external():
        from exllamav3.ext import exllamav3_ext as ext
        from exllamav3.modules.gated_delta_net_fn import causal_conv1d_update, gated_delta_rule_fn
        from exllamav3.modules.gated_rmsnorm import GatedRMSNorm
        from exllamav3.modules.quant.exl3 import LinearEXL3
        return SimpleNamespace(ext=ext, conv=causal_conv1d_update, rule=gated_delta_rule_fn, GatedRMSNorm=GatedRMSNorm, LinearEXL3=LinearEXL3)
    return load_served(_SERVED, "cuda-glm-qwen/exllamav3", native, external)


_MERGE_ST = defaultdict(int)                  # the group hand-off counts its launches here (linear_merge.Group.take(st))


class Exl3Linear:
    """one EXL3 linear on the served kernels, built from a core Tensor (fmt exl3: parts trellis / suh / svh / mcg / mul1 / bias)"""

    def __init__(self, w, dev="cuda", key=None):
        S = served()
        p = {k: to_torch(v, dev) for k, v in w.parts.items()}
        nout, kin = w.shape
        self.in_features, self.out_features = kin, nout
        self.meta = w.meta
        self.inner = S.LinearEXL3(None, kin, nout, suh=p.get("suh"), svh=p.get("svh"), trellis=p["trellis"], mcg=p.get("mcg"), mul1=p.get("mul1"),
                                  bias=p.get("bias"), key=key or w.name)

    def __call__(self, x, out_dtype=None, params=None):
        return self.inner.forward(x.contiguous(), params if params is not None else {}, out_dtype)


class StoredRouter(_DD.DeviceRouter):
    """a router in any stored format: a dense one on the fused decode launch of every router (1..8 rows; the vendor's product of so small a matrix takes
    70 us on gfx11 at any row count, the launch 13), else the backend's own linear, decode rows on the one-launch softmax route kernel"""
    kernels = DeviceKernels("rocm" if torch.version.hip else "cuda", hip=bool(torch.version.hip))      # of the running build; no expert plan: EXL3 experts read none

    def whole(self, c):
        c.bias = None if c.bias is None else self.be.T(c.bias)
        c.scale = self.be.T(c.scale) if hasattr(c.scale, "fmt") else c.scale
        return None if is_exl3(c.router) else super().whole(replace(c, router=self.be.T(c.router)))

    def logits(self, c):
        return self.be.linear(c.x.reshape(-1, c.x.shape[-1]), weight=c.router)

    def epilogue(self, c, lg):
        return _DD.decode_softmax(c, lg)

    def shared(self, c, lg):
        return super().shared(c, lg.float())


class StoredHead(_DD.ScreenedHead):
    """an EXL3 head through the backend's own `linear`; a bf16 one as stored (widening matmul: no fp32 shadow, half the per-token read); else fp32"""

    def stored(self, c):
        return is_exl3(c.weight)

    def product(self, c):
        x = c.x
        if not x.is_cuda:
            return super().product(c)
        # fp32 out of the product at every row count: a verify pass through 16 bits has other logits than the one-row step (graph/exl3_block.lm_head)
        return self.be.L(c.weight)(x.half().reshape(-1, x.shape[-1]), torch.float32).reshape(*x.shape[:-1], -1)

    def screen_weight(self, c):
        return self.be.Wraw(c.weight) if getattr(c.weight, "fmt", None) in ("bf16", "f16") else None

    def dense(self, c):
        from kyojin_core.backends import wdtype_mm as mm
        from kyojin_core.weights.formats import BF16_FMT
        y = None
        if getattr(c.weight, "fmt", None) == BF16_FMT and mm.available(c.x.device):          # probe first: no raw copy when the fast path cannot run
            w = self.be.Wraw(c.weight)
            y = _DD.few_rows(c.x, w[:c.vocab], torch.float32)
            y = mm.mm_wdtype(c.x, w) if y is None else y
        return (c.x.float() @ self.be.W(c.weight).T if y is None else y)[..., :c.vocab]


class Backend(_MC.HalfMlp):
    """per-device block set; weights are cached by canonical name. Registered by `register()` as backend "cuda-glm-qwen"."""
    xp = torch

    def __init__(self, dev="cuda"):
        self.dev = dev
        self._lin = {}
        self._t = {}

    # ---- weights ----
    def L(self, w):
        o = self._lin.get(w.name)
        if o is None:
            from kyojin_core.backends import exl3_kernels as EK
            par = EK.draft_view_for(w, self.dev)                    # a reduced draft head: read in place from the full head's tiles (0 VRAM)
            o = self._lin[w.name] = EK.DraftViewLin(self.L(par), int(w.shape[0])) if par is not None else Exl3Linear(w, self.dev)
        return o

    def T(self, w, dtype=None):
        o = self._t.get((w.name, dtype))
        if o is None:
            o = to_torch(w, self.dev)
            o = o if dtype is None else o.to(dtype)
            self._t[(w.name, dtype)] = o
        return o

    # ---- blocks ----
    def linear(self, x, *, weight, bias=None):
        """x @ W.T. exl3 weights go through the served trellis GEMM / GEMV (codebook picked from the parts); plain tensors through torch (fp16)"""
        if is_exl3(weight):
            lin = self.L(weight)
            g = getattr(lin, "group", None)
            y = None
            rows = x.numel() // x.shape[-1] if x.numel() else 0
            if g is not None and rows >= 1 and x.is_cuda:              # 1 row (decode) / up to MAX_ROWS (verify): a sibling group (q / k / v, qkv / z ...)
                y = g.take(lin, x.reshape(rows, -1), _MERGE_ST)          # shares ONE sliced mgemm launch when the group pays at that row count, else None
                if y is not None:
                    y = y.reshape(*x.shape[:-1], -1)
            if y is None:
                y = lin(x)
        else:
            w = self.T(weight)
            y = _DR.linear(x, w)
            y = _DD.few_rows(x, w) if y is None else y
            y = x.to(w.dtype) @ w.T if y is None else y
        return y if bias is None else y + self.T(bias)

    def rows_products(self, x, ws, outs, ups=None, adds=None):
        """the products of the rows x with several stored weights in one launch (backends/dense_rows: casts, SwiGLU with `ups`, residual `adds` inside), None
        outside its contract"""
        return None if any(is_exl3(w) for w in (*ws, *(ups or ()))) else _DR.rows_products(x, [self.T(w) for w in ws], outs, ups and [self.T(w) for w in ups], adds)

    moe_route = route_entry(StoredRouter)

    def moe_experts(self, x, sel, w, *, act, n_expert, expert=None, gate=None, up=None, down=None, limit=0.0):
        """routed experts on the native EXL3 kernels: shares ONE contiguous ExpertStack in self._k1 across fused decode (exl3_dec_moe / exl3_dec_moe_union on both CUDA and ROCm) and sorted/WMMA prefill (zero 2x VRAM duplication)."""
        if expert is None and gate is not None and up is not None and down is not None and x.is_cuda:
            from kyojin_core.backends import exl3_kernels as EK
            from kyojin_core.graph.exl3_experts import routed
            y = routed(EK, self, x, sel, w, act=act, n_expert=n_expert, gate=gate, up=up, down=down, limit=limit)
            if y is not None:
                return y
        return self.experts_loop(x, sel, w, act=act, n_expert=n_expert, expert=expert, gate=gate, up=up, down=down, limit=limit)

    attn_gqa_gated = _MC.attn_gqa_gated
    attn_mla_nope = _MC.attn_mla_nope

    def _gated_norm(self, w, eps, sigmoid):
        S = served()
        key = ("gnorm", w.name, sigmoid)
        n = self._t.get(key)
        if n is None:
            n = S.GatedRMSNorm(None, w.name, eps, out_dtype=torch.half, gate_activation="sigmoid" if sigmoid else "silu")
            n.device = torch.device(self.dev)
            n.weight = torch.nn.Parameter(self.T(w), requires_grad=False)
            n._numel = n.weight.numel()
            if hasattr(S.ext, "BC_GatedRMSNorm"):
                n.bc = S.ext.BC_GatedRMSNorm(n.weight, eps, 0.0, 1, False, 1 if sigmoid else 0)
            self._t[key] = n
        return n

    # ---- what the neutral graph/ blocks ask this backend for ----
    gqa_ops, kv_static = get_ops("torch"), True                     # graph/gqa_block: one in-place position-indexed store per layer
    gqa_reference = _SS.gqa_reference
    gqa_static_kern, gqa_sessions = _SS.StaticKern, _SS.sessions_row
    gdn_inplace = True                                              # graph/gdn_layer: state buffers written in place

    def kernels(self):
        return served()

    capturing = staticmethod(_caps.capturing)

    def state_zeros(self, dev, dk, dv):
        """zeros(shape, rec) of a gdn state: bf16 conv window, the recurrent S in gdn_state_dtype"""
        return lambda shape, rec: torch.zeros(*shape, dtype=gdn_state_dtype(dk, dv) if rec else torch.bfloat16, device=dev)

    @property
    def glue(self):
        from kyojin_core.backends.cuda import glue_triton
        return glue_triton

    def load(self, w):
        return to_torch(w, self.dev)

    def delta_kernels(self, x, dk, dv):
        """the kernels that take one row of N sessions in one launch, None: not on this device / head shape"""
        from kyojin_core.backends.torch_ref import _delta_kernels
        return _delta_kernels(x, dk, dv)

    def fused_ok(self, x):
        """the fused glue kernels apply to x"""
        return x.is_cuda

    def fused_build(self):
        """this build also has the fused gate / cast-free variants"""
        return _caps.build().fused_glue

    def _run_users(self, N, fn):
        """fn(i) for each of N sessions; inside a graph capture the independent per-user chains fork onto side streams"""
        if not (N > 1 and _caps.capturing()):
            return [fn(i) for i in range(N)]
        if not self.__dict__.get("_gdn_par_logged"):
            self._gdn_par_logged = True
            print(f"[gdn-par] fork {N} users on side streams (capture)", flush=True)
        main = torch.cuda.current_stream()
        ss = self.__dict__.setdefault("_gdn_streams", [])
        while len(ss) < N:
            ss.append(torch.cuda.Stream())
        outs = []
        for i in range(N):
            ss[i].wait_stream(main)
            with torch.cuda.stream(ss[i]):
                outs.append(fn(i))
        for i in range(N):
            main.wait_stream(ss[i])
        return outs

    def _chunk_ckpt(self):
        """does this build's chunk kernel write the recurrent state at a chunk boundary mid-call ? else the op splits the delta rule"""
        return _caps.build().state_taps

    def _taps_on(self, dev):
        """mark taps of the gated delta net: the build profile (tap_device) or, on CUDA, the split delta rule"""
        return bool(tap_device(dev)) or getattr(dev, "type", "") == "cuda"

    def _kda_gate(self, f, dt_bias, a_log, heads, hd, lower_bound):
        """fused KDA gate + chunk cumsum kernel"""
        from kyojin_core.ext import has_native_ext
        if has_native_ext():
            from kyojin_core.ext.gdn_fn.kda_gate import kda_gate
            from kyojin_core.ext.fla import RCP_LN2
        else:
            from exllamav3.modules.gated_delta_net_fn.kda_gate import kda_gate
            from exllamav3.vendor.fla import RCP_LN2
        return kda_gate(f.contiguous(), self.T(dt_bias).float(), torch.exp(self.T(a_log).float()), heads, hd, lower_bound, cumsum_chunk=64, cumsum_scale=RCP_LN2)

    # Qwen3.5 gated-delta-net / GLM 5.3 Kimi-delta-attention mixers (graph/gdn_serve) on the served conv + delta-rule kernels
    linear_attn_gdn, linear_attn_kda = _GS.gdn_mixer, _GS.kda_mixer


def register():
    """expose the blocks as backend 'cuda-glm-qwen': weights arrive as stored pack Tensors, materialised on the device once and cached by name"""
    from kyojin_core.backend import register as _reg
    from kyojin_core.backends.cuda.backend import CudaBackend
    from kyojin_core.engine.graph_decode_inputs import HostEmbed
    from kyojin_core.graph.shared_blocks import NormBlocks
    from kyojin_core.graph.weight_cache import DeviceWeights

    @_reg("cuda-glm-qwen")
    class CudaGlmQwen(DeviceWeights, HostEmbed, CudaBackend, Backend):
        name = "cuda-glm-qwen"
        norm_bias = 0.0                                                 # the qwen38 adapter sets 1.0

        def __init__(self, device="cuda"):
            self._w = {}
            Backend.__init__(self, device)

        def blocks(self):
            d = dict(super().blocks())
            d.update({"linear": "EXL3 trellis GEMM / GEMV (served LinearEXL3; 3inst / mcg / mul1)", "dense_mlp": "gated MLP on exl3 linears",
                      "attn_mla_nope": "NoPE MLA (kv_b expand) + torch sdpa, dense while T <= index_topk",
                      "attn_gqa_gated": "served fused qk-norm + rope kernel, torch sdpa, sigmoid gate",
                      "moe_route": "sigmoid noaux_tc top-k", "moe_experts": "served EXL3 GEMV per selected expert",
                      "linear_attn_gdn": "served causal conv + delta rule + gated rmsnorm",
                      "gated_short_conv": "gated short causal depthwise conv on EXL3 in_proj/out_proj",
                      "gdn": "graph gdn on the served conv + delta rule (state dict)", "attn_gqa": "torch sdpa over a fp16 KV cache", "rope_heads": "torch fp32 rope (neox / norm)",
                      "split_gate": "per-head [q | gate] slice", "rmsnorm": "per-head norm when the weight is narrower than x", "linear_attn_kda": "served KDA (channelwise decay) rule"})
            return d

        def embed_table(self, table):
            """the table stays in its stored dtype (an fp32 copy doubles / quadruples it); only the gathered rows are widened (exact)"""
            return self.host_table(table) or self.Wraw(table)

        def embed_rms(self, rows, w, eps):
            return self.rmsnorm(rows, weight=w, eps=eps)

        def embed_dtype(self):
            return torch.float32

        def _norm_weight(self, x, weight, offset):
            return NormBlocks._norm_weight(self, x, self.W(weight) if hasattr(weight, "fmt") else weight, offset)

        def _norm_rows(self, x, weight, eps, scale):
            if weight is not None and x.dim() == 2 and x.dtype == torch.float32 and x.shape[0] <= 8 and x.is_cuda:
                y = self.K.rmsnorm(x, weight, eps)
                return y if scale == 1.0 else y * float(scale)
            return NormBlocks._norm_rows(self, x.float(), weight, eps, scale)

        # ---- graph-convention (spec v2) blocks for Qwen3.5 / 3.8: x [T, D], state = the graph's state dict ----
        def _tref(self):
            r = getattr(self, "_tr", None)
            if r is None:
                from kyojin_core.backends.torch_ref import TorchRef
                r = self._tr = TorchRef(self.dev)
            return r

        def static_kv_ok(self, n_head, n_kv, head_dim, window=0, sinks=None):
            """capability: attn_gqa of this backend keeps any GQA layer's KV in the preallocated, position-indexed (capture-safe) store {kk, vv, n}
            (_attn_gqa_static, every layout). Draft heads read it (mtp_gqa ensure) to preallocate their own KV the same way."""
            return True

        plan_weights_early = True                                       # graph/exec.py: plan at executor creation (capture_safe() reads _moe_dec_ok)

        def capture_safe(self):
            """whole-step CUDA graphs (decode + spec verify, graph_decode.GraphDecode) are valid on this backend: static KV on, no host-sync MoE / dynamic conv / sliding-window torch fallback"""
            return ((not getattr(self, "_has_moe", False) or getattr(self, "_moe_exl3_dec", False))
                    and not getattr(self, "_has_window", False))

        def linear(self, x, *, weight, bias=None):
            if is_exl3(weight):
                lead = x.shape[:-1]
                y = Backend.linear(self, self._half(x).reshape(-1, x.shape[-1]), weight=weight, bias=bias)
                return y if y.shape[:-1] == lead else y.reshape(*lead, -1)     # 2-D rows: the output itself (a reshape alias is a view: a stateful node's
                                                                                # one-session output would be copied by graph.batch._cat_rows)
            return Backend.linear(self, x, weight=weight, bias=bias)

        sigmoid_gate, rmsnorm, add = _FR.sigmoid_gate, _FR.rmsnorm, _FR.add
        split_gate, rope_heads, qk_norm_rope = _FR.split_gate, _FR.rope_heads, _FR.qk_norm_rope
        attn_gqa, attn_gqa_batch = _QB.attn_gqa, _QB.attn_gqa_batch
        _attn_gqa_static = _GB.attn_gqa_static

        _half = _MC.half_memo                                           # x -> fp16, the cast of the last fp32 input reused

        lm_head = head_entry(StoredHead)

        node_aware = True

        def plan_graph(self, graph):
            """residual `add` nodes whose output feeds a full-width `rmsnorm` node: {add id: rmsnorm weight name} (add() fuses the pair). The trunk and its
            MTP head plan on one backend: the pairs of both are kept, the flags of capture_safe are the trunk's (backends/plan_verdict)"""
            moe, _, window, pairs = _CP.plan_flags(graph)
            if plan_verdict.note(self, graph, not window):
                self._has_moe, self._has_window = moe, window
            self._addn_plan = {**getattr(self, "_addn_plan", {}), **pairs}
            return True

        gdn, gdn_batch = _GL.gdn, _GL.gdn_batch                        # graph-convention gdn over the state dict {conv, rec}
        gdn_inplace, delta_kernels = Backend.gdn_inplace, Backend.delta_kernels      # this state model's answers, not those of CudaBackend's functional states

        dense_mlp, _mlp_act = _MC.HalfMlp.dense_mlp, _MC.HalfMlp._mlp_act
        moe_route, moe_experts = Backend.moe_route, Backend.moe_experts

        gated_short_conv, gated_short_conv_batch = _MC.gated_short_conv, _MC.gated_short_conv_batch

    return CudaGlmQwen


import kyojin_core.graph.gdn_state_kinds  # noqa: F401,E402  (registers CatKV / GdnRecurrent / StaticKV)
