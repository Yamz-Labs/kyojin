# SPDX-License-Identifier: MIT
"""The GPU device backends as data + routing: per device kind a plan table (capture rules, weights / graph plan) and an expert route table, and
the one block policy they all run. Nothing here names a device library: `be.xp` = the array library, `be.K` /
`be.kern(name)` = the kernels.
"""
from __future__ import annotations

import importlib
from functools import partial

from kyojin_core.backends import caps
from kyojin_core.backends.head_ops import wide_glu
from kyojin_core.backends.linear_route import mlp_scope
from kyojin_core.ext.portable_glue import head_norm_clip
from kyojin_core.graph import block_math as BM, conv_ring as CR, device_dense as DD, device_moe as DM, device_plan as DP, packed_experts as PX
from kyojin_core.graph.arena import ArenaStates
from kyojin_core.graph.capture_plan import CaptureRules, capture_plan
from kyojin_core.graph.head_major import mark_head_major
from kyojin_core.graph.logits_op import head_entry, route_entry
from kyojin_core.graph.shared_blocks import gated_mlp
from kyojin_core.weights.fq_formats import ROUTED_ROWS_FMTS

# stacked expert formats read raw as stored
RAW_EXPERT_FMTS = ("nvfp4", "q8_0", "q2_k", "q3_k", "q4_k", "q5_k", "q6_k", "iq1_m", "iq2_xxs", "iq2_xs", "iq2_s", "iq3_xxs", "iq3_s", "iq4_xs", "iq4_nl",
                   *sorted(ROUTED_ROWS_FMTS - {"q8_0"}))


def _reference(c):
    """whatever no kernel above takes: the reference op (a stored host stack becomes a lazy device stack)"""
    return DM.lazy_stacks(c, lambda *a, **k: c.be._ref_call("moe_experts", *a, **k))


def _on_token_indexer():
    from kyojin_core.backends import tokidx_static
    return tokidx_static.enabled()


CUDA_PLAN = DP.PlanTable(
        CaptureRules(
            unsafe_stateless=frozenset({"engram", "engram_qk", "engram_lookup", "kpool_indexer", "kpool_index", "vision_encode"}),
            check_moe_experts=True,      # situ (beta > 0) or separate-stack SwiGLU (K-quant moe_experts_kq); plan_weights vets the stored formats
            stateful_blocks=frozenset({"attn_gqa_bias_sink", "short_conv", "kda", "gdn", "qsa_indexer", "ple_ngram", "attn_gqa", "gated_short_conv", "token_indexer", "swa_kv_append"}),
            bias_sink_head_dims=(128,),
            short_conv_positive_channels=True,
            pass_blocks=frozenset({"ple_ngram"}),     # rows are fed on the host before the replay (graph_decode _ple_nodes)
        ),
        moe_blocks=("moe_experts", "moe_latent"), rules=(DP.kquant_pair, DP.kquant_separate, DP.relu2_stacks, DP.nvfp4_per_expert), first=DP.exl3_decode_node,
        record_moe=True, tokidx_on=_on_token_indexer, after=DP.add_norm_pairs)
ROCM_PLAN = DP.PlanTable(
        CaptureRules(
            # explicit allowlist of capture-safe stateful blocks (prevents silent capture corruption on host-syncing / reallocating blocks)
            unsafe_stateless=frozenset({"engram_qk", "engram_lookup", "kpool_index", "vision_encode"}),
            stateful_blocks=frozenset({"attn_gqa_bias_sink", "short_conv", "attn_gqa", "kda", "gdn", "kpool_indexer", "qsa_indexer",
                                       "token_indexer", "ple_ngram", "engram", "attn_swa_pool", "swa_kv_append", "attn_mla", "gated_short_conv"}),
            bias_sink_head_dims=(64, 128),
            pass_blocks=frozenset({"ple_ngram", "engram"}),
        ),
        moe_blocks=("moe_experts", "moe_latent"), rules=(DP.kquant_grouped, DP.dense_indexed, DP.relu2_stacks, DP.nvfp4_per_expert, DP.exl3_decode), multi_verdict=True,
        rowtable_blocks_multi=True, raw_prefill_chunk=2048, bias_sink_chunk=2048, tokidx_on=_on_token_indexer,
        after=DP.capture_diagnostics)
CUDA_EXPERTS = {
    "packed": (("any", PX.serve),),
    "stack": (("any", DM.mxfp4_stacks), ("any", DM.nvfp4_stacks)),
    "*": (("any", DM.stored_bytes), ("any", DM.kq_stacks), ("any", DM.exl3_stacks), ("any", _reference)),
}
ROCM_EXPERTS = CUDA_EXPERTS


def _conv_takes_rows(be) -> bool:
    """does the short conv launch take several rows per session? False where its kernel module cannot be loaded: nothing runs that launch there
    (graph/path_report asks this of a pack without running a kernel)"""
    try:
        return be.K._kern("glue_short_conv").batch_rows_supported()
    except ImportError:
        return False


class DeviceBlocks:
    """The block policy of a GPU device backend: one dispatch per op (graph/device_dense), its steps read from the DeviceTable. A backend gives PLAN
    (a PlanTable), `moe_experts` over its expert table and `_ref_call(name, ...)`, the op behind its own kernels."""
    PLAN = None
    raw_expert_fmts = RAW_EXPERT_FMTS

    def kern_shared(self, name):
        return importlib.import_module("kyojin_core.backends." + name)

    def packed_kernels(self, x):
        return self.kern_shared("modelopt_moe").TorchPacked(self) if caps.on_accel(x) else None

    @staticmethod
    def _conv8_ok(x, T, k, C):                                        # the decode conv launch also serves N sessions (short_conv_batch)
        return x.is_cuda and T <= 8 and k == 4 and C % 128 == 0

    # ---- short_conv over N sessions
    def short_conv_batch(self, x, *dyn, k, channels, dynamic, off, heads, taps, states, rows, **epilogue):
        """run_batch hook: N sessions (rows = 1..8 each) in ONE conv launch (its batched mode: session b reads / writes ring base + SLOT[b] * s_slot
        starting at position POS[b] or POS[b * rows]). The sessions' rings are separate [16, n_chan] fp32 tensors: a table of each session's ring
        address (PTAB mode: AMD buffer loads reject far / negative offsets from one base), cached per ring set and built outside any capture (BatchGraphDecode runs eager warmups first). Same per-row maths as short_conv.
        epilogue: the clip / rms / residual the launch takes with it (conv_fused res, epi, thr, eps). None (-> the per-session loop): rows not in 1..8, no device positions, a ring not allocated yet / offsets unknown under capture."""
        N, C = x.shape
        pos = getattr(self, "_batch_pos", None)
        if isinstance(states, ArenaStates):                              # the kernel's slot mode: session b reads and writes slot SLOT[b] of the one ring tensor
            if rows < 1 or rows > 8 or pos is None or N != len(states) * rows or not self._conv8_ok(x, rows, k, C):
                return None
            if rows > 1 and states.at is None and not self.K._kern("glue_short_conv").batch_rows_supported():
                return None
            t, d = states.t["ring"], dyn[0].reshape(N, heads, k) if dynamic else None
            if states.at is not None:
                return self._conv_rows(x, t[states.at][:, off:off + C], CR.conv_taps(taps, k, C), pos.reshape(-1), dyn=d, **epilogue)
            return self._conv_rows(x, t[0][:, off:off + C], CR.conv_taps(taps, k, C), pos.reshape(-1), dyn=d, slotv=states.slots, s_slot=t.stride(0),
                                   **({"rows": rows} if rows > 1 else {}), **epilogue)
        if rows < 1 or rows > 8 or N != len(states) * rows or pos is None or not self._conv8_ok(x, rows, k, C):
            return None
        if rows > 1 and not self.K._kern("glue_short_conv").batch_rows_supported():
            return None
        table = CR.batch_ring_table(self.xp, states, off, pos, x.device, caps.on_accel(x) and caps.capturing(), rows=rows)
        if table is None:
            return None
        r0, ptrs = table
        d = dyn[0].reshape(N, heads, k) if dynamic else None
        return self._conv_rows(x, r0[:, off:off + C], CR.conv_taps(taps, k, C), pos.reshape(-1), dyn=d, ring_ptrs=ptrs,
                               **({"rows": rows} if rows > 1 else {}), **epilogue)

    short_conv_batch.arena = True
    short_conv_batch.arena_node = lambda be, p: None if p["k"] == 4 and p["channels"] % 128 == 0 else f"short conv of {p['k']} taps over {p['channels']} channels"
    short_conv_batch.arena_verify = lambda be: be is not None and _conv_takes_rows(be)

    # ---- plan / capture
    def plan_graph(self, graph):
        return DP.plan_graph(self, graph, self.PLAN)

    def plan_weights(self, graph, weights):
        DP.plan_experts(self, graph, weights, self.PLAN)
        DP.plan_merges(self, graph, weights, sliced=self.DEVICE.sliced_merge)

    def _mark_head_major(self, graph):
        mark_head_major(graph, self.__dict__.setdefault("_hm_nodes", {}))     # read by attn_kernels._hm_node

    def capture_safe_for(self, graph) -> bool:
        """non-trunk graph capture verdict: graph's own CaptureRules + plan_weights verdict + backend env/multi gates."""
        if self.PLAN is not None and hasattr(graph, "required_blocks"):
            if not capture_plan(graph, self.PLAN.capture, self.PLAN.tokidx_on or (lambda: False)).ok:
                return False
        return super().capture_safe_for(graph)

    def _capture_multi_ok(self) -> bool:
        return bool(getattr(self, "_graph_multi_ok", not self.PLAN.multi_verdict))

    def capture_safe_multi(self) -> bool:
        return self.capture_safe() and self._capture_multi_ok()

    # ---- products (routing: graph/device_dense)
    def linear(self, x, *, weight, bias=None):                       # Backend spec signature (tests/core/test_spec_v2 drift); rounding goes through linear_cast
        return DD.device_linear(self, x, weight=weight, bias=bias)

    def linear_cast(self, x, *, weight, xround=None, out_dtype=None):
        """linear() with x rounded to xround and the result to out_dtype: folded into the launch where the kernel rounds on load / in its store"""
        return DD.device_linear(self, x, weight=weight, xround=xround, out_dtype=out_dtype)

    def linear_multi(self, x, weights):
        return DD.linear_multi(self, x, weights)

    def _xround_pairs(self):
        return self.K._kern("fused_proj").XROUND

    lm_head = head_entry(DD.DeviceHead)
    moe_route = route_entry(DD.DeviceRouter)

    def draft_head_q8(self, weight, vocab, bits=8):
        return DD.draft_head_q8(self, weight, vocab, bits)

    def draft_head_signs(self, weight, vocab):
        return DD.draft_head_signs(self, weight, vocab)

    def draft_head_rows(self, qh, n):
        return DD.draft_head_rows(self, qh, n)

    def draft_head_logits(self, x, qh):
        return DD.draft_head_logits(self, x, qh)

    # ---- element-wise ops: one launch where the table lists it (DEVICE.row_ops), else the op behind
    # BACKEND-ONLY: fused Triton rmsw2 (+ fp16 copy); max abs diff vs block_math.rms_norm 0.0 (fp32 randn [1, 2048], [1, 5120]), speedup 1.74x / 1.76x, RTX 3090
    def _rms_half(self, x, weight, eps):
        return DD.half_norm(self, x, weight, eps)

    def rmsnorm(self, x, *, eps, weight=None, split=None, weight_offset=0.0, head_dim=None, scale=1.0, out16=False):
        if "rmsnorm" not in self.DEVICE.row_ops:
            return self._ref_call("rmsnorm", x, eps=eps, weight=weight, split=split, weight_offset=weight_offset, head_dim=head_dim, scale=scale, out16=out16)
        return DD.rows_rmsnorm(self, x, eps=eps, weight=weight, split=split, weight_offset=weight_offset, head_dim=head_dim, scale=scale, out16=out16)

    def add(self, a, b, *, scale=None):
        return DD.device_add(self, a, b, scale=scale)

    def norm_add_rmsnorm(self, x, y, weights, **kw):
        return DD.norm_add_rmsnorm(self, x, y, weights, **kw) if "rmsnorm" in self.DEVICE.row_ops else None

    def dense_mlp(self, x, **kw):
        with mlp_scope():                       # an approximate prompt product may take these matrices (never attention, never the head)
            return self._dense_mlp(x, **kw)

    def _dense_mlp(self, x, *, act, gate=None, up, down, beta=0.0, linear_beta=0.0, limit=0.0):
        """EXL3 triple on its fused path, dense tensors and non-gated acts on the reference, any other stored weight through `linear`"""
        ek, ws = self.kern_shared("exl3_kernels"), dict(gate=gate, up=up, down=down)
        if gate is not None and ek._all_exl3(gate, up, down) and not beta and not linear_beta:
            return ek.Exl3Mixin.dense_mlp(self, x, act=act, **ws, limit=limit)
        if "mlp" not in self.DEVICE.row_ops or gate is None or all(map(self.xp.is_tensor, ws.values())):
            return self._ref_call("dense_mlp", x, act=act, **ws, beta=beta, linear_beta=linear_beta, limit=limit)
        return gated_mlp(x, None if act.startswith("relu2_clamp@") else gate, up, down, lambda v, w: self.linear(v, weight=w),
                         lambda g, u: wide_glu(g, u, act, x.dtype, DD.swiglu_fused_ok, beta, linear_beta, limit),
                         lambda: self._stored_glu(x, gate, up, down) if act in ("silu", "swiglu") and not (beta or linear_beta or limit) else None)

    def _stored_glu(self, x, gate, up, down):
        """the gated MLP of two stored matrices whose products and activation are one route (rot8_gemm.glu), or None"""
        if not (self.xp.is_tensor(x) and caps.on_accel(x)):
            return None
        h = self.kern_shared("foreign_quant_kernels").gated_hidden(self, x, gate, up)
        return None if h is None else self.linear(h, weight=down)

    def head_norm_clip(self, x, *, heads, dim, mode, clip, scale=None):
        return head_norm_clip(partial(self._ref_call, "head_norm_clip"), x, heads=heads, dim=dim, mode=mode, clip=clip, scale=scale)

    def pos_scale(self, x, pos, *, alpha, floor):
        return DD.scaled_positions(self, x, pos, alpha=alpha, floor=floor)

    def rel_bias_table(self, R, *, extent, table):
        if "rel_table" not in self.DEVICE.row_ops:
            return super().rel_bias_table(R, extent=extent, table=table)          # low-rank factors at prefill (device_blocks.BiasSinkAttn)
        return DD.scaled_rows_table(self, R, extent=extent, table=table)

    def sigmoid_gate(self, x, g, *, round_sigmoid=False):
        below = lambda a, b, r: self._ref_call("sigmoid_gate", a, b, round_sigmoid=r)           # per-row [T, 1] gates, head-major x, other shapes
        if "sigmoid_gate" not in self.DEVICE.row_ops or not caps.on_accel(x):
            return below(x, g, round_sigmoid)
        gs = self.kern("glue_small")
        return BM.dispatch_sigmoid_gate(x, g, round_sigmoid, fast=gs.sigmoid_gate, ok=gs.sigmoid_gate_ok, fallback=below)
