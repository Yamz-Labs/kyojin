# SPDX-License-Identifier: MIT
"""Planning of a graph and of its stored weights for the GPU device backends, once: the whole-step capture verdict, which MoE nodes take a
fixed-launch expert path, the add + norm pairs. A backend gives a PlanTable (its capture rules and which verdicts it records)."""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Callable

from kyojin_core.graph.moe_block import parse_swiglu
from kyojin_core.backends import plan_verdict
from kyojin_core.graph import moe_plan as MP
from kyojin_core.graph.capture_plan import CaptureRules, capture_plan
from kyojin_core.weights.formats import CUDA_KQUANT_FORMATS, EXL3_OR_STACK_FORMATS


# ---------------------------------------------------------------- expert rules: fn(backend, node, act, beta, gate_up, down, weights) -> bool
def _gate_and_up(n, weights):
    return [weights(n.weights[r]) if r in n.weights else None for r in ("gate", "up")]


def kquant_pair(be, n, act, beta, gu, dn, weights):
    return getattr(gu, "fmt", None) in CUDA_KQUANT_FORMATS and getattr(dn, "fmt", None) in CUDA_KQUANT_FORMATS


def kquant_separate(be, n, act, beta, gu, dn, weights):
    """separate gate / up / down K-quant stacks (GGUF Q3_K_M ...): moe_experts_kq, no host sync"""
    if gu is not None or dn is None or "gate" not in n.weights or "up" not in n.weights:
        return False
    from kyojin_core.backends.foreign_quant_kernels import routed_ok
    ts = (*_gate_and_up(n, weights), dn)
    return (not any(be.xp.is_tensor(t) for t in ts) and str(act).split("@")[0] in ("swiglu", "silu") and not beta
            and routed_ok("cuda", *ts))


def kquant_grouped(be, n, act, beta, gu, dn, weights):
    """separate K-quant stacks the grouped kernels take, by block size of the inner dimension"""
    from kyojin_core.backends.foreign_quant_kernels import routed_ok
    g, u = _gate_and_up(n, weights)
    return parse_swiglu(act)[0] and routed_ok("cuda", g, u, dn)


def nvfp4_per_expert(be, n, act, beta, gu, dn, weights):
    """gated NVFP4 experts stored one tensor each: stacked as stored by the eager steps, fixed launches (graph/device_moe.nvfp4_stacks)"""
    g, u = _gate_and_up(n, weights)
    ts = (g, u, dn)
    return (gu is None and all(getattr(t, "fmt", None) == "stack" and hasattr(t, "bind") for t in ts) and (parse_swiglu(act)[0] or act in ("situ", "geglu"))
            and all(getattr(t.bind(t.pattern.format(E=0)), "fmt", None) == "nvfp4" for t in ts))


def dense_indexed_ok(xp, act, gu, g, u, dn) -> bool:
    """a moe_experts node on dense 16-bit device stacks that TorchRef.moe_experts runs as _moe_experts_dense_idx (one indexed GEMV per projection, fixed
    launches, no host sync: capturable for the 1 <= rows <= 8 a decode / verify / draft launch has). Any other layout: False"""
    from kyojin_core.backends import torch_ref as tr
    if not isinstance(act, str) or not (act in ("swiglu", "silu") or act.startswith("swiglu_clamp@")):
        return False
    ts = (dn, gu) if gu is not None else (dn, g, u)

    def dense16(t):               # a dense half tensor, or the int8 + per-row-scale stack of a draft layer (gguf_common.Q8DenseStack)
        if xp.is_tensor(t):
            return t.dim() == 3 and t.dtype in (xp.bfloat16, xp.float16)
        d3 = tr._dense3(t)
        return d3 is not None and d3[0].dim() == 3

    return all(dense16(t) for t in ts)


def dense_indexed(be, n, act, beta, gu, dn, weights):
    g, u = _gate_and_up(n, weights)
    return dense_indexed_ok(be.xp, act, gu, g, u, dn)


def relu2_stacks(be, n, act, beta, gu, dn, weights):
    """MXFP4 up / down stacks: one GEMV launch per product, packed on the device by the eager steps before the capture"""
    from kyojin_core.graph.device_moe import relu2_stacks as takes
    return gu is None and "gate" not in n.weights and "up" in n.weights and takes(act, weights(n.weights["up"]), dn)


def exl3_decode(be, n, act, beta, gu, dn, weights):
    g, u = _gate_and_up(n, weights)
    from kyojin_core.backends import exl3_kernels as EK
    from kyojin_core.graph.exl3_experts import decode_built
    from kyojin_core.graph.moe_block import relu2_limit
    if g is None:
        if relu2_limit(act) is None or any(t is None or getattr(t, "fmt", None) not in EXL3_OR_STACK_FORMATS for t in (u, dn)):
            return False
    elif any(t is None or getattr(t, "fmt", None) not in EXL3_OR_STACK_FORMATS for t in (g, u, dn)):
        return False
    if not EK.dec_moe_supported(need_beta=(act == "situ" and beta > 0.0), device=be.dev):
        return False
    stk = EK.get_expert_stack(be, g, u, dn, purpose="dec")
    return stk is not None and bool(stk.dec_ok) and decode_built(stk)


def exl3_decode_node(be, n, weights) -> bool:
    """True when this moe_experts node runs the fused multi-expert EXL3 decode launch (device expert table, no host sync, fixed shapes): SwiGLU or
    2-matrix ReLU^2 experts on stacked EXL3 weights with an eligible built stack. The capture verdict of such a node (one rule, per block, not per model)."""
    try:
        from kyojin_core.backends import exl3_kernels as EK
        from kyojin_core.graph.exl3_experts import decode_built
        from kyojin_core.graph.moe_block import relu2_limit
        if not EK.dec_moe_supported(need_beta=False, device=be.dev) or "down" not in n.weights or "up" not in n.weights:
            return False
        act = n.params.get("act", "")
        is_swiglu, _lim = parse_swiglu(act, float(n.params.get("limit", 0.0)))
        is_relu2 = relu2_limit(act) is not None
        d = weights(n.weights["down"])
        u = weights(n.weights["up"])
        if "gate" in n.weights:
            g = weights(n.weights["gate"])
            if not is_swiglu or not EK._all_stack(g, u, d):
                return False
        else:
            g = None
            if not is_relu2 or not EK._all_stack(u, d):
                return False
        stk = EK.get_expert_stack(be, g, u, d, purpose="dec")
        return stk is not None and bool(stk.dec_ok) and decode_built(stk)
    except Exception:
        return False


@dataclass(frozen=True)
class PlanTable:
    capture: CaptureRules
    moe_blocks: tuple
    rules: tuple                                   # expert rules above, tried per node
    first: Callable[..., bool] | None = None       # verdict taken before the stored weights are read
    record_moe: bool = False                       # keep _moe_exl3_dec / _moe_raw_gguf (capture_safe / chunk sizing read them)
    rowtable_blocks_multi: bool = False            # a row-table embed forbids multi-row capture
    raw_prefill_chunk: int | None = None           # prefill chunk when a node holds raw situ experts
    bias_sink_chunk: int | None = None             # prefill chunk for graphs with the biased-sink attention
    multi_verdict: bool = False                    # multi-row capture needs the verdict of the graph plan (else capture_safe is enough)
    tokidx_on: Callable[[], bool] | None = None
    after: Callable[..., bool] = field(default=lambda be, graph, cp: True)


def plan_experts(be, graph, weights, t: PlanTable) -> None:
    """the weights plan: only the trunk's plan writes the flags, every graph keeps its own verdict (backends/plan_verdict)"""
    rowtable = t.rowtable_blocks_multi and any(n.block == "embed" and "table" in n.weights and hasattr(weights(n.weights["table"]), "rows")
                                               for n in getattr(graph, "nodes", ()))
    bind = lambda rule: (lambda *a: rule(be, *a))
    ok, n_moe, n_first, n_raw = MP.plan_experts(graph, weights, blocks=t.moe_blocks, first=None if t.first is None else (lambda n: t.first(be, n, weights)),
                                                rules=tuple(bind(r) for r in t.rules))
    if t.raw_prefill_chunk and n_raw and getattr(be, "prefill_chunk", None) is None:
        be.prefill_chunk = t.raw_prefill_chunk
    if plan_verdict.note(be, graph, ok and not rowtable):
        be._weights_graph_ok = ok
        if rowtable:
            be._graph_multi_ok = False
        if t.record_moe:
            be._moe_exl3_dec = bool(n_moe and n_first == n_moe)     # every MoE node of the trunk on the fused EXL3 decode launch
            be._moe_raw_gguf = bool(n_moe and n_raw == n_moe)       # every MoE node on raw GGUF NVFP4 / Q8_0 experts (graph_spec.raw_moe_chunk)


def plan_merges(be, graph, weights, *, sliced: bool) -> None:
    """sibling EXL3 linears on one input -> one launch (sliced: a backend with its own linear per weight, one exl3_mgemm over pointer tables and per-row-count output buffers, no weight copy: the
    concatenating plan cost a 24 GB card its VRAM headroom), then the foreign-quant dense siblings: one stacked fq_gemv launch per set"""
    from kyojin_core.backends import foreign_quant_kernels as fqk, linear_merge
    if not sliced:
        be._merge_groups = linear_merge.plan_graph(graph, weights, owner=be)
    else:
        try:
            be._merge_groups = linear_merge.plan_graph(graph, weights, be, sliced=True)
        except Exception:
            be._merge_groups = []
    fqk.plan_merge_backend(be, graph, weights)


_TRUNK_GRAPH_FLAGS = ("_graph_ok", "_graph_why", "_graph_multi_ok", "_hip_uses_kpool", "_hip_uses_qsa", "_hip_uses_kda")


def plan_graph(be, graph, t: PlanTable) -> Any:
    """capture-safe stateful blocks (graph/capture_plan), then the backend's own follow-up; False = run per step without capture.
    Once a trunk is recorded on `be` (plan_verdict), non-trunk graphs (draft heads) keep the trunk's capture flags intact."""
    cp = capture_plan(graph, t.capture) if t.tokidx_on is None else capture_plan(graph, t.capture, t.tokidx_on)
    if be.__dict__.get("_plan_trunk") is not None and not plan_verdict.is_trunk(be, graph):
        saved = {k: be.__dict__[k] for k in _TRUNK_GRAPH_FLAGS if k in be.__dict__}
        try:
            return t.after(be, graph, cp)
        finally:
            for k in _TRUNK_GRAPH_FLAGS:
                if k in saved:
                    be.__dict__[k] = saved[k]
                else:
                    be.__dict__.pop(k, None)
    if t.bias_sink_chunk and "attn_gqa_bias_sink" in graph.required_blocks() and getattr(be, "prefill_chunk", None) is None:
        be.prefill_chunk = t.bias_sink_chunk
    be._graph_ok, be._graph_why = cp.ok, cp.why
    return t.after(be, graph, cp)


def capture_diagnostics(be, graph, cp) -> bool:
    """keep which state kinds the capture uses and its multi-row verdict; mark the head-major nodes (node-aware executor: self._cur)"""
    if cp.unsafe:
        return False
    be._graph_multi_ok = cp.multi_ok
    be._hip_uses_kpool, be._hip_uses_qsa, be._hip_uses_kda = cp.uses_kpool, cp.uses_qsa, cp.uses_kda
    be._mark_head_major(graph)
    return True


def add_norm_pairs(be, graph, cp) -> bool:
    """the residual add + following rmsnorm pairs one launch can carry; node-aware (self._cur) only where a pair exists"""
    if cp.unsafe:
        return False
    from kyojin_core.graph.add_norm import add_norm_plan
    plan, k16, k16i = add_norm_plan(graph)
    be._k16 = frozenset(getattr(be, "_k16", frozenset()) | k16)
    be._k16i = frozenset(getattr(be, "_k16i", frozenset()) | k16i)     # gdn in-block projections read in fp16
    be._addn_plan = {**getattr(be, "_addn_plan", {}), **plan}          # the trunk and its MTP head plan on one backend: keep both
    return bool(plan)
