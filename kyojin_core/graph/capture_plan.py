"""One graph-capture planner for the CUDA and ROCm backends: pure Python over graph.nodes (block / params / state / weights).

The per-block capture-safety rules are written once here; each backend holds a `CaptureRules` constant with every difference
(blocks allowed, head_dim limits, ...) and keeps only its own side effects (flags, attributes, device checks) around the call.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Optional

from kyojin_core.backends import caps


@dataclass(frozen=True)
class CaptureRules:
    unsafe_stateless: frozenset          # a required block from this set refuses capture outright (why "block a,b")
    stateful_blocks: frozenset           # stateful blocks this backend captures; any other stateful block refuses capture
    eager_nodes: frozenset = frozenset()  # blocks refused on any node, stateful or not
    check_moe_experts: bool = False      # a moe_experts node must be situ (beta > 0) or separate-stack SwiGLU (gate / up / down)
    bias_sink_head_dims: tuple = (64, 128)
    short_conv_positive_channels: bool = False   # short_conv: channels must be > 0 as well as a multiple of 128
    pass_blocks: frozenset = frozenset()  # stateful blocks captured with no further check (host-fed, device-position bodies)


@dataclass(frozen=True)
class CapturePlan:
    ok: bool
    multi_ok: bool = True                # the multi-row (verify / draft) graph may be captured too
    why: Optional[str] = None                      # "block ..." (unsafe block) / "node <block>" (first blocker) / None when ok
    uses_kpool: bool = False
    uses_qsa: bool = False
    uses_kda: bool = False
    unsafe: bool = False                 # refused by `unsafe_stateless` before any node was looked at


def _moe_experts_ok(n) -> bool:
    kq_swiglu = (str(n.params.get("act", "")).split("@")[0] in ("swiglu", "silu") and not float(n.params.get("beta", 0.0) or 0.0)
                 and all(k in n.weights for k in ("gate", "up", "down")))
    return kq_swiglu or not (n.params.get("act") != "situ" or float(n.params.get("beta", 0.0) or 0.0) <= 0.0)


def _stateful_ok(n, rules: CaptureRules, token_indexer_enabled) -> bool:
    """capture-safety of one stateful node on the blocks of `rules.stateful_blocks`"""
    b, p = n.block, n.params
    if b not in rules.stateful_blocks:
        return False
    if b in rules.pass_blocks:
        return True
    if b == "attn_gqa_bias_sink":
        return p.get("head_dim") in rules.bias_sink_head_dims
    if b == "short_conv":
        ch = int(p.get("channels", 0))
        return not (p.get("k") != 4 or (rules.short_conv_positive_channels and ch <= 0) or ch % 128 != 0)
    if b == "gated_short_conv":
        return int(p.get("k", 0)) > 1                        # its history is one buffer, written in place (backends/torch_mixers)
    if b == "attn_gqa":
        return not ("sinks" in n.weights or not caps.tile_width(p.get("head_dim")))
    if b in ("kda", "gdn"):
        dk, dv = int(p.get("dk", 0)), int(p.get("dv", 0))
        return not (int(p.get("conv_k", 0)) != 4 or dk <= 0 or (dk & (dk - 1)) != 0 or dk > 256 or dv <= 0 or dv > 256)
    if b == "kpool_indexer":
        kp, hd, rd = int(p.get("kpool", 0)), int(p.get("head_dim", 0)), int(p.get("rope_dim", 0))
        if kp <= 0 or (kp & (kp - 1)) != 0 or kp > 16 or hd <= 0 or (hd & (hd - 1)) != 0 or hd > 256:
            return False
        return not ("value" in n.weights and (rd <= 0 or rd > hd or ((rd // 2) & ((rd // 2) - 1)) != 0))
    if b == "qsa_indexer":
        r, hd, rd = int(p.get("compress_ratio", 0)), int(p.get("head_dim", 0)), int(p.get("rope_dim", 0))
        return not (r <= 0 or (r & (r - 1)) != 0 or r > 16 or hd <= 0 or (hd & (hd - 1)) != 0 or hd > 256
                    or rd <= 0 or rd > hd or ((rd // 2) & ((rd // 2) - 1)) != 0)
    if b == "token_indexer":
        return bool(token_indexer_enabled())
    if b == "attn_swa_pool":
        nh, hd, rd = int(p.get("n_head", 0)), int(p.get("head_dim", 0)), int(p.get("rope_dim", 0))
        win, rat = int(p.get("window", 0) or 0), int(p.get("ratio", 0) or 0)
        return not (nh <= 0 or nh % 16 != 0 or not caps.tile_width(hd) or hd % 64 or win <= 0
                    or (rat != 0 and (rat > 256 or (rat & (rat - 1)) != 0))
                    or rd < 2 or rd >= hd or ((rd // 2) & ((rd // 2) - 1)) != 0)
    if b == "swa_kv_append":
        hd, win = int(p.get("head_dim", 0)), int(p.get("window", 0) or 0)
        return not (not caps.tile_width(hd) or hd % 64 or win <= 0)
    if b == "attn_mla":
        rp, rm = int(p.get("rope_dim", 0)), p.get("rope_mode")
        win, is_masked = int(p.get("window", 0) or 0), bool(p.get("masked", False))
        return not (int(p.get("n_head", 0)) % 16 != 0 or int(p.get("kv_lora", 0)) % 128 != 0 or (is_masked and win > 0)
                    or not caps.rope_width(rp) or (rp > 0 and rm not in (None, "norm")))
    return False


def capture_plan(graph, rules: CaptureRules, token_indexer_enabled=lambda: False) -> CapturePlan:
    """the whole-step capture verdict of `graph` under `rules` (no side effect)"""
    req = graph.required_blocks()
    bad = req & rules.unsafe_stateless
    if bad:
        return CapturePlan(False, why="block " + ",".join(sorted(bad)), unsafe=True)
    ok = multi_ok = True
    why = None
    uses_kpool = uses_qsa = uses_kda = False
    for n in getattr(graph, "nodes", ()):
        if n.block in rules.eager_nodes:
            why, ok = n.block, False
            break
        if rules.check_moe_experts and n.block == "moe_experts" and not _moe_experts_ok(n):
            why, ok = n.block, False
            break
        if not n.state:
            continue
        why = n.block                                        # the last stateful node looked at: the blocker when the loop breaks with ok False
        if n.block in ("kda", "gdn"):
            uses_kda = True
        elif n.block == "kpool_indexer":
            uses_kpool = True
        elif n.block == "qsa_indexer":
            uses_kpool = uses_qsa = True
        elif n.block == "attn_swa_pool":
            rat = int(n.params.get("ratio", 0) or 0)
            if not (rat == 0 or rat >= 16):
                multi_ok = False
        if not _stateful_ok(n, rules, token_indexer_enabled):
            ok = False
            break
    return CapturePlan(ok, ok and multi_ok, None if ok else "node " + str(why), uses_kpool, uses_qsa, uses_kda)


def capture_ok(graph, rules: CaptureRules, token_indexer_enabled=lambda: False):
    """(ok, why): whole-step capture allowed for `graph`, and the blocker when not"""
    cp = capture_plan(graph, rules, token_indexer_enabled)
    return cp.ok, cp.why


def plan_flags(graph):
    """(has_moe, has_gconv, has_window, {add id: rmsnorm weight name}) of a graph: the residual `add` nodes whose output feeds ONE full-width unscaled rmsnorm"""
    nodes = graph.nodes
    plan = {}
    for n in nodes:
        if n.block == "add" and "scale" not in n.weights:
            plan[n.id] = [m for m in nodes if m.block == "rmsnorm" and m.ins[:1] == n.outs[:1] and "weight" in m.weights
                          and not m.params.get("split") and float(m.params.get("scale", 1.0)) == 1.0]
    return (any(n.block == "moe_experts" for n in nodes), any(n.block == "gated_short_conv" for n in nodes),
            any(n.block == "attn_gqa" and n.params.get("window") for n in nodes), {k: v[0].weights["weight"] for k, v in plan.items() if len(v) == 1})
