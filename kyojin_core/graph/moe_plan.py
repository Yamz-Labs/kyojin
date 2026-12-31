# SPDX-License-Identifier: MIT
"""Capture plan of the expert nodes' stored weights for the device backends: a graph is captured only when every MoE node takes a launch with
fixed shapes and no host read. The node walk and the two layouts every device serves are here; a backend adds its own rules."""
from __future__ import annotations

from dataclasses import dataclass
from typing import Any

from kyojin_core.backends.fmt_kind import raw_pair
from kyojin_core.graph import expert_offload
from kyojin_core.graph.packed_experts import is_packed


def plan_experts(graph, weights, *, blocks, first=None, rules=()):
    """-> (ok, n_moe, n_first, n_situ_raw) over the nodes of `blocks`; stops at the first node no rule accepts (ok False).
    `first(node)` = a verdict taken before the stored weights are read; `rules` = fn(node, act, beta, gate_up, down, weights) -> bool."""
    n_moe = n_first = n_raw = 0
    for n in getattr(graph, "nodes", ()):
        if n.block not in blocks:
            continue
        n_moe += 1
        if first is not None and first(n):
            n_first += 1
            continue
        gu = weights(n.weights["gate_up"]) if "gate_up" in n.weights else None
        dn = weights(n.weights["down"]) if "down" in n.weights else None
        act = n.params.get("act", "")
        beta = float(n.params.get("beta", 0.0))
        if is_packed(gu) and is_packed(dn):
            if expert_offload.enabled():                          # the slab of a call is built from its routed ids on the host
                return False, n_moe, n_first, n_raw
            continue
        if act == "situ" and beta > 0.0 and raw_pair(gu, dn):
            n_raw += 1
            continue
        if not any(rule(n, act, beta, gu, dn, weights) for rule in rules):
            return False, n_moe, n_first, n_raw
    return True, n_moe, n_first, n_raw


def kq_stacks_ok(g, u, dn, group: dict) -> bool:
    """separate gate / up / down K-quant stacks [E, I, D] / [E, I, D] / [E, D, I] the grouped K-quant kernels take (`group` = fmt -> block size of
    the inner dimension, its keys = the formats served)"""
    ts = (g, u, dn)
    if any(t is None or getattr(t, "fmt", None) not in group or len(getattr(t, "shape", ())) != 3 for t in ts):
        return False
    gs, us, ds = (tuple(int(s) for s in t.shape) for t in ts)
    return (gs == us and ds[0] == gs[0] and ds[1] == gs[2] and ds[2] == gs[1]
            and all(shape[2] % group[t.fmt] == 0 for shape, t in zip((gs, us, ds), ts)))


# ---- stored expert stacks of the grouped prefill kernels (GGUF NVFP4 / Q8_0, ModelOpt NVFP4) ----

FMT_GGUF_NVFP4, FMT_GGUF_Q8_0, FMT_MODELOPT_NVFP4 = 0, 1, 2
GGUF_NV_BLK = 36      # GGUF type 40: bytes per 64 values
GGUF_Q8_BLK = 34      # GGUF type 8 (Q8_0): fp16 scale (2B) + 32 int8 values
# most rows of one call a grouped kernel serves faster than the one-expert-at-a-time pass (sm_86, 128 experts, top 8, 2304 / 1152): the portable kernel, then the
# matrix-unit one, whose gain at 4097 / 6144 / 8192 rows is NVFP4 1.30x / 1.13x / 1.00x, Q8_0 1.67x / 1.40x / 1.24x (slices of 4096 rows: 0.93x and 1.15x at 8192)
GROUPED_PREFILL_ROWS = {FMT_GGUF_NVFP4: 2048, FMT_GGUF_Q8_0: 3072}
PROMPT_EXPERT_ROWS = {FMT_GGUF_NVFP4: 6144, FMT_GGUF_Q8_0: 8192}


def grouped_prefill_shapes(fmt_id: int, x, gu, dn, gsc, dsc) -> tuple:
    """(E, FF, D, rb_gu, rb_dn, BK, sb_gu, sb_dn) of concat / interleaved gate-up [E, 2 FF, rb] and down [E, D, rb] stacks; ValueError when the
    shapes do not fit the format. Shapes only: no array call."""
    who = "moe_prefill_gguf_triton"
    if fmt_id not in (FMT_GGUF_NVFP4, FMT_GGUF_Q8_0, FMT_MODELOPT_NVFP4):
        raise ValueError(f"{who}: unsupported fmt={fmt_id} (expected 0, 1, or 2)")
    E, n2, rb_gu = gu.shape
    if n2 % 2 != 0:
        raise ValueError(f"{who}: gate_up dim1={n2} must be even")
    FF, D, rb_dn = n2 // 2, int(dn.shape[1]), int(dn.shape[2])
    if dn.shape[0] != E:
        raise ValueError(f"{who}: expert count mismatch gu={E} vs dn={dn.shape[0]}")
    if x.shape[-1] != D:
        raise ValueError(f"{who}: x last dim {x.shape[-1]} != D={D}")
    if fmt_id != FMT_MODELOPT_NVFP4:
        name, BK, blk = ("NVFP4", 64, GGUF_NV_BLK) if fmt_id == FMT_GGUF_NVFP4 else ("Q8_0", 32, GGUF_Q8_BLK)
        if D % BK != 0 or FF % BK != 0 or rb_gu != (D // BK) * blk or rb_dn != (FF // BK) * blk:
            raise ValueError(f"{who}: invalid GGUF {name} shapes D={D}, FF={FF}, rb_gu={rb_gu}, rb_dn={rb_dn}")
        return E, FF, D, rb_gu, rb_dn, BK, 0, 0
    if gsc is None or dsc is None:
        raise ValueError(f"{who}: fmt=2 (ModelOpt NVFP4) requires gsc and dsc scale planes")
    if (D % 16 != 0 or FF % 16 != 0 or rb_gu != D // 2 or rb_dn != FF // 2
            or tuple(gsc.shape) != (E, n2, D // 16) or tuple(dsc.shape) != (E, D, FF // 16)):
        raise ValueError(f"{who}: invalid ModelOpt NVFP4 shapes D={D}, FF={FF}, "
                         f"gu={tuple(gu.shape)}, gsc={tuple(gsc.shape)}, dn={tuple(dn.shape)}, dsc={tuple(dsc.shape)}")
    return E, FF, D, rb_gu, rb_dn, 64, D // 16, FF // 16


@dataclass
class RawCall:
    """routed rows x [T, D], sel / w [T, k] over raw stored stacks: gate_up [E, 2 FF, bytes] ([g; u], or g0 u0 g1 u1 .. when `inter`), down [E, D, bytes], their
    per-expert fp32 factors or None, and for ModelOpt NVFP4 the scale planes. beta > 0: SiTU (linear cap lb), else SwiGLU (|gate|, |up| capped by limit > 0)"""
    x: Any
    sel: Any
    w: Any
    gate_up: Any
    down: Any
    s_gate_up: Any
    s_down: Any
    beta: float
    lb: float
    fmt: int
    gsc: Any = None
    dsc: Any = None
    inter: bool = False
    limit: float = 0.0

    def __post_init__(self):
        self.T, self.k = (int(n) for n in self.sel.shape)


def raw_fmt(q8: bool, fmt=None) -> int:
    return (FMT_GGUF_Q8_0 if q8 else FMT_GGUF_NVFP4) if fmt is None else int(fmt)
