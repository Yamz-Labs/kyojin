# SPDX-License-Identifier: MIT
"""Routed experts of a Qwen3.5-MoE / Qwen3-Next pack on the fused Metal MoE path (moe.MoeGather), for `load_exl3` (mlx-lm model, no mlx-vlm).
The converter writes one trellis per expert (`<layer>.mlp.experts.<e>.<proj>.{trellis,suh,svh,mul1}`); `stack_experts` concatenates them into the
ragged layout MoeGather reads (same arrays as tools/convert_stack.py, built in memory), `patch_sparse_blocks` swaps the block's `switch_mlp` call for
the gather (routing, shared expert and its gate stay the model's own code)."""
from __future__ import annotations

from types import SimpleNamespace

import numpy as np
import mlx.core as mx

from ...weights.exl3_stack import read_ragged
from . import moe as M

def stack_experts(per_e: dict, cb: str = "mul1") -> M.Stack:
    """per_e {e: {trellis [kt, nt, 16K] int16, suh, svh}} -> Stack (ragged: K may differ between experts), read by weights/exl3_stack.read_ragged."""
    n = len(per_e)
    assert sorted(per_e) == list(range(n)), "expert ids are not contiguous"
    ts = [SimpleNamespace(name=f"expert {e}", meta={"codebook": cb}, parts={
        "trellis": np.array(per_e[e]["trellis"]), **{k: np.array(per_e[e][k]).astype(np.float16) for k in ("suh", "svh")}}) for e in range(n)]
    assert all(t.parts["trellis"].dtype == np.int16 for t in ts)
    h = read_ragged(ts)
    return M.Stack(*(mx.array(h[k]) for k in ("buf", "off", "ks", "suh", "svh")), h["kt"], h["nt"], cb, h.get("kt_of"), h.get("nt_of"))
