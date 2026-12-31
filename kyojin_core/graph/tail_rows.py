# SPDX-License-Identifier: MIT
"""The rows of a prompt pass that nobody reads: once the last state is written and the last value a caller asked for exists, the rest of the graph only feeds the
head, on the rows the head reads (the last row of a prompt; the decode rows beside it). Those steps run on these rows alone: one feed-forward block of a pass, whatever
the model, the format and the machine."""
from __future__ import annotations

# blocks whose output row i is a function of input row i alone
ROW_BLOCKS = frozenset(("rmsnorm", "add", "linear", "dense_mlp", "sigmoid_gate", "moe_route", "moe_experts", "lm_head", "row_select"))
MIN_ROWS = 8                                                   # a pass of more rows is a prompt (the decode kernels take up to 8)
AMBIENT = ("head_rows", "pos", "rope_pos", "tokens")


def is_rows(x, n: int) -> bool:
    """an array of n rows, in the first axis"""
    return getattr(x, "ndim", 0) > 0 and x.shape[0] == n


def tail(steps, outputs, logits="logits"):
    """(i, names): steps[i:] (nodes or fused spans) are row-wise, write no state and give no graph output but the logits; `names` = the values they read from the steps
    before. (len(steps), ()) when there is nothing to cut"""
    n = i = len(steps)
    keep = set(outputs) - {logits}
    while i and all(m.block in ROW_BLOCKS and not m.state and not keep & set(m.outs) for m in getattr(steps[i - 1], "nodes", None) or (steps[i - 1],)):
        i -= 1
    made = {o for s in steps[i:] for o in s.outs}
    names = tuple(dict.fromkeys(v for s in steps[i:] for v in s.ins if v not in made and v not in AMBIENT))
    work = any(m.block not in ("rmsnorm", "lm_head", "row_select") for s in steps[i:] for m in getattr(s, "nodes", None) or (s,))
    return (i, names) if work and names else (n, ())
