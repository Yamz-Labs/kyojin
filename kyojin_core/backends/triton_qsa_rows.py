# SPDX-License-Identifier: MIT
"""Per-row visible token ids of a block-top-k prefill selection in ONE launch: the eager `rows_from_topk` is ~25 elementwise / cat / where launches over [T, k, r]
tensors plus a host sync (`dense.any()`) per indexer layer and chunk. Integer logic only, bitwise equal to the torch reference."""
from __future__ import annotations

import torch
import triton
import triton.language as tl


@triton.jit
def _qsa_rows_kernel(TOPB, QE, OUT, kb, s_tb, s_o, bt, KPAD, R: tl.constexpr, BLOCK: tl.constexpr):
    t = tl.program_id(0)
    j = tl.program_id(1) * BLOCK + tl.arange(0, BLOCK)
    qe = tl.load(QE + t).to(tl.int64)
    cc = (qe - 1) // R
    in_sel = j < kb * R
    b = j // R
    a = j % R
    tb = tl.load(TOPB + t * s_tb + b, mask=in_sel, other=0).to(tl.int64)
    sel_tok = tb * R + a
    ok_sel = (tb < cc) & (sel_tok < qe)
    tail_tok = cc * R + (j - kb * R)
    in_tail = (~in_sel) & (j < kb * R + R)
    ok_tail = in_tail & (tail_tok < qe)
    tok = tl.where(in_sel, sel_tok, tail_tok)
    ok = tl.where(in_sel, ok_sel, ok_tail)
    sparse = tl.where(ok, tok, -1)
    dense = tl.where(j < qe, j.to(tl.int64), -1)
    res = tl.where(cc <= bt, dense, sparse)
    tl.store(OUT + t * s_o + j, res.to(tl.int32), mask=j < KPAD)


def rows_from_topk(top_b: torch.Tensor, q_ends: torch.Tensor, r: int, block_topk: int, kpad: int) -> torch.Tensor:
    """top_b [T, kb] block ids, q_ends [T] (position + 1) -> [T, kpad] int32 (-1 padded); the visible set of graph/qsa_allow.rows_from_topk_ref"""
    T, kb = top_b.shape
    out = torch.empty((T, kpad), dtype=torch.int32, device=top_b.device)
    if T == 0:
        return out
    assert kb * r + r <= kpad, (kb, r, kpad)
    BLOCK = 512
    _qsa_rows_kernel[(T, triton.cdiv(kpad, BLOCK))](top_b, q_ends, out, int(kb), top_b.stride(0), out.stride(0), int(block_topk), int(kpad), R=int(r), BLOCK=BLOCK, num_warps=4)
    return out
