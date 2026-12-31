# SPDX-License-Identifier: MIT
"""graph/qsa_allow.PoolRows.key_lists on the GPU in one Triton launch: the k-pool prefill selection (order [T, C] block ids, unique per row, in score
order; take [T, C]) + the partial-block tail -> idx [T, K] int32 ascending, -1 padded, cnt [T] int32. Same ids, same shape as the torch path.

Per row: sort the <= C block ids (tl.sort on the padded row), keep the taken blocks below the row's own block (every key <= pos), write their
k keys at the prefix-sum offsets, then the row's own block pos // k last: keys [b * k, pos] (< n_tot) when that block is taken (b < n_tot // k)
or the tail is non-empty (select_tail, or pos % k != k - 1); the torch path's tail [lo, pos] is that same range, so there is no duplicate.
Blocks above pos // k hold no key <= pos. K comes from the shapes (graph/qsa_allow.list_width), cnt stays on the device: no host sync."""
from __future__ import annotations

import torch
import triton
import triton.language as tl

from kyojin_core.graph.qsa_allow import list_width


@triton.jit
def _kpool_ids_kernel(ORD, TAKE, POS, CNT, IDX, C, s_o, s_t, K, P, n_tot,
                      KP: tl.constexpr, SEL_TAIL: tl.constexpr, BLOCK_C: tl.constexpr):
    t = tl.program_id(0).to(tl.int64)
    pos = tl.load(POS + t).to(tl.int64)
    own = pos // KP
    c = tl.arange(0, BLOCK_C)
    cm = c < C
    b = tl.load(ORD + t * s_o + c, mask=cm, other=-1).to(tl.int64)
    tk = tl.load(TAKE + t * s_t + c, mask=cm, other=0) != 0
    full = cm & tk & (b >= 0) & (b < P) & (b < own)                      # taken blocks wholly below the row's own block: k keys each, all <= pos
    own_taken = tl.sum((cm & tk & (b == own) & (own < P)).to(tl.int32), 0) > 0
    if SEL_TAIL:
        tail = pos >= 0
    else:
        tail = (pos % KP) != (KP - 1)
    hi = tl.minimum(pos, n_tot - 1)
    n_own = tl.where((own_taken | tail) & (hi >= own * KP), hi - own * KP + 1, 0).to(tl.int32)
    n_full = tl.sum(full.to(tl.int32), 0)
    total = n_full * KP + n_own
    big = 2147483647
    sb = tl.sort(tl.where(full, b, big).to(tl.int32), 0)                  # ascending block ids, the kept ones first
    keep = sb != big
    off = (tl.cumsum(keep.to(tl.int32), 0) - keep.to(tl.int32)) * KP
    base = IDX + t * K
    for j in tl.static_range(KP):
        tl.store(base + off + j, sb * KP + j, mask=keep)
    o = tl.arange(0, KP)
    tl.store(base + n_full * KP + o, (own * KP + o).to(tl.int32), mask=o < n_own)
    tl.store(CNT + t, total)


@triton.jit
def _cut_ties_kernel(SC, LOW, NEED, OUT, P, s_sc, n, BLOCK: tl.constexpr):
    """one program per row, over at once when NEED[t] = 0: the ids with a score above LOW[t], in ascending order from slot 0, and the NEED[t] lowest
    ids that equal it, in ascending order after them"""
    t = tl.program_id(0).to(tl.int64)
    need = tl.load(NEED + t)
    if need > 0:
        low = tl.load(LOW + t)
        above, equal = tl.zeros((), dtype=tl.int32), tl.zeros((), dtype=tl.int32)
        for a in range(0, P, BLOCK):
            i = a + tl.arange(0, BLOCK)
            x = tl.load(SC + t * s_sc + i, mask=i < P, other=float("-inf"))
            gt, eq = ((i < P) & (x > low)).to(tl.int32), ((i < P) & (x == low)).to(tl.int32)
            at_gt, at_eq = above + tl.cumsum(gt, 0) - 1, equal + tl.cumsum(eq, 0) - 1
            tl.store(OUT + t * n + at_gt, i.to(tl.int64), mask=(gt != 0) & (at_gt < n))
            tl.store(OUT + t * n + (n - need) + at_eq, i.to(tl.int64), mask=(eq != 0) & (at_eq < need))
            above += tl.sum(gt, 0)
            equal += tl.sum(eq, 0)


def cut_ties(sc, low, need, out):
    """out [T, n] int64 (contiguous), rewritten where need [T] > 0: the n - need ids of sc [T, P] above low [T], then the `need` lowest ids that equal it"""
    s = sc if sc.stride(-1) == 1 else sc.contiguous()
    _cut_ties_kernel[(int(s.shape[0]),)](s, low.contiguous(), need.to(torch.int32).contiguous(), out, int(s.shape[1]), s.stride(0), int(out.shape[1]),
                                         BLOCK=1024, num_warps=4)
    return out


def direct_indices(order, take, pos, k: int, select_tail: bool, n_tot: int):
    """the GPU path of PoolRows.key_lists (same contract); None when not covered (the caller keeps the torch path)"""
    T = int(pos.shape[0])
    if T == 0 or not pos.is_cuda or order.dim() != 2 or order.shape[0] != T or k <= 0 or k & (k - 1) or k > 64:
        return None
    C = int(order.shape[1])
    K = list_width(C, k, n_tot)
    if C > 4096:
        return None
    o = order if order.stride(-1) == 1 else order.contiguous()
    tk = take if take.dtype != torch.bool else take.view(torch.uint8)
    if tk.stride(-1) != 1:
        tk = tk.contiguous()
    if C == 0:                                                           # no selection: the own-block keys only
        o = torch.full((T, 1), -1, dtype=torch.int64, device=pos.device)
        tk = torch.zeros((T, 1), dtype=torch.uint8, device=pos.device)
        C = 1
    ps = pos.reshape(-1)
    bc = max(16, triton.next_power_of_2(C))
    P = int(n_tot) // k
    cnt = torch.empty(T, dtype=torch.int32, device=pos.device)
    idx = torch.full((T, K), -1, dtype=torch.int32, device=pos.device)
    _kpool_ids_kernel[(T,)](o, tk, ps, cnt, idx, C, o.stride(0), tk.stride(0), K, P, int(n_tot),
                            KP=k, SEL_TAIL=bool(select_tail), BLOCK_C=bc, num_warps=4)
    return idx, cnt
