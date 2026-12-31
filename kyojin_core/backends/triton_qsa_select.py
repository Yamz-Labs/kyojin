# SPDX-License-Identifier: MIT
"""The block selection of a QSA decode step, one row of each of N sessions (CUDA & ROCm, capture-safe): the scores of the sessions' own block keys, then the
kept blocks as a set. Both read a row's count of completed blocks on the device and leave what lies past it alone: the cost follows the length of a
conversation, not the capacity of its store, and a row whose completed blocks all fit the budget is not sorted at all."""
from __future__ import annotations

import torch
import triton
import triton.language as tl

from kyojin_core.backends import caps

MAX_BLOCKS = 16384            # block keys a row holds in registers while its threshold is searched
_TILE = 32                    # block keys a program scores


@triton.jit
def _score_kernel(Q, BLK, POS, SESS, SC, P, H, R: tl.constexpr, D: tl.constexpr, B: tl.constexpr, MANY: tl.constexpr):
    """grid (P / B, N): SC [N, P] = sum over the heads of relu(q_h . key_p), for the completed blocks p < POS // R only (the others stay unwritten).
    MANY: SESS [N, 1] = the elements from BLK to the keys of session n (torch_static_store.session_table)"""
    n = tl.program_id(1).to(tl.int64)
    ids = tl.program_id(0) * B + tl.arange(0, B)
    cc = tl.minimum(tl.load(POS + n) // R, P).to(tl.int32)
    if tl.program_id(0) * B < cc:
        if MANY:
            BLK = BLK + tl.multiple_of(tl.load(SESS + n), 4)
        d = tl.arange(0, D)
        k = tl.load(BLK + ids[:, None] * D + d[None, :], mask=(ids < cc)[:, None], other=0.0)
        tot = tl.zeros([B], tl.float32)
        for h in range(0, H):
            q = tl.load(Q + (n * H + h) * D + d)
            tot += tl.maximum(tl.sum(k * q[None, :], 1), 0.0)
        tl.store(SC + n * P + ids, tot, mask=ids < cc)


@triton.jit
def _set_kernel(SC, POS, TOP, OK, P, K, R: tl.constexpr, BP: tl.constexpr, BK: tl.constexpr, ALL: tl.constexpr):
    """one program a row: TOP [N, K] = the K best completed blocks in ascending order (equal scores: the lower id), OK = the slots in use. The K-th score is
    found by halving the range of the bits of a float >= 0"""
    n = tl.program_id(0).to(tl.int64)
    cc = tl.minimum(tl.load(POS + n) // R, P).to(tl.int32)
    s = tl.arange(0, BK)
    tl.store(OK + n * K + s, (s < cc).to(tl.uint8), mask=s < K)
    if ALL:
        tl.store(TOP + n * K + s, s.to(tl.int64), mask=s < K)
    else:
        if cc <= K:
            tl.store(TOP + n * K + s, s.to(tl.int64), mask=s < K)
        else:
            i = tl.arange(0, BP)
            x = tl.load(SC + n * P + i, mask=i < cc, other=0.0).to(tl.int32, bitcast=True)
            x = tl.where(i < cc, x, -1)
            lo, hi = tl.full((), 0, tl.int32), tl.full((), 0x7F800001, tl.int32)
            for _ in range(0, 31):
                mid = lo + (hi - lo) // 2
                enough = tl.sum((x >= mid).to(tl.int32), 0) >= K
                lo = tl.where(enough, mid, lo)
                hi = tl.where(enough, hi, mid)
            above, equal = x > lo, (x == lo).to(tl.int32)
            need = K - tl.sum(above.to(tl.int32), 0)
            keep = above | ((equal != 0) & (tl.cumsum(equal, 0) <= need))
            at = tl.cumsum(keep.to(tl.int32), 0) - 1
            tl.store(TOP + n * K + at, i.to(tl.int64), mask=keep)


def serves(blks, hd: int) -> bool:
    return caps.tile_width(hd) and all(b.is_cuda and b.dtype == torch.float32 and b.is_contiguous() and 0 < b.shape[0] <= MAX_BLOCKS for b in blks)


def select(qn, blk, pos, r: int, P: int, k: int, sess=None):
    """(ids int64, valid bool) [N, min(k, P)] of the best completed blocks of N rows: qn [N, H, D] fp32, pos int64 [N], blk [P, D] the keys of the one session,
    or the base of N sessions' (`sess` their table, P the largest of their capacities)"""
    N, H, D = qn.shape
    k, pos = min(int(k), int(P)), pos.reshape(-1).long().contiguous()
    top, ok = torch.empty((N, k), dtype=torch.int64, device=qn.device), torch.empty((N, k), dtype=torch.bool, device=qn.device)
    sc = None
    if k < P:
        sc = torch.empty((N, P), dtype=torch.float32, device=qn.device)
        _score_kernel[((P + _TILE - 1) // _TILE, N)](qn.contiguous(), blk, pos, sess, sc, P, H, R=r, D=D, B=_TILE, MANY=sess is not None, num_warps=4)
    bp = max(1024, triton.next_power_of_2(P))
    _set_kernel[(N,)](sc, pos, top, ok.view(torch.uint8), P, k, R=r, BP=bp, BK=max(16, triton.next_power_of_2(k)), ALL=sc is None, num_warps=8 if bp > 4096 else 4)
    return top, ok
