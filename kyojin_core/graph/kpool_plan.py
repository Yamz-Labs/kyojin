# SPDX-License-Identifier: MIT
"""k-pool indexer planning and reference maths, over the OpTable (`o` = get_ops(...)): block counts, static-path eligibility,
pooling, visibility, dense scores and the per-mark staging snapshots. Fused kernels stay in the backends."""
from __future__ import annotations

import math

from kyojin_core.graph.mla_ops import doubled, regrown


def _pow2(n: int) -> bool:
    return (n & (n - 1)) == 0


def static_shape(d: int, k: int) -> bool:
    """shapes the capture-safe fused decode / verify kernels accept"""
    return _pow2(d) and d <= 256 and 0 < k <= 16 and _pow2(k)


def static_rope(rope_dim: int, d: int) -> bool:
    half = int(rope_dim) // 2
    return 0 < rope_dim <= d and half > 0 and _pow2(half)


INIT_BLOCKS = 256


def init_blocks(max_ctx, k: int) -> int:
    """pooled-key rows of a new state: a small first bucket whatever the served ctx (grow_blocks follows the live rows)"""
    return INIT_BLOCKS


def grown_blocks(have: int, need: int) -> int:
    return doubled(have, need + 64, floor=0)


def grow(o, state, need_p: int, id_rows, key="pk", ids="_gend"):
    """the pooled-key buffer state[key] holds at least need_p blocks (doubling growth, old rows kept); id_rows(cap) = its per-block row state[ids]"""
    old = state[key]
    if old.shape[0] < need_p:
        cap = grown_blocks(old.shape[0], need_p)
        state[key], state[ids] = regrown(o, old, cap, old.shape[0]), id_rows(cap)


def window(state, need_p=None, min_rows=0, key="pk", ids="_gend"):
    """(pooled keys, their per-block row: end positions or ids) the score / top-n of a static decode or verify step reads, k-pool and QSA alike: the first `_qcap` blocks (set by
    graph_decode._grow_state from the live length, part of the graph key; at least the top-n width) instead of the whole buffer. The buffer is sized for the
    served ctx (a GLM c272384 pool is 68K blocks at 32K live): the score GEMM, relu / scale / sum, mask and top-n scale with the block rows they are given.
    Outside a capture a window the live length has outgrown (need_p blocks) is ignored: the full buffer, never a silently missing block."""
    pk, gend = state[key], state[ids]
    qc = state.get("_qcap")
    if qc and qc < pk.shape[0] and qc >= min_rows and (need_p is None or qc >= need_p):
        return pk[:qc], gend[:qc]
    return pk, gend


def visible_groups(o, pos, P: int, k: int, select_tail: bool):
    """per row, the number of k-pool groups visible to position pos (group g ends at g * k + k - 1: < pos with select_tail, <= pos
    without) = (gend[None] < / <= pos[:, None]).sum(1) in integer arithmetic: no [T, P] bool mask and no [T, P] reduction (hy4 256K
    prefill, box: the mask + its sum were 2.6 % of the prefill's GPU time)"""
    return o.clip((pos if select_tail else pos + 1) // k, 0, P)


def mask_visible(o, sc, pos, gend, select_tail: bool):
    """sc [R, cap] with -inf where the pooled block is not visible at pos [R] (blocks completed before pos; at pos too unless select_tail)"""
    p = pos.reshape(-1)[:, None]
    return o.where((gend[None, :] < p) if select_tail else (gend[None, :] <= p), sc, -math.inf)


def block_scores(o, s, wt, scale=None):
    """s [R, H, P] raw q . pooled-key products, wt [R, H] head weights -> [R, P]: sum_h relu(s [* scale]) * wt"""
    if scale is not None:
        s = s * scale
    return (o.relu(s) * wt[:, :, None]).sum(1)


def dense_scores(o, iq, wt, pk, scale=None):
    """unmasked [R, cap]: block_scores of iq [R, H, d] @ pk[cap, d]^T"""
    R, H, d = iq.shape
    reduce = o.fused(f"kpool.block_scores.{scale}", lambda s, w: block_scores(o, s, w, scale))       # one kernel where the framework compiles: no [R, H, cap] temporary
    return reduce((iq.reshape(R * H, d) @ o.permute(pk, 1, 0)).reshape(R, H, pk.shape[0]), wt)


def pool(o, gate, value, ape, m: int, k: int):
    """gate / value [m * k, d] -> [m, d]: per block of k rows, sum(softmax(gate + ape) * value)"""
    d = value.shape[-1]
    w = o.softmax(gate.reshape(m, k, d) + o.cast(ape[None], "float32"), 1)
    return o.ssum(w * value.reshape(m, k, d), 1).reshape(m, d)


def tap_snapshots(o, state, marks, n0: int, k: int, buf_v, buf_g):
    """(mark, {n, ik_buf, gt_buf}) per (mark, row): the counter and a copy of the open pool block's rows after that row.
    buf_v / buf_g = the rows of this call behind the n0 % k rows carried in from the state."""
    rem0 = n0 % k
    for mk, rr in marks:
        rem = (n0 + rr) % k
        snap = {"n": n0 + rr}
        for key, buf in (("ik_buf", buf_v), ("gt_buf", buf_g)):
            old = state[key]
            snap[key] = o.concat([buf[rem0 + rr - rem:rem0 + rr], old[rem:]] if rem else [old], 0)
        yield mk, snap
