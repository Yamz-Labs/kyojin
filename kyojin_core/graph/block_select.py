# SPDX-License-Identifier: MIT
"""Selection over blocks of `bs` consecutive keys (the candidate source / consumer layers of a two-level indexer), written once over an OpTable `o`:
rank the blocks of a row by their best key, keep k, then take the top keys from the kept blocks alone. A backend supplies the scores and `best`."""
from __future__ import annotations

from kyojin_core.graph.mla_block import scan_rows

NONE = 0x7FFFFFFF                       # position of a gathered column that holds no key (never < a causal length)
SPAN_MIN = 5                            # block ids replace the [T, n] candidate mask from n >= SPAN_MIN x the kept keys


def block_maxima(o, sc, bs: int):
    """[.., n] scores -> [.., ceil(n / bs)] the best score of each block"""
    pad = (-sc.shape[-1]) % bs
    if pad:
        sc = o.concat([sc, o.full((*sc.shape[:-1], pad), float("-inf"), sc.dtype)], -1)
    return o.amax(sc.reshape(*sc.shape[:-1], -1, bs), -1)


def best_columns(o, sc, k: int, lens):
    """the k best columns c < lens[u] of each row, int32 [N, k] ascending with a -1 tail, ties to the lower column"""
    cols = o.arange(0, sc.shape[1])[None, :]
    idx = o.cast(o.top_idx(o.where(cols < lens[:, None], sc, float("-inf")), min(k, sc.shape[1])), "int32")
    idx = o.sort(o.where(idx < lens[:, None], idx, NONE), -1)
    return o.where(idx < NONE, idx, -1)


def source_rank(o, bm, is_last, lens, k: int, best=best_columns):
    """the candidate-source ranking over the block maxima bm [N, n]: the last visible block first whatever its maximum, then the maximum, ties to the lower
    column, and no block whose maximum is -inf. int32 [N, k] ascending columns, -1 = none"""
    bm = o.where(is_last, float("inf"), bm)
    cols = best(o, bm, k, lens)
    return o.where((cols >= 0) & (o.take_along(bm, o.clamp_min(cols, 0), 1) > float("-inf")), cols, -1)


def pick_blocks(o, bm, clen, k: int, bs: int, force_last: bool, best=best_columns):
    """the k best blocks of each row from their maxima; clen [N] = causal key count of the row. int32 [N, k] ascending block ids, -1 = none"""
    nb = bm.shape[1]
    lens = o.cast(o.clip((clen + (bs - 1)) // bs, 0, nb), "int32")
    if not force_last:
        return best(o, bm, k, lens)
    return source_rank(o, bm, o.arange(0, nb)[None, :] == ((clen - 1) // bs)[:, None], lens, k, best)


def rerank_blocks(o, sc, ids, clen, k: int, bs: int, best=best_columns):
    """the k candidate blocks from the exact scores sc [r, P * bs] of more blocks than needed, ids [r, P] ascending, -1 = none"""
    r, P = ids.shape
    cols = source_rank(o, o.amax(sc.reshape(r, P, bs), 2), ids == ((clen - 1) // bs)[:, None], o.full((r,), P, o.int32), k, best)
    return o.where(cols >= 0, o.take_along(ids, o.clamp_min(cols, 0), 1), -1)


def key_blocks(o, keys, bs: int):
    """keys [n, D] -> [ceil(n / bs), bs, D], zero rows at the end; a view when n is a multiple of bs. Built once per layer, not per row block"""
    pad = (-keys.shape[0]) % bs
    if pad:
        keys = o.concat([keys, o.zeros((pad, keys.shape[1]), keys.dtype)], 0)
    return keys.reshape(-1, bs, keys.shape[1])


def positions(o, ids, bs: int):
    """int32 [r, K * bs]: the key column of every gathered slot, NONE where the block id is -1"""
    return o.where((ids >= 0)[..., None], ids[..., None] * bs + o.arange(0, bs), NONE).reshape(ids.shape[0], -1)


def top_of_blocks(o, sc, ids, topk: int, bs: int, columns=None):
    """the top-k key positions [r, topk], ascending, from the scores of the keys of the blocks `ids`: ties to the lower position (the columns ascend, the
    order is stable). columns(sc, k): a kernel that returns the best columns in ascending order (ids ascending, so nothing is left to sort)"""
    pos = positions(o, ids, bs)
    return o.sort(o.take_last(pos, o.top_idx(sc, topk)), -1) if columns is None else o.take_last(pos, columns(sc, topk))


def consumer_topk(o, score, ids, topk: int, bs: int, columns=None, **rows):
    """a candidate consumer: the top-k of each row over the blocks the source kept (ids [T, K]). score(ids of the rows, t0) -> [r, K * bs], -inf for none
    and for keys the row does not see. One row stays lazy: there is no score tile to free and a decode step must not wait for it"""
    def top(t0, kept):
        return top_of_blocks(o, score(kept, t0), kept, topk, bs, columns)
    return top(0, ids) if ids.shape[0] == 1 else scan_rows(o, lambda t0, n: ids[t0:t0 + n], ids.shape[0], top, **rows)
