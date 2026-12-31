# SPDX-License-Identifier: MIT
"""The rows of several sessions through one launch per kernel (batched decode of MLA-DSA, graph/mla_dsa.DsaBlock): the index rows left unscored by
their layer, and the window + pool attention. Launch planning only, over the table `o`:

  index_sessions / attend_sessions     most sessions of one launch with one buffer per session
  pool_rows_max                        most rows copied side by side for a launch over any number of sessions
  index_pool(rows, table)              (scores, width) of all the rows over concatenated keys, None = these keys do not concatenate
  index_rows(rows)                     (scores, width) of at most index_sessions rows, None = one by one
  index_select(layer, scores, width, rows)     (ids [S, k], candidate mask [S, width] | None)
  pool_lens(rows)                      pool rows per session when their rings and pools concatenate, else None
  attend_pool(layer, rows, q, kv, lens) / attend_rows(layer, rows, q, kv)     (out [S, H, D], the written rings [S, W, D])"""
from __future__ import annotations

from kyojin_core.graph.mla_block import pooled_idx_ok


class WaitingRow:
    """one session's index row, scored later with the other sessions' of its layer. It stands for ids of `shape` until `ids` is set."""
    ids = None

    def __init__(self, kit, cache, cand):
        self.kit, self.cache, self.cand, self.n = kit, cache, cand, kit.n
        self.size = kit.layer.idx_topk
        self.shape = (1, 1, self.size)

    def store(self, ids, mask) -> None:
        """what the layer would have stored had it scored the row itself"""
        self.ids = ids
        if self.cache.topk_idxs is self:
            self.cache.topk_idxs = ids
        if mask is not None:
            self.cache.candidates = mask

    def alone(self):
        ids, mask, _ = self.kit.select(self.kit.scores(self.cand))
        self.store(ids, mask)
        return ids


def _alike(rows) -> tuple:
    """(all with or all without candidates, all keys packed, no keys packed)"""
    packed = [hasattr(r.kit.index_k, "codes") for r in rows]
    return len({r.cand is None for r in rows}) == 1, all(packed), not any(packed)


def _pooled_scores(o, rows):
    same, packed, dense = _alike(rows)
    half = o.float16
    lens = [r.n for r in rows]
    if not pooled_idx_ok(same, all(r.kit.q.dtype == half and r.kit.weights.dtype == half for r in rows), packed, dense,
                         not dense or all(r.kit.index_k.dtype == half for r in rows), sum(lens), o.pool_rows_max):
        return None
    return o.index_pool(rows, lens)


def _session_scores(o, rows):
    same, packed, dense = _alike(rows)
    if len(rows) == 1 or not same or not (packed or dense) or packed and any(r.kit.q.dtype != o.float16 for r in rows):
        return None
    return o.index_rows(rows)


def score_waiting(o, rows: list) -> None:
    """scores and selects the waiting rows of one layer: one launch over concatenated keys past the per-launch session count, else launches of at
    most that many sessions, else row by row"""
    most = o.index_sessions
    groups = [rows[a:a + most] for a in range(0, len(rows), most)]
    scored = _pooled_scores(o, rows) if len(groups) > 1 else None
    if scored is not None:
        groups = [rows]
    for part in groups:
        got = scored if scored is not None else _session_scores(o, part)
        if got is None:
            for r in part:
                r.alone()
            continue
        ids, masks = o.index_select(part[0].kit.layer, *got, part)
        for i, r in enumerate(part):
            r.store(ids[i:i + 1].reshape(1, 1, -1), None if masks is None else masks[i:i + 1, :r.n].reshape(1, 1, r.n))


class JoinedRow:
    """one session's decode / verify rows ready for the shared attention launch: its place in the batch, its layer state, and the ring / pool / ids it reads"""
    def __init__(self, place: int, st, ring, pool, ids):
        self.place, self.st, self.ring, self.pool, self.ids = place, st, ring, pool, ids
        self.pos = st.cache.offset


def pick_rows(o, places: list, *xs):
    """the ascending `places` of each [1, N, D] array as [len(places), D]: a view when they are contiguous, else a gather"""
    lo, hi = places[0], places[-1] + 1
    if hi - lo == len(places):
        return tuple(x[0, lo:hi] for x in xs)
    at = o.asarray(places, "int32")
    return tuple(o.gather(x[0], at, 0) for x in xs)


def attend_joined(o, layer, rows: list, q_raw, kv, n: int = 1):
    """the attention of the joined sessions, n rows each, their rings written -> [S * n, H, D]"""
    most, lens = o.attend_sessions, None
    if len(rows) > most and n == 1:
        lens = o.pool_lens(rows)
        if lens is not None and not 0 < sum(lens) <= o.pool_rows_max:
            lens = None
    outs = []
    for part in [rows] if lens is not None else [rows[a:a + most] for a in range(0, len(rows), most)]:
        kv_rows, q_rows = pick_rows(o, [r.place * n + j for r in part for j in range(n)], kv, q_raw)
        if lens is not None:
            out, rings = o.attend_pool(layer, part, q_rows, kv_rows, lens)
        else:
            out, rings = o.attend_rows(layer, part, q_rows, kv_rows, n)
        for i, r in enumerate(part):                                # the ring behind each row stays with the session (a rewind takes one of them) until its next pass
            r.st.cache.put_rings(r.st.attn.layer_idx, rings[i * n:(i + 1) * n])
        outs.append(out)
    return outs[0] if len(outs) == 1 else o.concat(outs, 0)
