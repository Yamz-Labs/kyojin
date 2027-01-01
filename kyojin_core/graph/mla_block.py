# SPDX-License-Identifier: MIT
"""Absorbed-MLA dense attention core, written ONCE over the OpTable (`o` = get_ops("mlx" | "torch")); no framework import. MLX (growing state) and torch share it."""
from __future__ import annotations


def mla_attend(o, qa, q_pe, lat, kpe, vis, sinks, scale):
    """qa [.., H, T, R] (q_nope @ k_b), q_pe [.., H, T, P], lat [S, R], kpe [S, P] (roped), vis bool broadcastable to [.., H, T, S] (True = attend), sinks [H] | None.
    fp32 scores = (qa . lat + q_pe . kpe) * scale, fp32 softmax with an optional sink column; returns o_lat [.., H, T, R] (the caller applies v_b)."""
    sc = o.cast(o.linear(qa, lat), "float32") * scale + o.cast(o.linear(q_pe * scale, kpe), "float32")
    sc = o.where(vis, sc, float("-inf"))
    if sinks is not None:
        sc = o.concat([sc, o.cast(sinks, "float32").reshape(-1, 1, 1) + o.zeros_like(sc[..., :1])], -1)
    return o.linear(o.cast(o.softmax(sc, -1)[..., :lat.shape[0]], lat.dtype), o.permute(lat, 1, 0))


ROW_BLOCK = 512          # rows per block of a prefill indexer selection (a chunk no larger keeps the single-pass shape)


def scan_rows(o, make_block, n_rows: int, fn, block: int = ROW_BLOCK):
    """Reduce `n_rows` rows block by block: `make_block(t0, n)` -> scores of those rows, `fn(t0, scores)` -> array or tuple of arrays.

    At most two blocks are in flight (o.next_block), which is where the memory goes: the score tile of an older block (and the sort scratch over it) is
    dead at that point instead of being kept alive by the graph of the whole chunk. The blocks of each position are concatenated along the rows."""
    outs = []
    for t0 in range(0, max(n_rows, 1), block):
        r = fn(t0, make_block(t0, min(block, n_rows - t0)))
        r, many = (tuple(r), True) if isinstance(r, (tuple, list)) else ((r,), False)
        o.next_block(outs, *r)
    whole = outs[0] if len(outs) == 1 else tuple(o.concat([b[i] for b in outs], 0) for i in range(len(outs[0])))
    return whole if many else whole[0]


def window_base(start_pos: int, window: int, nohist: bool = False) -> int:
    """first position the window ring still holds at start_pos (CED tail: nothing before start_pos is valid)"""
    return start_pos if nohist else max(0, start_pos - window + 1)


def ring_read(o, buf, batch: int, base: int, start_pos: int, win: int):
    """rows of positions base .. start_pos - 1 of the ring buf [B, win, D] (slot = position % win): one slice, or two when they wrap"""
    s, n, b = base % win, start_pos - base, buf[:batch]
    return b[:, s:s + n] if s + n <= win else o.concat([b[:, s:], b[:, :s + n - win]], 1)


def ring_write(o, buf, batch: int, tail, end_pos: int, win: int):
    """a new ring: buf with the rows `tail` [batch, r <= win, D] at the slots of positions end_pos - r .. end_pos - 1, in the ring's dtype"""
    r, tail = tail.shape[1], o.cast(tail, buf.dtype)
    s = (end_pos - r) % win
    first = min(r, win - s)                                  # rows that land on slots s .. s + first - 1; the rest wraps to slot 0
    head, rest = buf[:batch], r - first
    pieces = [tail[:, first:], head[:, rest:s], tail[:, :first], head[:, s + first:]]
    pieces = [p for p in pieces if p.shape[1]]
    out = pieces[0] if len(pieces) == 1 else o.concat(pieces, 1)
    return out if buf.shape[0] == batch else o.concat([out, buf[batch:]], 0)


def pad_count(have: int, topk: int, kmax: int) -> int:
    """-1 columns to append so an index row reaches `topk` for the fused kernels (0 when full or topk > kmax)"""
    return topk - have if have < topk <= kmax else 0


def short_index(n: int, topk: int, is_cand_src: bool, cand_span: int, uses_cand: bool, cand_ids_live: bool) -> bool:
    """every compressed row (n of them, possibly 0) is selected: n <= topk (and <= cand_span on a candidate source, no live block ids on a consumer)"""
    return n <= topk and (not is_cand_src or n <= cand_span) and (not uses_cand or not cand_ids_live)


def trivial_index(n: int, topk: int, is_cand_src: bool, cand_span: int, uses_cand: bool, cand_ids_live: bool) -> bool:
    """short_index with at least one compressed row: no scoring needed"""
    return n > 0 and short_index(n, topk, is_cand_src, cand_span, uses_cand, cand_ids_live)


def slice_rows(pre, lo: int, hi: int):
    """rows lo:hi (axis 1) of a batched projection: None | tensor | tuple of tensors (one session's share of an all-sessions GEMM)"""
    if pre is None:
        return None
    return tuple(p[:, lo:hi] for p in pre) if isinstance(pre, tuple) else pre[:, lo:hi]


def decode_index_ok(batch: int, seqlen: int, enabled: bool, n_heads: int, head_dim: int, n: int, half: bool, gpu: bool, is_cand_src: bool, block_size: int) -> bool:
    """the dsa_decode score + select kernels apply: one row (a candidate source needs block 8) or a 2..8 row verify window, 32 x 128 heads, a compressed row, q / weights / keys fp16 | bf16 alike"""
    return (batch == 1 and (seqlen == 1 and (not is_cand_src or block_size == 8) or 2 <= seqlen <= 8) and enabled and n_heads == 32 and head_dim == 128 and n > 0
            and half and gpu)


def fused_decode_ok(batch: int, seqlen: int, ratio: int, head_dim: int, half: bool, end_pos: int, gpu: bool) -> bool:
    """the fused decode / verify attention applies: batch 1, 1..8 rows, a compressed layer with head_dim 512 and a compressed row, fp16 | bf16, GPU"""
    return batch == 1 and 1 <= seqlen <= 8 and bool(ratio) and head_dim == 512 and half and end_pos // ratio > 0 and gpu


def pooled_idx_ok(same_cand: bool, f16_qw: bool, all_packed: bool, none_packed: bool, dense_f16: bool, total_k: int, max_rows: int) -> bool:
    """one pooled indexer launch serves the sessions: alike candidate use, fp16 q / w, keys all packed or all dense fp16, 0 < total keys <= max_rows"""
    return same_cand and f16_qw and (all_packed or none_packed) and (all_packed or dense_f16) and 0 < total_k <= max_rows


def verify_flags(cache, layer_idx: int, start_pos: int, seqlen: int, batch: int) -> None:
    """layer-0 bookkeeping of the verify window on a duck-typed cache (_verify_p0/_verify_M, light-verify records)"""
    if layer_idx != 0:
        return
    lv = getattr(cache, "_light_verify", False)
    cache._rewound_snap_id = None              # a new pass: "already rewound" is an id(), which a later snapshot can get again
    if 2 <= seqlen <= 8 or (lv and 1 <= seqlen <= 8):
        cache._verify_p0, cache._verify_M = start_pos, seqlen
        if lv:
            cache.record_light_verify(start_pos, seqlen, batch)
            cache._light_verify = False
    else:
        cache._verify_p0, cache._verify_M = None, 0
        if lv:
            cache._light_verify = False
            cache.clear_light_verify()
    if not lv and cache._verify_light_p0 is not None:
        cache.clear_light_verify()


def compress_chunk_plan(start_pos: int, seqlen: int, ratio: int) -> dict:
    """slot arithmetic of the chunked compressor (start_pos > 0): `slot0` rows already in the partial window, `take` rows that top it up,
    `closes` whether that window completes, `pos_off` = take, `n_full` whole windows after it, `tail` rows left over (start at seqlen - tail)"""
    slot0 = start_pos % ratio
    take = min(seqlen, ratio - slot0) if slot0 > 0 else 0
    rem = seqlen - take
    return {"slot0": slot0, "take": take, "closes": slot0 > 0 and slot0 + take == ratio, "pos_off": take,
            "n_full": max(rem, 0) // ratio, "tail": max(rem, 0) % ratio}


def compress_chunk(o, st_kv, st_sc, kv, score, start_pos: int, ratio: int, init):
    """softmax-pooled compressor over the op table. kv / score [B, T, D] fp32; st_kv / st_sc [B', ratio, D] partial-window state (None = unset),
    `init()` -> fresh (zeros, -inf) state pair. Returns (pooled [B, n, D] | None, st_kv, st_sc); pooled rows are un-normed."""
    batch, seqlen, hd = kv.shape[0], kv.shape[1], kv.shape[2]

    def pool(k, s, ax):
        return o.ssum(k * o.softmax(s, ax), ax)

    if start_pos == 0:
        rem = seqlen % ratio
        cutoff = seqlen - rem
        if rem:
            if st_kv is None:
                st_kv, st_sc = init()
            st_kv = o.concat([kv[:, cutoff:], st_kv[:batch, rem:]], 1)
            st_sc = o.concat([score[:, cutoff:], st_sc[:batch, rem:]], 1)
        if seqlen < ratio:
            return None, st_kv, st_sc
        g = (batch, -1, ratio, hd)
        return pool(kv[:, :cutoff].reshape(g), score[:, :cutoff].reshape(g), 2)[:, :, 0], st_kv, st_sc
    if st_kv is None:
        st_kv, st_sc = init()
    pl = compress_chunk_plan(start_pos, seqlen, ratio)
    slot0, take, pos_off = pl["slot0"], pl["take"], pl["pos_off"]
    pooled = []
    if slot0 > 0:
        pk, ps = [st_kv[:batch, :slot0], kv[:, :take]], [st_sc[:batch, :slot0], score[:, :take]]
        if slot0 + take < ratio:
            pk.append(st_kv[:batch, slot0 + take:])
            ps.append(st_sc[:batch, slot0 + take:])
        st_kv, st_sc = o.concat(pk, 1), o.concat(ps, 1)
        if pl["closes"]:
            pooled.append(pool(st_kv[:batch], st_sc[:batch], 1))
    if seqlen - pos_off > 0:
        n_full, tail = pl["n_full"], pl["tail"]
        if n_full > 0:
            end_full = pos_off + n_full * ratio
            g = (batch, n_full, ratio, hd)
            pooled.append(pool(kv[:, pos_off:end_full].reshape(g), score[:, pos_off:end_full].reshape(g), 2)[:, :, 0])
        if tail > 0:
            t0 = seqlen - tail
            st_kv = o.concat([kv[:, t0:], st_kv[:batch, tail:]], 1)
            st_sc = o.concat([score[:, t0:], st_sc[:batch, tail:]], 1)
    if not pooled:
        return None, st_kv, st_sc
    return (o.concat(pooled, 1) if len(pooled) > 1 else pooled[0]), st_kv, st_sc
