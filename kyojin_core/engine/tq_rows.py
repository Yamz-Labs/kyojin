"""TurboQuant row policy and pure math, written once over an OpTable `o` (graph/ops.py): where a stored row is read from (positions [0, S) from the
fp16 sink, the newest `window` positions from the fp16 ring, the rest from the quantized pool), which rows a block selection reads, when a call takes
the decode kernel, and the online softmax over key chunks. Rows are [..., N, D], rotated domain. Store layouts and kernels stay in the backends."""
from __future__ import annotations

DECODE_ROWS, GROUP_ROWS = 8, 64                                 # decode / verify kernels: T <= 8 rows and (query heads per kv head) * T <= 64


def past_rows(o, a: int, b: int, n: int, sink: int, window: int, pool, sink_rows, ring_rows):
    """positions [a, b) of a store holding n rows; each source is a callable (lo, hi) -> rows of positions [lo, hi)"""
    S = min(sink, n)
    c0 = max(S, n - window)
    spans = ((sink_rows, a, min(b, S)), (pool, max(a, S), min(b, c0)), (ring_rows, max(a, c0), b))
    parts = [read(lo, hi) for read, lo, hi in spans if lo < hi]
    return o.concat(parts, -2) if len(parts) > 1 else parts[0]


def block_rows(o, blocks, tail0, r: int):
    """row positions read under a block selection: blocks [T, B] of r rows each, then the open tail block starting at tail0 [T] -> [T, (B + 1) r]"""
    ar = o.arange_like(r, blocks)
    sel = (blocks[:, :, None] * r + ar[None, None, :]).reshape(blocks.shape[0], -1)
    return o.concat([sel, tail0[:, None] + ar[None, :]], 1)


def block_positions(o, blocks, block_ok, tail0, r: int, end):
    """(positions, visible) [T, (B + 1) r] of block_rows: a row is visible when its block is (block_ok [T, B]; the tail always) and 0 <= position < end [T]"""
    idx = block_rows(o, blocks, tail0, r)
    T, B = blocks.shape
    sel = o.broadcast(block_ok[:, :, None], (T, B, r)).reshape(T, B * r)
    ok = o.concat([sel, ~o.falses((T, r), idx)], 1)
    return idx, ok & (idx >= 0) & (idx < end[:, None])


def overlay_rows(o, x, tiers):
    """gathered pool rows x [..., N, D] with the fp16 rows swapped in: tiers = [(rows, idx [N], mask [N])], a later tier wins"""
    for rows, idx, mask in tiers:
        x = o.where(mask[:, None], o.gather(rows, idx, -2), x)
    return x


def head_split(o, x, n: int, d: int):
    """rows [T, n * d] -> [n, T, d]"""
    return o.permute(x.reshape(x.shape[0], n, d), 1, 0, 2)


def head_join(o, a):
    """[H, T, d] -> [T, H * d]"""
    return o.permute(a, 1, 0, 2).reshape(a.shape[1], -1)


def block_attend(o, blocks, block_ok, tail0, r: int, end, cap: int, pool, tiers, attend, few=None):
    """attention over the rows of a block selection only (selected blocks + the open tail, block_positions), K / V gathered at the stored precision:
    pool(c, flat) -> dequantized rows at the flat positions (c = "k" | "v"), tiers(c, flat) = its fp16 overlays (overlay_rows), attend(K, V, ok) = the
    backend's masked score kernel. few [T] bool = rows whose allow is every key [0, end) (no more completed blocks than the selection holds)."""
    idx, ok = block_positions(o, blocks, block_ok, tail0, r, end)
    if few is not None:
        ar = o.arange_like(idx.shape[1], idx)[None, :]
        idx = o.where(few[:, None], ar, idx)
        ok = o.where(few[:, None], ar < end[:, None], ok)
    flat = o.clip(idx, 0, cap - 1).reshape(-1)
    K, V = (overlay_rows(o, pool(c, flat), tiers(c, flat)) for c in ("k", "v"))
    return attend(K, V, ok)


def lse_attend(o, q, k, v, scale: float, visible=None):
    """dense softmax attention with its log-sum-exp: q [H, M, D], k / v [H, N, D], visible bool [.., M, N] -> (out fp32 [H, M, D], lse fp32
    [H, M]); a row with nothing visible: out 0, lse -inf"""
    s = (o.cast(q, "float32") @ o.permute(o.cast(k, "float32"), 0, 2, 1)) * scale
    if visible is not None:
        s = o.where(visible, s, float("-inf"))
    lse = o.logsumexp(s, -1)
    fin = (lse - lse) == 0
    w = o.exp(s - o.where(fin, lse, 0.0)[..., None])
    return o.where(fin[..., None], w @ o.cast(v, "float32"), 0.0), lse


def causal_rows(o, n: int, like):
    """bool [n, n]: key j is visible to row i when j <= i"""
    a = o.arange_like(n, like)
    return a[None, :] <= a[:, None]


def grouped_attend(o, q, K, V, ok, scale: float):
    """every row over its own keys: q [H, T, D] (heads in groups of H / n_kv), K / V [n_kv, T * M, D], ok bool [T, M] -> fp32 [H, T, D]"""
    n_kv, (T, M), D = K.shape[0], ok.shape, q.shape[-1]
    K, V = (o.cast(x.reshape(n_kv, T, M, D), "float32") for x in (K, V))
    qg = o.permute(q.reshape(n_kv, -1, T, D), 0, 2, 1, 3)                              # [n_kv, T, group, D]
    s = (qg @ o.permute(K, 0, 1, 3, 2)) * scale
    w = o.softmax(o.where(ok[None, :, None, :], s, float("-inf")), -1)
    return o.permute(w @ V, 0, 2, 1, 3).reshape(q.shape[0], T, D)


def decode_rows(n_head: int, n_kv: int, T: int, window: int) -> bool:
    """T rows go to the decode / verify kernel (it reads the newest rows from the ring: without a window only one row)"""
    return T <= DECODE_ROWS and (n_head // n_kv) * T <= GROUP_ROWS and (window > 0 or T == 1)


def stale_span(n: int, hi: int, nrm: int):
    """a circular ring of nrm rows written up to position hi (exclusive), now holding n rows: positions [a, b) to refill from the pool (empty when
    a >= b). n < hi (rewind): the slots of [n - nrm, hi - nrm) were overwritten by later rows. n > hi: the rows never written."""
    lo = max(0, n - nrm)
    if n < hi:
        return lo, min(n, max(0, hi - nrm))
    return max(lo, hi), n


def merge_lse(o, acc, lse, out, l):
    """merge two softmax attentions over disjoint key sets by their log-sum-exp: acc / out [..., D], lse / l [...]; a side with lse = -inf drops out"""
    if acc is None:
        return out, l
    m = o.where(lse > l, lse, l)
    m = o.where((m - m) == 0, m, 0.0)
    wa, wb = o.exp(lse - m), o.exp(l - m)
    den = o.clamp_min(wa + wb, 1e-30)
    return (acc * wa[..., None] + out * wb[..., None]) / den[..., None], m + o.log(den)


def chunk_rows(budget: int, n_kv: int, head_dim: int, score_cells: int, page: int) -> int:
    """keys per past chunk: fp16 K (and V) rows within `budget` bytes, whole pages; score_cells = n_head * T bounds a masked fp32 score tile to 256 MiB"""
    C = max(page, (budget // (n_kv * head_dim * 2)) // page * page)
    return max(page, min(C, ((256 << 20) // (score_cells * 4)) // page * page)) if score_cells else C


def chunked_attend(o, n0: int, chunk: int, attend):
    """online softmax over the keys [0, n0) in chunks: attend(a, b) -> (out, lse) over positions [a, b); returns (None, None) when n0 == 0"""
    acc = lse = None
    for a in range(0, n0, chunk):
        acc, lse = merge_lse(o, acc, lse, *attend(a, min(n0, a + chunk)))
    return acc, lse
