# SPDX-License-Identifier: MIT
"""The TurboQuant KV store written once over an OpTable `o` (graph/ops.py) and a store kit `k`, for every backend: allocate, grow, the tiered window
(fp16 sink | quantized pool | fp16 ring), ring repair and rewind, fork, row writes, block-selected / masked / chunked attention and the decode /
prefill dispatch. Stored row order and tiers: engine/tq_rows.

State: a mapping of arrays named k.prefix + kw vw (pool words), ks vs (pool scales), sk sv (fp16 sink rows), rk rv (fp16 ring rows).
The ring is circular: row p in slot p % N, repaired from the pool after a rewind. The sink arrays end with one junk row (writes past the sink).

A kit subclasses StoreKit and holds primitives only (StoreKit composes the rest over them):
  ops, prefix, word_dtype, tiled_k (K words 32 keys wide), attends_new_row (the decode kernel takes the unwritten row as an input)
  fmt(st) -> (kbits, vbits, sink, window)    dequant(st, which, words, scales)    rows(st, name) when the array has a lead batch axis
  rot(x) / unrot(x)                          fp32 rotation of [..., D] and its inverse
  quantize(rows [N, D], bits) -> (words, scales)
  fused_lse(q, k, v, scale, causal)          one-kernel attention + log-sum-exp of a key chunk, None = the dense form (tq_rows.lse_attend)
  capturing(), device_ok(st, q), device_positions(q, pos, T)                  circular store only: graph capture, device decode path
  ck_prefill(q, K, V, L, ...), causal_sdpa(q, K, V, scale), masked_prefill(q, K, V, n0)      circular store: the one-shot prefill kernels
  put(st, name, rows, at)                    rows stored at device positions (has a default)
  cache(cfg), row_write, put_at, compile, pool_prefix, pool_pair, blocks_rows            fixed store"""
from __future__ import annotations

from kyojin_core.graph.qsa_allow import sparse_parts
import functools

import numpy as np

from kyojin_core.backends.common import tq_kv_eligible as eligible
from kyojin_core.engine.tq_rows import (DECODE_ROWS, block_attend, causal_rows, chunk_rows, chunked_attend, decode_rows, grouped_attend, head_join, head_split,
                                      lse_attend, merge_lse, past_rows, stale_span)
from kyojin_core.graph.mla_ops import regrown
from kyojin_core.graph.mla_state import GrowingRows
from kyojin_core.graph.ops import get_ops
from kyojin_core.graph.poshint import host_pos
from kyojin_core.kv import tq_format as F
from kyojin_core.kv.tq_format import parse_config

ENV = "KYOJIN_TQ"


# ------------------------------------------------------------------ config and eligibility (shapes only)
def config(env, bits: tuple, what: str) -> dict | None:
    """KYOJIN_TQ -> dict(kbits, vbits, sink, window), None when off. Raises on a malformed value or bit widths the kernels of `what` lack."""
    c = parse_config(env)
    if c is None:
        return None
    kb, vb, sink, window = c
    if kb not in bits or vb not in bits:
        raise ValueError(f"{ENV}={':'.join(map(str, c))!r}: k/v bits must be in {list(bits)} ({what})")
    return dict(kbits=kb, vbits=vb, sink=sink, window=window)


def graph_states(graph, cfg) -> tuple[dict | None, list, list]:
    """(cfg, eligible state names, other kv state names) of a graph"""
    on, off = [], []
    for name, spec in (getattr(graph, "states", None) or {}).items():
        if isinstance(spec, dict) and spec.get("kind") == "kv":
            (on if eligible(spec, cfg) else off).append(name)
    return cfg, on, off


def fixed_ok(spec: dict, cfg: dict | None) -> bool:
    """the fixed-shape store needs a fp16 window: the decode / verify kernel reads the newest rows from the ring (window 0 = T 1 only)"""
    return eligible(spec, cfg) and int(cfg["window"]) > 0


def _name(k, n: str) -> str:
    return k.prefix + n


class StoreKit:
    """one per process and backend: a state copy shares it"""
    prefix, word_dtype, ops = "", "uint32", ""
    tiled_k = attends_new_row = False

    def __deepcopy__(self, memo):
        return self

    @property
    def o(self):
        return get_ops(self.ops)

    # -------------------------------------------------- arrays and layout
    def zeros(self, shape, dtype, like=None):
        return self.o.zeros(shape, dtype, like)

    def int_rows(self, v):
        return self.o.asarray(v, "int32")

    def positions(self, pos):
        return self.o.asarray(pos, "int32")

    def word_shape(self, which, cap, head_dim, bits):
        w = head_dim // 32 * bits
        return (cap // 32, w, 32) if which == "k" and self.tiled_k else (cap, w)      # tiled: row p -> tile p // 32, lane p % 32

    def rows(self, st, name):
        return st[_name(self, name)]

    def rot(self, x):
        return rotate(self.o, self.o.cast(x, "float32"))

    def unrot(self, x):
        return rotate(self.o, x, True)

    # -------------------------------------------------- writes
    def put(self, st, name, x, at):
        """rows x [H, T, ...] at the positions `at` [T] of the array `name`"""
        n = _name(self, name)
        st[n] = self.o.put_rows(st[n], x[None], at, 2)

    # -------------------------------------------------- dequantized rotated pool rows
    def pool_at(self, st, which, pos):
        """rows at the flat positions pos [N] -> [..., H, N, D]"""
        o, words = self.o, self.rows(st, which + "w")
        if which == "k" and self.tiled_k:                                   # K: one gather of the words out of the tiles
            wk, n = words.shape[-2], pos.shape[0]
            at = ((pos // 32)[:, None] * wk + o.arange_like(wk, pos)[None, :]) * 32 + (pos % 32)[:, None]
            lead = words.shape[:-3]
            words = o.gather(words.reshape(*lead, -1), at.reshape(-1), -1).reshape(*lead, n, wk)
        else:
            words = o.gather(words, pos, -2)
        return self.dequant(st, which, words, o.gather(self.rows(st, which + "s"), pos, -1))

    def pool_span(self, st, which, lo: int, hi: int):
        """rows [lo, hi) of a rows-layout pool"""
        return self.dequant(st, which, self.rows(st, which + "w")[..., lo:hi, :], self.rows(st, which + "s")[..., lo:hi])

    # -------------------------------------------------- attention over dense / gathered keys
    def fused_lse(self, q, k, v, scale, causal):
        return None

    def block_scores(self, st, q, K, V, ok, scale):
        return grouped_attend(self.o, q, K, V, ok, scale)

    def sdpa_mask(self, q, k, v, mask, scale):
        return self.o.sdpa(q, k, v, mask=mask, scale=scale)

    def blocks_rows(self, q, k, v, allow, scale):
        return None

    def sdpa_allow(self, q, k, v, allow, L, scale):
        """a prompt chunk's BlockRows takes the gathered block-top-k kernel when it routes (sparse attention), else its dense mask"""
        if hasattr(allow, "top_b"):
            out = self.blocks_rows(q, k, v, allow, scale)
            if out is not None:
                return out
        return self.sdpa_mask(q, k[:, :, :L], v[:, :, :L], allow.mask[None, None, :, :L], scale)

    def dense_attend(self, qr, K, V, n0, *, n_head, n_kv, head_dim, scale):
        """one-shot prefill over the dense fp16 keys [0, n0 + T), bottom-right causal. The CK and masked kernels scale by 1 / sqrt(D): another
        scale is folded into the queries."""
        o, L = self.o, n0 + qr.shape[1]
        folded = qr if scale == head_dim ** -0.5 else o.cast(o.cast(qr, "float32") * (scale * head_dim ** 0.5), "float16")
        out = self.ck_prefill(folded, K, V, L, n_head, n_kv, head_dim)
        if out is not None:
            return out
        return self.causal_sdpa(qr, K, V, scale) if n0 == 0 else self.masked_prefill(folded, K, V, n0)

    # -------------------------------------------------- decode / verify of a fixed store
    def decodes_new(self, st, kn):
        """the attention reads the buffers BEFORE the write and takes the new row as an input"""
        return self.attends_new_row and kn.shape[2] == 1 and int(st.cfg["window"]) > 0

    def write_rows(self, st, kn, vn, pos):
        return fixed_write(self.o, self, st, kn, vn, pos)

    def decode(self, st, qh, scale, info, new=None):
        """the cache shell's decode kernel over the state's buffers"""
        sh = st.bind()
        bound = min(int(st.live), st.cap) if st.live else st.cap
        if new is not None:
            new = tuple(x.reshape(x.shape[1], x.shape[3]) for x in new)
        return sh._decode(qh, scale, dyn=(info, max(bound, qh.shape[2])), new=new)


@functools.lru_cache(maxsize=None)
def fmt_table(ops: str, name: str, *args, dtype: str | None = None, device=None):
    """one device copy of a format constant of kv/tq_format (codebook, midpoints, signs: name(*args))"""
    o = get_ops(ops)
    a = o.asarray(np.array(getattr(F, name)(*args)), dtype)
    return a if device is None else o.to(a, device)


def rotate(o, x, inverse: bool = False):
    """rows x [.., D] into the rotated domain of the store (x @ R^T), or back (x @ R); kv/tq_format.rotation"""
    R = fmt_table(o.kind, "rotation", x.shape[-1], device=o.device_of(x))
    return x @ (R if inverse else R.T)


# ------------------------------------------------------------------ layout: allocate, grow
def alloc_arrays(k, st, *, cap: int, n_kv: int, head_dim: int, kbits: int, vbits: int, sink_rows: int, ring_rows: int, dtype, like=None) -> None:
    for c, bits in (("k", kbits), ("v", vbits)):
        st[_name(k, c + "w")] = k.zeros((1, n_kv, *k.word_shape(c, cap, head_dim, bits)), k.word_dtype, like)
        st[_name(k, c + "s")] = k.zeros((1, n_kv, cap), "float16", like)
        st[_name(k, "s" + c)] = k.zeros((1, n_kv, sink_rows, head_dim), dtype, like)
        st[_name(k, "r" + c)] = k.zeros((1, n_kv, ring_rows, head_dim), dtype, like)


def grow(o, k, st, need: int, page_ceil) -> None:
    """pool rows for `need` positions (at least 1.5x the old capacity, whole pages), the four planes or none; sink and ring are fixed"""
    cap = st[_name(k, "kw")].shape[2]
    if cap >= need:
        return
    new = max(page_ceil(max(need, 1)), cap + cap // 2)
    st.update({p: regrown(o, st[p], new, cap, 2) for p in (_name(k, n) for n in ("kw", "vw", "ks", "vs"))})


# ------------------------------------------------------------------ window: the three tiers of a stored row
def tail_span(ring, lo: int, hi: int, n: int):
    """positions [lo, hi) of rows whose last one is position n - 1 (a growing cache's ring)"""
    R = ring.shape[-2]
    return ring[..., R - (n - lo):R - (n - hi), :]


def circular_ring(o, ring, lo: int, hi: int, like, axis: int = -2):
    """positions [lo, hi) of a circular ring (row p in slot p % N)"""
    return o.gather(ring, (o.arange_like(hi - lo, like) + lo) % ring.shape[axis], axis)


def past(o, k, st, n: int, which: str, a: int = 0, b: int | None = None):
    """rotated fp16 rows of positions [a, b) of a circular store holding n rows, at the stored precision"""
    _, _, sink, window = k.fmt(st)
    return past_rows(o, a, n if b is None else b, n, sink, window,
                     lambda lo, hi: k.pool_span(st, which, lo, hi),
                     lambda lo, hi: k.rows(st, "s" + which)[:, lo:hi],
                     lambda lo, hi: circular_ring(o, k.rows(st, "r" + which), lo, hi, k.rows(st, which + "s")))


def ring_linear(o, k, st, L: int):
    """(rk, rv) of a circular ring as linear views of positions [L - min(L, N), L); None without a ring"""
    ring = st[_name(k, "rk")]
    nrm = ring.shape[2]
    if nrm == 0:
        return None
    return tuple(circular_ring(o, st[_name(k, "r" + c)], L - min(L, nrm), L, st[_name(k, "ks")], 2) for c in "kv")


def ring_fix(o, k, st, n: int, hi: int) -> None:
    """a ring written up to position hi made to hold positions [max(0, n - N), n) after a rewind or a gap (tq_rows.stale_span), refilled from the pool"""
    H, nrm, D = st[_name(k, "rk")].shape[1:]
    if nrm and n != hi:
        a, b = stale_span(n, hi, nrm)
        if b > a:
            pos = o.arange_like(b - a, st[_name(k, "rk")]) + a
            for c in "kv":
                k.put(st, "r" + c, k.pool_at(st, c, pos).reshape(H, b - a, D), pos % nrm)


# ------------------------------------------------------------------ writes
def encoded(o, k, kr, vr, kbits: int, vbits: int):
    """rotated fp32 rows [H, T, D] -> ((words [H, T, W], scales [H, T], fp16 rows [H, T, D]) of K, the same of V)"""
    H, T, D = kr.shape
    out = []
    for x, bits in ((kr, kbits), (vr, vbits)):
        w, s = k.quantize(x.reshape(-1, D), bits)
        out.append((w.reshape(H, T, -1), s.reshape(H, T), o.cast(x, "float16")))
    return out


def put_overlay(o, k, st, streams, n0: int, sink: int) -> None:
    """the unquantized copies of rotated rows (K, V) [H, T, D] at the host positions [n0, n0 + T): the sink's part and the newest ring rows"""
    T, nrm = streams[0].shape[1], st[_name(k, "rk")].shape[2]
    m, a = min(sink, n0 + T) - n0, max(n0, n0 + T - nrm)
    for c, x in zip("kv", streams):
        if m > 0:
            k.put(st, "s" + c, x[:, :m], o.arange_like(m, x) + n0)
        if nrm:
            k.put(st, "r" + c, x[:, a - n0:], (o.arange_like(n0 + T - a, x) + a) % nrm)


def write(o, k, st, kr, vr, n0: int) -> None:
    """kr / vr fp32 [n_kv, T, D] rotated rows of positions [n0, n0 + T), host positions: pool, sink, circular ring"""
    kbits, vbits, sink, _ = k.fmt(st)
    T = kr.shape[1]
    rows, p = encoded(o, k, kr, vr, kbits, vbits), o.arange_like(T, kr) + n0
    for c, (w, s, _) in zip("kv", rows):
        k.put(st, c + "w", w, p)
        k.put(st, c + "s", s, p)
    put_overlay(o, k, st, [r[2] for r in rows], n0, sink)
    if st[_name(k, "rk")].shape[2]:
        st[_name(k, "hi")] = n0 + T


def write_at(o, k, st, kr, vr, p) -> None:
    """the same rows at DEVICE positions p [T], no host read: a row past the sink lands in the sink's junk row `sink`"""
    kbits, vbits, sink, _ = k.fmt(st)
    nrm = st[_name(k, "rk")].shape[2]
    for c, (w, s, x) in zip("kv", encoded(o, k, kr, vr, kbits, vbits)):
        k.put(st, c + "w", w, p)
        k.put(st, c + "s", s, p)
        if sink:
            k.put(st, "s" + c, x, o.clip(p, 0, sink))
        if nrm:
            k.put(st, "r" + c, x, p % nrm)


# ------------------------------------------------------------------ rows through one cache object (a fixed store's prompt chunk)
def through_cache(o, k, st, cache, kn, vn, p0: int, attend):
    """append rows [p0, p0 + T) through a growing-cache object that writes the store's pool, run attend(cache, L), then store the unquantized copies"""
    sink, L = int(st.cfg["sink"]), p0 + kn.shape[2]
    cache.kq, cache.vq, cache.offset = (st["kw"], st["ks"]), (st["vw"], st["vs"]), p0
    n = min(sink, p0)
    if (hi := int(st["hi"].item())) > p0:                       # the chunk reads every ring row: repair what a rewind lost
        ring_fix(o, k, st, p0, hi)
        st["hi"] = k.int_rows([p0])
    cache.sk, cache.sv = (st["sk"][:, :, :n], st["sv"][:, :, :n]) if n else (None, None)
    cache.rk, cache.rv = ring_linear(o, k, st, p0) if p0 else (None, None)
    like = st["rk"]
    cache.update_and_fetch(o.cast_like(kn, like), o.cast_like(vn, like))
    out = attend(cache, L)
    st["kw"], st["ks"] = cache.kq
    st["vw"], st["vs"] = cache.vq
    put_overlay(o, k, st, [x[0] for x in cache._chunk], p0, sink)
    st["n"] = k.int_rows([L])
    return out


# ------------------------------------------------------------------ attention over a block selection
def circular_tiers(o, k, st, T: int, p, window: int, sink: int, lo=None):
    """tiers(c, flat) of block_attend for a circular store: row t reads position a at fp16 when p[t] - window < a (ring) or a < sink; lo [1] = the first
    position the ring still holds (rows a rewind overwrote: the pool serves them)"""
    def tiers(c, flat):
        ic = flat.reshape(T, -1)
        out = []
        if st[_name(k, "rk")].shape[2]:
            ring, near = k.rows(st, "r" + c), (ic > (p[:, None] - window)) & (ic >= sink)
            out.append((ring, flat % ring.shape[-2], (near if lo is None else near & (ic >= lo)).reshape(-1)))
        if sink:
            out.append((k.rows(st, "s" + c), o.clip(flat, 0, sink - 1), (ic < sink).reshape(-1)))
        return out
    return tiers


def attend_blocks(o, k, st, q, *, blocks, block_ok, tail0, r: int, p, window: int, scale: float, lo=None, few=None):
    """attention of q (rotated, rows at positions p [T]) over the selected blocks + open tail only (tq_rows.block_attend): pool rows gathered, the fp16
    tiers of circular_tiers(window, lo) swapped in"""
    cap, T = st[_name(k, "ks")].shape[2], p.shape[0]
    return block_attend(o, blocks, block_ok, tail0, r, p + 1, cap, lambda c, flat: k.pool_at(st, c, flat),
                        circular_tiers(o, k, st, T, p, window, int(k.fmt(st)[2]), lo),
                        lambda K, V, ok: k.block_scores(st, q, K, V, ok, scale), few=few)


# ------------------------------------------------------------------ dense and chunked attention under a mask / causality
def dense_past_and_new(o, k, st, n0: int, kr, vr):
    """the whole past of a circular store + the new rotated rows, fp16 [n_kv, n0 + T, D] each"""
    new = [o.cast(x, "float16") for x in (kr, vr)]
    return tuple(o.concat([past(o, k, st, n0, c), x], 1) if n0 else x for c, x in zip("kv", new))


def mask_rows(mask, a: int, b: int):
    return mask.chunk_mask(a, b) if hasattr(mask, "chunk_mask") else mask[:, a:b]


def attn_lse(o, k, q, kc, vc, scale: float, causal: bool):
    """(out, lse) of one key chunk: the backend's fused kernel, else the dense form; causal = top-left aligned (M == N)"""
    r = k.fused_lse(q, kc, vc, scale, causal)
    return lse_attend(o, q, kc, vc, scale, causal_rows(o, q.shape[1], q) if causal else None) if r is None else r


def prefill_chunked(o, k, st, qr, kr, vr, n0: int, *, n_head: int, n_kv: int, head_dim: int, scale: float, chunk_bytes: int, page: int, mask=None):
    """qr fp16 [n_head, T, D] rotated queries, kr / vr fp16 [n_kv, T, D] new rows -> fp16 [n_head, T, D] rotated output. Past keys [0, n0) in chunks
    (dequantized per chunk, GQA folded into the query rows), then the T new rows; merged by lse (attn_lse, tq_rows.lse_attend).
    mask None: no mask on the past, the new rows causal. mask = a dense allow [T, n0 + T]: it alone decides (the score tile is bounded)."""
    g, T = n_head // n_kv, qr.shape[1]
    qf = qr.reshape(n_kv, g * T, head_dim)

    def part(a, b):
        kc, vc = past(o, k, st, n0, "k", a, b), past(o, k, st, n0, "v", a, b)
        if mask is None:
            return attn_lse(o, k, qf, kc, vc, scale, False)
        return lse_attend(o, qf, kc, vc, scale, o.repeat_heads(mask_rows(mask, a, b)[None], g, 0).reshape(g * T, b - a)[None])

    acc, lse = chunked_attend(o, n0, chunk_rows(chunk_bytes, n_kv, head_dim, 0 if mask is None else n_head * T, page), part)
    kn, vn = o.repeat_heads(kr, g, 0), o.repeat_heads(vr, g, 0)
    out, l = (attn_lse(o, k, qr, kn, vn, scale, True) if mask is None
              else lse_attend(o, qr, kn, vn, scale, mask_rows(mask, n0, n0 + T)[None]))
    if acc is None:
        return o.cast(out, "float16")
    return o.cast(merge_lse(o, acc.reshape(n_head, T, head_dim), lse.reshape(n_head, T), out, l)[0], "float16")


def dense_keys(o, pool, sinks, rings, L: int, sink: int, held: int, like):
    """(K, V) of positions [0, L) in like's dtype from a cache object's three sources: pool(lo, hi) -> (K, V) dequantized rows, sinks / rings =
    the fp16 (K, V); the right-aligned rings hold the last `held` positions"""
    return tuple(past_rows(o, 0, L, L, sink, held,
                           lambda lo, hi: o.cast_like(pool(lo, hi)[i], like),
                           lambda lo, hi: o.cast_like(s[..., lo:hi, :], like),
                           lambda lo, hi: o.cast_like(tail_span(r, lo, hi, L), like))
                 for i, (s, r) in enumerate(zip(sinks, rings)))


def masked_dense(o, k, cache, qh, allow, L: int, scale: float):
    """attention of qh [1, Hq, T, D] over ALL L rows of a cache object (sk / sv / rk / rv + its pool) under a bool `mask` [T, >= L] (block-sparse
    selection, causality included). The fused TQ kernels take no mask: the keys are rebuilt dense (k.pool_pair), k.sdpa_allow attends."""
    D, like = qh.shape[-1], qh
    rn = min(int(cache.rk.shape[2]), L) if cache.rk is not None else 0
    K, V = dense_keys(o, k.pool_pair(cache), (cache.sk, cache.sv), (cache.rk, cache.rv), L, int(cache.sink), rn, like)
    Sb = int(getattr(allow, "S", 0))
    if Sb > L:                                                  # the allow's bucket is wider than the live rows: zero pad (rows >= qe are never read)
        z = k.zeros((1, K.shape[1], Sb - L, D), K.dtype, K)
        K, V = o.concat([K, z], 2), o.concat([V, z], 2)
    return o.cast_like(k.unrot(k.sdpa_allow(o.cast_like(k.rot(qh), like), K, V, allow, L, scale)), like)


def masked_window(o, k, st, qh, mask, L, scale: float):
    """masked_dense over a fixed store with a DEVICE live length L [1]: traceable, no host sync. Keys = the pool dequantized for the mask's width W
    (every row is in the pool), the fp16 ring dropped at positions [L - R, L) and the fp16 sink at [0, sink) (k.put_at); rows >= L are whatever the
    buffers hold and the mask hides them"""
    R, sink = st.R, int(st.cfg["sink"])
    at = o.cast(o.arange_like(R, L), "int32") + L                       # row i of the ring part = position at[i] - R, padded row at[i] of kp
    held = (at >= st["hi"])[:, None]                                    # rows a rewind overwrote in the ring stay the pool's
    W = min(int(mask.shape[-1]), st.capT)
    pools = k.pool_prefix(st, W)
    out = []
    for c, pool in zip("kv", pools):
        z = k.zeros((1, pool.shape[1], R, pool.shape[3]), qh.dtype, pool)
        kp = o.concat([z, o.cast_like(pool[:, :, :W], qh)], 2)          # R pad rows in front: the ring start L - R may be negative
        ring = o.where(held, o.cast_like(o.gather(st["r" + c], at % R, 2), qh), o.gather(kp, at, 2))
        kp = k.put_at(kp, ring, L)[:, :, R:]
        out.append(k.put_at(kp, o.cast_like(st["s" + c][:, :, :sink], qh), k.int_rows([0])) if sink else kp)
    return o.cast_like(k.unrot(k.sdpa_mask(o.cast_like(k.rot(qh), qh), out[0], out[1], mask[None, None, :, :W], scale)), qh)


# ------------------------------------------------------------------ dispatch
def device_rows(o, k, st, qh, kn, vn, pos, scale: float, **extra):
    """decode / verify rows on the device (traceable / capturable): k.write_rows stores them and returns what the decode kernel needs (live length or
    the kernel info), k.decode attends. A kit whose kernel takes the new row as an input (k.decodes_new) attends first, so it does not wait for the write."""
    if k.decodes_new(st, kn):
        info = kernel_info(o, k, o.cast(pos[:1], "int32"), 0, sink=int(st.cfg["sink"]), window=int(st.cfg["window"]), R=st.R, capT=st.capT, NS=st.NS)
        out = k.decode(st, qh, scale, info, new=(kn, vn), **extra)
        k.write_rows(st, kn, vn, pos)
        return out
    return k.decode(st, qh, scale, k.write_rows(st, kn, vn, pos), **extra)


def host_rows(o, k, st, q, k_new, v_new, n0: int, *, n_head: int, n_kv: int, head_dim: int, scale: float, decode: bool, bias_pf, chunk_min: int,
              chunk_bytes: int, page: int):
    """rows at host positions [n0, n0 + T) of a circular store -> (rows, rotated). decode(qh, L, ring) = the host-length decode op (not rotated);
    bias_pf = the backend's rel-bias prefill over the dense past; a long past -> chunked online softmax; else dense (k.dense_attend)"""
    L = n0 + q.shape[0]
    split = lambda x, n: o.permute(x.reshape(x.shape[0], n, head_dim), 1, 0, 2)
    kr, vr = (k.rot(o.cast(split(x, n_kv), "float32")) for x in (k_new, v_new))
    if decode is not None:
        write(o, k, st, kr, vr, n0)
        return decode(split(q, n_head)[None], L, ring_linear(o, k, st, L)), False
    qr = o.cast(k.rot(o.cast(split(q, n_head), "float32")), "float16")
    if bias_pf is None and n0 and n0 > chunk_min:
        a = prefill_chunked(o, k, st, qr, o.cast(kr, "float16"), o.cast(vr, "float16"), n0, n_head=n_head, n_kv=n_kv, head_dim=head_dim,
                            scale=scale, chunk_bytes=chunk_bytes, page=page)
        write(o, k, st, kr, vr, n0)
        return a, True
    K, V = dense_past_and_new(o, k, st, n0, kr, vr)
    write(o, k, st, kr, vr, n0)
    if bias_pf is not None:
        return bias_pf(qr, K, V, n0), True
    return k.dense_attend(qr, K, V, n0, n_head=n_head, n_kv=n_kv, head_dim=head_dim, scale=scale), True


def attend_block_allow(o, k, st, qh, allow, L, scale: float):
    """T = 1 decode of a fixed store under one BlockRows row: attend_blocks, traceable (static row count), L device [1]; every ring row (window + margin)
    is read at the stored precision"""
    r = int(allow.r)
    blk = o.cast(allow.top_b, "int32")
    cc = o.cast(allow.cc.reshape(()), "int32")
    out = attend_blocks(o, k, st, o.cast_like(k.rot(qh), qh), blocks=blk, block_ok=blk < cc, tail0=(cc * r).reshape(1), r=r, p=L - 1, window=st.R,
                        scale=scale, lo=st["hi"] - st.R, few=(cc <= int(blk.shape[1])).reshape(1))
    return o.cast_like(k.unrot(out), qh)


def kernel_info(o, k, L, back: int, *, sink: int, window: int, R: int, capT: int, NS: int):
    """the decode kernel's int32 row [L, S, T0, R, capT, NS, window, -1 = circular ring] from the DEVICE length L [1]; T0 = first fp16-ring position of the
    oldest of `back` query rows (0: the row is not written yet and comes in as an input)"""
    S = o.clip(L, None, sink)
    return o.concat([L, S, o.clip(L - window - back + 1, S, None), k.int_rows([R, capT, NS, window, -1])], 0)


FIXED_ARRAYS = ("kw", "ks", "vw", "vs", "sk", "sv", "rk", "rv")


@functools.lru_cache(maxsize=64)
def row_program(k, T: int, kbits: int, vbits: int, NS: int, R: int, sink: int, window: int, capT: int):
    """the device part of a <= 8-row call of a fixed store (the kit's fused row_write, the pool rows, the kernel info), ONE compiled program per shape: the
    batched eager decode (one call per session per layer) otherwise pays ~25 host dispatches each; inside a compiled step it is inlined."""
    def f(*a):
        o, (kn, vn, p0) = k.o, a[len(FIXED_ARRAYS):]
        st = dict(zip(FIXED_ARRAYS, a))
        wk, ks, wv, vs, *overlay = k.row_write(kn[0], vn[0], *(st[n] for n in ("rk", "rv", "sk", "sv")), p0, kbits, vbits)
        st.update(zip(("rk", "rv", "sk", "sv"), overlay))
        p = p0 if T == 1 else o.cast(o.arange_like(T, p0), "int32") + p0
        for n, x in (("vw", wv), ("vs", vs), ("ks", ks), ("kw", wk)):
            k.put(st, n, x, p)
        info = kernel_info(o, k, p0 + T, T, sink=sink, window=window, R=R, capT=capT, NS=NS)
        return *(st[n] for n in FIXED_ARRAYS), p0 + T, info
    return k.compile(f)


def fixed_write(o, k, st, kn, vn, pos):
    """rows at the device positions pos into a fixed store by row_program; returns the kernel info"""
    prog = row_program(k, kn.shape[2], int(st.cfg["kbits"]), int(st.cfg["vbits"]), st.NS, st.R, int(st.cfg["sink"]), int(st.cfg["window"]), st.capT)
    out = prog(*(st[n] for n in FIXED_ARRAYS), kn, vn, o.cast(pos[:1], "int32"))
    for n, v in zip(FIXED_ARRAYS, out):
        st[n] = v
    st["n"] = out[8]
    return out[9]


# ------------------------------------------------------------------ state dispatch (rows [1, heads, T, D])
def fixed_attend(o, k, st, qh, kn, vn, pos, scale: float, allow=None):
    """a fixed store: <= 8 rows written and attended on the device at the positions `pos`; a longer prompt piece through a cache object"""
    T = kn.shape[2]
    if T > DECODE_ROWS:
        p0 = host_pos(pos)
        if p0 + T > st.cap:
            raise ValueError(f"attn_gqa: pos+T ({p0 + T}) exceeds FixedTqKV cap ({st.cap})")

        def attend(cache, L):
            q = o.cast_like(qh, st["rk"])
            return masked_dense(o, k, cache, q, allow, L, scale) if allow is not None else cache.attend(q, scale)
        return through_cache(o, k, st, k.cache(st.cfg), kn, vn, p0, attend)
    qh = o.cast_like(qh, st["rk"])
    if allow is None:
        out = device_rows(o, k, st, qh, kn, vn, pos, scale)
    else:                                                       # block-sparse selection: write the rows, then attend under it
        k.write_rows(st, kn, vn, pos)
        L = st["n"]
        st.bind()
        out = (attend_block_allow(o, k, st, qh, allow, L, scale) if T == 1 and hasattr(allow, "top_b")
               else masked_window(o, k, st, qh, allow.mask, L, scale))
    st.unbind()                                                 # no tracer / buffer kept on the shell
    return out


def growing_attend(o, k, st, qh, kn, vn, scale: float, allow=None):
    """a growing store: its cache object writes and attends (decode kernel for verify rows, chunked prefill otherwise); a mask rebuilds dense keys"""
    st.c.update_and_fetch(kn, vn)
    qh = o.cast_like(qh, kn)
    return masked_dense(o, k, st.c, qh, allow, int(st.c.offset), scale) if allow is not None else st.c.attend(qh, scale)


def gqa_attend(o, k, q, k_new, v_new, pos, *, n_head: int, n_kv: int, head_dim: int, state, allow=None):
    """causal GQA of T rows (q [T, n_head * hd], k / v [T, n_kv * hd] after rope) appended to the TQ state (fixed or growing) -> [T, n_head * hd]
    in q's dtype"""
    qh, kn, vn = (head_split(o, x, n, head_dim)[None] for x, n in ((q, n_head), (k_new, n_kv), (v_new, n_kv)))
    vn = o.cast_like(vn, kn)
    scale = head_dim ** -0.5
    if state.fixed:
        if "kw" not in state:                                   # fp32 prompt rows (some graphs) -> fp16 copies, as the decode rows
            state._alloc(n_kv, head_dim, "float16" if str(kn.dtype).endswith("float32") else kn.dtype)
        out = fixed_attend(o, k, state, qh, kn, vn, k.positions(pos), scale, allow)
    else:
        out = growing_attend(o, k, state, qh, kn, vn, scale, allow)
    return o.cast_like(head_join(o, out[0]), q)


# ------------------------------------------------------------------ the circular (growing) store: a mapping + "_tqfmt" (kbits, vbits, sink, window, ring rows)
def circular_alloc(k, st, *, cap: int, n_kv: int, head_dim: int, cfg, margin: int, like=None) -> int:
    """the arrays of a fresh circular store (ring = window + margin rows, 0 without a window; one junk sink row); returns the ring rows"""
    kbits, vbits, sink, window = cfg
    nrm = window + margin if window > 0 else 0
    alloc_arrays(k, st, cap=cap, n_kv=n_kv, head_dim=head_dim, kbits=kbits, vbits=vbits, sink_rows=sink + 1, ring_rows=nrm, dtype="float16", like=like)
    st["_tqfmt"] = (kbits, vbits, sink, window, nrm)
    st[_name(k, "hi")] = 0
    st.setdefault("n", 0)
    return nrm


def rotated(o, k, x, n: int, head_dim: int):
    """raw rows [T, n * head_dim] -> fp32 rotated [n, T, head_dim]"""
    return k.rot(o.cast(head_split(o, x, n, head_dim), "float32"))


def _unrotated_rows(o, k, a):
    """rotated [n_head, T, D] -> fp32 [T, n_head * D]"""
    return head_join(o, k.unrot(o.cast(a, "float32")))


def _prepare(o, k, st, need: int, n0: int, page_ceil) -> None:
    grow(o, k, st, need, page_ceil)
    ring_fix(o, k, st, n0, st[_name(k, "hi")])
    st[_name(k, "hi")] = n0


def circular_attend(o, k, st, q, k_new, v_new, n0: int, *, n_head: int, n_kv: int, head_dim: int, op, scale, pos, bias, bias_pf,
                    page: int, page_ceil, chunk_min: int, chunk_bytes: int):
    """q [T, n_head * hd], k_new / v_new [T, n_kv * hd] raw (post-rope) -> fp32 [T, n_head * hd]; writes rows [n0, n0 + T). Decode / verify rows go to the
    device path (device positions and length, graph-capturable) when the kit has it, else to the host-length decode `op`; prompt rows to host_rows."""
    T = q.shape[0]
    _, _, sink, window = k.fmt(st)
    sc = float(scale) if scale is not None else head_dim ** -0.5
    captured = k.capturing()
    decode = decode_rows(n_head, n_kv, T, window)
    if decode and k.device_ok(st, q):
        if not captured:
            _prepare(o, k, st, n0 + T, n0, page_ceil)
        p = k.device_positions(q, pos, T)
        if p is None:
            if captured:
                raise RuntimeError("tq_static: a captured TQ step needs the device positions")
            p = o.arange_like(T, q) + n0
        out = device_rows(o, k, st, head_split(o, q, n_head, head_dim)[None], k_new, v_new, p, sc, **({} if bias is None else {"bias": bias}))
        if not captured:
            st[_name(k, "hi")] = n0 + T
        return o.cast(head_join(o, out[0]), "float32")
    if captured:
        raise RuntimeError("tq_static: only decode / verify rows (T <= 8) on the device path can be captured")
    if bias is not None and T <= DECODE_ROWS:
        raise RuntimeError("tq_static: rel-bias attention needs the device decode path (native TQ kernels)")
    _prepare(o, k, st, n0 + T, n0, page_ceil)

    def host_decode(qh, L, ring):
        kb, vb = k.fmt(st)[:2]
        n = min(sink, L)
        a = lambda name: st[_name(k, name)]
        return op(qh, (a("kw"), a("ks")), (a("vw"), a("vs")), (a("sk")[:, :, :n], a("sv")[:, :, :n]), ring, length=L, scale=sc, window=window,
                  sink_n=sink, kbits=kb, vbits=vb)

    a, is_rotated = host_rows(o, k, st, q, k_new, v_new, n0, n_head=n_head, n_kv=n_kv, head_dim=head_dim, scale=sc,
                              decode=host_decode if decode else None, bias_pf=bias_pf, chunk_min=chunk_min, chunk_bytes=chunk_bytes, page=page)
    return _unrotated_rows(o, k, a) if is_rotated else o.cast(head_join(o, a[0]), "float32")


def circular_attend_blocks(o, k, st, q, k_new, v_new, n0: int, allow, *, n_head: int, n_kv: int, head_dim: int, scale, page_ceil):
    """decode / verify rows (T <= 8) under a QSA block-top-k allow (PoolRows): the new rows are written, then only the allowed rows (selected
    blocks + tail block) are gathered from pool / sink / ring at the stored precision and attended. Fixed shapes, no host sync (graph-capturable on
    the device-position path)."""
    T = q.shape[0]
    window = k.fmt(st)[3]
    sc = float(scale) if scale is not None else head_dim ** -0.5
    captured = k.capturing()
    top_p, valid_p, p, r, stail = sparse_parts(o, allow, T)
    p = o.cast(o.to(p, o.device_of(q)), "int64")
    if not captured:
        end = host_pos(p, -1) + 1
        _prepare(o, k, st, end, n0, page_ceil)
    if k.device_ok(st, q):
        k.write_rows(st, k_new, v_new, p)
    elif captured:
        raise RuntimeError("tq_static: a captured TQ step needs the device-length path (native TQ kernels)")
    else:
        write_at(o, k, st, rotated(o, k, k_new, n_kv, head_dim), rotated(o, k, v_new, n_kv, head_dim), p)
    tail0 = (p - (p % r)) if stail else (p - ((p + 1) % r) + 1)
    a = attend_blocks(o, k, st, rotated(o, k, q, n_head, head_dim), blocks=o.cast(top_p, "int64"), block_ok=o.cast(valid_p, "bool"), tail0=tail0,
                      r=r, p=p, window=window, scale=sc)
    if not captured:
        st[_name(k, "hi")] = end
    return _unrotated_rows(o, k, a)


def circular_attend_masked(o, k, st, q, k_new, v_new, n0: int, allow, *, n_head: int, n_kv: int, head_dim: int, scale, page: int, page_ceil,
                           chunk_bytes: int):
    """T > 8 rows under a QSA allow (dense bool mask [T, n0 + T] / BlockRows / RowIndexAllow via to_dense_mask)"""
    T = q.shape[0]
    sc = float(scale) if scale is not None else head_dim ** -0.5
    dev = o.device_of(q)
    _prepare(o, k, st, n0 + T, n0, page_ceil)
    if hasattr(allow, "chunk_mask"):
        mask = allow
    else:
        mask = o.cast(allow.to_dense_mask(n0 + T, dev) if hasattr(allow, "to_dense_mask") else o.to(allow, dev), "bool")
    kr, vr = rotated(o, k, k_new, n_kv, head_dim), rotated(o, k, v_new, n_kv, head_dim)
    a = prefill_chunked(o, k, st, o.cast(rotated(o, k, q, n_head, head_dim), "float16"), o.cast(kr, "float16"), o.cast(vr, "float16"), n0,
                        n_head=n_head, n_kv=n_kv, head_dim=head_dim, scale=sc, chunk_bytes=chunk_bytes, page=page, mask=mask)
    write(o, k, st, kr, vr, n0)
    return _unrotated_rows(o, k, a)


# ------------------------------------------------------------------ state objects
class GrowingStore:
    """growing graph state over one cache object (B = 1, n_kv heads) that owns its rows: offset, nbytes, empty(), fork(), trim(n). `n` = live rows."""
    fixed = False
    kit = None

    def __init__(self, spec: dict, cfg: dict, cache):
        self.spec, self.cfg, self.c = dict(spec), dict(cfg), cache

    def attend(self, q, k_new, v_new, pos=None, *, n_head: int, n_kv: int, head_dim: int, allow=None):
        return gqa_attend(self.kit.o, self.kit, q, k_new, v_new, pos, n_head=n_head, n_kv=n_kv, head_dim=head_dim, state=self, allow=allow)

    @property
    def n(self) -> int:
        return int(self.c.offset)

    @property
    def nbytes(self) -> int:
        return int(self.c.nbytes) if not self.c.empty() else 0

    def fork(self):
        return type(self)(self.spec, self.cfg, self.c.fork())

    def __deepcopy__(self, memo):
        c = self.fork()
        memo[id(self)] = c
        return c

    def trim_to(self, n: int) -> None:
        if self.c.offset > n:
            self.c.trim(self.c.offset - int(n))


class FixedStore(GrowingRows, dict):
    """Fixed-shape TurboQuant GQA state (safe inside a compiled step): capT pool rows (whole 32-key tiles + one spare), sink + 1 sink rows, a
    circular fp16 ring of R = window + margin rows, n = live rows int32 [1]. Every row goes to the pool; kernels read the
    pool only for keys [S, T0) and the fp16 copies for the rest, so rows past n (a rejected verify tail) are never read."""
    fixed = True
    grows = (("ks", 2), ("vs", 2), ("vw", 2), ("kw", 2))                # the pool; sink and ring have one size for every capacity
    ops = property(lambda self: self.kit.o)

    def __init__(self, k, cap: int, spec: dict, cfg: dict, margin: int):
        super().__init__()
        self._set_cap(cap)
        self.kit, self.spec, self.cfg = k, dict(spec), dict(cfg)
        self.margin = int(margin)
        self.R = int(cfg["window"]) + self.margin
        self.NS = int(cfg["sink"]) + 1                          # + the junk row write_at sends rows past the sink to
        self.live = None
        self._sh = None

    @staticmethod
    def _pool_rows(cap: int) -> int:
        return (cap + 31) // 32 * 32 + 32                       # + one spare tile: a verify tail at the last row never runs past the pool

    capT = property(lambda self: self._pool_rows(self.cap))

    def _words_per_row(self, name: str) -> int:
        return 32 if name == "kw" and self.kit.tiled_k else 1   # tiled K words: one row of the buffer holds 32 positions

    def buf_rows(self, name, cap):
        return self._pool_rows(cap) // self._words_per_row(name)

    def cap_of(self, name, rows):
        return rows * self._words_per_row(name) - 32

    def _alloc(self, n_kv: int, head_dim: int, dtype) -> None:
        alloc_arrays(self.kit, self, cap=self.capT, n_kv=n_kv, head_dim=head_dim, kbits=self.cfg["kbits"], vbits=self.cfg["vbits"],
                     sink_rows=self.NS, ring_rows=self.R, dtype=dtype)
        self["n"] = self.kit.int_rows([0])
        self["hi"] = self.kit.int_rows([0])                     # the furthest position written before a rewind: the ring holds none below hi - R

    def attend(self, q, k_new, v_new, pos=None, *, n_head: int, n_kv: int, head_dim: int, allow=None):
        return gqa_attend(self.kit.o, self.kit, q, k_new, v_new, pos, n_head=n_head, n_kv=n_kv, head_dim=head_dim, state=self, allow=allow)

    def rewind(self, n_new: int) -> None:
        """back to n_new live rows (spec rejection), no array work while every window row is still in the ring (rows written past n_new overwrote the
        oldest ones: `hi` keeps how far); a deeper rewind refills the ring from the pool"""
        if "kw" in self and (n := int(self["n"].item())) > n_new:
            hi = max(n, int(self["hi"].item()))
            if hi - n_new > self.margin:
                ring_fix(self.kit.o, self.kit, self, int(n_new), hi)
                hi = n_new
            self["n"], self["hi"] = self.kit.int_rows([n_new]), self.kit.int_rows([hi])

    def bind(self):
        """the shell cache over the current buffers (the fused decode kernels read them there)"""
        sh = self.shell()
        sh.kq, sh.vq = (self["kw"], self["ks"]), (self["vw"], self["vs"])
        sh.sk, sh.sv, sh.rk, sh.rv = self["sk"], self["sv"], self["rk"], self["rv"]
        return sh

    def unbind(self) -> None:
        sh = self.shell()
        sh.kq = sh.vq = sh.sk = sh.sv = sh.rk = sh.rv = None

    def shell(self):
        """a cache object over this state's buffers (attributes set by the caller); reused across calls"""
        if self._sh is None:
            self._sh = self.kit.cache(self.cfg)
        return self._sh

    @property
    def nbytes(self) -> int:
        return sum(int(v.nbytes) for v in self.values())

