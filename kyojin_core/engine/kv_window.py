"""The growing tiered KV store written once over an OpTable `o` (graph/ops.py): a quantized pool of every row next to the first `sink` rows and the
newest rows kept unquantized. Append, capacity growth, rollback (with window refill from the pool), fork, snapshot and the dense windowed attention
live here; pool formats and fused kernels stay with the backend's cache classes. Rows are [..., N, D], pool arrays grow along axis 2."""
from __future__ import annotations

import copy


def sink_append(o, old, new, prev: int, sink: int):
    """the sink after rows `new` were written at position `prev`: the rows of positions < sink are kept"""
    if prev >= sink:
        return old
    part = new[..., :min(sink - prev, new.shape[-2]), :]
    return part if old is None else o.concat([old, part], -2)


def ring_append(o, old, new, cap: int):
    """the right-aligned ring after appending `new`: the newest `cap` rows (cap 0 = no ring)"""
    if cap <= 0:
        return old
    ring = new if old is None else o.concat([old, new], -2)
    return ring[..., -cap:, :]


def grown(o, pools, fresh, rows: int | None = None, added: int = 1):
    """pool arrays with capacity added: the first `rows` rows of each (None = all of it) followed by the fresh ones. `added` = the rows the fresh
    arrays hold: an array that packs several rows per entry of axis 2 (tiled words) is cut in the same proportion."""
    return tuple(o.concat([a if rows is None else a[:, :, :rows * b.shape[2] // added], b], 2) for a, b in zip(pools, fresh))


def _own(o, t):
    """an independent handle on an array (or a tuple of arrays): a copy where the library writes in place, else shared until one side writes"""
    if t is None:
        return None
    return tuple(o.own_copy(x[...]) for x in t) if isinstance(t, tuple) else o.own_copy(t[...])


class TieredStore:
    """a cache object with `offset`, sink arrays SINKS and right-aligned ring arrays RINGS (one entry per stored stream: keys, values).
    A subclass sets `o`, `window`, `sink_rows`; `refill(lo, hi)` (one array per stream, None = the reader needs no refill) rebuilds ring rows
    from the pool."""
    o = None
    offset: int
    window: int
    sink_rows: int
    SINKS, RINGS = ("sk", "sv"), ("rk", "rv")
    refill = None

    def overlay_append(self, streams, prev: int, margin: int) -> None:
        cap = self.window + margin if self.window > 0 else 0
        for s, r, x in zip(self.SINKS, self.RINGS, streams):
            setattr(self, s, sink_append(self.o, getattr(self, s), x, prev, self.sink_rows))
            setattr(self, r, ring_append(self.o, getattr(self, r), x, cap))

    def is_trimmable(self):
        return True

    def trim(self, n):
        """Drop the last n rows (speculative rollback). The ring keeps spare rows, so a rollback within them keeps the window exact; a deeper one
        refills the missing window rows from the pool (lossy, still correct)."""
        n = min(self.offset, n)
        if n == 0:
            return 0
        self.offset -= n
        for s in self.SINKS:
            t = getattr(self, s)
            if t is not None and t.shape[-2] > self.offset:
                setattr(self, s, t[..., :self.offset, :])
        if getattr(self, self.RINGS[0]) is not None:
            keep = max(getattr(self, self.RINGS[0]).shape[-2] - n, 0)
            for r in self.RINGS:
                setattr(self, r, getattr(self, r)[..., :keep, :])
            need = min(self.window, self.offset)                # the ring may hold more than the window: refill only below the window
            if keep < need and self.refill is not None:
                for r, rows in zip(self.RINGS, self.refill(self.offset - need, self.offset - keep)):
                    setattr(self, r, rows if keep == 0 else self.o.concat([rows, getattr(self, r)], -2))
        return n


class TieredCache(TieredStore):
    """the K / V store: pool arrays `kq` / `vq` (tuples, format of the subclass) + sinks + ring.
    Subclass hooks: _fresh_pool(keys, values, rows) -> (kq, vq) for rows like these, on their device, _cap(), _write_pool(prev, keys, values), _deq_rows(lo, hi),
    _pool_state() (pool arrays in row layout cut to `offset`), _load_pool(arrays), _pool_scores(q, L, rep) = q against the pool keys [0, L),
    _pool_pv(p, L, rep) = p @ the pool values [0, L) (rep > 1: q / p carry a query-group axis before the rows)."""
    step = 256
    ROW_ALIGN = 1                                               # rows of the smallest unit the pool can be cut at
    NPOOL = 0                                                   # leading entries of `state` that grow with the context
    OVERLAY = ("sk", "sv", "rk", "rv")

    def __init__(self, kbits: int, vbits: int, sink: int, window: int, margin: int, f32: bool = False):
        self.f32 = f32                                          # scores / softmax / P @ V in fp32; False = in the query dtype
        self.kbits, self.vbits = kbits, vbits
        self.sink, self.window, self.margin = sink, window, margin
        self._reset()

    def _reset(self) -> None:
        self.kq = self.vq = None
        self.offset = 0
        self.sk = self.sv = self.rk = self.rv = None
        self._src = None                                        # the last appended rows as the pool stores them, when they differ from _chunk
        self._prev = self._chunk = None                         # (rk, rv, prev offset) before the last append and its rows, for the chunk attention

    @property
    def sink_rows(self):
        return self.sink

    def refill(self, lo, hi):
        return self._deq_rows(lo, hi)

    def _alloc(self, keys, values, n: int) -> None:
        """room for n more rows, in whole steps; the rows past `offset` of the old arrays are dropped"""
        rows = (self.step + n - 1) // self.step * self.step
        fresh = self._fresh_pool(keys, values, rows)
        if self.kq is not None:
            live = -(-self.offset // self.ROW_ALIGN) * self.ROW_ALIGN if self.offset % self.step else None
            fresh = tuple(grown(self.o, a, b, live, rows) for a, b in zip((self.kq, self.vq), fresh))
        self.kq, self.vq = fresh

    def append(self, keys, values) -> None:
        n, prev = keys.shape[2], self.offset
        if self.kq is None or prev + n > self._cap():
            self._alloc(keys, values, n)
        self.offset += n
        self._write_pool(prev, keys, values)
        self._prev = (self.rk, self.rv, prev)
        self._chunk = (keys, values)
        self.overlay_append((keys, values), prev, self.margin)

    def update_and_fetch(self, keys, values):
        """append under the name mlx-lm calls it by; the attention reads the cache itself"""
        self.append(keys, values)
        return self, self

    def tail_rows(self) -> tuple:
        """(k, v) of the newest unquantized rows: the ring as it was before the last append + the rows of that append (every one of its rows still
        finds its window), or the ring alone after a restore"""
        if self._prev is None:
            return self.rk, self.rv
        return tuple(c if r is None else self.o.concat([r, c], -2) for r, c in zip(self._prev[:2], self._chunk))

    def attend(self, queries, scale: float):
        """queries [B, Hq, T, D] = the last T rows, any T: row p reads the keys (p - window, p] and the sinks from the unquantized rows, every other
        key <= p from the pool, one softmax over all of them"""
        o, L, win = self.o, self.offset, self.window
        B, Hq, T, D = queries.shape
        Hk = self.kq[0].shape[1]
        rep = Hq // Hk
        q = (o.cast(queries, "float32") if self.f32 else queries) * scale
        q = q.reshape(B, Hk, rep, T, D) if rep > 1 else q
        near = lambda x: o.cast_like(x[..., None, :, :] if rep > 1 else x, q)
        dev = o.device_of(q)
        s = self._pool_scores(q, L, rep)
        S, c0 = min(self.sink, L), L
        pos = o.arange(L - T, L, dev)[:, None]                  # absolute position of each query row
        fk, fv = self.tail_rows() if win > 0 else (None, None)
        if fk is not None:
            n = fk.shape[-2]
            c0 = max(S, L - n)                                  # first position of the unquantized tail (positions below S are sinks)
            fk, fv = (near(x[..., c0 - (L - n):, :]) for x in (fk, fv))
        parts = []
        if S > 0:
            parts.append(q @ near(self.sk[..., :S, :]).swapaxes(-1, -2))
        if c0 > S:
            parts.append(s[..., S:c0])
        if c0 < L:
            inwin = o.arange(c0, L, dev)[None, :] > pos - win
            parts.append(o.where(inwin, q @ fk.swapaxes(-1, -2), s[..., c0:L]))
        s = o.concat(parts, -1) if len(parts) > 1 else parts[0]
        s = o.where(o.arange(0, L, dev)[None, :] <= pos, s, o.xp.finfo(s.dtype).min)
        p = o.softmax(s, -1)
        if S == 0 and c0 == L:
            out = self._pool_pv(p, L, rep)
        else:
            pq = [o.zeros_like(p[..., :S])] if S > 0 else []    # the pool's share: 0 where the unquantized row serves
            out = None
            if c0 > S:
                pq.append(p[..., S:c0])
            if c0 < L:
                pt = p[..., c0:]
                pq.append(o.where(inwin, o.zeros_like(pt), pt))
                out = o.cast(o.where(inwin, pt, o.zeros_like(pt)) @ fv, "float32")
            oq = o.cast(self._pool_pv(o.concat(pq, -1) if len(pq) > 1 else pq[0], L, rep), "float32")
            out = oq if out is None else oq + out
            if S > 0:
                out = out + o.cast(p[..., :S] @ near(self.sv[..., :S, :]), "float32")
        out = o.cast_like(out, queries)
        return out.reshape(B, Hq, T, D) if rep > 1 else out

    def fork(self):
        """Independent copy (shared-prefix fork)"""
        c = copy.copy(self)
        c._reset()
        for a in ("kq", "vq", *self.OVERLAY):
            setattr(c, a, _own(self.o, getattr(self, a)))
        c.offset = self.offset
        return c

    def empty(self):
        return self.kq is None

    @property
    def nbytes(self):
        n = sum(a.nbytes for t in (self.kq, self.vq) if t is not None for a in t)
        return n + sum(a.nbytes for a in (getattr(self, x) for x in self.OVERLAY) if a is not None)

    @property
    def state(self):
        """[pool arrays cut to `offset` rows, sink k, sink v, ring k, ring v] (None = absent); [] when empty. The sink and ring are part of the
        state: a restored cache attends bit for bit like the one that was saved."""
        if self.kq is None:
            return []
        return [*self._pool_state(), *(getattr(self, x) for x in self.OVERLAY)]

    @state.setter
    def state(self, v):
        if not v:
            self._reset()
            return
        self._load_pool(v[:self.NPOOL])
        for a, t in zip(self.OVERLAY, v[self.NPOOL:]):
            setattr(self, a, t)
        self.offset = v[0].shape[2]
        self._prev = self._chunk = None
