"""Packed KV slots written once over an OpTable (graph/ops.get_ops): growth, append, lazy grid check, rewind, copy and segmented snapshot of the compressed
KV pool and index keys. A backend subclass supplies the codec, the dense-mirror kit and `ops` (ext/mlx/fp4pool: fp4pack + depthflat).

The vendor model rounds every pooled KV row (blocks of 16, e4m3 scale) and every index key (blocks of 32, power-of-two scale) to the fp4 grid before it enters
the cache, so the values are exactly representable in 4.5 / 4.25 bits. `PackedDsCache` keeps `compress` and `keys` as `PackedSlots`: a list of per-layer
entries stored as (codes, scales) that reads back, on `slots[l]` / iteration, as the dense fp16 array the readers (prefill, ced, dsv4_core, spec, kvdisk
checkpoints) already expect, and packs again on `slots[l] = dense`. Reads are bit-identical to the dense cache by construction; a write whose rows are NOT on the
grid (checked on every write) keeps that layer dense instead of rounding it, so the cache can never lose a bit.

Segments (SEG = 8192 rows): a prefix snapshot (`rows.snapshot`) stops aliasing the live buffer. An alias makes the live session's next append copy the
whole capacity-sized buffer (the buffer is shared, so the slice update cannot run in place) and pins that buffer in the snapshot, so a snapshot costs O(rows) bytes and
the copy grows with the depth. With segments of N = SEG rows the rows already full (every N rows) are copied out ONCE into immutable segments that every later snapshot of the
session, and every session forked from one, shares by identity; a snapshot adds the segments completed since the last one plus a copy of the open tail (< N rows).
The live `_Pk` keeps its single contiguous `codes` / `scales`, so every kernel (dsa_attend.attend_packed, fuse_index, dsa_decode.scores_packed) binds the same one buffer
as without segments; segments exist only in snapshots (`SegSnapPk`, held by the `Seg*Slots` classes) and a fork thaws one into a private contiguous buffer.

Lazy grid check (LAZY_POOL, LAZY_KEYS): the on-grid check of a pool append (`_try_pack`: pack, unpack, array_equal, read back) is a host sync, so it moves to
a lazy bool and is resolved at the next read / append / snapshot of the layer (`_settle`). The appended rows are written into the dense mirror as they were written, so
every read is exact before the verdict; a layer whose check comes back off the grid goes dense exactly as the checked append makes it. Without the depthflat mirror
the checked append runs (the lazy path needs an existing mirror).

A pending layer (`ok` not None) may not be copied, thawed into a segment or snapshotted: `copy`, `segment_snapshot` and `raw` resolve it first, because the codes hold
the round trip's bits, not necessarily the rows the layer reads back.

Readers that must not unpack: `serve.backends.arrays_of` (state evaluation) reads `raw_arrays()`, `spec.shell` / `spec.copy_layer` and `rows.fork` use `copy()` / `raw` /
`raw_set`."""
from __future__ import annotations

import itertools
import math
import threading

from kyojin_core.graph.ops import get_ops

_PK_GEN = itertools.count(1)
_MEMO_TLS = threading.local()


def _next_gen() -> int:
    return next(_PK_GEN)


def enter_dense_memo() -> None:
    _MEMO_TLS.depth = getattr(_MEMO_TLS, "depth", 0) + 1


def exit_dense_memo() -> int:
    d = max(0, getattr(_MEMO_TLS, "depth", 0) - 1)
    _MEMO_TLS.depth = d
    return d


def dense_memo_active() -> bool:
    return getattr(_MEMO_TLS, "depth", 0) > 0

SEG = 8192                                         # rows per immutable snapshot segment
MEMO_BYTES = 8 * 2 ** 20       # a layer whose dense rows fit this stays unpacked in memory after its first read (0 = always packed)
HITS = {"seal": 0, "snap": 0, "thaw": 0, "reset": 0,                               # segments copied out / segmented snapshots taken / snapshot layers thawed / seal restarts
        "lazy": 0, "settle": 0, "settle_dense": 0,                                 # deferred grid checks taken / resolved / resolved off the grid (pf_pool_lazy)
        "tail_fast": 0, "tail_check": 0, "tail_dense": 0}                                      # tiny dense tail appends, batch checks, off-grid dense conversions
FLOATS = ("float16", "bfloat16", "float32")


class _Pk:
    """One layer: codes uint8 [B, cap, D / 2], scales uint8 [B, cap, D / block], n valid rows, the dtype of the rows it replaces."""
    __slots__ = ("codes", "scales", "n", "dtype", "memo", "mirror", "mn", "segs", "sealed", "sr", "sb", "ok", "owned", "tail", "tn", "gen")

    def __init__(self, codes, scales, n, dtype):
        self.codes, self.scales, self.n, self.dtype = codes, scales, n, dtype
        self.gen = _next_gen()                              # monotonic write/rewind generation: invalidates memos across in-place MLX slice updates
        self.tail, self.tn = None, 0                        # tiny dense tail of T=1 appends awaiting the batch on-grid verdict (see append_rows_tail)
        self.sb = 0                                         # bytes of the sealed segments (they stay resident in the live session while any snapshot or hit shares them)
        self.segs, self.sealed, self.sr = None, 0, 0        # SEG: tuple of immutable (codes, scales) segments of `sr` rows covering rows [0, sealed) (copies, never views of codes)
        self.memo = None                                    # dense rows of a short layer (speed); long layers stay packed at rest
        self.mirror, self.mn = None, 0                      # depthflat: dense buffer [B, cap, D], first `mn` rows valid (see depthflat.mirror_read)
        self.ok = None                                      # pf_pool_lazy: lazy bool, "every row appended since the last settle is on the grid"; the mirror holds the written rows themselves

    def moved(self, codes, scales) -> "_Pk":
        """This layer on other code buffers that hold the same n rows: every side state (dense mirror, memo, sealed segments, deferred check, tail) goes along."""
        e = _Pk(codes, scales, self.n, self.dtype)
        for name in ("memo", "mirror", "mn", "segs", "sealed", "sr", "sb", "ok", "tail", "tn"):
            setattr(e, name, getattr(self, name))
        return e


class PackedView:
    """A packed pool layer handed to the decode attention without unpacking (`PackedSlots.lazy`): codes uint8 [1, cap, D / 2], scales
    uint8 [1, cap, D / block], n valid rows (the readable bound; `stride` is the capacity of the code buffers). Supports the slices the vendor code takes
    (`[:batch, :n]`), `.shape`, and `.dense()` for every reader that needs the fp16 rows."""
    __slots__ = ("codes", "scales", "n", "dtype", "D", "owner", "block", "e4m3", "forced_packed", "slots", "gen")

    def __init__(self, codes, scales, n, dtype, owner=None, block=16, e4m3=True, forced_packed=False, *, slots, gen: int = 0):
        self.codes, self.scales, self.n, self.dtype, self.D = codes, scales, n, dtype, codes.shape[-1] * 2
        self.owner = owner                                  # (slots, _Pk) the view was cut from: its dense mirror serves `.dense()` (depthflat)
        self.slots = slots                                  # the PackedSlots class whose codec / mirror read this layer
        self.block, self.e4m3 = block, e4m3                  # the codec of the layer (pool 16 / e4m3, index keys 32 / ue8m0)
        self.forced_packed = forced_packed                   # True: packed readers take the codes  (compressed MlaDsa pool)
        self.gen = int(gen)                                 # _Pk.gen snapshot at view creation (0 = untracked, never memoized)

    @property
    def shape(self):
        return (1, self.n, self.D)

    def __getitem__(self, key):
        if isinstance(key, tuple) and len(key) == 2 and all(isinstance(k, slice) for k in key) and key[0].stop in (None, 1) and key[1].start in (None, 0):
            return PackedView(self.codes, self.scales, self.n if key[1].stop is None else min(self.n, key[1].stop), self.dtype, self.owner,
                              self.block, self.e4m3, self.forced_packed, slots=self.slots, gen=self.gen)
        return self.dense()[key]

    def dense(self):
        if self.owner is not None:
            M = self.slots.mirrors()
            d = M.mirror_read(*self.owner)                          # rows < self.n never change (append-only): a view older than the owner's n slices the mirror
            if d is not None and d.shape[1] >= self.n:
                M.HITS["view"] += 1
                return d[:, :self.n]
        return self.slots.codec.unpack(self.codes[:, :self.n], self.scales[:, :self.n], self.block, self.e4m3, self.dtype)


class PackedSlots(list):
    BLOCK = 16
    E4M3 = True
    STEP = 256
    TAIL_ROWS = 0                                           # >0: T=1 appends keep a tiny dense tail of this many rows and check the pack in one batch at the boundary
    MIRROR = True                                           # False: reads unpack transiently, no dense mirror kept (compressed caches: MlaDsaCache)
    lazy = False                                            # True: a long packed layer reads back as a PackedView (pool only; set around the decode attention core)
    defer_dense = False                                     # True (around a tail flush): `append_rows` does not read the layer back dense, so no mirror is built or grown

    ops = ""                                                # the OpTable of the layer arrays (graph/ops.get_ops)
    codec = None                                            # pack(x, block, e4m3) -> (codes, scales); unpack(codes, scales, block, e4m3, dtype); round_trip = both

    @staticmethod
    def mirrors():
        """the dense-mirror kit: mirror_read(slots, e), capacity(rows, step), MIRROR_BYTES, SLACK_SHIFT, HITS"""
        raise NotImplementedError

    @property
    def o(self):
        return get_ops(self.ops)

    @property
    def seg_rows(self) -> int:
        return SEG

    @property
    def memo_bytes(self) -> int:
        return MEMO_BYTES

    def __init__(self, items=()):
        super().__init__()
        for v in items:
            super().append(self._enc(v))

    # ------------------------------------------------------------ codec
    def _try_pack(self, v):
        codes, scales, rt = self.codec.round_trip(v, self.BLOCK, self.E4M3)
        ok = bool((rt == v).all())
        return (codes, scales) if ok else None

    def _repack(self, v, packed):
        """(codes, scales) of rows that come with `packed`, the form their fake quant gave them in the same launch: the bytes of the checked pack, with no read
        on the host. A block that the re-pack does not give back (a subnormal scale can round twice) takes the carried form, chosen on the device."""
        codes, scales, rt = self.codec.round_trip(v, self.BLOCK, self.E4M3)
        o, blocks = self.o, (*scales.shape, self.BLOCK // 2)
        ok = (rt == v).reshape(*scales.shape, self.BLOCK).all(-1)
        codes = o.where(ok[..., None], codes.reshape(blocks), packed[0].reshape(blocks)).reshape(codes.shape)
        return codes, o.where(ok, scales, packed[1])

    def _enc(self, v, packed=None):
        """packed: see `_repack`"""
        if v is None or isinstance(v, _Pk):
            return v
        if 0 in v.shape:
            return None
        if v.shape[-1] % self.BLOCK or self.o.dtype_of(v) not in FLOATS:
            return v
        p = self._try_pack(v) if packed is None else self._repack(v, packed)
        return v if p is None else _Pk(p[0], p[1], v.shape[1], v.dtype)

    lazy_check = False                                      # PoolSlots: True while pf_pool_lazy is on

    def _settle(self, i) -> None:
        """Resolve the deferred grid check of layer i (pf_pool_lazy). On the grid: nothing to do (the codes are right). Off the grid: the layer goes dense, as the
        checked append would have made it: the mirror holds the rows exactly as they were written, so it is that dense layer."""
        e = list.__getitem__(self, i)
        if not isinstance(e, _Pk):
            return
        if e.ok is not None:
            ok, e.ok = e.ok, None
            HITS["settle"] += 1
            if not bool(ok):
                HITS["settle_dense"] += 1
                list.__setitem__(self, i, e.mirror[:, :e.n])
                return
        if e.tn:
            self._flush_tail(i)

    def _flush_tail(self, i) -> None:
        """Verify the tiny dense tail of MlaDsa T=1 appends against the codes in one batch (one host sync per TAIL_ROWS rows). On the grid: drop the tail;
        off the grid: rebuild the exact dense layer (unpacked prefix + written tail rows) so a late append is never rounded."""
        e = list.__getitem__(self, i)
        if not isinstance(e, _Pk) or not e.tn:
            return
        tn, tail = e.tn, e.tail
        assert tail is not None
        e.tn, e.tail = 0, None
        start = e.n - tn
        HITS["tail_check"] += 1
        rt = self.codec.unpack(e.codes[:, start:e.n], e.scales[:, start:e.n], self.BLOCK, self.E4M3, e.dtype)
        vals = tail[:, :tn]
        if bool((rt == vals).all()):
            return
        HITS["tail_dense"] += 1
        pre = self.codec.unpack(e.codes[:, :start], e.scales[:, :start], self.BLOCK, self.E4M3, e.dtype) if start else None
        list.__setitem__(self, i, self.o.concat([pre, vals], 1) if pre is not None else vals)
        e.memo = None

    def _settle_all(self) -> None:
        for i in range(len(self)):
            self._settle(i)

    def _dec(self, e, i=None):
        if isinstance(e, _Pk):
            if e.ok is not None:                            # a pending layer is read through its mirror only (exact rows); anything else needs the verdict first
                if self.MIRROR and e.mirror is not None and e.mn == e.n and not self.lazy:
                    return e.mirror[:, :e.n]
                i = self._index_of(e) if i is None else i
                self._settle(i)
                return self._dec(list.__getitem__(self, i), i)
            if e.memo is not None:
                return e.memo
            if self.lazy and e.dtype == self.o.dtype("float16") and e.codes.shape[0] == 1 and e.n * e.codes.shape[2] * 4 > self.memo_bytes:
                return PackedView(e.codes, e.scales, e.n, e.dtype, (self, e), self.BLOCK, self.E4M3, slots=type(self), gen=e.gen)
            if self.MIRROR:
                d = self.mirrors().mirror_read(self, e)
                if d is not None:
                    return d
            d = self.codec.unpack(e.codes[:, :e.n], e.scales[:, :e.n], self.BLOCK, self.E4M3, e.dtype)
            if math.prod(d.shape) * 2 <= self.memo_bytes:
                e.memo = d
            return d
        return e

    def _index_of(self, e) -> int:
        for j, x in enumerate(list.__iter__(self)):
            if x is e:
                return j
        raise ValueError("entry not in slots")

    # ------------------------------------------------------------ list API (dense view)
    def __getitem__(self, i):
        if isinstance(i, slice):
            return [self._dec(e) for e in super().__getitem__(i)]
        return self._dec(super().__getitem__(i), i if i >= 0 else len(self) + i)

    def __iter__(self):
        for e in list.__iter__(self):
            yield self._dec(e)

    def __setitem__(self, i, v):
        if isinstance(i, slice):
            super().__setitem__(i, [self._enc(x) for x in v])
        else:
            super().__setitem__(i, self._enc(v))

    # ------------------------------------------------------------ packed access
    def raw(self, i):
        self._settle(i if i >= 0 else len(self) + i)
        return list.__getitem__(self, i)

    def raw_get(self, slot: int):
        """The raw stored slab, without settling a pending tail / verdict (RawSlotStore; the hot append / read path)."""
        return list.__getitem__(self, slot)

    def raw_set(self, slot: int, value) -> None:
        """Write an already-stored slab into `slot` without invoking `_enc` (RawSlotStore)."""
        list.__setitem__(self, slot, value)

    def rewind(self, slot: int, keep: int) -> None:
        """Truncate `slot` logically to at most `keep` rows in O(1), keeping capacity and bypassing `_enc`."""
        raw = self.raw_get(slot)
        if raw is None:
            return
        if isinstance(raw, _Pk):
            keep = min(keep, raw.n)
            if keep <= 0:
                list.__setitem__(self, slot, None)
                return
            codes, scales = raw.codes, raw.scales                 # keep the code capacity (no view shrink): the next append writes in place without a reallocation
            new = _Pk(codes, scales, keep, raw.dtype)
            if raw.segs and keep >= raw.sealed:
                new.segs, new.sealed, new.sr, new.sb = raw.segs, raw.sealed, raw.sr, raw.sb
            list.__setitem__(self, slot, new)
            return
        if self.o.is_tensor(raw):
            self.raw_set(slot, raw[:, :keep] if keep > 0 else None)

    def raw_arrays(self) -> list:
        """Arrays that hold the state, for evaluation. A pending layer adds its deferred verdict: it is evaluated with the codes, no host read."""
        out = []
        for e in list.__iter__(self):
            if isinstance(e, SegSnapPk):
                out += e.arrays()
            elif isinstance(e, _Pk):
                out += [e.codes[:, :e.n], e.scales[:, :e.n]]
                if e.ok is not None:
                    out.append(e.ok)
                if e.tail is not None:
                    out.append(e.tail)
            elif e is not None:
                out.append(e)
        return out

    def _copy_of(self, x):
        """An independent copy of an array slice (a real op: a view would keep the live buffer referenced and force the live session's next append to copy it whole)."""
        return x + self.o.zeros((1,), x.dtype)

    @staticmethod
    def cow(e):
        if isinstance(e, _Pk):
            c = _Pk(e.codes[...], e.scales[...], e.n, e.dtype)
            if e.mirror is not None:                                # an alias (new array object): an append to either side never shows in the other
                c.mirror, c.mn = e.mirror[...], e.mn
            if e.segs is not None:                                  # sealed rows never change (append-only): the copy shares the segments
                c.segs, c.sealed, c.sr, c.sb = e.segs, e.sealed, e.sr, e.sb
            if e.tail is not None:
                c.tail, c.tn = e.tail[...], e.tn
            return c
        return None if e is None else e[...]

    def retained(self, seen: set, billed: dict | None = None) -> dict:
        """Read-only ledger of what these layers keep resident (flag-independent, never builds a mirror: raw entries only). `seen` holds ids of entries already counted
        (one entry reached twice counts once; `cow` aliases a mirror under a new array object, so a forked pair can still count a mirror twice: an upper bound).
        counted = what `raw_arrays` / `nbytes` bills (the n valid rows); slack = the rest of the code buffers; mirror / memo = dense buffers `nbytes` never sees;
        seg_overlap = sealed segments of a live layer that the prefix ledger (`billed`: {id(segment): bytes}) already bills."""
        out = dict.fromkeys(("counted", "slack", "mirror", "memo", "tail", "seg", "seg_overlap"), 0)
        for e in list.__iter__(self):
            if not isinstance(e, _Pk) or id(e) in seen:
                continue
            seen.add(id(e))
            n_c = e.codes.shape[0] * e.n * e.codes.shape[2] + e.scales.shape[0] * e.n * e.scales.shape[2]       # shape arithmetic: no slice op, safe beside the engine thread (uint8: 1 B per element)
            out["counted"] += n_c
            out["slack"] += e.codes.nbytes + e.scales.nbytes - n_c
            out["mirror"] += 0 if e.mirror is None else e.mirror.nbytes
            out["memo"] += 0 if e.memo is None else e.memo.nbytes
            out["tail"] += 0 if e.tail is None else e.tail.nbytes
            out["seg"] += e.sb
            if billed and e.segs:
                out["seg_overlap"] += sum(b for b in (billed.get(id(sg)) for sg in e.segs) if b)
        return out

    def copy(self):
        self._settle_all()
        new = type(self)()
        for e in list.__iter__(self):
            list.append(new, self.cow(e))
        return new

    # ------------------------------------------------------------ SEG
    def segment_snapshot(self):
        """A snapshot of these slots that shares the full segments and copies only the open tail (see the module doc). The live entries are not aliased: their buffers stay
        donatable, so the next append writes in place. Layers that are not packed (None, dense off-grid) are aliased as `cow` does. The sealed copies are evaluated here
        (a lazy copy would keep the live buffer alive until it ran). A pending lazy grid check is resolved first: until then the codes are not the rows the layer reads back."""
        self._settle_all()
        new = seg_class(type(self))()
        pend, todo, seg = [], [], self.seg_rows
        for e in list.__iter__(self):
            if isinstance(e, _Pk) and e.codes is not None:
                if e.sr != seg or e.sealed > e.n:                   # the segment size changed, or the layer was rebuilt below its sealed rows: start over
                    if e.segs:
                        HITS["reset"] += 1
                    e.segs, e.sealed, e.sr, e.sb = (), 0, seg, 0
                full = e.n // seg * seg
                fresh = []
                for a in range(e.sealed, full, seg):
                    fresh.append((self._copy_of(e.codes[:, a:a + seg]), self._copy_of(e.scales[:, a:a + seg])))
                tail = None if e.n == full else (self._copy_of(e.codes[:, full:e.n]), self._copy_of(e.scales[:, full:e.n]))
                for c, sc in fresh:
                    pend += [c, sc]
                if tail is not None:
                    pend += list(tail)
                todo.append((e, fresh, full))
                list.append(new, SegSnapPk(e.segs + tuple(fresh), tail, e.n, e.dtype, seg, e.sb + sum(c.nbytes + sc.nbytes for c, sc in fresh), slots=type(self)))
            else:
                list.append(new, self.cow(e))
        if pend:
            self.o.eval(*pend)
        for e, fresh, full in todo:                                 # commit after the copies ran: a failed eval leaves the live entry as it was
            if fresh:
                e.segs, e.sealed, e.sb = e.segs + tuple(fresh), full, e.sb + sum(c.nbytes + sc.nbytes for c, sc in fresh)
                HITS["seal"] += len(fresh)
        HITS["snap"] += 1
        return new

    # ------------------------------------------------------------ pf_pool_lazy
    def _lazy_ok(self, e, values) -> bool:
        """pf_pool_lazy applies: a packed layer that already has an exact dense mirror of all its rows, the same dtype, inside the mirror budget."""
        if not (self.lazy_check and values.dtype == e.dtype):
            return False
        dt = self.o.dtype_of(values)
        return (e.mirror is not None and e.mn == e.n and dt in FLOATS
                and e.codes.shape[0] * (e.n + values.shape[1]) * e.codes.shape[2] * 2 * (4 if dt == "float32" else 2) <= self.mirrors().MIRROR_BYTES)

    def _mirror_write(self, e, values) -> None:
        """Write the appended rows themselves into the mirror tail (what the checked append's unpack of the codes gives when the rows are on the grid)."""
        M = self.mirrors()
        n, end = e.n, e.n + values.shape[1]
        m, B, D = e.mirror, e.codes.shape[0], e.codes.shape[2] * 2
        if m.shape[1] < end:                                        # grow: copy the valid prefix once per n/8 rows (as depthflat.mirror_read)
            M.HITS["grow"] += 1
            cap = -(-(end + (end >> M.SLACK_SHIFT)) // self.STEP) * self.STEP
            m = self.o.concat([m[:, :n], self.o.zeros((B, cap - n, D), e.dtype)], 1)
        M.HITS["tail"] += 1
        m[:, n:end] = values
        e.mirror, e.mn = m, end

    def _grown(self, i, e, end: int):
        """Layer `e` of slot i with code buffers that hold `end` rows: `e` itself, else a copy of its n rows into the next capacity step, stored in the slot."""
        if end <= e.codes.shape[1]:
            return e
        cap = self.mirrors().capacity(end, self.STEP)
        B = e.codes.shape[0]
        codes = self.o.zeros((B, cap, e.codes.shape[2]), "uint8")
        scales = self.o.zeros((B, cap, e.scales.shape[2]), "uint8")
        codes[:, :e.n], scales[:, :e.n] = e.codes[:, :e.n], e.scales[:, :e.n]
        e = e.moved(codes, scales)
        list.__setitem__(self, i, e)
        return e

    def _append_dense(self, i, e, values) -> None:
        """a tail append that found its layer dense: concatenate, no dense readback"""
        list.__setitem__(self, i, self.o.concat([e, values], 1))

    def append_rows_tail(self, i, values, packed=None):
        """MlaDsa fast append: T=1 rows go into a tiny dense tail (TAIL_ROWS rows) while the codes are packed without a host sync; every TAIL_ROWS rows the tail is
        checked against the codes in one batch and dropped. Larger appends (prefill chunks) and rows that come with their stored form (`packed`) go to
        append_rows; returns None (no dense readback)."""
        e = list.__getitem__(self, i)
        if (packed is not None or self.MIRROR or self.TAIL_ROWS <= 0 or not isinstance(e, _Pk) or values.dtype != e.dtype or values.shape[0] != e.codes.shape[0]
                or values.shape[1] > self.TAIL_ROWS or values.shape[1] == 0):
            if isinstance(e, _Pk) and self.TAIL_ROWS > 0:
                self._settle(i)
                e = list.__getitem__(self, i)
                if not isinstance(e, _Pk):
                    return self._append_dense(i, e, values)
            old, self.defer_dense = self.defer_dense, True
            try:
                return self.append_rows(i, values, packed)
            finally:
                self.defer_dense = old
        if e.tn and e.tn + values.shape[1] > self.TAIL_ROWS:
            self._flush_tail(i)
            e = list.__getitem__(self, i)
            if not isinstance(e, _Pk):
                return self._append_dense(i, e, values)
        if e.tail is None:
            D = e.codes.shape[2] * 2
            e.tail = self.o.zeros((e.codes.shape[0], self.TAIL_ROWS, D), e.dtype)
        p = self.codec.pack(values, self.BLOCK, self.E4M3)
        end = e.n + values.shape[1]
        HITS["tail_fast"] += 1
        e = self._grown(i, e, end)
        e.codes[:, e.n:end], e.scales[:, e.n:end] = p
        e.n = end
        e.memo = None
        e.gen = _next_gen()
        tail_buf = e.tail
        assert tail_buf is not None
        tail_buf[:, e.tn:e.tn + values.shape[1]] = values
        e.tn += values.shape[1]
        if e.tn >= self.TAIL_ROWS:
            self._flush_tail(i)
        return None

    def append_rows(self, i, values, packed=None):
        """Append `values` [B, m, D] to layer i; returns the dense layer. packed: see `_repack`."""
        e = list.__getitem__(self, i)
        if e is None or not isinstance(e, _Pk):
            cur = e
            new = values if cur is None else self.o.concat([cur, values], 1)
            list.__setitem__(self, i, self._enc(new, packed) if cur is None else new)
            return None if self.defer_dense else self[i]
        lazy = packed is None and self._lazy_ok(e, values)
        if lazy:
            codes_new, scales_new, rt = self.codec.round_trip(values, self.BLOCK, self.E4M3)
            ok = (rt == values).all()                             # not read here (array_equal: -0.0 == +0.0, so the mirror takes the unpacked bits, see _mirror_write)
            p = (codes_new, scales_new)
            HITS["lazy"] += 1
        else:
            self._settle(i)
            e = list.__getitem__(self, i)
            if not isinstance(e, _Pk):                              # the pending check came back off the grid: the layer is dense now
                list.__setitem__(self, i, self.o.concat([e, values], 1))
                return None if self.defer_dense else self[i]
            p = None if values.dtype != e.dtype else self._try_pack(values) if packed is None else self._repack(values, packed)
        if p is None:                                               # off the grid: the layer goes dense (never rounded)
            list.__setitem__(self, i, self.o.concat([self._dec(e, i), values], 1))
            return self[i]
        end = e.n + values.shape[1]
        e = self._grown(i, e, end)
        if lazy:
            e.ok = ok if e.ok is None else e.ok & ok
            # The checked path reads an on-grid layer back as unpack(codes) (bits: -0.0 comes back +0.0) and a layer that went dense as the written rows. The mirror gets
            # the same bits before the verdict is known: the unpacked rows while every append since the last settle is on the grid, else the rows as written.
            self._mirror_write(e, self.o.where(e.ok, rt, values))
        e.codes[:, e.n:end], e.scales[:, e.n:end] = p
        e.n = end
        e.memo = None
        e.gen = _next_gen()
        return None if self.defer_dense else self[i]

class SegSnapPk:
    """One packed layer of a segmented snapshot: sealed segments (shared by identity with the live session and every other snapshot of it), a private copy of the open
    tail, and no contiguous buffer. `[...]` (what `PackedSlots.cow` does) thaws it into a private `_Pk` with its own contiguous buffer: one O(rows) concatenation, the
    copy a hit pays today at its first append. The thawed `_Pk` keeps the segments, so its own snapshots stay O(new rows)."""
    __slots__ = ("segs", "tail", "n", "dtype", "sr", "sb", "slots")

    def __init__(self, segs, tail, n, dtype, sr, sb, *, slots):
        self.segs, self.tail, self.n, self.dtype, self.sr, self.sb, self.slots = segs, tail, n, dtype, sr, sb, slots

    def arrays(self) -> list:
        out = [a for seg in self.segs for a in seg]
        return out + list(self.tail or ())

    def __getitem__(self, key):
        assert key is Ellipsis, key
        HITS["thaw"] += 1
        codes = [seg[0] for seg in self.segs] + ([self.tail[0]] if self.tail else [])
        scales = [seg[1] for seg in self.segs] + ([self.tail[1]] if self.tail else [])
        cap = self.slots.mirrors().capacity(self.n, PackedSlots.STEP)
        o = get_ops(self.slots.ops)
        if cap > self.n:
            B = codes[0].shape[0]
            codes.append(o.zeros((B, cap - self.n, codes[0].shape[2]), "uint8"))
            scales.append(o.zeros((B, cap - self.n, scales[0].shape[2]), "uint8"))
        e = _Pk(o.concat(codes, 1) if len(codes) > 1 else codes[0][...], o.concat(scales, 1) if len(scales) > 1 else scales[0][...], self.n, self.dtype)
        e.segs, e.sealed, e.sr, e.sb = self.segs, len(self.segs) * self.sr, self.sr, self.sb
        return e


_SEG_CLASSES: dict = {}


def seg_class(base):
    """The slots class of a segmented snapshot of `base` (PoolSlots / KeySlots): every reader that a snapshot meets (dense read, copy / fork, cow, state arrays, append)
    works on it, whatever SEG is now; the live classes carry none of these overrides, so their read paths are unchanged."""
    cls = _SEG_CLASSES.get(base)
    if cls is None:
        class SegSlots(base):
            seg_base = base

            def _dec(self, e, i=None):
                return base._dec(self, e[...] if isinstance(e, SegSnapPk) else e, i)

            def copy(self):
                self._settle_all()                           # a pending lazy grid check is resolved before the codes are copied
                new = base()
                for e in list.__iter__(self):
                    list.append(new, base.cow(e))               # a SegSnapPk thaws through `e[...]`, the others alias as always
                return new

            def retained(self, seen: set, billed: dict | None = None) -> dict:
                """A snapshot lists its segments in `raw_arrays`: nothing is hidden. Layers that were thawed into a `_Pk` are counted as live ones."""
                out = dict.fromkeys(("counted", "slack", "mirror", "memo", "tail", "seg", "seg_overlap"), 0)
                for e in list.__iter__(self):
                    if isinstance(e, _Pk):
                        one = base.retained(self._one(e), seen, billed)
                        for k, v in one.items():
                            out[k] += v
                return out

            @staticmethod
            def _one(e):
                s = base()
                list.append(s, e)
                return s

            def append_rows(self, i, values, packed=None):      # a snapshot that is written to becomes a live layer first
                e = list.__getitem__(self, i)
                if isinstance(e, SegSnapPk):
                    list.__setitem__(self, i, e[...])
                return base.append_rows(self, i, values, packed)

            def segment_snapshot(self):
                return base.segment_snapshot(self.copy())

        SegSlots.__name__ = SegSlots.__qualname__ = "Seg" + base.__name__
        cls = _SEG_CLASSES[base] = SegSlots
    return cls


def retained_walk(obj, seen: set | None = None, billed: dict | None = None, acc: dict | None = None) -> dict:
    """Sum `PackedSlots.retained` over every packed slots object reachable from a cache (lists, tuples, dicts, objects), each once. Read only."""
    seen = set() if seen is None else seen
    acc = dict.fromkeys(("counted", "slack", "mirror", "memo", "tail", "seg", "seg_overlap"), 0) if acc is None else acc
    if obj is None or isinstance(obj, (int, float, str, bytes)) or (hasattr(obj, "dtype") and hasattr(obj, "shape")) or id(obj) in seen:
        return acc
    seen.add(id(obj))
    if hasattr(obj, "retained") and isinstance(obj, list):
        for k, v in obj.retained(seen, billed).items():
            acc[k] += v
    elif isinstance(obj, (list, tuple)):
        for v in obj:
            retained_walk(v, seen, billed, acc)
    elif isinstance(obj, dict):
        for v in obj.values():
            retained_walk(v, seen, billed, acc)
    elif hasattr(obj, "__dict__") and not isinstance(obj, type):
        for v in list(vars(obj).values()):
            retained_walk(v, seen, billed, acc)
    return acc
