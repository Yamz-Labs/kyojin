"""SSD-resident row tables (WP W6): n-gram / Engram / per-layer token tables that are read by rows, never loaded and never mapped into the model.

A table is flagged in the name table (`"ssd_rows": [canonical patterns]`), so a new model only marks its tensors. `open_weights` then gives those tensors
`Tensor.ssd = True` (view() refuses) and a file location; `SsdRowTable.from_source(ws, name)` reads them:

  * `read(rows)`: rows of any shape (global row ids). Dedup (np.unique), runs of neighbouring rows merged into one pread, the preads of a request spread over
    `threads` worker threads (os.preadv / os.pread release the GIL), result gathered back to the request order. `out=` takes caller buffers (a pinned host
    buffer for CUDA / ROCm: the block then copies it to the device).
  * `prefetch(rows)` / `prefetch_ids(row_fn, token_ids)`: the same read on the pool, returns a Future; a later `read` of the same rows takes the result
    (so the I/O of the next block overlaps the compute of the current one). The row-id function is supplied by the block (it is model maths: the n-gram hash).
  * parts: a table is the main tensor plus companions read with the same row ids (DS4.1: `.weight` [rows, 256] f8_e4m3 and `.scale` [rows, 8] f8_e8m0).
    A table split in shards (Qwen3.8-Flash-Next: shard_N.trellis) is a part with several segments (first_row, n_rows, path, offset, row_bytes).
numpy + stdlib only."""
from __future__ import annotations

import contextlib
import ctypes
import fcntl
import mmap
import os
import sys
import threading
import time
import weakref
from concurrent.futures import Future, ThreadPoolExecutor
from dataclasses import dataclass
from typing import Callable, Dict, List, Optional, Sequence

import numpy as np

from .native_io import native_io
from .residency import open_nocache

_PREADV = hasattr(os, "preadv")
_PAGE = os.sysconf("SC_PAGE_SIZE") if hasattr(os, "sysconf") else 4096
_MC: list = []
_PENDING = 64          # prefetch() requests kept until read: one table serves several layers x several batch lanes per decode step (4 lanes x 4
                       # n-gram layers = 16 per step); an evicted request is read twice, the second time on the step's critical path
_PENDING_BYTES = 256 << 20   # ... and never more than these result bytes per table: a read-ahead nobody takes (a peek the next forward did not follow) would hold
                             # its rows until 64 newer requests push it out, ~24 MB each on a long prefill


def _mincore():
    """libc mincore (darwin / linux) through ctypes, or None"""
    if not _MC:
        try:
            f = ctypes.CDLL(None, use_errno=True).mincore
            f.argtypes = [ctypes.c_void_p, ctypes.c_size_t, ctypes.c_char_p]
            f.restype = ctypes.c_int
            _MC.append(f)
        except Exception:      # noqa: BLE001
            _MC.append(None)
    return _MC[0]

def _no_readahead(mm: np.memmap) -> None:
    """Linux: table rows are read at random, but a fault on a map reads up to read_ahead_kb around the page (4 MB per cold row on some hosts)."""
    if sys.platform.startswith("linux"):
        with contextlib.suppress(OSError, AttributeError):           # no madvise here: the map still reads, with readahead
            mm._mmap.madvise(mmap.MADV_RANDOM)


def _reads_ahead() -> None:
    if (lib := native_io()) is not None:
        lib.rowtable_ahead(1)


def ahead_pool(workers: int, name: str) -> ThreadPoolExecutor:
    """threads that read rows before anybody waits for them: in the C reader their calls let every other one pass"""
    return ThreadPoolExecutor(max_workers=workers, thread_name_prefix=name, initializer=_reads_ahead)


def native_threads() -> int:
    """C reader threads of a prefill-sized read: 64 on macOS (V1 engram_rows ROWREAD_THREADS: 64 plain
    preads reach the Ultra's NVMe limit, ~350k reads/s), 128 elsewhere (PCIe 4 drive of a gfx1151 host, cold rows of 192 bytes, 32 -> 128 threads:
    400 rows 9.2 -> 5.7 ms, 5000 79 -> 53, 20000 242 -> 186; 256 gives 5 to 12 % more)"""
    return 64 if sys.platform == "darwin" else 128


NATIVE_MIN_WIDTH = 32       # narrowest part (bytes per row) the C reader takes; narrower parts stay on the map (0 = all)
HOT_SAMPLE = 512            # evenly spaced rows of a request probed for page-cache residency (0 = never)
HOT_PCT = 98                # percent of the probed rows that must be resident for the request to skip the C reader
# One-copy invariant: SSD row tables are read-only weights that are never loaded into MLX. On macOS plain preads / memmap faults keep every touched
# 16 KiB page of the 190 GiB Engram tables in the unified buffer cache (36-38 GiB at DS4.1 32K, a second resident copy that drove the host into the
# leakguard). F_NOCACHE bypasses the cache; parts of NATIVE_MIN_WIDTH bytes or more always take the native pread path (never the map). Narrower
# parts (8-byte scales) keep the map for decode/prefill speed; their page cache is bounded by the table size and does not grow with prompt length.
NOCACHE = sys.platform == "darwin" and hasattr(fcntl, "F_NOCACHE")

# Bounded app-level hot-row cache for wide parts read through the F_NOCACHE fd (one resident copy, never the OS page cache): a repeated prefill
# document (prefix reuse, same session) would otherwise hit NVMe for every row of every chunk. The budget is charged against the server memory
# plan (row_cache_budget_bytes()); LRU eviction keeps the resident bytes under it. Narrow parts stay on their bounded map.
# Default floor is 448 MiB; on macOS/Linux with ample free RAM it scales up to min(4 GiB, 10% of free RAM). KYOJIN_ROW_CACHE_MB overrides.
from kyojin_core.engine.kv_budget import (
    ROW_CACHE_DEFAULT_BYTES,
    ROW_CACHE_ENV,
    ROW_CACHE_MAX_BYTES,  # noqa: F401  (re-export)
    row_cache_budget_bytes as _row_cache_budget_bytes,
)

ROW_CACHE_BYTES = ROW_CACHE_DEFAULT_BYTES
_ROW_CACHE_AUTO_BYTES = [ROW_CACHE_DEFAULT_BYTES]
ROW_CACHE_META_BYTES = 32        # budgeted per cached row; the index takes at most 28 (sorted fallback: 28)
ROW_CACHE_BLOCK_ROWS = 65536     # payload slab block (x row_bytes), allocated on first use of its slots


def _free_ram_bytes() -> Optional[int]:
    """Best-effort host free/reclaimable RAM in bytes (macOS vm_stat / Linux /proc/meminfo), or None."""
    try:
        from kyojin_core.engine.kv_budget import reclaimable_bytes
        free = reclaimable_bytes()
        return int(free) if free is not None and free > 0 else None
    except Exception:      # noqa: BLE001
        return None


def resolve_row_cache_bytes(free_bytes: Optional[int] = None, env_mb: Optional[str] = None) -> int:
    """Resolve the row-cache budget in bytes via shared `engine.kv_budget.row_cache_budget_bytes`."""
    env = None if env_mb is None else {ROW_CACHE_ENV: env_mb}
    raw = os.environ.get(ROW_CACHE_ENV) if env_mb is None else env_mb
    if free_bytes is None and (raw is None or str(raw).strip() == ""):
        free_bytes = _free_ram_bytes()
    return _row_cache_budget_bytes(free_bytes, env=env)

STATS = {"calls": 0, "rows": 0, "uniq": 0, "preads": 0, "bytes": 0, "seconds": 0.0, "prefetch_hits": 0,
         "cache_hits": 0, "cache_misses": 0, "cache_bytes": 0}


class _NativeRowIndex:
    """row id -> payload slot with exact LRU eviction, O(1) a row (rowtable_io.c rowcache_get / rowcache_put over these arrays)."""
    def __init__(self, lib, cap: int):
        self.lib, self.cap = lib, cap
        buckets = 1 << max(0, cap - 1).bit_length()
        self.mask = buckets - 1
        self.st = np.empty(3, np.int64)
        self.keys = np.zeros(cap, np.int64)                 # zeros / full: every metadata page is faulted here, not in a request
        self.prev, self.next, self.chain = (np.full(cap, -1, np.int32) for _ in range(3))
        self.bucket = np.empty(buckets, np.int32)
        self._args = tuple(a.ctypes.data for a in (self.st, self.keys, self.prev, self.next, self.chain, self.bucket))
        self.clear()

    def __len__(self) -> int:
        return int(self.st[2])

    def clear(self) -> None:
        self.st[:] = (-1, -1, 0)
        self.bucket.fill(-1)

    def lookup(self, rows: np.ndarray) -> np.ndarray:
        """the slot of each row (-1 = absent); hits become the most recent, in request order"""
        rows = np.ascontiguousarray(rows, np.int64)
        out = np.empty(len(rows), np.int32)
        self.lib.rowcache_get(*self._args, self.mask, rows.ctypes.data, len(rows), out.ctypes.data)
        return out

    def insert(self, rows: np.ndarray) -> np.ndarray:
        """a slot for each of at most `cap` rows, evicting the least recent ones; -1 = already there"""
        rows = np.ascontiguousarray(rows, np.int64)
        out = np.empty(len(rows), np.int32)
        self.lib.rowcache_put(*self._args, self.mask, self.cap, rows.ctypes.data, len(rows), out.ctypes.data)
        return out


class _SortedRowIndex:
    """_NativeRowIndex without the C library (no compiler on the host): sorted keys + access stamps in numpy. Same calls, O(cap) a call."""
    def __init__(self, cap: int):
        self.cap = cap
        self._keys = np.zeros(cap, np.int64)
        self._slots = np.zeros(cap, np.int32)
        self._slot_key = np.zeros(cap, np.int64)
        self._stamp = np.zeros(cap, np.int64)
        self.clear()

    def __len__(self) -> int:
        return self._n

    def clear(self) -> None:
        self._n = self._clock = 0

    def _find(self, rows: np.ndarray):
        """-> (present mask, position in the sorted keys)"""
        m = self._n
        if not m:
            return np.zeros(len(rows), bool), np.zeros(len(rows), np.int64)
        pos = np.searchsorted(self._keys[:m], rows)
        pc = np.minimum(pos, m - 1)
        return (pos < m) & (self._keys[pc] == rows), pc

    def lookup(self, rows: np.ndarray) -> np.ndarray:
        hit, pos = self._find(rows)
        out = np.full(len(rows), -1, np.int32)
        hs = out[hit] = self._slots[pos[hit]]
        self._stamp[hs] = np.arange(self._clock, self._clock + len(hs))
        self._clock += len(hs)
        return out

    def insert(self, rows: np.ndarray) -> np.ndarray:
        out = np.full(len(rows), -1, np.int32)
        fresh = np.zeros(len(rows), bool)
        fresh[np.unique(rows, return_index=True)[1]] = True
        fresh &= ~self._find(rows)[0]
        new = rows[fresh]
        need, m = len(new), self._n
        if not need:
            return out
        slots = np.arange(m, min(self.cap, m + need), dtype=np.int32)      # never-used slots first
        ne = need - len(slots)
        if ne:                                                             # then those of the least recent rows
            ev = np.argpartition(self._stamp[:m], ne - 1)[:ne].astype(np.int32)
            keep = np.ones(m, bool)
            keep[np.searchsorted(self._keys[:m], self._slot_key[ev])] = False
            left = m - ne
            self._keys[:left] = self._keys[:m][keep]
            self._slots[:left] = self._slots[:m][keep]
            slots, m = np.concatenate([slots, ev]), left
        order = np.argsort(new, kind="stable")
        at = np.searchsorted(self._keys[:m], new[order])
        keys = np.insert(self._keys[:m], at, new[order])
        sl = np.insert(self._slots[:m], at, slots[order])
        self._n = m + need
        self._keys[:self._n], self._slots[:self._n] = keys, sl
        self._slot_key[slots] = new
        self._stamp[slots] = np.arange(self._clock, self._clock + need)
        self._clock += need
        out[fresh] = slots
        return out


class _TableRowCache:
    """Per-table LRU cache of one wide part's rows: an index (row id -> slot) over fixed-block byte slabs.
    Capacities are reserved from ROW_CACHE_BYTES at creation (equal share of the live cache-enabled tables, never above the remaining budget), so
    the sum of resident bytes of all caches stays under the fixed budget counted by the server memory plan."""
    def __init__(self, row_bytes: int, part: str = "", max_rows: Optional[int] = None):
        self.row_bytes, self.part = int(row_bytes), part
        self.planned = False                              # True once prewarm_row_caches() has sized it for the load-time budget
        with _CACHE_LOCK:
            share = ROW_CACHE_BYTES // max(1, len(_CACHE_TABLES))
            avail = max(0, ROW_CACHE_BYTES - _CACHE_RESERVED[0])
            budget = min(share, avail)
            self.cap = budget // (self.row_bytes + ROW_CACHE_META_BYTES)
            if max_rows is not None:
                self.cap = min(self.cap, int(max_rows))
            self.budget_bytes = self.cap * (self.row_bytes + ROW_CACHE_META_BYTES)
            _CACHE_RESERVED[0] += self.budget_bytes
        self._lock = threading.RLock()
        lib = native_io()
        self._index = _NativeRowIndex(lib, self.cap) if hasattr(lib, "rowcache_put") else _SortedRowIndex(self.cap)
        # Preallocate and fault every slab and metadata page now (called at model load via row_cache_budget_bytes): otherwise the
        # first prefill allocates/faults ~0.45 GiB of slabs inside the request and stalls it for seconds under the wired weights.
        self._blocks: List[np.ndarray] = []
        for i in range(0, self.cap, ROW_CACHE_BLOCK_ROWS):
            rows = max(1, min(ROW_CACHE_BLOCK_ROWS, self.cap - i))
            blk = np.empty((rows, self.row_bytes), np.uint8)
            blk[:, 0] = 0                                   # touch one byte per row -> every 16 KiB slab page is resident
            self._blocks.append(blk)

    def _block(self, b: int) -> np.ndarray:
        while len(self._blocks) <= b:
            i = len(self._blocks)
            rows = min(ROW_CACHE_BLOCK_ROWS, self.cap - i * ROW_CACHE_BLOCK_ROWS)
            self._blocks.append(np.empty((max(1, rows), self.row_bytes), np.uint8))
        return self._blocks[b]

    def get(self, rows: np.ndarray):
        """Return (hit_mask, hit_rows in request order) and make the hits the most recent."""
        n = len(rows)
        vals = None
        with self._lock:
            if n == 0 or len(self._index) == 0:
                return np.zeros(n, dtype=bool), vals
            slots = self._index.lookup(rows)
            hit = slots >= 0
            hs = slots[hit]
            if len(hs):
                vals = np.empty((len(hs), self.row_bytes), np.uint8)
                bi, off = np.divmod(hs, ROW_CACHE_BLOCK_ROWS)
                for b in np.unique(bi):
                    mm = bi == b
                    vals[mm] = self._blocks[int(b)][off[mm]]
        return hit, vals

    def put(self, rows: np.ndarray, arr: np.ndarray) -> None:
        """Insert the rows not cached yet (a concurrent insert or a repeat in the batch keeps the first), evicting the least recent."""
        if self.cap == 0 or len(rows) == 0:
            return
        if len(rows) > self.cap:                          # a single request larger than the whole cache: keep the newest rows
            rows, arr = rows[-self.cap:], arr[-self.cap:]
        with self._lock:
            slots = self._index.insert(rows)
            new = slots >= 0
            if not new.all():
                slots, arr = slots[new], arr[new]
            bi, off = np.divmod(slots, ROW_CACHE_BLOCK_ROWS)
            for b in np.unique(bi):
                blk = self._block(int(b))
                mm = bi == b
                blk[off[mm]] = arr[mm]

    def clear(self) -> None:
        with self._lock:
            self._index.clear()
            self._blocks = []

    def size(self) -> int:
        with self._lock:
            blocks = sum(b.nbytes for b in self._blocks)
            return len(self._index) * ROW_CACHE_META_BYTES + blocks


_CACHE_LOCK = threading.Lock()
_CACHE_RESERVED = [0]
_CACHE_TABLES: "weakref.WeakSet" = weakref.WeakSet()   # tables whose wide part uses the cache: reserve its budget in the server memory plan


def clear_row_cache() -> None:
    """Drop every cached row and reset the cache accounting (tests, model unload)."""
    with _CACHE_LOCK:
        for t in list(_CACHE_TABLES):
            c = getattr(t, "_row_cache_obj", None)
            if c is not None:
                c.clear()
            t._row_cache_obj = None
        _CACHE_RESERVED[0] = 0


def release_probe_row_caches() -> None:
    """Drop the caches a read made before the load-time budget was known (the chunk / memory probes read the tables first, at the default
    floor), so that prewarm_row_caches() sizes them again. No-op once any live cache has been sized by it."""
    with _CACHE_LOCK:
        live = [(t, c) for t in list(_CACHE_TABLES) if (c := getattr(t, "_row_cache_obj", None)) is not None]
        if any(c.planned for _, c in live):
            return
        for t, c in live:
            _CACHE_RESERVED[0] = max(0, _CACHE_RESERVED[0] - c.budget_bytes)
            c.clear()
            t._row_cache_obj = None


def prewarm_row_caches() -> None:
    """Create and pre-fault every live table's row cache at load time (equal split of ROW_CACHE_BYTES over the final table count).
    Caches made by earlier reads are dropped first; ROW_CACHE_BYTES is then taken from post-load free RAM (or KYOJIN_ROW_CACHE_MB)
    unless a caller pinned it."""
    global ROW_CACHE_BYTES
    release_probe_row_caches()
    tables = list(_CACHE_TABLES)
    if tables and _CACHE_RESERVED[0] == 0 and all(getattr(t, "_row_cache_obj", None) is None for t in tables):
        if ROW_CACHE_BYTES == _ROW_CACHE_AUTO_BYTES[0]:
            resolved = resolve_row_cache_bytes()
            ROW_CACHE_BYTES = resolved
            _ROW_CACHE_AUTO_BYTES[0] = resolved
    for t in tables:
        if getattr(t, "_row_cache_obj", None) is None:
            wide = next((k for k, rb in t.row_bytes.items() if rb >= NATIVE_MIN_WIDTH), None)
            if wide is not None:
                t._get_row_cache(wide)
        if t._row_cache_obj is not None:
            t._row_cache_obj.planned = True


def row_cache_budget_bytes() -> int:
    """Fixed bytes the row cache is allowed to hold (0 when no live table uses it): the server memory plan subtracts this.
    Also finishes cache slab preallocation during load, before the first request."""
    if len(_CACHE_TABLES):
        prewarm_row_caches()
    return ROW_CACHE_BYTES if len(_CACHE_TABLES) else 0


def rowtable_stats() -> dict:
    """/v1/stats row-table counters: cumulative rows hits/misses, per-request deltas give the row-cache hit rate (no env knob)."""
    with _CACHE_LOCK:
        caches = [getattr(t, "_row_cache_obj", None) for t in _CACHE_TABLES]
        used = sum(c.size() for c in caches if c is not None)
    out = dict(STATS)
    out["cache_bytes"] = used
    out["cache_budget_bytes"] = ROW_CACHE_BYTES
    tot = int(STATS["cache_hits"]) + int(STATS["cache_misses"])
    out["cache_hit_rate"] = round(int(STATS["cache_hits"]) / tot, 4) if tot else 0.0
    return out


@dataclass(frozen=True)
class Segment:
    first_row: int
    n_rows: int
    path: str
    offset: int          # absolute byte offset of row 0 of this segment
    row_bytes: int


def _row_bytes(t) -> int:
    n = t.shape[0] if t.shape else 1
    return t.nbytes // n


class _Begun:
    """a read SsdRowTable.begin started, among the pending ones: `result` reads what the drive still owed"""

    def __init__(self, table, rest, got):
        self.table, self.rest, self.got = table, rest, got

    def done(self) -> bool:
        return True

    def result(self):
        rest, self.rest = self.rest, []
        self.table._step_rest(rest)
        return self.got


class SsdRowTable:
    def __init__(self, parts: Dict[str, List[Segment]], threads: int = 16, name: str = "table"):
        if not parts:
            raise ValueError("no part")
        self.name, self.threads = name, threads
        self.nocache = bool(NOCACHE)
        self.parts = {k: sorted(v, key=lambda s: s.first_row) for k, v in parts.items()}
        self.row_bytes = {k: v[0].row_bytes for k, v in self.parts.items()}
        ns = {sum(s.n_rows for s in v) for v in self.parts.values()}
        if len(ns) != 1:
            raise ValueError(f"{name}: parts disagree on the row count {sorted(ns)}")
        self.n_rows = ns.pop()
        for k, v in self.parts.items():
            pos = 0
            for s in v:
                if s.first_row != pos or s.row_bytes != self.row_bytes[k] or s.n_rows <= 0:
                    raise ValueError(f"{name}.{k}: segments are not contiguous / same width")
                pos += s.n_rows
        self._fds: Dict[object, int] = {}
        self._mms: Dict[tuple, np.memmap] = {}
        self._pool = ThreadPoolExecutor(max_workers=max(threads, 64 if NOCACHE else threads), thread_name_prefix="ssdrows")
        self._pre_pool = ahead_pool(2, "ssdrows-pre")
        self._lock = threading.Lock()
        self._pending: List[tuple] = []                  # (rows bytes key, Future)
        self._row_cache_obj: Optional[_TableRowCache] = None
        if self.nocache and sum(1 for rb in self.row_bytes.values() if rb >= NATIVE_MIN_WIDTH) == 1:
            _CACHE_TABLES.add(self)

    @classmethod
    def from_source(cls, ws, name: str, companions: Sequence[str] = ("scale",), threads: int = 16) -> "SsdRowTable":
        """name: canonical name of the flagged tensor (`<stem>.weight`); companions: sibling suffixes (`<stem>.scale`) read with the same row ids."""
        t = ws.get(name)
        if not t.ssd:
            raise ValueError(f"{name}: not flagged ssd_rows in the name table")
        parts = {"weight": cls.segments(t)}
        stem = name.rsplit(".", 1)[0]
        for c in companions:
            n2 = f"{stem}.{c}"
            if n2 in ws:
                t2 = ws.get(n2)
                if t2.shape[0] != t.shape[0]:
                    raise ValueError(f"{n2}: {t2.shape[0]} rows, table has {t.shape[0]}")
                parts[c] = cls.segments(t2)
        return cls(parts, threads, name)

    @classmethod
    def from_shards(cls, ws, parts: Dict[str, Sequence[str]], threads: int = 16, name: str = "table") -> "SsdRowTable":
        """A table split in shards (Qwen3.8-Flash-Next ngram_embedding: shard_0 .. shard_127 .trellis, row ids global across the shards in order):
        parts = {"weight": [canonical names of the shards, in row order]}; every named tensor must be flagged ssd_rows."""
        segs = {}
        for p, names in parts.items():
            first, lst = 0, []
            for n in names:
                t = ws.get(n)
                if not t.ssd:
                    raise ValueError(f"{n}: not flagged ssd_rows in the name table")
                lst.append(cls._seg(t, first))
                first += t.shape[0]
            segs[p] = lst
        return cls(segs, threads, name)

    @staticmethod
    def segments(t) -> List[Segment]:
        """where the rows of a table are: one run of bytes, or one per stored tensor of a table laid end to end (names.py "row_shards")"""
        first, out = 0, []
        for n, path, off in getattr(t, "meta", {}).get("row_shards") or [(t.shape[0], *t.loc)]:
            out.append(Segment(first, int(n), path, int(off), _row_bytes(t)))
            first += int(n)
        return out

    @staticmethod
    def _seg(t, first) -> Segment:
        path, off = t.loc
        return Segment(first, t.shape[0], path, off, _row_bytes(t))

    def _fd(self, path: str, cached: bool = False) -> int:
        """the open file; cached: a second one whose reads stay in the page cache (`_page_in`)"""
        key = (path, True) if cached and self.nocache else path
        fd = self._fds.get(key)
        if fd is None:
            with self._lock:
                fd = self._fds.get(key)
                if fd is None:
                    fd = self._fds[key] = open_nocache(path, self.nocache and not cached)
        return fd

    # one worker: runs of consecutive (sorted, unique) rows of one segment -> one pread each
    def _read_chunk(self, seg: Segment, rows: np.ndarray, dst: np.ndarray) -> int:
        fd, rb, n = self._fd(seg.path), seg.row_bytes, 0
        loc = rows - seg.first_row
        cut = np.flatnonzero(np.diff(loc) != 1) + 1
        starts = np.concatenate([[0], cut]).tolist()
        ends = np.concatenate([cut, [len(loc)]]).tolist()
        for a, b in zip(starts, ends):
            mv = memoryview(dst[a:b].reshape(-1))
            off, want, got = seg.offset + int(loc[a]) * rb, (b - a) * rb, 0
            while got < want:
                if _PREADV:
                    k = os.preadv(fd, [mv[got:]], off + got)
                else:
                    d = os.pread(fd, want - got, off + got)
                    k = len(d)
                    mv[got:got + k] = d
                if k <= 0:
                    raise IOError(f"{self.name}: short read at {seg.path}+{off + got} ({got}/{want})")
                got += k
            n += 1
        return n

    def _check(self, rows) -> np.ndarray:
        r = np.asarray(rows, np.int64)
        if r.size and (r.min() < 0 or r.max() >= self.n_rows):
            raise IndexError(f"{self.name}: row id out of [0, {self.n_rows}) (min {r.min()}, max {r.max()}): would read the next tensor of the file")
        return r

    _BIG_MMAP = 2048
    _COLD_S = 40e-6
    _step_read = sys.platform == "linux"      # rowtable_step_first until it says this file system has none

    def _mm(self, key: str, seg: Segment) -> np.memmap:
        mk = (key, seg.first_row, seg.path, seg.offset)
        mm = self._mms.get(mk)
        if mm is None:
            with self._lock:
                mm = self._mms.get(mk)
                if mm is None:
                    mm = np.memmap(
                        seg.path, dtype=np.uint8, mode="r",
                        offset=seg.offset, shape=(seg.n_rows, seg.row_bytes),
                    )
                    _no_readahead(mm)                                # before any other thread can fault it in
                    self._mms[mk] = mm
        return mm

    def _runs(self, k: str) -> List[Segment]:
        """segments of part k merged where they sit back to back in one file (one native read call per run instead of one per shard)"""
        rs = self.__dict__.setdefault("_runs_c", {}).get(k)
        if rs is None:
            rs = []
            for sg in self.parts[k]:
                if rs and rs[-1].path == sg.path and rs[-1].offset + rs[-1].n_rows * rs[-1].row_bytes == sg.offset:
                    rs[-1] = Segment(rs[-1].first_row, rs[-1].n_rows + sg.n_rows, sg.path, rs[-1].offset, sg.row_bytes)
                else:
                    rs.append(sg)
            self._runs_c[k] = rs
        return rs

    def _mostly_hot(self, u: np.ndarray) -> bool:
        """True when at least HOT_PCT percent of up to HOT_SAMPLE evenly spaced
        rows of the request sit in the page cache (mincore on the main part's memmap). Even 5-40% cold rows on NVMe serialize QD=1 page faults in
        np.take (8.4s vs 48ms in the multi-threaded C reader), so only truly resident requests (>=98% hot) skip the C reader (DS4.1 hot chunks)."""
        n_s = HOT_SAMPLE
        if n_s <= 0:
            return False
        mc = _mincore()
        if mc is None:
            return False
        k = next(iter(self.parts))
        segs = self._runs(k)
        firsts = [sg.first_row for sg in segs]
        pick = u[np.linspace(0, len(u) - 1, min(n_s, len(u))).astype(np.int64)]
        pg = _PAGE
        vec = ctypes.create_string_buffer(4)
        hot = 0
        for r in pick.tolist():
            sg = segs[max(0, np.searchsorted(firsts, r, side="right") - 1)]
            mm = self._mm(k, sg)
            addr = mm.ctypes.data + (r - sg.first_row) * sg.row_bytes
            a0 = addr & ~(pg - 1)
            ln = addr + sg.row_bytes - a0
            npg = (ln + pg - 1) // pg
            if npg > 4 or mc(ctypes.c_void_p(a0), ctypes.c_size_t(ln), vec) != 0:
                continue
            hot += all(vec.raw[q] & 1 for q in range(npg))
        return hot * 100 >= HOT_PCT * len(pick)

    def _native_parts(self, u: np.ndarray, out: Dict[str, np.ndarray], min_width: int, only: Optional[Sequence[str]], max_threads: int, step: Optional[list] = None) -> set:
        """step: a decode step's read, the pass that does not wait; what it left to read is appended there (_step_rest)"""
        try:
            from .native_io import native_io
            lib = native_io()
        except Exception:      # noqa: BLE001
            lib = None
        if lib is None:
            return set()
        nt = native_threads()
        if max_threads:
            nt = max(1, min(nt, int(max_threads)))
        done = set()
        for k in self.parts:
            if only is not None and k not in only:
                continue
            if self.row_bytes[k] < min_width:
                continue
            for r in self._runs(k):
                lo, hi = np.searchsorted(u, [r.first_row, r.first_row + r.n_rows])
                if hi <= lo:
                    continue
                loc = np.ascontiguousarray(u[lo:hi] - r.first_row, dtype=np.int64)
                dst = out[k][lo:hi]
                at = (self._fd(r.path), int(r.offset), loc.ctypes.data, int(hi - lo), int(r.row_bytes), dst.ctypes.data)
                if step is not None:
                    miss = np.empty(hi - lo, np.int64)
                    rc = lib.rowtable_step_first(*at, miss.ctypes.data)
                    if rc == -2:
                        return set()
                    if rc > 0:
                        step.append((k, at, int(rc), (miss, loc, dst)))      # the arrays: alive until the rest is read
                    rc = min(rc, 0)
                else:
                    rc = lib.rowtable_read(*at, nt)
                if rc != 0:
                    raise IOError(f"{self.name}.{k}: native row read failed (rc {rc})")
            done.add(k)
            STATS["preads"] += len(u)
            STATS["bytes"] += out[k].nbytes
        return done

    def _native_big(self, u: np.ndarray, out: Dict[str, np.ndarray], max_threads: int = 0) -> set:
        """prefill-sized request read by the C reader (native_io.native_io, torch-free: one pread per row over native_threads() threads, no GIL).
        A cold table (evicted by the model weights) is NVMe-latency bound: a deep queue instead of one page fault at a time per shard.
        Wide parts only (row_bytes >= NATIVE_MIN_WIDTH): a narrow part (DS4.1 `.scale`, 8 bytes, 512 rows
        a page, a small table the page cache keeps) costs one pread per row there against one fault per page on the map (V1 engram_rows
        ROWREAD_MIN_WIDTH: 13-130 ms on the map against ~335 ms of preads for 196k rows). Returns the parts it read (empty: no native reader,
        no gcc); the caller reads the others from the map. Same bytes as the memmap path."""
        return self._native_parts(u, out, NATIVE_MIN_WIDTH, None, max_threads)

    def _page_in(self, s: Segment, mm: np.memmap, loc: np.ndarray, rest: int = 0) -> int:
        """Before a prompt-sized take from the map: the pages `loc` (sorted) needs and memory does not hold, read together by the C reader. A page fault
        waits for the one before it (60 000 rows of 8 bytes spread over 3 GB, nothing resident: 3.2-3.7 s of faults, 0.4 s of reads together, 14 ms once
        resident). When the cold pages needed are a quarter or more of all the cold ones, the whole part is read, in order: a page in a row costs a
        quarter of a page alone (0.33 s for the 3 GB), and the next pieces find theirs. rest: rows the caller asks for next, counted as needed too (a prompt
        read in 40 pieces that each ask for the state of the 3 GB and read their own pages: 7 s). Returns the pages read; 0 = the map as it is."""
        mc = _mincore()
        try:
            from .native_io import native_io
            lib = native_io()
        except Exception:      # noqa: BLE001
            lib = None
        if mc is None or lib is None or len(loc) == 0:
            return 0
        head = s.offset % _PAGE
        base, one = mm.ctypes.data - head, ctypes.create_string_buffer(1)
        probe = (head + loc[np.linspace(0, len(loc) - 1, min(HOT_SAMPLE, len(loc))).astype(np.int64)] * s.row_bytes) // _PAGE
        if all(mc(base + int(p) * _PAGE, 1, one) == 0 and one.raw[0] & 1 for p in probe):
            return 0                                                  # the state of every page of 3 GB costs 0.15 s to ask, this 0.5 ms
        n_pg = (head + s.n_rows * s.row_bytes + _PAGE - 1) // _PAGE
        vec = ctypes.create_string_buffer(n_pg)
        if mc(ctypes.c_void_p(base), ctypes.c_size_t(n_pg * _PAGE), vec) != 0:
            return 0
        cold = (np.frombuffer(vec, np.uint8) & 1) == 0
        first = head + loc * s.row_bytes
        need = np.zeros(n_pg, dtype=bool)
        need[first // _PAGE] = True
        need[(first + s.row_bytes - 1) // _PAGE] = True              # rows here are narrower than a page
        need &= cold
        n_need = int(need.sum())
        if n_need < 2:
            return 0
        pages = np.flatnonzero(cold if n_need * (1 + rest / len(loc)) * 4 >= int(cold.sum()) else need).astype(np.int64) + s.offset // _PAGE
        rc = lib.rowtable_touch(self._fd(s.path, cached=True), pages.ctypes.data, len(pages), _PAGE, native_threads())
        if rc != 0:
            return 0                                                  # the faults of the map read them, or raise
        STATS["paged_in"] = STATS.get("paged_in", 0) + len(pages)
        return len(pages)

    def _map_part_into(self, k: str, rows: np.ndarray, dst: np.ndarray, rest: int = 0) -> None:
        """Read `rows` (sorted unique) of part k from the read-only memmaps into dst; prefill-sized narrow parts spread over native_threads()."""
        n_mm = 0
        nt = max(1, min(native_threads(), 64))
        for s in self._runs(k):
            lo, hi = np.searchsorted(rows, [s.first_row, s.first_row + s.n_rows])
            if hi <= lo:
                continue
            mm = self._mm(k, s)
            loc = rows[lo:hi] - s.first_row
            d = dst[lo:hi]
            n_loc = hi - lo
            if n_loc < self._BIG_MMAP or nt <= 1:
                np.take(mm, loc, axis=0, out=d)
            else:
                if s.row_bytes <= _PAGE:
                    self._page_in(s, mm, loc, rest)
                cut = np.linspace(0, n_loc, nt + 1).astype(np.int64)
                futs = [
                    self._pool.submit(np.take, mm, loc[a:b], 0, d[a:b])
                    for a, b in zip(cut[:-1].tolist(), cut[1:].tolist())
                    if b > a
                ]
                for f in futs:
                    f.result()
            n_mm += 1
        STATS["preads"] += n_mm
        STATS["bytes"] += dst.nbytes

    def _get_row_cache(self, k: str) -> _TableRowCache:
        c = self._row_cache_obj
        if c is None or c.part != k:
            c = self._row_cache_obj = _TableRowCache(sum(self.row_bytes.values()), k, max_rows=self.n_rows)
        return c

    def _native_adaptive(self, u: np.ndarray, out: Dict[str, np.ndarray]) -> set:
        """decode-sized native read. Linux: rowtable_step_first / _rest, one thread: cached rows are copied, the others asked for together (gfx1151 host, 512 rows: 32 of
        them new 3.3 -> 0.9 ms, all new after cached steps 173 -> 6 ms). Where the system has no such read: hot rows cost ~0.3 us on one thread and more with
        wake-ups, cold ones need queue depth, so the last call's per-row time picks the mode (one thread when it was fast, ~1 thread per 2 rows when it was not)"""
        if self._step_read:
            rest = []
            done = self._native_parts(u, out, NATIVE_MIN_WIDTH, None, 1, step=rest)
            if done:
                self._step_rest(rest)
                return done
            self._step_read = False
        hot = getattr(self, "_small_hot", False)
        t0 = time.perf_counter()
        done = set(self._native_big(u, out, 1 if hot else max(1, len(u) // 2)))
        if done:
            self._small_hot = (time.perf_counter() - t0) / len(u) < (5e-6 if hot else 3e-6)
        return done

    def _read_uniq_cached(self, u: np.ndarray, k: str, small: bool = False, rest: int = 0) -> Dict[str, np.ndarray]:
        """F_NOCACHE read with the bounded app-level row cache for every part (wide weights + narrow companion scales, packed in one slot).
        Used for both prefill-sized (>= _BIG_MMAP) and decode-sized (< _BIG_MMAP) requests so hot/repeated rows avoid NVMe F_NOCACHE preads.
        Misses go through the same native C reader as the uncached path, so the first read is unchanged, repeated rows avoid NVMe and no
        companion part ever touches the mmap page cache."""
        order = sorted(self.parts, key=lambda p: self.row_bytes[p], reverse=True)
        widths = {kk: self.row_bytes[kk] for kk in order}
        offs, col = {}, 0
        for kk in order:
            offs[kk] = (col, col + widths[kk])
            col += widths[kk]
        out = {kk: np.empty((len(u), widths[kk]), np.uint8) for kk in order}
        cache = self._get_row_cache(k)
        hit_mask, hit_vals = cache.get(u)
        nh = int(hit_mask.sum())
        if nh:
            assert hit_vals is not None
            for kk in order:
                a, b = offs[kk]
                out[kk][hit_mask] = hit_vals[:, a:b]
        if nh < len(u):
            miss = ~hit_mask
            um = u[miss]
            tmp = {kk: np.empty((len(um), widths[kk]), np.uint8) for kk in order}
            if small:
                # the narrow parts at the same time as the wide one: on the map each cold row is a page fault behind the last one (24 rows of 8 bytes: 2.8 ms, 0.47 ms here)
                rest = [kk for kk in order if widths[kk] < NATIVE_MIN_WIDTH]
                fut = self._pool.submit(self._native_parts, um, tmp, 0, rest, max(1, len(um) // 2)) if rest else None
                done = self._native_adaptive(um, tmp)
                if fut is not None:
                    done |= fut.result()
            else:
                done = set(self._native_big(um, tmp))
            for kk in order:
                if kk not in done:
                    self._map_part_into(kk, um, tmp[kk], rest)
                out[kk][miss] = tmp[kk]
            cache.put(um, np.concatenate([tmp[kk] for kk in order], axis=1))
        STATS["cache_hits"] += nh
        STATS["cache_misses"] += len(u) - nh
        STATS["cache_bytes"] = cache.size()
        return out

    def _read_uniq(self, u: np.ndarray) -> Dict[str, np.ndarray]:
        out = {k: np.empty((len(u), self.row_bytes[k]), np.uint8) for k in self.parts}
        if len(u) == 0:
            return out
        # Prefill-sized requests (>= 2048 unique rows): parallel np.take over persistent read-only
        # memmap eliminates ~100k-400k Python os.preadv syscalls per chunk (identical bytes).
        if len(u) >= self._BIG_MMAP:
            wide = [k for k in self.parts if self.row_bytes[k] >= NATIVE_MIN_WIDTH]
            if self.nocache and len(wide) == 1:
                return self._read_uniq_cached(u, wide[0])
            done = self._native_big(u, out) if (self.nocache or not self._mostly_hot(u)) else set()
            for k in self.parts:
                if k not in done:
                    self._map_part_into(k, u, out[k])
            return out
        # Decode-sized requests (< 2048 unique rows): when F_NOCACHE is active, check and populate
        # the bounded app-level row cache so repeated/hot rows never hit cold NVMe preads.
        wide = [k for k in self.parts if self.row_bytes[k] >= NATIVE_MIN_WIDTH]
        if self.nocache and len(wide) == 1:
            return self._read_uniq_cached(u, wide[0], small=True)
        done = self._native_adaptive(u, out)            # the C reader: no per-row Python; the Python preads below take what it left
        jobs = []
        for k, segs in self.parts.items():
            if k in done:
                continue
            for s in segs:
                lo, hi = np.searchsorted(u, [s.first_row, s.first_row + s.n_rows])
                if hi <= lo:
                    continue
                step = max(1, -(-(hi - lo) // (self.threads * 2)))
                for a in range(lo, hi, step):
                    b = min(hi, a + step)
                    jobs.append((s, u[a:b], out[k][a:b]))
        if len(jobs) <= 1:
            n = self._read_chunk(*jobs[0]) if jobs else 0
        else:
            n = 0
            i = 0
            while i < len(jobs):
                t0 = time.perf_counter()
                n += self._read_chunk(*jobs[i])
                i += 1
                if time.perf_counter() - t0 > self._COLD_S and len(jobs) - i >= 2:
                    futs = [self._pool.submit(self._read_chunk, *j) for j in jobs[i:]]
                    n += sum(f.result() for f in futs)
                    break
        STATS["preads"] += n
        STATS["bytes"] += sum(a.nbytes for k, a in out.items() if k not in done)
        return out

    def read_unique(self, rows) -> tuple[np.ndarray, Dict[str, np.ndarray]]:
        """rows: int array of any shape -> (inv [rows.size], {part: uint8 [n_uniq, row_bytes]}); reuses pending prefetch() results."""
        r = self._check(rows).reshape(-1)
        if r.size == 0:
            return np.empty(0, dtype=np.int64), {k: np.empty((0, self.row_bytes[k]), np.uint8) for k in self.parts}
        key = r.tobytes()
        got = self._take(key)
        t0 = time.perf_counter()
        if got is None:
            u, inv = np.unique(r, return_inverse=True)
            got = (inv, self._read_uniq(u), len(u))
        else:
            STATS["prefetch_hits"] += 1
        inv, d, nu = got
        STATS["calls"] += 1
        STATS["rows"] += len(r)
        STATS["uniq"] += nu
        STATS["seconds"] += time.perf_counter() - t0
        return inv, d

    def read(self, rows, out: Optional[Dict[str, np.ndarray]] = None) -> Dict[str, np.ndarray]:
        """rows: int array of any shape -> {part: uint8 [rows.size, row_bytes]} in request order. out: optional {part: uint8 buffer [>= rows.size, row_bytes]}
        (pinned host memory); the returned arrays are then views of it."""
        inv, d = self.read_unique(rows)
        n = len(inv)
        res = {}
        for k, a in d.items():
            if out is not None:
                np.take(a, inv, axis=0, out=out[k][:n])
                res[k] = out[k][:n]
            else:
                res[k] = a[inv]
        return res

    def prefetch(self, rows) -> Future:
        """Start reading `rows` now; the next `read` of the same rows (same order) takes the result. Keeps the _PENDING newest requests."""
        r = self._check(rows).reshape(-1)
        key = r.tobytes()
        with self._lock:
            for k0, f0, _ in self._pending:              # already queued (read-ahead of the previous prefill chunk): reuse, do not read twice
                if k0 == key:
                    return f0

        def run():
            t0 = time.perf_counter()
            u, inv = np.unique(r, return_inverse=True)
            got = (inv, self._read_uniq(u), len(u))
            STATS["read_s"] = STATS.get("read_s", 0.0) + time.perf_counter() - t0
            return got
        fut = self._pre_pool.submit(run)                 # a shared one-worker pool (share_prefetch): FIFO across the tables of a group
        self._queue(key, fut, len(r))
        return fut

    def _queue(self, key: bytes, fut, n_rows: int) -> None:
        """keep a started read until `_take`: the newest ones, bounded in count and in result bytes (the newest always stays). A dropped one is not
        cancelled (its caller may hold the future); a later read of those rows reads them again."""
        nbytes = n_rows * (sum(self.row_bytes.values()) + 8)          # upper bound: every row distinct, plus the int64 inverse
        with self._lock:
            keep = (self._pending + [(key, fut, nbytes)])[-_PENDING:]
            held = sum(e[2] for e in keep)
            while len(keep) > 1 and held > _PENDING_BYTES:
                held -= keep.pop(0)[2]
            self._pending = keep

    def _step_rest(self, rest: list) -> None:
        from .native_io import native_io
        for k, (fd, base, loc, _, rb, dst), nm, (miss, *_) in rest:
            rc = native_io().rowtable_step_rest(fd, base, loc, nm, rb, dst, miss.ctypes.data)
            if rc != 0:
                raise IOError(f"{self.name}.{k}: native row read failed (rc {rc})")

    def begin(self, rows) -> bool:
        """the part of a decode-sized read that does not wait for the drive, now, on this thread: the cached rows are copied, the others asked for. The next
        `read` of the same rows waits for those only: what the caller does in between hides the drive. False: nothing begun, the read does it all"""
        r = self._check(rows).reshape(-1)
        if not self._step_read or self.nocache or not 0 < r.size < self._BIG_MMAP or min(self.row_bytes.values()) < NATIVE_MIN_WIDTH:
            return False
        u, inv = np.unique(r, return_inverse=True)
        out, rest = {k: np.empty((len(u), self.row_bytes[k]), np.uint8) for k in self.parts}, []
        if not self._native_parts(u, out, NATIVE_MIN_WIDTH, None, 1, step=rest):
            return False
        self._queue(r.tobytes(), _Begun(self, rest, (inv, out, len(u))), r.size)
        return True

    def prefetch_ids(self, row_fn: Callable[[np.ndarray], np.ndarray], token_ids) -> Future:
        """Prefetch ahead from token ids: row_fn (supplied by the block, e.g. the n-gram hash) maps token ids to global row ids."""
        return self.prefetch(row_fn(np.asarray(token_ids)))

    def warm_rows(self) -> int:
        """most rows `warm` may bring ahead of their use without pushing out what is still to be read: half of the row cache; 0 = no such cache"""
        c = self._row_cache_obj
        return 0 if c is None else c.cap // 2

    def warm(self, rows, rest: int = 0) -> Future:
        """rows a later request will ask for, whatever it asks for with them: read into the row cache behind the reads already asked for, nothing kept to hand
        over. rest: about how many more rows the next calls bring"""
        u = np.unique(self._check(rows))
        return self._pre_pool.submit(lambda: self._read_uniq_cached(u, self._row_cache_obj.part, rest=rest) and None)

    def pending(self, rows) -> bool:
        """a prefetch() of exactly these rows (same order) is waiting to be read"""
        key = self._check(rows).reshape(-1).tobytes()
        with self._lock:
            return any(e[0] == key for e in self._pending)

    def _take(self, key: bytes):
        with self._lock:
            for i, (k, f, _) in enumerate(self._pending):
                if k == key:
                    del self._pending[i]
                    break
            else:
                return None
        if f.done():
            return f.result()
        if f.cancel():                                   # still queued behind the read-ahead of other rows: the caller reads them now, first in the C pool
            STATS["queue_skips"] = STATS.get("queue_skips", 0) + 1
            return None
        t0 = time.perf_counter()                         # the read-ahead was not finished when the layer asked: this wait is NVMe time the GPU did not hide
        try:
            return f.result()
        finally:
            STATS["wait_s"] = STATS.get("wait_s", 0.0) + time.perf_counter() - t0
            STATS["waits"] = STATS.get("waits", 0) + 1

    def share_prefetch(self, pool: ThreadPoolExecutor) -> None:
        """prefetch jobs of this table run on `pool` (shared by a group of tables: one worker = the jobs of a chunk read one table after the other in
        submit order, so the first table a chunk needs gets the whole NVMe queue instead of sharing it with the later ones)"""
        self._pre_pool = pool

    def close(self):
        _CACHE_TABLES.discard(self)
        if self._row_cache_obj is not None:
            with _CACHE_LOCK:
                c = self._row_cache_obj
                _CACHE_RESERVED[0] = max(0, _CACHE_RESERVED[0] - c.budget_bytes)
                c.clear()
            self._row_cache_obj = None
        self._pre_pool.shutdown(wait=False)
        self._pool.shutdown(wait=False)
        self._mms.clear()
        for fd in self._fds.values():
            os.close(fd)
        self._fds = {}


def raw_unique_rows(rt, tensor, idx: np.ndarray, n_rows: int, row_bytes: int):
    """the one distinct-rows read of a disk table: idx (flat int64) -> (inv, uint8 [n_uniq, row_bytes]); through the shared reader `rt`
    (SsdRowTable, or None) else straight from the tensor's mapped bytes."""
    if rt is not None:
        inv, d = rt.read_unique(idx)
        return inv, d["weight"]
    uniq, inv = np.unique(idx, return_inverse=True)
    if uniq.size and (int(uniq[0]) < 0 or int(uniq[-1]) >= n_rows):
        raise IndexError(f"row id {int(uniq[0]) if int(uniq[0]) < 0 else int(uniq[-1])} out of range [0, {n_rows})")
    return inv, np.ascontiguousarray(tensor.view().reshape(n_rows, row_bytes)[uniq])


def table_dims(tensor, who: str):
    """(n_rows, dim, row_bytes) of a 2-D row table tensor; ValueError on a non-positive shape or nbytes not a multiple of rows."""
    if len(tensor.shape) != 2 or int(tensor.shape[0]) <= 0 or int(tensor.shape[1]) <= 0:
        raise ValueError(f"{who} requires positive 2-D shape, got {tensor.shape!r} for {tensor.name}")
    if int(tensor.nbytes) <= 0 or int(tensor.nbytes) % int(tensor.shape[0]) != 0:
        raise ValueError(f"{who} nbytes {tensor.nbytes} not divisible by rows {tensor.shape[0]} for {tensor.name}")
    n_rows = int(tensor.shape[0])
    return n_rows, int(tensor.shape[1]), int(tensor.nbytes) // n_rows


def open_table_reader(tensor, n_rows: int, row_bytes: int, threads: int = 16, pre_pool=None):
    """the common SsdRowTable over one disk-backed row table tensor (None when the tensor has no file location)."""
    if tensor.loc is None:
        return None
    rt = SsdRowTable({"weight": SsdRowTable.segments(tensor)}, threads=int(threads), name=getattr(tensor, "name", "table"))
    if pre_pool is not None:
        rt.share_prefetch(pre_pool)
    return rt


class GgufRows:
    """A per-layer token table in any GGUF row format (Hy4: f8_e4m3 [rows, 96]) behind a SsdRowTable: rows(ids) -> f32 [..., k], unique rows
    read and dequantised once. dequant(fmt, raw, k) -> host f32 values, array(np) -> framework array."""

    def __init__(self, rowtable, fmt: str, k: int, dequant, array):
        self.rt, self.fmt, self.k, self.dequant, self.array = rowtable, fmt, k, dequant, array

    def rows(self, ids):
        r = np.asarray(ids, np.int64)
        u, inv = np.unique(r.reshape(-1), return_inverse=True)
        raw = self.rt.read(u)["weight"]
        d = np.asarray(self.dequant(self.fmt.upper(), np.ascontiguousarray(raw), self.k), np.float32).reshape(len(u), self.k)
        return self.array(d[inv].reshape(r.shape + (self.k,)))

    def prefetch(self, ids):
        return self.rt.prefetch(np.unique(np.asarray(ids, np.int64).reshape(-1)))


class EngramRows:
    """One Engram layer's f8 row table ('weight' bytes + 'scale') behind a SsdRowTable, plus the siblings of the other layers (prefetch
    targets). Subclass: array(np) -> framework array, dequant(weight, scale, shape) -> rows of `shape` + (dim,)."""

    def __init__(self, rowtable, layer_id: int, group: list):
        self.rows, self.layer_id, self.group = rowtable, layer_id, group
        if callable(getattr(rowtable, "share_prefetch", None)):
            # one worker for the group: one read already fills the NVMe queue (145K rows/s from 32 to 192 threads, one table or two), so the tables are
            # read one after the other in submit order and the first one, which the device waits for, never shares the drive with the later ones
            pool = next((g._pf_pool for g in group if getattr(g, "_pf_pool", None) is not None), None)
            if pool is None:
                pool = ahead_pool(1, "engram-pre")
            self._pf_pool = pool
            rowtable.share_prefetch(pool)
        self.group.append(self)
        self.layer_pos = None                      # set from the engram spec at first use

    def read_rows(self, row_ids):
        r = np.asarray(row_ids, np.int64)
        ru = getattr(self.rows, "read_unique", None)
        if ru is not None:
            inv, d = ru(r)
            n_uniq = int(d["weight"].shape[0])
            if n_uniq > 0 and n_uniq * 4 <= inv.size * 3:          # enough repeats: dequantise the unique rows once, gather on the device
                uniq = self.dequant(self.array(d["weight"]), self.array(d["scale"]), (n_uniq,))
                idx = self.array(inv.astype(np.int32) if n_uniq < (1 << 31) else inv)
                return uniq[idx].reshape(tuple(r.shape) + (uniq.shape[-1],))
            w = d["weight"][inv] if n_uniq > 0 else d["weight"]
            s = d["scale"][inv] if n_uniq > 0 else d["scale"]
            return self.dequant(self.array(w), self.array(s), r.shape)
        d = self.rows.read(r)
        return self.dequant(self.array(d["weight"]), self.array(d["scale"]), r.shape)

    def read_row_parts(self, parts):
        """rows of several requests (one per batch lane: each the exact ids its prefetch was keyed on, so each is a prefetch hit) -> ONE
        dequantised block [sum of rows, ...]: the same rows, in the same order, as read_rows(np.concatenate(parts))"""
        rs = [np.asarray(p, np.int64) for p in parts]
        if len(rs) > 1:
            cat = np.concatenate(rs)
            pend = getattr(self.rows, "pending", None)
            if pend is None or pend(cat) or not any(pend(r) for r in rs):
                return self.read_rows(cat)
        ds = [self.rows.read(r) for r in rs]
        shape = (sum(int(r.shape[0]) for r in rs),) + tuple(rs[0].shape[1:])
        return self.dequant(self.array(np.concatenate([d["weight"] for d in ds])), self.array(np.concatenate([d["scale"] for d in ds])), shape)
