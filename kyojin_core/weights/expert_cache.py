"""SSD-cold expert cache: a MoE layer keeps only its hottest experts in host memory, the rest is paged from a file on demand (LRU).

  ExpertStore(path, n_experts, expert_bytes, header=0)   fixed-size expert records in one file; read(e) -> owned uint8 array (no page-cache residency)
  write_store(path, blobs)                                write helper (tests, pack tools)
  ExpertCache(store, budget_bytes, pinned=())             LRU of expert records under a byte budget; get(e), get_many(ids), stats
  CacheStats                                              hits / misses / evictions / bytes_read, hit_rate

Policy: strict LRU over expert ids; `pinned` ids are never evicted (e.g. shared experts); budget counts record bytes. get_many() serves the
whole top-k of a token batch: ids already resident are touched first so a miss never evicts an expert of the same call (a call larger than
the budget raises instead of thrashing). The cache returns the stored bytes untouched, so an offloaded expert is byte-identical to a resident one.
Bytes only: the caller views the record as its own dtype/shape, so every backend and weight format shares this layer.
"""
from __future__ import annotations

import os
import threading
from collections import OrderedDict
from dataclasses import dataclass

import numpy as np

from kyojin_core.weights.residency import read_nocache


@dataclass
class CacheStats:
    hits: int = 0
    misses: int = 0
    evictions: int = 0
    bytes_read: int = 0

    @property
    def hit_rate(self) -> float:
        n = self.hits + self.misses
        return self.hits / n if n else 0.0

    def as_dict(self) -> dict:
        return {"hits": self.hits, "misses": self.misses, "evictions": self.evictions,
                "bytes_read": self.bytes_read, "hit_rate": round(self.hit_rate, 6)}


def write_store(path: str, blobs, header: int = 0) -> int:
    """write equal-size expert records back to back after `header` zero bytes; returns the record size"""
    size = None
    with open(path, "wb") as f:
        f.write(b"\0" * header)
        for b in blobs:
            b = np.ascontiguousarray(b).view(np.uint8).reshape(-1)
            if size is None:
                size = b.nbytes
            elif b.nbytes != size:
                raise ValueError("expert records must have the same size")
            f.write(b.tobytes())
    return size or 0


class ExpertStore:
    def __init__(self, path: str, n_experts: int, expert_bytes: int, header: int = 0):
        self.path, self.n, self.size, self.header = path, int(n_experts), int(expert_bytes), int(header)
        need = self.header + self.n * self.size
        if os.path.getsize(path) < need:
            raise ValueError(f"{path}: {os.path.getsize(path)} bytes, need {need}")

    def read(self, e: int) -> np.ndarray:
        if not 0 <= e < self.n:
            raise IndexError(f"expert {e} outside 0..{self.n - 1}")
        out = np.empty(self.size, dtype=np.uint8)
        return read_nocache(self.path, self.header + e * self.size, out)


class ExpertCache:
    def __init__(self, store: ExpertStore, budget_bytes: int, pinned=()):
        self.store = store
        self.pinned = frozenset(int(p) for p in pinned)
        self.capacity = int(budget_bytes) // store.size              # records that fit
        if self.capacity < len(self.pinned):
            raise ValueError("budget smaller than the pinned experts")
        self._lru: OrderedDict[int, np.ndarray] = OrderedDict()
        self._lock = threading.Lock()
        self.stats = CacheStats()
        for p in sorted(self.pinned):                                # pinned = resident from the start, not counted as traffic
            self._lru[p] = store.read(p)

    @property
    def resident(self) -> list:
        return list(self._lru)

    @property
    def resident_bytes(self) -> int:
        return len(self._lru) * self.store.size

    def _evict_one(self, keep: frozenset) -> None:
        for k in self._lru:                                          # oldest first
            if k not in self.pinned and k not in keep:
                del self._lru[k]
                self.stats.evictions += 1
                return
        raise MemoryError("expert cache budget smaller than one call's working set")

    def _get(self, e: int, keep: frozenset) -> np.ndarray:
        buf = self._lru.get(e)
        if buf is not None:
            self._lru.move_to_end(e)
            self.stats.hits += 1
            return buf
        self.stats.misses += 1
        while len(self._lru) >= self.capacity:
            self._evict_one(keep)
        buf = self.store.read(e)
        self.stats.bytes_read += buf.nbytes
        self._lru[e] = buf
        return buf

    def get(self, e: int) -> np.ndarray:
        with self._lock:
            return self._get(int(e), frozenset((int(e),)))

    def get_many(self, ids) -> dict:
        """records for the distinct ids of one call (a token batch's top-k); resident ones are touched first"""
        want = list(dict.fromkeys(int(i) for i in np.asarray(ids).reshape(-1)))
        keep = frozenset(want)
        if len(keep) > self.capacity:
            raise MemoryError(f"{len(keep)} experts in one call, cache holds {self.capacity}")
        with self._lock:
            out = {}
            for e in want:
                if e in self._lru:
                    out[e] = self._get(e, keep)
            for e in want:
                if e not in out:
                    out[e] = self._get(e, keep)
            return out


class RawExperts:
    """a layer's experts as one stacked tensor of RAW packed bytes on the device (the served grouped kernel reads them as they are).
    raw uint8 [E, rows, row_bytes]; scale fp32 [E] or None; q8 = Q8_0 layer (else NVFP4); mm / n_in = reference-backend fallback (dequantise one expert)."""
    _census_role = "experts"                                     # tools/census_model.py: the tensors this object holds are expert weights

    def __init__(self, raw, scale, q8, n_in, dequant_expert):
        self.raw, self.scale, self.q8, self.n_in, self._dq = raw, scale, q8, n_in, dequant_expert

    def mm(self, e, x):
        return x @ self._dq(e).T
