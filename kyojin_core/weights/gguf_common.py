# SPDX-License-Identifier: MIT
"""Backend-neutral constants, base classes, and helpers for GGUF weight loading.

Pure constants, `serve_dtype`, `make_expert_chunk_reader`, `PerExpertStack`, and
base classes live here with zero `torch`, `mlx`, `triton`, `Metal`, or `importlib`
backend loading. The dequantizers, stacks and providers written over an OpTable
live in `kyojin_core.weights.array_bind`."""
from __future__ import annotations

from collections import OrderedDict
import os

import numpy as np

from .formats import (
    BF16_FMT,
    BIG_TABLE_ROWS,  # noqa: F401
    F32_FMT,
)
from .rowtable import open_table_reader, raw_unique_rows, table_dims

SMALL_DENSE_BYTES = 64 << 20
GGUF_FP32_MAX_BYTES = 2 << 20
_CHUNK_DEQ_BYTES = 256 << 20
_INT_DT = {"i64": np.int64, "i32": np.int32}
_DEV_QUANT = ("q4_0", "q8_0", "iq4_nl")
_DRAFT_EXPERTS_Q8 = True  # False = keep a draft-only dense expert stack in bf16
NGRAM_DECODE_ROWS = 1 << 13     # rows of one trellis decode: its int64 temporaries stay a few MB whatever the prompt
NGRAM_STEP_IDS = 256            # row ids of a decode / verify step: decoded on this thread and copied up once. On the card it is a dozen small launches per
#                                 table and session, issued while the step's graph waits for the CPU


def serve_dtype(dtype=None):
    """Dense dtype rule of a torch load: None = default, 'f32' = exact fp32."""
    d = dtype or os.environ.get("KYOJIN_SERVE_DTYPE") or None
    if d in (None, BF16_FMT):
        return None
    if d != F32_FMT:
        raise ValueError(f"KYOJIN_SERVE_DTYPE={d!r}: expected f32 or bf16")
    return d


def make_expert_chunk_reader(t, E: int, chunk: int):
    """Return a callable `src(e0, e1)` reading raw uint8 expert slices [e0:e1] via F_NOCACHE or memmap view."""
    loc, nb = getattr(t, "loc", None), int(getattr(t, "nbytes", 0) or 0)
    if loc is not None and nb > 0:
        from .residency import read_nocache
        per = nb // E
        buf = np.empty(min(chunk, E) * per, np.uint8)
        return lambda e0, e1: read_nocache(loc[0], int(loc[1]) + e0 * per, buf[:(e1 - e0) * per])
    v = np.ascontiguousarray(t.view()).reshape(-1)
    per = v.nbytes // E
    return lambda e0, e1: v[e0 * per:e1 * per]


class _LazyStackBase:
    """Backend-neutral LRU cache over a stacked [E, N, K] GGUF expert tensor."""

    def __init__(self, t, device, dtype):
        self.t, self.device, self.dtype = t, device, dtype
        self.n_experts, self.n_out, self.n_in = int(t.shape[0]), int(t.shape[1]), int(t.shape[2])
        self.cache = OrderedDict()
        self.cap = 96

    def __getitem__(self, e):
        e = int(e)
        w = self.cache.get(e)
        if w is None:
            w = self._load_expert(e)
            self.cache[e] = w
            while len(self.cache) > self.cap:
                self.cache.popitem(last=False)
        else:
            self.cache.move_to_end(e)
        return w

    def mm(self, e, x):
        return x @ self[e].to(x.dtype).T


class _RowTableBase:
    """Backend-neutral SsdRowTable reader plumbing and lifecycle for RowTable."""

    def __init__(self, t, threads: int = 16, pre_pool=None):
        self.t, self.fmt = t, t.fmt
        self.n_rows, self.dim, self.row_bytes = table_dims(t, type(self).__name__)
        self._ssd = open_table_reader(t, self.n_rows, self.row_bytes, threads=threads, pre_pool=pre_pool)

    def _raw_unique(self, idx: np.ndarray):
        return raw_unique_rows(self._ssd, self.t, idx, self.n_rows, self.row_bytes)

    def _ids(self, ids) -> np.ndarray:
        return np.asarray(ids, dtype=np.int64)

    def ngram_rows(self, ids, dev=None):
        """rows of an `exl3_ngram_trellis` table -> fp32 [*ids.shape, dim] on `dev`, decoded by array ops (numpy for a step, else `kit`): each distinct
        row is one ring (codebook value x its scale), plus the bias of the hash head its row id falls in (meta "ngram", weights/source._ngram_parts)"""
        from .pack_ops import ring_values
        o, meta, idx = self.kit.o, self.t.meta["ngram"], self._ids(ids)
        flat = idx.reshape(-1)
        inv, raw = self._raw_unique(flat)
        inv = np.asarray(inv, np.int32).reshape(-1)
        rings = np.ascontiguousarray(raw).view(np.int16)
        head = (np.searchsorted(meta["starts"], flat, side="right") - 1).astype(np.int32)
        if flat.size <= NGRAM_STEP_IDS:
            from kyojin_core.graph.block_math import NP_OPS
            from kyojin_core.ref.exl3 import codebook
            rows = ring_values(NP_OPS, rings, codebook(), self.dim)[inv] + meta["bias"][head]
            return o.put(rows, dev, non_blocking=True).reshape(*idx.shape, self.dim)
        rings = o.put(rings, dev, non_blocking=True)
        dev = o.device_of(rings)
        codebook = self.kit.codebook(dev)
        vals = [ring_values(o, rings[a:a + NGRAM_DECODE_ROWS], codebook, self.dim) for a in range(0, max(1, len(raw)), NGRAM_DECODE_ROWS)]
        vals = vals[0] if len(vals) == 1 else o.concat(vals, 0)
        held = self.__dict__.setdefault("_head_bias", {})
        bias = held.get(str(dev))
        if bias is None:
            bias = held[str(dev)] = o.put(meta["bias"], dev)
        rows = vals[o.put(inv, dev, non_blocking=True)] + bias[o.put(head, dev, non_blocking=True)]
        return rows.reshape(*idx.shape, self.dim)

    def prefetch(self, ids):
        if self._ssd is not None:
            return self._ssd.prefetch(self._ids(ids).reshape(-1))
        return None

    def warm_rows(self) -> int:
        return 0 if self._ssd is None else self._ssd.warm_rows()

    def warm(self, ids, rest: int = 0):
        return self._ssd.warm(self._ids(ids).reshape(-1), rest)

    def begin(self, ids) -> bool:
        return self._ssd is not None and self._ssd.begin(self._ids(ids).reshape(-1))

    def close(self) -> None:
        if self._ssd is not None:
            self._ssd.close()
            self._ssd = None


class PerExpertStack:
    """the stacked weight of a routed-experts block, for a pack that stores every expert as its own tensor."""
    fmt = "stack"

    def __init__(self, ws, pattern, n_experts, backend, bind=None):
        """bind(name) -> the weight as this pack's linears are bound (the provider); None: the stored tensor"""
        self.ws, self.pattern, self.n_experts, self.backend = ws, pattern, n_experts, backend
        self.bind = bind or ws.get
        t0 = ws.get(pattern.format(E=0))
        self.n_in = int(t0.shape[1])
        self.shape = (n_experts, int(t0.shape[0]), self.n_in)

    @property
    def nbytes(self):
        return sum(int(self.ws.get(self.pattern.format(E=e)).nbytes) for e in range(self.n_experts))

    def mm(self, e, x):
        return self.backend.linear(x, weight=self.bind(self.pattern.format(E=e)))

    def __getitem__(self, e):
        return self.ws.get(self.pattern.format(E=e))


class ExpertMat:
    """one projection (w1 | w2 | w3) of the 512 experts of a layer, dequantised per expert on demand (small LRU); .mm(e, x) = x @ W_e.T"""
    _census_role = "experts"
    _census_skip = ("src",)

    def __init__(self, o, src, layer, w, n_in):
        self.o, self.src, self.layer, self.w, self.n_in, self.cache = o, src, layer, w, n_in, {}

    def get(self, e):
        if e not in self.cache:
            if len(self.cache) >= 48:
                self.cache.pop(next(iter(self.cache)))
            self.cache[e] = self.o.put(self.src.mxfp4(self.layer, e, self.w))
        return self.cache[e]

    def mm(self, e, x):
        return x @ self.get(e).to(x.dtype).T
