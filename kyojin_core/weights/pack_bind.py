# SPDX-License-Identifier: MIT
"""Backend-neutral F_NOCACHE pool, descriptors, and orchestration base for pack weight binding.

Pure file I/O (`_FdPool`, `_raw_bytes`, `_NOCACHE`), format constants, and
backend-neutral base classes (`NpRowTable`, `_PackWeightsBase`, etc.) live here
with zero `mlx`, `torch`, `triton`, `Metal`, or `importlib` backend loading.
A provider subclasses `_PackWeightsBase` with `kit` (array_bind.ArrayKit) and the `_make_*` kernel objects (backends/mlx_pack_backend);
the grouped weight objects are in weights/pack_objects."""
from __future__ import annotations

import json
import os
import re
import sys
import threading
import time
from typing import Any, Callable, Optional

import numpy as np

from kyojin_core.weights.exl3_stack import read_ragged

from .array_bind import NvfpRows
from .formats import (
    BF16_FMT,
    F16_FMT,
    F32_FMT,
    FLOAT_FORMATS,
    FP8_B128,
    NGRAM_FMT,
    NP_DTYPE,
    fp8_b128_dense_bytes,
    Q8_0_FMT,
    RAW_FP8_FORMATS,
    is_exl3_fmt,
    quant_tag,
)
from .ggml_dequant import F8_E4M3_TAB, bf16_to_f32
from .gguf_common import _RowTableBase
from .pack_objects import QuantStack, StExpertStack, GgufStack, eval_devpack, exact_member_cls
from .pack_ops import decode_ggml_blocks, dense_expert_names, engram_shards, fmt_view, fp8_blk32
from .pack_descriptor import (
    EXL3_FMTS as _EXL3_FMTS,
    PackDescriptor,
    RAW_DEV_BLOCK_BYTES,
    raw_dev_rows_ok,
    all_source_names,
    cb_of,
    dense_ahead_plan,
    dense_ahead_window,
    exl3_expert_order,
    exl3_expert_prefix,
    exl3_hadamard_keys,
    exl3_ud_prefix,
    is_gguf_expert_stack,
    is_quant_row_table,
    mla_absorb_role as _mla_absorb_role,
    mlx_quant_prefix,
    mx5_expert_names,
    plan_fused_group,
    plan_fusion_groups,
    quant_params as _mlx_quant_params,
    slice_names,
    st_expert_names,
    st_prefix as _st_prefix,
    stored_in_parts,
    validate_mlx_quant_concat,
    validate_positive_shape,
    validate_st_expert_packs,
)
from .provider import Provider
from .read_ahead import SetReadAhead
from .residency import open_nocache
from .rowtable import SsdRowTable
from .safetensors import DTYPES as _ST_DTYPES
from .source import WeightSource, count_indexed, layout_of, open_weights

_NOCACHE = True
_F8_E4M3_LUT = F8_E4M3_TAB
_ROWTABLE_FMTS = frozenset((*FLOAT_FORMATS, *RAW_FP8_FORMATS, NGRAM_FMT))
_ST_TAG = {fmt: tag for tag, (fmt, _sz) in _ST_DTYPES.items()}


class _FdPool:
    """Thread-safe F_NOCACHE file-descriptor pool (darwin-only F_NOCACHE set before publication)."""

    def __init__(self):
        self._lock = threading.Lock()
        self._fds: dict[str, int] = {}
        self._tls = threading.local()
        self._ahead: dict = {}
        self._ahead_ex = None

    def get(self, path: str) -> int:
        with self._lock:
            fd = self._fds.get(path)
            if fd is not None:
                return fd
        fd = open_nocache(path, _NOCACHE)
        with self._lock:
            existing = self._fds.get(path)
            if existing is not None:
                os.close(fd)
                return existing
            self._fds[path] = fd
            return fd

    _PREAD_CHUNK = 64 << 20  # macOS pread/preadv returns EINVAL for single reads > INT_MAX (e.g. >2 GiB embed tables)
    _PG = 16384              # macOS Apple Silicon page size: F_NOCACHE only bypasses UBC for page-aligned off/len/buf

    def pread_into(self, path: str, offset: int, dest: memoryview) -> None:
        fd = self.get(path)
        nbytes = len(dest)
        if _NOCACHE and sys.platform == "darwin" and nbytes > 0:
            pg = self._PG
            lo = offset - (offset % pg)
            hi = ((offset + nbytes + pg - 1) // pg) * pg
            total = hi - lo
            chunk_sz = self._PREAD_CHUNK
            need_sz = min(total, chunk_sz) + pg
            scratch = getattr(self._tls, "scratch", None)
            if scratch is None or scratch.size < need_sz:
                scratch = self._tls.scratch = np.empty(need_sz, dtype=np.uint8)
            base = (-scratch.ctypes.data) % pg
            written = 0
            pos = lo
            while pos < hi and written < nbytes:
                want = min(hi - pos, chunk_sz)
                sv = memoryview(scratch)[base:base + want]
                got = 0
                while got < want:
                    r = os.preadv(fd, [sv[got:]], pos + got)
                    if r <= 0:
                        break
                    got += r
                c_lo = max(pos, offset)
                c_hi = min(pos + got, offset + nbytes)
                if c_hi > c_lo:
                    cnt = c_hi - c_lo
                    dest[written:written + cnt] = sv[c_lo - pos:c_hi - pos]
                    written += cnt
                if got < want:
                    break
                pos += want
            if written < nbytes:
                raise OSError(f"short pread on {path} at {offset + written} ({written}/{nbytes})")
            return
        got = 0
        while got < nbytes:
            end = min(nbytes, got + self._PREAD_CHUNK)
            r = os.preadv(fd, [dest[got:end]], offset + got)
            if r <= 0:
                raise OSError(f"short pread on {path} at {offset + got}")
            got += r

    def read_ranges(self, path: str, offs, lens, out: np.ndarray, dsts, threads: int | None = None) -> None:
        """Byte ranges `(offs[i], lens[i])` of one file -> `out.view(uint8)[dsts[i]:+lens[i]]` in parallel."""
        n = len(offs)
        if n == 0:
            return
        from .fastload import load_workers
        nt = int(threads or load_workers())
        flat = out.reshape(-1).view(np.uint8)
        fd = self.get(path)
        from .native_io import native_io
        lib = native_io()
        if lib is not None and hasattr(lib, "bulk_read"):
            a = [np.ascontiguousarray(x, dtype=np.int64) for x in (offs, lens, dsts)]
            rc = lib.bulk_read(fd, int(bool(_NOCACHE and sys.platform == "darwin")), n, a[0].ctypes.data, a[1].ctypes.data, a[2].ctypes.data,
                               flat.ctypes.data, nt, self._PREAD_CHUNK)
            if rc != 0:
                raise OSError(rc if rc > 0 else 5, f"bulk read of {n} ranges from {path} failed ({rc})")
            return
        from concurrent.futures import ThreadPoolExecutor
        mv = memoryview(flat)
        with ThreadPoolExecutor(max_workers=min(nt, n)) as ex:
            list(ex.map(lambda i: self.pread_into(path, int(offs[i]), mv[int(dsts[i]):int(dsts[i]) + int(lens[i])]), range(n)))

    def _read_buf(self, path: str, offset: int, nbytes: int) -> bytearray:
        buf = bytearray(nbytes)
        if nbytes:
            self.read_ranges(path, [offset], [nbytes], np.frombuffer(buf, dtype=np.uint8), [0], threads=1)
        return buf

    def prefetch(self, path: str, offset: int, nbytes: int) -> None:
        """Start reading a byte range on a background thread; the next pread of that range takes the result."""
        key = (path, int(offset), int(nbytes))
        with self._lock:
            if key in self._ahead:
                return
            if self._ahead_ex is None:
                from concurrent.futures import ThreadPoolExecutor
                self._ahead_ex = ThreadPoolExecutor(max_workers=4, thread_name_prefix="pool-read-ahead")
            self._ahead[key] = self._ahead_ex.submit(self._read_buf, *key)

    def drop_ahead(self, keys) -> None:
        with self._lock:
            for k in keys:
                f = self._ahead.pop(k, None)
                if f is not None:
                    f.cancel()

    def pread(self, path: str, offset: int, nbytes: int) -> bytearray:
        with self._lock:
            f = self._ahead.pop((path, int(offset), int(nbytes)), None)
        if f is not None:
            return f.result()
        return self._read_buf(path, offset, nbytes)

    def close(self) -> None:
        with self._lock:
            fds = list(self._fds.values())
            self._fds.clear()
            ex, self._ahead_ex, self._ahead = self._ahead_ex, None, {}
        if ex is not None:
            ex.shutdown(wait=True, cancel_futures=True)
        self._tls = threading.local()
        for fd in fds:
            try:
                os.close(fd)
            except OSError:
                pass


def _raw_bytes(t, pool: _FdPool) -> memoryview:
    if t.loc is not None and _NOCACHE:
        return memoryview(pool.pread(t.loc[0], t.loc[1], t.nbytes))
    return memoryview(t.view()).cast("B")


def gather_tensors(pool: _FdPool, tensors, out: np.ndarray, dsts) -> None:
    """the raw bytes of `tensors` (weights.Tensor handles) into out.view(uint8) at byte offsets `dsts`: every disk-backed one of a file in one parallel bulk
    read, the others (in-memory sources) copied"""
    flat = out.reshape(-1).view(np.uint8)
    by_file: dict = {}
    for t, d in zip(tensors, dsts):
        if t.loc is not None and _NOCACHE:
            by_file.setdefault(t.loc[0], []).append((int(t.loc[1]), int(t.nbytes), int(d)))
        else:
            flat[int(d):int(d) + int(t.nbytes)] = np.frombuffer(_raw_bytes(t, pool), dtype=np.uint8)
    for path, items in by_file.items():
        o, ln, ds = (np.fromiter((x[i] for x in items), np.int64, len(items)) for i in range(3))
        pool.read_ranges(path, o, ln, flat, ds)


def read_expert_set(ws, pre: str, read_stack) -> list:
    """the host side of the expert stack set `pre` (`<layer>.moe.experts`): one `read_stack` dict per projection the pack holds, under "proj" """
    out = []
    for proj in ("gate", "up", "down"):
        if n := count_indexed(ws, f"{pre}.{{}}.{proj}.weight"):
            out.append(dict(read_stack([ws.get(f"{pre}.{e}.{proj}.weight") for e in range(n)]), proj=proj))
    return out


class ExpertSets:
    """The host side of the expert stacks of one weight source, for an engine that binds them one projection at a time (torch): the bulk reader reads a
    whole layer, and the layers after it are read ahead while this one is copied to the device"""

    def __init__(self, ws):
        self.ws, self.pool, self.held, self.key, self.bound = ws, _FdPool(), {}, None, set()
        order = exl3_expert_order(ws.names(), lambda n: exl3_expert_prefix(ws, n))
        order.sort(key=lambda p: [int(x) if x.isdigit() else x for x in re.split(r"(\d+)", p)])      # layers are bound in the order they run
        self.ahead = SetReadAhead(self._read, order)

    @classmethod
    def of(cls, ws) -> "ExpertSets":
        """the one reader of `ws`, closed with it"""
        sets = ws.__dict__.get("_expert_sets")
        if sets is None:
            sets = ws.__dict__["_expert_sets"] = cls(ws)
            ws._closers.append(sets)
        return sets

    def _read(self, pre: str) -> list:
        return read_expert_set(self.ws, pre, lambda ts: read_ragged(ts, lambda t, out, d: gather_tensors(self.pool, t, out, d)))

    def take(self, pre: str, proj: str) -> dict:
        """the host dict (weights/exl3_stack.read_ragged) of one projection of set `pre`; each is handed out once"""
        if pre != self.key or proj not in self.held:
            self.key, self.held = pre, {h["proj"]: h for h in self.ahead.take(pre, self.bound)}
            self.bound.add(pre)
        return self.held.pop(proj)

    def close(self) -> None:
        self.ahead.close()
        self.held = {}
        self.pool.close()
        self.ws.__dict__.pop("_expert_sets", None)


class _BiasedLinear:
    def __init__(self, inner, bias):
        self.inner, self.bias = inner, bias
        self.fmt = getattr(inner, "fmt", None)

    def __call__(self, x):
        return self.inner(x) + self.bias.astype(x.dtype)


def _make_foreign_linear(FL, pk, out_dtype):
    """the device linear of a host Pack; the Pack itself is NOT kept (its numpy payload would stay resident next to the device copy: two copies of every weight)"""
    maker = getattr(FL, "make_linear", None) or FL.ForeignLinear
    lin = maker(pk, None, out_dtype)
    lin.pack_fmt = getattr(pk, "fmt", None)
    return lin


class _WsCheckpoint:
    """vendor_input.Checkpoint view of a safetensors WeightSource (native names, raw bytes read through the provider's pread pool), for the V1 Pack builders."""

    def __init__(self, ws, pool, config: dict):
        self.ws, self.pool, self.config = ws, pool, config
        self._info = None

    def info(self):
        if self._info is None:
            self._info = {t.native: (_ST_TAG.get(t.fmt, t.fmt.upper()), tuple(int(d) for d in t.shape))
                          for t in (self.ws.get(n) for n in self.ws.names()) if t.native and t.fmt not in _EXL3_FMTS}
        return self._info

    def raw(self, name):
        from . import vendor_input as VI
        t = self.ws.get(name)
        tag = _ST_TAG.get(t.fmt, t.fmt.upper())
        a = np.frombuffer(_raw_bytes(t, self.pool), dtype=VI._NP[tag]).reshape(tuple(int(d) for d in t.shape))
        return tag, tuple(int(d) for d in t.shape), a

    def f32(self, name):
        from . import vendor_input as VI
        tag, _, a = self.raw(name)
        return VI.to_f32(tag, a)

    def scale_f32(self, name):
        from . import vendor_input as VI
        tag, _, a = self.raw(name)
        return VI.scale_to_f32(tag, a)


class NpRowTable(_RowTableBase):
    """Backend-neutral disk-backed lookup/Engram table over SsdRowTable (C native_io parallel pread, mincore memmap, async prefetch)."""
    _is_row_table = True
    kit = None                                    # ArrayKit: set by kit.bound(...), needed by the device-array methods

    @property
    def device_rows(self) -> bool:
        """rows() decodes on the device: a batched read joins them there instead of bringing each back through rows_np"""
        return self.fmt == NGRAM_FMT

    def rows(self, ids):
        return self.ngram_rows(ids) if self.device_rows else self.kit.o.put(self.rows_np(ids))

    def __init__(self, tensor, pool=None, pre_pool=None):
        super().__init__(tensor, pre_pool=pre_pool)
        self._owns_pool = pool is None
        self._pool = pool if pool is not None else _FdPool()

    def rows_np(self, ids) -> np.ndarray:
        """rows of `ids` as float32 [*ids.shape, dim]"""
        if self.device_rows:
            return self.kit.o.host(self.ngram_rows(ids))
        idx = np.asarray(ids, dtype=np.int64)
        flat = idx.reshape(-1)
        if flat.size == 0:
            return np.empty((*idx.shape, self.dim), dtype=np.float32)
        inv, raw_u = self._raw_unique(flat)
        return self._decode(raw_u, int(raw_u.shape[0]))[inv].reshape(*idx.shape, self.dim)

    def _decode(self, raw_u, n_u: int) -> np.ndarray:
        """n_u stored rows -> float32 [n_u, dim]"""
        if self.fmt == BF16_FMT:
            return bf16_to_f32(raw_u.view(np.dtype("<u2")).reshape(n_u, self.dim))
        if self.fmt == F16_FMT:
            return raw_u.view(np.dtype("<f2")).reshape(n_u, self.dim).astype(np.float32)
        if self.fmt == F32_FMT:
            return raw_u.view(np.dtype("<f4")).reshape(n_u, self.dim)
        if self.fmt in RAW_FP8_FORMATS:
            return _F8_E4M3_LUT[raw_u.reshape(n_u, self.dim)]
        raise NotImplementedError(f"{type(self).__name__}: unsupported row format {self.fmt!r}")

    def close(self) -> None:
        super().close()
        if self._owns_pool:
            self._pool.close()


class NpGgufRowTable(NpRowTable):
    """GGUF quantized embedding/lookup table backed by the common SsdRowTable (C native_io + mincore memmap + async prefetch).
    Also callable as a linear (`weight(x)`) for tied-embedding `lm_head` graphs (lazily builds ForeignLinear once)."""
    _is_gguf_row_table = True
    _linear = _emb = None

    def device_ok(self) -> bool:
        """True iff the rows can be gathered ON the device from a resident copy of the stored blocks (V1 StoredEmbedding, its emb_stored_all rule: a type
        with a dequant kernel, the kernel's row alignment, Metal). Then an embed reads them inside the step (traceable: compiled and pipelined decode need
        no host read). Costs the table's stored bytes in device memory, as V1."""
        return self.kit.foreign_linear().stored_rows_on_device(self.fmt, self.dim)

    # ---- raw-byte device rows (q5_0 / q4_0 / q8_0): the resident raw blocks, decoded by array ops inside a traced step ----
    def raw_dev_ok(self) -> bool:
        """True iff the rows can be gathered + decoded on the device from the resident RAW blocks (formats without a stored-pack kernel): then a table read
        inside a compiled step needs no host read (the PLE n-gram table: the next step's rows follow from the device-side token). Costs the table's
        bytes in device memory; the table is capped at 24 GB."""
        if not raw_dev_rows_ok(self.fmt, self.dim, self.row_bytes, int(self.t.nbytes)):
            return False
        return self.kit.gpu()

    def _stored(self):
        """the whole table as its stored bytes [rows, row_bytes]"""
        return fmt_view(_raw_bytes(self.t, self._pool), (self.n_rows, self.row_bytes))

    def materialize_raw(self) -> None:
        if getattr(self, "_raw_dev", None) is None:
            self._raw_dev = self.kit.o.put(self._stored())
            self.kit.o.eval(self._raw_dev)

    def take_raw(self, ids):
        """rows of `ids` (device int array, any shape) -> float32 [*ids.shape, dim], bit-equal to rows_np (ggml_dequant): gather + decode on the device (traceable)"""
        o = self.kit.o
        flat = o.cast(ids.reshape(-1), "int32")
        N, nb = int(flat.shape[0]), self.dim // 32
        f = str(self.fmt).lower()
        b = o.gather(self._raw_dev, flat, 0).reshape(N, nb, RAW_DEV_BLOCK_BYTES[f])
        return decode_ggml_blocks(o, b, f).reshape(*ids.shape, self.dim)

    def materialize(self) -> None:
        """device_ok tables: build the resident stored copy now (load time) instead of at the first embed"""
        if self._emb is None and self.device_ok():
            self.take(self.kit.o.zeros((1,), "int32"))

    def take(self, ids):
        """the rows of `ids` (device int array, any shape) gathered and dequantised on the device -> fp16 [*ids.shape, dim] (device_ok() tables)"""
        if self._emb is None:
            o, FL = self.kit.o, self.kit.foreign_linear()
            self._emb = FL.StoredEmbedding(self.kit.foreign_gguf().to_pack(self.fmt.upper(), self._stored(), self.dim))
            eval_devpack(o, self._emb.dev)
            # MLX binds an input under 8 elements in the `constant` address space and the decode kernels read `device` pointers: one row of a narrow
            # table (IQ3_XXS, 1024 wide: 4 scale words) is read with repeats of itself
            self._min_rows = max(-(-8 // max(1, a.size // self.n_rows)) for a in self._emb.dev.arrays() if a.ndim and a.shape[0] == self.n_rows)
        n = int(np.prod(ids.shape))
        if 0 < n < self._min_rows:
            flat = ids.reshape(-1)
            return self._emb(self.kit.o.concat([flat] + [flat[:1]] * (self._min_rows - n), 0))[:n].reshape(*ids.shape, self.dim)
        return self._emb(ids)

    def rows(self, ids):
        r = np.asarray(ids, dtype=np.int64)
        if r.size == 0:
            return self.kit.o.zeros((*r.shape, self.dim), "float32")
        return super().rows(r)

    def _decode(self, raw_u, n_u: int):
        """the rows dequantised on the host"""
        return np.asarray(self.kit.foreign_gguf().dequant(self.fmt.upper(), raw_u, self.dim), dtype=np.float32).reshape(n_u, self.dim)

    def __call__(self, x):
        if self._linear is None:
            pk = self.kit.foreign_gguf().to_pack(self.fmt.upper(), self._stored(), self.dim)
            self._linear = _make_foreign_linear(self.kit.foreign_linear(), pk, self.kit.o.dtype("float16"))
        return self._linear(x)


class _QuantLinearBase:
    """Backend-neutral metadata holder for MLX-native quantised linears/embeddings."""

    def __init__(self, w, scales, biases, group_size: int, bits: int, mode: str, global_scale=None):
        self.w, self.scales, self.biases = w, scales, biases
        self.group_size, self.bits, self.mode, self.global_scale = int(group_size), int(bits), str(mode), global_scale
        self.out_features = int(w.shape[0])
        self.in_features = int(w.shape[-1]) * 32 // self.bits

    def _kw(self):
        kw = {"group_size": self.group_size, "bits": self.bits, "mode": self.mode}
        if self.global_scale is not None:
            kw["global_scale"] = self.global_scale
        return kw

    def rows(self, ids):
        o = self.o
        idx = o.cast(ids, "int32") if o.is_tensor(ids) else o.put(np.asarray(list(ids), np.int32))
        return self._dequantize(self.w[idx], self.scales[idx], None if self.biases is None else self.biases[idx])

    def __getitem__(self, ids):
        return self.rows(ids)


class _Exl3MultiLinearBase:
    """Backend-neutral shape and group holder for grouped EXL3 linears."""

    def __init__(self, groups: list, fq_in: bool = False):
        self.groups = groups
        self.num_groups = len(groups)
        self.fq_in = fq_in
        self.in_features = int(groups[0].kin) if groups and hasattr(groups[0], "kin") else 0
        self.out_features = int(groups[0].nout) if groups and hasattr(groups[0], "nout") else 0
        self._mgrp = None

    def _group_kernel(self):
        """the one-launch group kernel over `self.groups`, or None (this backend has none)"""
        return None

    def _get_mgrp(self):
        if self._mgrp is None:
            try:
                self._mgrp = self._group_kernel() or False
            except Exception:  # noqa: BLE001 - no fused kernel for these groups: the per-group path below serves them
                self._mgrp = False
        return self._mgrp or None

    def _fused(self, x):
        """fast one-launch decode of [1, G, T, K] fp16 on the GPU (T within the kernel's limit), else None"""
        if (x.ndim == 4 and x.shape[0] == 1 and x.shape[1] == self.num_groups and x.shape[-1] % 128 == 0
                and self.o.dtype_of(x) == "float16" and self.kit.gpu()):
            mg = self._get_mgrp()
            if mg is not None and mg.can_fuse(int(x.shape[2])):
                return self.o.cast(mg.fused(x.squeeze(0), fq8=self.fq_in)[None], "float16")
        return None

    def __call__(self, x):
        y = self._fused(x)
        if y is not None:
            return y
        o = self.o
        if not self.fq_in:
            return o.stack([g(x[:, i]) for i, g in enumerate(self.groups)], 1)
        outs = []
        for i, g in enumerate(self.groups):
            xi = x[:, i]
            if getattr(g, "fmt", None) in _EXL3_FMTS:
                outs.append(g(xi, fq8=True))
                continue
            sh = xi.shape
            y = g(self._fq(xi if xi.ndim == 2 else xi.reshape(-1, sh[-1])))
            outs.append(y if xi.ndim == 2 else y.reshape(*sh[:-1], y.shape[-1]))
        return o.stack(outs, 1)


def read_st_expert_packs(owner, names: list) -> list:
    """Read per-expert safetensors packs in expert order (expert 0 first to populate shared caches, experts 1.. on load_workers() threads)."""
    from .fastload import load_workers

    def one(n):
        got = owner.st_linear_pack(owner.ws.get(n))
        if got is None:
            raise ValueError(f"{n}: per-expert tensor is not a quantised safetensors linear")
        return got[1]

    out = [one(n) for n in names[:1]]
    rest = names[1:]
    nw = load_workers()
    if nw > 1 and len(rest) > 1:
        from concurrent.futures import ThreadPoolExecutor
        with ThreadPoolExecutor(max_workers=min(nw, len(rest))) as ex:
            out += list(ex.map(one, rest))
    else:
        out += [one(n) for n in rest]
    validate_st_expert_packs(names[0], out)
    return out


class _PackWeightsBase(Provider):
    """Backend-neutral weight source orchestration, caching, aliasing, read-ahead, and lifecycle for pack weight providers."""

    binds_in_perm = True
    MOE_AHEAD = 2                                 # expert stack sets (host memory ~4.7 GB each on a 256-expert EXL3 layer) read ahead of the bind cursor
    DENSE_AHEAD_BYTES = 1 << 30                   # host bytes of dense tensors read ahead of the bind cursor
    DENSE_AHEAD_MAX = 512 << 20                   # a single tensor above this is read inline (embedding / lm_head tables)

    def _is_kind(self, kind: str) -> bool:
        return getattr(self.ws, "kind", None) == kind

    def __init__(
        self,
        path_or_ws: Any,
        *,
        family: Optional[str] = None,
        exl3_factory: Optional[Callable] = None,
        config: Optional[dict] = None,
    ):
        self._owns_ws = not isinstance(path_or_ws, WeightSource)
        super().__init__(None, open_weights(path_or_ws, family=family) if self._owns_ws else path_or_ws)
        if not self._owns_ws:
            self._config = dict(config or {})
        else:
            self._config = dict(config) if config is not None else PackDescriptor.raw_config_json(str(path_or_ws))
        self._fuse_of: dict = {}                    # canonical weight -> its same-input group (plan_fusion), consumed when the group is bound
        self.exl3_factory = exl3_factory
        self._aliases = {}
        self._pool = _FdPool()
        self._row_pool = _FdPool()
        self._ssd_group: list = []
        self.load_prof: dict = {}                      # load profile counters (moe_wait_s: main thread blocked on the expert read; moe_dev_s: device copy)

    _make_quant_stack = staticmethod(QuantStack)

    def _make_st_expert_stack(self, names: list):
        return StExpertStack(self, names)

    def _make_row_table(self, t):
        return self.kit.bound(NpRowTable)(t, self._row_pool, pre_pool=self._get_rt_pre_pool())

    def _make_gguf_row_table(self, t, pre_pool=None):
        return self.kit.bound(NpGgufRowTable)(t, self._row_pool, pre_pool=pre_pool)

    def _make_gguf_stack(self, t):
        return self.kit.bound(GgufStack)(t, self._pool)

    def _make_foreign_lin(self, pk):
        return _make_foreign_linear(self.kit.foreign_linear(), pk, self.kit.o.dtype("float16"))

    def _mxfp4_experts(self, name: str):
        k = mx5_expert_names(self.ws, name)
        if k is None:
            return None
        pre = f"{k[0]}.experts"
        n = count_indexed(self.ws, f"{pre}.{{}}.{k[1]}.weight")
        return self.kit.mxfp4_experts(*([self.ws.get(f"{pre}.{e}.{k[1]}.{w}") for e in range(n)] for w in ("weight", "weight_scale")))

    def st_linear_pack(self, t):
        """(classify_linear dict, V1 Pack) of a quantised safetensors linear, or None when dense."""
        from . import vendor_input as VI
        pre = _st_prefix(str(getattr(t, "native", "") or ""))
        if pre is None:
            return None
        ck = self._st_checkpoint()
        c = VI.classify_linear(ck.info(), pre)
        if c is None or c["fmt"].startswith("dense_") or c["fmt"] == "mxfp4_blocks":
            return None
        return c, self.kit.foreign_linear().st_linear_pack(ck, c, VI._config_block(self._config), pre)

    def names(self) -> set[str]:
        return all_source_names(self.ws)

    def _st_checkpoint(self) -> "_WsCheckpoint":
        ck = self.__dict__.get("_st_ck")
        if ck is None:
            ck = self.__dict__["_st_ck"] = _WsCheckpoint(self.ws, self._pool, self._config)
        return ck

    def _gather(self, tensors, out: np.ndarray, dsts) -> None:
        gather_tensors(self._pool, tensors, out, dsts)

    def _read_exl3_stack(self, ts: list) -> dict:
        """HOST side of one EXL3 expert stack (the per-expert linears `ts`), read by the parallel bulk reader"""
        return read_ragged(ts, self._gather)

    def _read_exl3_moe(self, pre: str) -> list:
        """one EXL3 expert stack set, a stack per projection (no device work, so it runs on a read-ahead thread while the previous layer is copied to the device)"""
        return read_expert_set(self.ws, pre, self._read_exl3_stack)

    def _moe_read(self, pre: str) -> list:
        """the host read of `pre` (taken from the read-ahead when it was started), and the read-ahead of the stack set that follows it in the binding
        order (sorted names), so the disk reads layer j + 1 while layer j is copied to the device. MOE_AHEAD sets at most, fewer when the memory left gets short."""
        ahead = getattr(self, "_moe_ahead", None)
        if ahead is None:
            order = exl3_expert_order(self.names(), lambda n: exl3_expert_prefix(self.ws, n))
            ahead = self._moe_ahead = SetReadAhead(lambda p: self._read_exl3_moe(p), order, self.MOE_AHEAD)
        t0 = time.perf_counter()
        host = ahead.take(pre, self.cache)
        self.load_prof["moe_wait_s"] = self.load_prof.get("moe_wait_s", 0.0) + time.perf_counter() - t0
        self.load_prof["moe_bytes"] = self.load_prof.get("moe_bytes", 0) + sum(int(h["buf"].nbytes) for h in host)
        return host

    def plan_fusion(self, graph) -> list:
        """Same-input linear fusion (weights/fuse_linear.py): remembers the graph's groups; each is bound as one concatenated linear on its first lookup.
        Returns the groups (canonical names)."""
        groups, self._fuse_of = plan_fusion_groups(self.ws, graph, self.cache)
        return groups

    def __contains__(self, name: str) -> bool:
        canon = self._aliases.get(name, name)
        return canon in self.cache or name in self.ws or stored_in_parts(self.ws, name)

    def _bind_missing(self, name: str):
        """a name the source does not store: the grouped object that serves it, or None"""
        shards = engram_shards(self.ws, name)
        if shards:                                    # an n-gram table split in shards: its rows are read from the disk
            self.bound[name] = f"ssd-rows-{len(shards)}"
            return SsdRowTable.from_shards(self.ws, {"weight": shards}, threads=16, name=name)
        for match, bind in ((exl3_expert_prefix, self._bind_exl3_moe), (exl3_ud_prefix, lambda ud: self._bind_exl3_ud(*ud))):
            key = match(self.ws, name)
            if key is not None:
                pre = key if isinstance(key, str) else key[0]
                if pre not in self.cache:
                    self.cache[pre] = bind(key)
                return self.cache[pre]
        en = st_expert_names(self.ws, name)
        if en is not None:
            self.bound[name] = f"st-experts-{len(en)}"
            return self._make_st_expert_stack(en)
        qx = self._mxfp4_experts(name)
        if qx is not None:
            self.bound[name] = f"mxfp4-experts-{qx.n_experts}"
            return qx
        de = dense_expert_names(self.ws, name)
        if de is not None:
            v = self.kit.o.stack([self._to_array(self.ws.get(n)) for n in de], 0)
            self.kit.o.eval(v)
            self.bound[name] = f"dense-experts-{len(de)}"
            return v
        sl = slice_names(self.ws, name)
        if sl is None:
            return None
        groups = [self._bind(sn, self.ws.get(sn)) for sn in sl]
        self.bound[name] = f"exl3-multi-{len(groups)}"
        return self._make_exl3_multi(groups, fq_in=bool(layout_of(self.ws, "act_fp8_fake_quant", False)))

    def _bind_named(self, canon: str, t):
        if canon in self._fuse_of:
            self._bind_fused(self._fuse_of.pop(canon))
            if canon in self.cache:
                return self.cache[canon]
        return super()._bind_named(canon, t)

    def _finish(self, val):
        return self._dense_cast(val)

    def _bind_exl3_ud(self, pre: str, n: int):
        stacks = {
            proj: self._dev_exl3_stack_host(self._read_exl3_stack([self.ws.get(f"{pre}.{e}.{role}.weight") for e in range(n)]))
            for proj, role in (("up", "w1"), ("down", "w2"))
        }
        self.kit.clear_cache()
        self.bound[pre] = f"exl3-ud-moe-{n}"
        return self._make_exl3_ud(stacks, n)

    def _bind_exl3_moe(self, pre: str):
        n = count_indexed(self.ws, f"{pre}.{{}}.gate.weight")
        hosts = self._moe_read(pre)
        t_dev = time.perf_counter()
        stacks = {h["proj"]: self._dev_exl3_stack_host(h) for h in hosts}
        self.kit.clear_cache()
        self.load_prof["moe_dev_s"] = self.load_prof.get("moe_dev_s", 0.0) + time.perf_counter() - t_dev
        fq_in = bool(layout_of(self.ws, "act_fp8_fake_quant", False))
        obj = self._make_exl3_moe(stacks, n, fq_in=fq_in)
        self.bound[pre] = f"exl3-moe-{n}"
        return obj

    def _bind_st_linear(self, name: str, t):
        got = self.st_linear_pack(t)
        if got is None:
            return None
        c, pk = got
        lin = self._make_foreign_lin(pk)
        self.bound[name] = f"foreign-st-{c['fmt']}-{pk.fmt}"
        return lin

    def _dev_exl3_stack_host(self, h: dict):
        """one host-side expert stack (`_read_exl3_stack`) on the device; the host buffer is dropped as soon as it is uploaded"""
        o = self.kit.o
        words = o.put(h.pop("buf"))
        o.eval(words)
        st = self.kit.exl3_stack(words, *(o.put(h[k]) for k in ("off", "ks", "suh", "svh")), h["kt"], h["nt"], h["cb"], *((h.get("kt_of"), h.get("nt_of")) if "kt_of" in h or "nt_of" in h else ()))
        o.eval(st.offset, st.k, st.suh, st.svh)
        self.kit.clear_cache()
        return st

    def _bind_fused(self, names: list):
        """Bind a same-input group: group eligible ForeignLinears over one concatenated DevPack."""
        FL = self.kit.foreign_linear()
        lins = {}
        for n in names:
            v = self._bind(n, self.ws.get(n))
            self.cache[n] = v
            if type(v) is FL.ForeignLinear and getattr(v, "_in_perm", None) is None and getattr(v, "_bias", None) is None:
                lins.setdefault((v.fmt, v.in_features, v.out_dtype), []).append((n, v))
        for part in lins.values():
            if len(part) < 2 or not FL.group_ok([v for _, v in part]):
                continue
            dev = FL.DevPack.grouped([v.dev for _, v in part])
            planned = plan_fused_group(FL, dev, [v.dev for _, v in part], [v.out_features for _, v in part])
            if planned is None:
                del dev
                continue
            alone, cuts = planned
            eval_devpack(self.kit.o, dev)
            grp = FL._Group(dev, cuts)
            for i, (n, v) in enumerate(part):
                gm = exact_member_cls(FL)(grp, i, v, alone[i])
                gm._ab = (cuts[i], cuts[i + 1])
                self.cache[n] = gm
                self.bound[n] = f"{self.bound[n]}+group{len(part)}" + (f"(alone at {len(alone[i])} row counts)" if alone[i] else "")
                v.dev = None

    def _bind_mlx_quant(self, name: str, t):
        """mlx-lm / mlx-community quantised module: `<p>.weight` u32 + `<p>.scales` [+ `<p>.biases`, `<p>.global_scale`]."""
        native = str(getattr(t, "native", "") or "")
        pre = mlx_quant_prefix(self.ws, native)
        if pre is None:
            return None
        sc_t = self.ws.get(pre + ".scales")
        has_b = (pre + ".biases") in self.ws
        gs, bits, mode, has_g = _mlx_quant_params(self._config, pre, t.shape, sc_t.shape, has_b)
        gsc = self._to_array(self.ws.get(pre + ".global_scale")) if has_g and (pre + ".global_scale") in self.ws else None
        ql = self._make_quant_linear(
            self._to_array(t),
            self._to_array(sc_t),
            self._to_array(self.ws.get(pre + ".biases")) if has_b else None,
            gs, bits, mode, gsc,
        )
        tag = "mlx-" + quant_tag(mode, bits, gs)
        if len(t.shape) == 3:
            self.bound[name] = "mlx-stack-" + tag[4:]
            return self._make_quant_stack(ql)
        self.bound[name] = tag
        return ql

    def set_dense_dtype(self, dtype) -> int:
        """Convert bound dense bf16 arrays to `dtype` once per unique array object (tied/aliased names share it)."""
        self._dense_dtype = dtype
        names, n = {}, 0                                      # names only: a list of the arrays would keep every original alive until the last cast
        for k, v in self.cache.items():
            if self._is_dense_array(v):
                names.setdefault(id(v), []).append(k)
        for keys in names.values():
            v = self.cache[keys[0]]
            c = self._dense_cast(v)
            n += c is not v
            for k in keys:
                self.cache[k] = c                             # the last name moved: the original is freed before the next cast
        return n

    def _bind_concat(self, name: str, t):
        """Bind a table `concat` tensor over EXL3, safetensors foreign-quant, or MLX-quant parts."""
        parts = [t.parts[str(i)] for i in range(len(t.parts))]
        if parts and all(is_exl3_fmt(p.fmt) for p in parts):
            lin = self._make_exl3_concat([self._bind(p.native or p.name, p) for p in parts])
            for p in parts:
                self.bound.pop(p.native or p.name, None)
            self.bound[name] = f"exl3-concat{len(parts)}"
            return lin
        got = [self.st_linear_pack(p) for p in parts] if self._is_kind("safetensors") else [None] * len(parts)
        if all(g is None for g in got):
            return self._bind_concat_mlx_quant(name, parts) if self._is_kind("safetensors") else None
        if any(g is None for g in got):
            raise NotImplementedError(f"{name}: concat of quantised and dense parts {t.meta.get('concat')}")
        FL = self.kit.foreign_linear()
        pk = FL._concat_rows_exact([pk for _, pk in got])
        lin = self._make_foreign_lin(pk)
        self.bound[name] = f"foreign-st-concat{len(parts)}-{got[0][0]['fmt']}-{getattr(pk, 'fmt', 'split')}"
        return lin

    def _bind_concat_mlx_quant(self, name: str, parts):
        """Concatenate MLX-quantised parts (u32 weight + scales [+ biases]) into one MlxQuantLinear."""
        qs = [self._bind_mlx_quant(p.native, p) if str(p.fmt).lower() == "u32" else None for p in parts]
        for p in parts:
            self.bound.pop(p.native, None)
        if all(q is None for q in qs):
            return None
        if any(not isinstance(q, _QuantLinearBase) for q in qs):
            raise NotImplementedError(f"{name}: concat of mlx-quantised and other parts {[p.native for p in parts]}")
        q0 = qs[0]
        validate_mlx_quant_concat(name, qs)
        ql = self._concat_quant_linears(name, qs)
        self.bound[name] = f"mlx-concat{len(parts)}-" + quant_tag(q0.mode, q0.bits, q0.group_size)
        return ql

    def _bind(self, name: str, t):
        self._dense_ahead(t)
        return super()._bind(name, t)

    # ---- routes (weights/pack_descriptor.routes), None = not served here ------------------------------------------------------------------
    def _route_concat(self, name: str, t):
        return self._bind_concat(name, t)

    def _route_exl3_rows(self, name: str, t):
        """a trellis-row table: held packed on the device, the rows of a lookup decoded when read"""
        rows = self.kit.DeviceRows(t, self.device)
        self.kit.o.eval(*rows.arrays())
        self.bound[name] = "rows-exl3"
        return rows

    def _route_exl3(self, name: str, t):
        parts = {p: self._to_array(pt) for p, pt in t.parts.items()}
        for long, short in (("suh", "su"), ("svh", "sv")):
            if long not in parts and short in parts:
                parts[long] = parts[short]
        bias = parts.pop("bias", None)
        lin = self._make_exl3_linear(parts, int(t.shape[0]), int(t.shape[1]))
        self.bound[name] = "exl3-mlx"
        return _BiasedLinear(lin, bias) if bias is not None else lin

    def _route_engram(self, name: str, t):
        rt = SsdRowTable.from_source(self.ws, t.name, threads=16)
        tb = self._make_engram_table(rt, int(name.split(".")[1]), self._ssd_group)
        with open(os.path.join(os.path.dirname(t.loc[0]), "engram_token_map.json")) as f:
            tb.token_map = np.asarray(json.load(f), np.int64)
        self.bound[name] = "ssd-engram-mxfp8"
        return tb

    def _route_table(self, name: str, t):
        fmt = str(t.fmt).lower()
        if fmt in _ROWTABLE_FMTS:
            self.bound[name] = f"rowtable-{fmt}"
            return self._make_row_table(t)
        if self._is_kind("gguf"):
            self.bound[name] = f"gguf-rowtable-{fmt}"
            return self._make_gguf_row_table(t, pre_pool=self._get_rt_pre_pool())
        raise NotImplementedError(f"{type(self).__name__}: unsupported ssd/rowtable format {t.fmt!r} on {name}")

    def _route_fp8_scaled(self, name: str, t):
        sc_t = self.ws.get(name[:-6] + "scale")
        v = fp8_blk32(self.kit.o, fmt_view(_raw_bytes(t, self._pool), t.shape), fmt_view(_raw_bytes(sc_t, self._pool), sc_t.shape))
        self.kit.o.eval(v)
        self.bound[name] = "dense-fp8-blk32"
        return v

    def _route_modelopt(self, name: str, t):
        if self._is_kind("gguf"):
            return None
        qe = super()._route_modelopt(name, t)
        qe._auto_tile = True
        self.kit.o.eval(*qe.arrays())
        self.bound[name] = f"qexperts-{qe.mode}"
        return qe

    def _route_byte_pair(self, name: str, t):
        if not (self._is_kind("safetensors") and is_quant_row_table(name, getattr(t, "native", None))):
            return None
        from . import nvfp4 as _NV
        comp = _NV.composite(self.ws, t)
        if comp is None:
            return None
        if name == "embed.weight" and "head.weight" in self.ws:       # no head shares these rows: packed, a dense copy costs 3.5x the bytes
            rows = self.kit.NvfpRows(comp, None)
            self.kit.o.eval(*rows.arrays())
            self.bound[name] = "rows-nvfp4"
            return rows
        arr = self.kit.nvfp4_dense(comp, "bfloat16")
        self.kit.o.eval(arr)
        self.bound[name] = f"dense-nvfp4-{arr.dtype}"
        return arr

    def _route_st_quant(self, name: str, t):
        return self._bind_st_linear(name, t) if self._is_kind("safetensors") else None

    def _route_mlx_quant(self, name: str, t):
        return self._bind_mlx_quant(name, t) if self._is_kind("safetensors") else None

    def _route_trained_fp8(self, name: str, t):
        """a 16-bit matrix that ships the FP8 scale it was trained with (flag trained_fp8): one byte a weight on the device, the 16 bits are not kept"""
        from kyojin_core.ext.mlx import flags
        from .pack_descriptor import trained_scale
        from .fp8_pack import trained_fp8_pack
        if flags.value("trained_fp8") != "1" or not self._is_kind("safetensors"):
            return None
        ck = self._st_checkpoint()
        pk = trained_fp8_pack(ck.f32(t.native), np.asarray(ck.scale_f32(trained_scale(self.ws, t)), np.float32))
        if pk is None:
            return None
        self.bound[name] = f"trained-{pk.fmt}"
        return self._make_foreign_lin(pk)

    def _route_stored(self, name: str, t):
        self.bound[name] = f"dense-{str(t.fmt).lower()}"
        return self._to_array(t)

    def _route_fp8_b128(self, name: str, t):
        self.bound[name] = f"fp8-b128-{t.meta.get('dense', 'bf16')}"
        return self._to_array(t)

    def _route_stack(self, name: str, t):
        if not (self._is_kind("gguf") and is_gguf_expert_stack(name, getattr(t, "native", None) or "")):
            return None
        self.bound[name] = f"gguf-stack-{str(t.fmt).lower()}"
        return self._make_gguf_stack(t)

    def _route_other(self, name: str, t):
        """a quantised GGUF tensor: row table by name, else the vendor's linear / MLA absorb / host dequant"""
        if not self._is_kind("gguf"):
            return None
        fmt = str(t.fmt).lower()
        if is_quant_row_table(name, getattr(t, "native", None) or "") and len(t.shape) == 2:
            self.bound[name] = f"gguf-rowtable-{fmt}"
            return self._make_gguf_row_table(t)
        from kyojin_core.identity import NativeOnlyError
        try:
            GF = self.kit.foreign_gguf()
            if len(t.shape) == 2 and name.endswith(".weight"):
                validate_positive_shape(t.shape, name)
                pk = GF.to_pack(fmt.upper(), fmt_view(_raw_bytes(t, self._pool), (t.shape[0], -1)), int(t.shape[1]))
                lin = self._make_foreign_lin(pk)
                self.bound[name] = f"foreign-{fmt}"
                return lin
            if len(t.shape) == 3 and fmt == Q8_0_FMT and int(t.shape[-1]) % 32 == 0 and _mla_absorb_role(name):
                qm = self._make_q8mat(fmt_view(_raw_bytes(t, self._pool), (np.prod(t.shape[:-1]), -1)), tuple(int(x) for x in t.shape))
                self.kit.o.eval(*qm.arrays())
                self.bound[name] = "gguf-q8mat-q8_0"
                return qm
            if len(t.shape) in (2, 3):
                lead, k = tuple(int(x) for x in t.shape[:-1]), int(t.shape[-1])
                validate_positive_shape(t.shape, name)
                arr = np.asarray(GF.dequant(fmt.upper(), fmt_view(_raw_bytes(t, self._pool), (np.prod(lead), -1)), k), dtype=np.float32).reshape(*lead, k)
                self.bound[name] = f"gguf-dequant-{fmt}"
                return self.kit.o.put(arr)
            raise NotImplementedError(f"unsupported rank {len(t.shape)} for quantized tensor {name}")
        except (OSError, MemoryError, ModuleNotFoundError, NativeOnlyError, ValueError):
            raise
        except Exception as exc:  # noqa: BLE001
            raise NotImplementedError(
                f"{type(self).__name__}: no binder for quantized format {t.fmt!r} on {name} ({type(exc).__name__}: {exc})"
            ) from exc

    def _read(self, t):
        return _raw_bytes(t, self._pool)

    # ---- array rules --------------------------------------------------------------------------------------------------------------------
    def _to_array(self, t):
        """a stored tensor -> device array of its stored dtype (bf16 as its stored bits, no fp32 detour: a 1.3 GB embedding peaked at 8.8 GB RSS)"""
        fmt, shp = t.fmt, tuple(t.shape)
        if fmt == FP8_B128:                                    # block-128 fp8 FORMAT (weights/formats.FP8_B128): dequantised to meta["dense"]
            raw, fmt = fp8_b128_dense_bytes(t).reshape(-1), t.meta.get("dense", "bf16")
        else:
            raw = _raw_bytes(t, self._pool)
        if fmt in NP_DTYPE:
            return self.kit.stored(raw, fmt, shp)
        raise NotImplementedError(f"{type(self).__name__}: unsupported dense format {fmt!r} for {t.name}")

    def _is_dense_array(self, v) -> bool:
        return self.kit.o.is_tensor(v) or isinstance(v, NvfpRows)

    def _dense_cast(self, v):
        """set_dense_dtype: a finite-in-fp16 dense bf16 array -> fp16, anything else unchanged"""
        o, dt = self.kit.o, getattr(self, "_dense_dtype", None)
        if isinstance(v, NvfpRows):
            if dt is not None and str(dt).split(".")[-1] == "float16":
                v.narrow(dt)
            return v
        if (dt is None or str(dt).split(".")[-1] != "float16" or not o.is_tensor(v) or o.dtype_of(v) != "bfloat16" or 0 in v.shape
                or float(abs(v).max()) > 65504.0):
            return v
        c = o.cast(v, "float16")
        o.eval(c)
        return c

    def _concat_quant_linears(self, name: str, qs: list):
        o, q0 = self.kit.o, qs[0]
        g0 = q0.global_scale
        if g0 is not None and any(q.global_scale.shape != g0.shape or not bool((q.global_scale == g0).all()) for q in qs):
            raise ValueError(f"{name}: concat parts with different global scales")
        ql = self._make_quant_linear(o.concat([q.w for q in qs]), o.concat([q.scales for q in qs]),
                                     None if q0.biases is None else o.concat([q.biases for q in qs]), q0.group_size, q0.bits, q0.mode, g0)
        o.eval(ql.w, ql.scales, *([] if ql.biases is None else [ql.biases]))
        return ql

    def _dense_plan(self):
        """the dense (non-expert, non-table) tensors in bind order (sorted names) with the byte ranges each binds, prefix-summed: [(name, ranges)], index, cum"""
        plan = getattr(self, "_dplan", None)
        if plan is None:
            plan = self._dplan = dense_ahead_plan(self.ws, self.DENSE_AHEAD_MAX)
        return plan

    def _dense_ahead(self, t) -> None:
        """read the next DENSE_AHEAD_BYTES of dense tensors on the pool's background threads while this one binds."""
        if not _NOCACHE:
            return
        ents, idx, cum, st = self._dense_plan()
        drop, prefetch = dense_ahead_window(ents, idx, cum, st, t.name, self.DENSE_AHEAD_BYTES)
        if drop:
            self._pool.drop_ahead(drop)
        for a, b, c in prefetch:
            self._pool.prefetch(a, b, c)

    def materialize(self, embed_tables=()) -> tuple:
        t0, seen, todo = time.time(), set(), []
        for k, v in list(self.cache.items()):
            m = getattr(v, "materialize", None)
            if getattr(v, "_is_gguf_row_table", False) and k not in embed_tables:
                continue
            if callable(m) and id(v) not in seen:
                seen.add(id(v))
                todo.append((v, m))
        sts = [v for v, _ in todo if getattr(v, "_is_st_expert_stack", False) and v._dp is None]
        nxt = {id(a): b for a, b in zip(sts, sts[1:])}
        ex = None
        if len(sts) > 1:
            from concurrent.futures import ThreadPoolExecutor
            ex = ThreadPoolExecutor(max_workers=1)
        fut: dict = {}
        try:
            for v, m in todo:
                if ex is None or not getattr(v, "_is_st_expert_stack", False) or v._dp is not None:
                    m()
                    continue
                pk = fut.pop(id(v)).result() if id(v) in fut else v.packs()
                b = nxt.get(id(v))
                if b is not None:
                    fut[id(b)] = ex.submit(b.packs)
                v._devpack(pk)
        finally:
            if ex is not None:
                for f in fut.values():
                    f.cancel()
                ex.shutdown(wait=True)
        return len(todo), time.time() - t0

    def _drop_read_ahead(self) -> None:
        ahead = self.__dict__.pop("_moe_ahead", None)
        if ahead is not None:
            ahead.close()

    def release_source(self) -> None:
        self._drop_read_ahead()
        for v in self.cache.values():
            if getattr(v, "_is_st_expert_stack", False) and v._dp is None:
                v._devpack()
        needs_pool = any(getattr(v, "_is_gguf_stack", False) and v._dp is None for v in self.cache.values())
        needs_view = any(
            (getattr(v, "_is_row_table", False) and v.t.loc is None)
            or (getattr(v, "_is_gguf_stack", False) and v._dp is None and v.t.loc is None)
            for v in self.cache.values()
        )
        needs_ws = any(getattr(v, "_is_st_expert_stack", False) and v._dp is None for v in self.cache.values())
        if not needs_pool:
            self._pool.close()
        if not needs_pool and not needs_view and not needs_ws and self._owns_ws:
            self.ws.close()

    def _get_rt_pre_pool(self):
        pool = getattr(self, "_rt_pre_pool", None)
        if pool is None:
            from .rowtable import ahead_pool
            pool = self._rt_pre_pool = ahead_pool(1, "rowtable-pre")
        return pool

    def close(self) -> None:
        self._drop_read_ahead()
        for v in self.cache.values():
            if getattr(v, "_is_row_table", False):
                v.close()
        pre = getattr(self, "_rt_pre_pool", None)
        if pre is not None:
            pre.shutdown(wait=False)
            self._rt_pre_pool = None
        self._pool.close()
        self._row_pool.close()
        if self._owns_ws:
            self.ws.close()
