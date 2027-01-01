# SPDX-License-Identifier: MIT
"""name -> weight object over an OpTable (graph/ops.py): the format routes, row tables and expert stacks of the array backends,
written once. A backend subclasses `ArrayKit` for the few leaves that are kernels (`experts`, `fq_shape_ok`, `exl3_gather`) or
framework handles (`device`, `f32`)."""
from __future__ import annotations

import math

import numpy as np

from . import gguf_common as _gt
from . import pack_ops as P
from .fastload import to_device
from .pack_descriptor import exl3_ud_prefix
from .ggml_dequant import bf16_to_f32
from .formats import (
    BF16_F16_FORMATS, BF16_FMT, BYTE_PAIR_FORMATS, F16_FMT, F32_FMT, FP8_B128, FP8_FMT, FLOAT_FORMATS, FLOAT_OR_FP8_FORMATS, INT_FORMATS,
    MXFP4_FMT, NGRAM_FMT, NVFP4_FMT, Q8_0_FMT, RAW_FP8_FORMATS, fp8_b128_dense_bytes, fp8_b128_f32, is_materialized,
)
from .gguf_common import (
    GGUF_FP32_MAX_BYTES, PerExpertStack, SMALL_DENSE_BYTES, _CHUNK_DEQ_BYTES, _DEV_QUANT, _INT_DT, _LazyStackBase, _RowTableBase,
    make_expert_chunk_reader, serve_dtype,
)
from .provider import Provider

_DTYPE = {"f32": "float32", "f16": "float16", "bf16": "bfloat16"}
_ROW_DTYPE = {**_DTYPE, **dict.fromkeys(RAW_FP8_FORMATS, "float8_e4m3fn")}


_ROW_FORMATS = (Q8_0_FMT, "q4_k", "q3_k")


def device_f32(o, raw, fmt: str, shape):
    """the stored bytes of a float or block-quantised tensor, already on the device -> fp32 [*shape] in device ops"""
    if fmt in FLOAT_FORMATS:
        x = o.view(raw.reshape(-1), _DTYPE[fmt]).reshape(shape)
        return x if fmt == F32_FMT else o.cast(x, "float32")
    return P.decode_ggml_rows(o, o.view(raw.reshape(-1), "uint8"), fmt).reshape(shape)


def tensor_f32(o, t, device):
    """a weights Tensor (stored bytes) -> fp32 [*shape] on `device`: f32 / f16 / bf16 / q8_0 / fp8_b128 (what add/wire.DEQUANT_FORMATS lists)"""
    if t.fmt == FP8_B128:                                          # block-128 fp8 format: its exact fp32 value
        return o.put(fp8_b128_f32(t), device)
    if t.fmt not in FLOAT_FORMATS and t.fmt != Q8_0_FMT:
        raise NotImplementedError(f"dequant of {t.fmt}")
    raw = to_device(o, o.put(np.ascontiguousarray(t.view())), device)          # mmap -> device, no host clone
    return device_f32(o, raw, t.fmt, tuple(t.shape))


STEP_ROWS = 64      # rows of a decode / verify step: their repeats are gathered from the stored bytes on this thread. A host array library wakes its whole
#                    thread pool for that gather (4 rows, torch on 16 threads: 67 ms of CPU a step, 0.2 - 0.3 ms of wall)


def _host_f32(raw, fmt):
    """stored bf16 / f16 bytes -> fp32 on this thread (exact)"""
    return bf16_to_f32(raw.view(np.uint16)) if fmt == BF16_FMT else raw.view(np.float16).astype(np.float32)


class RowTable(_RowTableBase):
    """rows of a huge table (fp8 e4m3 / bf16 / f16 / f32 / quantised / exl3 rows -> float32)."""
    kit: "ArrayKit"

    def _ids(self, ids) -> np.ndarray:
        o = self.kit.o
        return np.asarray(o.host(ids) if o.is_tensor(ids) else ids, dtype=np.int64)

    def _read(self, ids):
        """(shape of `ids`, inverse index, raw bytes of the unique rows)"""
        shp = tuple(ids.shape) if self.kit.o.is_tensor(ids) else np.asarray(ids).shape
        return (shp, *self._raw_unique(self._ids(ids).reshape(-1)))

    def rows_dev(self, ids, dev):
        if self.fmt == NGRAM_FMT:
            return self.ngram_rows(ids, dev)
        o, q = self.kit.o, self.fmt in _DEV_QUANT
        dt = _ROW_DTYPE.get(self.fmt)
        if (dt is None and not q) or self._ssd is None or str(dev).startswith("cpu"):
            return o.to(self.rows(ids), dev, non_blocking=True)
        shp, inv, raw = self._read(ids)
        u = o.put(raw, dev, non_blocking=True)
        if q:
            r = self.kit.dev_dequant(u, self.fmt, self.dim)
        else:
            r = o.view(u, dt)
            r = r if dt == "float32" else o.cast(r, "float32")
        return r[o.put(inv.astype(np.int64).reshape(-1), dev, non_blocking=True)].reshape(*shp, -1)

    def rows(self, ids):
        if self.fmt == NGRAM_FMT:
            return self.ngram_rows(ids)
        o = self.kit.o
        shp, inv, raw = self._read(ids)
        step = inv.size <= STEP_ROWS
        raw = raw[inv.reshape(-1)] if step else raw
        if step and self.fmt in (BF16_FMT, F16_FMT):
            return o.put(_host_f32(np.ascontiguousarray(raw), self.fmt)).reshape(*shp, -1)
        a = o.put(raw)
        if self.fmt in (*RAW_FP8_FORMATS, BF16_FMT, F16_FMT, F32_FMT):
            r = o.view(a, _ROW_DTYPE[self.fmt])
            r = r if self.fmt == F32_FMT else o.cast(r, "float32")
        elif self.fmt == "exl3_rows":
            sg = self.__dict__.get("_signs")
            if sg is None:
                sg = self._signs = self.kit.exl3_signs(self.t)
            r = self.kit.decode_rows(a, sg)
        else:
            r = self.kit.host_dequant(a, self.fmt, (int(a.shape[0]), self.dim))
        return (r if step else r[o.put(inv)]).reshape(*shp, -1)


class LazyStack(_LazyStackBase):
    """stacked experts [E, N, K] (one GGUF tensor): expert e is read from the mapped file, dequantised on the device, kept in a small LRU"""
    kit: "ArrayKit"

    def __init__(self, t, device, dtype=None):
        super().__init__(t, device, self.kit.dense if dtype is None else dtype)

    def _load_expert(self, e: int):
        raw = self.kit.o.put(self.t.slice0(e).view(), self.device)
        return self.kit.o.cast(self.kit.dequant(raw, self.t.fmt, (self.n_out, self.n_in)), self.dtype)


class Q8DenseStack:
    """a dense half [E, N, K] expert stack held on the device as int8 rows + fp32 per-row scales."""
    __slots__ = ("t", "s", "n_experts", "n_out", "n_in")
    kit: "ArrayKit"

    def __init__(self, q, s):
        self.t, self.s = q, s
        self.n_experts, self.n_out, self.n_in = int(q.shape[0]), int(q.shape[1]), int(q.shape[2])

    @classmethod
    def from_tensor(cls, t, device, chunk=32):
        k, o = cls.kit, cls.kit.o
        E, N, K = (int(v) for v in t.shape)
        src = make_expert_chunk_reader(t, E, chunk)
        q, s = o.zeros((E, N, K), "int8", device), o.zeros((E, N), "float32", device)
        for e0 in range(0, E, chunk):
            e1 = min(E, e0 + chunk)
            w = k.dequant(o.put(src(e0, e1), device), t.fmt, (e1 - e0, N, K))
            sc = o.clamp_min(o.amax(abs(w), -1), 1e-12) / 127.0
            q[e0:e1] = o.cast(o.clip(o.round(w / sc[..., None]), -127, 127), "int8")
            s[e0:e1] = sc
            del w
        return cls(q, s)

    def __getitem__(self, e):
        return self.kit.o.cast(self._w(int(e)), self.kit.dense)

    def _w(self, e):
        return self.kit.o.cast(self.t[e], "float32") * self.s[e][:, None]

    def mm(self, e, x):
        o = self.kit.o
        return o.cast(o.cast(x, "float32") @ self._w(int(e)).T, x.dtype)


class DeviceRows:
    """a trellis-row table held packed on the device (rows x words int16: 0.38 GB for a 248K x 2048 vocab, 2.6x under fp16) and decoded by
    rows with device ops only: `table[ids]` gathers + decodes on the device, so a captured step (a draft chain feeding its own tokens back)
    embeds any token without a host round trip. Indexed like a dense table (TorchRef.embed: table[ids])."""
    kit: "ArrayKit"
    traces = True                                   # a compiled drafter may read it inside its graph

    def __init__(self, t, device):
        k = self.kit
        self.device = k.device(device)
        n = int(t.shape[0])
        self.packed = k.o.put(np.ascontiguousarray(t.view()).reshape(n, -1).view(np.int16), self.device)
        self.signs = k.o.to(k.o.cast(k.exl3_signs(t), "float32"), self.device)
        k.codebook(self.device)                                   # built here, never inside a capture (its constants read back to the host)
        self.shape = (n, int(self.signs.shape[0]) * P.EXL3_GROUP)
        self.dtype, self.fmt = k.f32, "exl3_rows"

    def arrays(self):
        return self.packed, self.signs

    def __getitem__(self, ids):
        k, o = self.kit, self.kit.o
        ids = o.to(o.asarray(ids), self.device)
        flat = o.contiguous(o.cast(ids.reshape(-1), "int64"))
        cb = k.codebook(self.device)
        y = k.exl3_gather(self.packed, flat, cb, self.signs)      # gather + decode in one launch
        if y is None:
            y = k.decode_rows(self.packed[flat], self.signs)
        return y.reshape(*ids.shape, self.shape[1])


class NvfpRows:
    """an NVFP4 vocabulary table held packed on the device: `table[ids]` gathers the stored rows and decodes them (bf16 or the fp16 of `narrow`, the
    values of the dense decode, weights/nvfp4.dense_rows). Device ops only, so a captured or compiled step embeds any token; indexed like a dense table."""
    kit: "ArrayKit"
    traces = True                                   # a compiled drafter may read it inside its graph

    def __init__(self, t, device):
        from .nvfp4 import pair_table, stored_parts
        k = self.kit
        w, s, g = stored_parts(t)
        self.device = k.device(device)
        self.w, self.s = (k.o.put(np.array(a), self.device) for a in (w, s))
        self.pairs = k.o.cast(k.o.put(pair_table(g).view(np.float32).reshape(-1, 2).copy(), self.device), "bfloat16")      # scale << 8 | weight byte
        self.shape = (int(w.shape[0]), 2 * int(w.shape[1]))

    @property
    def dtype(self):
        return self.pairs.dtype

    def narrow(self, dtype) -> None:
        """the dense rows this replaces are cast to `dtype` once (set_dense_dtype): the same cast on the value table gives the same rows"""
        self.pairs = self.kit.o.cast(self.pairs, dtype)

    def arrays(self):
        return self.w, self.s, self.pairs

    def __getitem__(self, ids):
        flat, shape = self.kit.row_ids(ids, self.device)
        at = self.kit.pair_index(self.s, self.w, flat)
        return self.pairs[at].reshape(*shape, self.shape[1])


class ArrayKit:
    RowTable: type[RowTable]
    LazyStack: type[LazyStack]
    Q8DenseStack: type[Q8DenseStack]
    DeviceRows: type[DeviceRows]
    NvfpRows: type[NvfpRows]

    def __init__(self, o):
        self.o = o
        self.dense, self.big, self.f32 = (o.dtype(n) for n in ("bfloat16", "float16", "float32"))
        self._cache: dict = {}
        for base in (RowTable, LazyStack, Q8DenseStack, DeviceRows, NvfpRows):
            setattr(self, base.__name__, self.bound(base))

    def bound(self, base):
        """`base` as a class of this kit (class attribute `kit`), one per (kit, base)"""
        cls = self._cache.get(base)
        if cls is None:
            slots = {"__slots__": ()} if "__slots__" in vars(base) else {}
            cls = self._cache[base] = type(base.__name__, (base,), {"kit": self, "__module__": type(self).__module__, **slots})
        return cls

    # ---- backend leaves ----------------------------------------------------------------------------------------------------------------
    def device(self, device):
        return device

    def experts(self, w, s, mode, fac, rows, device):
        raise NotImplementedError("no ModelOpt experts kernel")

    def joined_experts(self, fmt: str, device) -> bool:
        """this backend has the routed kernels of a stack of `fmt` kept in joined rows (weights/joined_stack)"""
        return False

    def fq_shape_ok(self, t, shp) -> bool:
        return False

    def exl3_gather(self, packed, flat, codebook, signs):
        return None

    def row_ids(self, ids, device):
        """ids (list or array, any shape) -> (flat integer ids on the device, their shape)"""
        raise NotImplementedError("no packed row table")

    def pair_index(self, scales, weights, flat):
        """[rows, K / 2] indices into a value-pair table: scale byte << 8 | weight byte; one scale byte covers 8 weight bytes"""
        raise NotImplementedError("no packed row table")

    def foreign_linear(self):
        raise NotImplementedError("no quantised linear module")

    def foreign_gguf(self):
        raise NotImplementedError("no GGUF pack module")

    def mxfp4_experts(self, weights, scales):
        raise NotImplementedError("no MXFP4 experts kernel")

    def exl3_stack(self, words, off, ks, suh, svh, kt, nt, cb, kt_of=None, nt_of=None):
        raise NotImplementedError("no EXL3 expert stack kernel")

    def gpu(self) -> bool:
        return False

    def clear_cache(self) -> None:
        pass

    # ---- constants kept per device ---------------------------------------------------------------------------------------------------------
    def _const(self, key: str, device, make):
        k = (key, str(device))
        v = self._cache.get(k)
        if v is None:
            v = self._cache[k] = self.o.put(make(), device)
        return v

    def codebook(self, device):
        """the 65536 decoded mul1 values (fp16), as the EXL3 kernels decode them"""
        from ..ref.exl3 import codebook
        return self._const("mul1", device, lambda: codebook().copy())

    def exl3_signs(self, t):
        raw = np.ascontiguousarray(t.parts["signs"].view()).reshape(-1).view(np.float16).copy()
        return self.o.put(raw).reshape(-1, P.EXL3_GROUP)

    def decode_rows(self, raw, signs):
        return P.exl3_decode_rows(self.o, raw, signs, self.codebook(self.o.device_of(raw)))

    # ---- decoding --------------------------------------------------------------------------------------------------------------------------
    def stored(self, a, fmt: str, shape, device=None, copy: bool = False):
        """the stored bytes of a plain dtype (host array / buffer) as a device array of that dtype"""
        return P.stored(self.o, a, fmt, shape, device, copy)

    def dequant(self, raw, fmt: str, shape):
        if fmt in FLOAT_FORMATS or fmt in _ROW_FORMATS:
            return device_f32(self.o, raw, fmt, tuple(shape))
        return self.host_dequant(raw, fmt, tuple(shape))

    def host_dequant(self, raw, fmt: str, shape):
        """every other ggml type (q5_k, q6_k, q4_0, q5_1, iq*, mxfp4 ...): the one numpy decoder (weights/ggml_dequant)."""
        from . import ggml_dequant as FG
        from kyojin_core.graph.block_math import flat_rows
        tname = fmt.upper()
        if tname not in FG.DEQUANT:
            raise NotImplementedError(f"gguf dequant of {fmt}")
        host = self.o.host(raw.reshape(-1)).reshape(flat_rows(shape), -1)
        out = np.ascontiguousarray(FG.dequant(tname, host, int(shape[-1])), np.float32)
        return self.o.put(out, self.o.device_of(raw)).reshape(shape)

    def dev_dequant(self, u, fmt: str, dim: int):
        """Q4_0 / IQ4_NL / Q8_0 raw rows [n, row_bytes] (uint8, on the device) -> float32 [n, dim]."""
        from .ggml_dequant import KVALUES_IQ4NL
        lut = self._const("iq4_nl", self.o.device_of(u), KVALUES_IQ4NL.copy) if fmt == "iq4_nl" else None
        B = u.reshape(u.shape[0], -1, 34 if fmt == Q8_0_FMT else 18)
        return P.decode_ggml_blocks(self.o, B, fmt, lut).reshape(u.shape[0], dim)

    def dequant_rows_dense(self, raw, fmt, shape, dt, rows_per=16384):
        """row-chunked dequant of a 2-D matrix straight into a `dt` array (peak = one fp32 chunk, not the whole matrix)"""
        o, n = self.o, shape[0]
        raw = o.view(raw.reshape(-1), "uint8")
        rb = raw.shape[0] // n
        return o.from_rows(n, (o.cast(self.dequant(raw[a * rb:min(n, a + rows_per) * rb], fmt, (min(n, a + rows_per) - a, shape[1])), dt)
                               for a in range(0, n, rows_per)))

    def nvfp4_dense(self, t, dtype, device=None, rows: int = 4096):
        """a composite nvfp4 Tensor as a dense [N, K] array (chunked decode, one full copy)"""
        from .nvfp4 import chunks
        o = self.o
        return o.from_rows(int(t.shape[0]), (o.cast(o.put(v, device), dtype) for _, v in chunks(t, rows)))

    def modelopt(self, ws, name, t, device=None, read=lambda x: x.view()):
        """a ModelOpt stacked-experts tensor -> the backend's experts object"""
        def f32(x):
            return self.o.cast(self.stored(read(x), x.fmt, x.shape, copy=True), "float32")

        return P.modelopt_experts(ws, name, t, read, f32, lambda *a: self.experts(*a, device))

    def permute_cols(self, w, perm):
        """dense [out, in] stored with permuted input columns -> the HF column order (exact, once)"""
        o = self.o
        return o.contiguous(w[:, o.put(np.argsort(np.asarray(perm), kind="stable").astype(np.int64), o.device_of(w))])   # not index_select: 12x slower on torch CPU

    # ---- dense bind rules ------------------------------------------------------------------------------------------------------------------
    def _narrow(self, w, t, is_linear: bool):
        """the GGUF dtype rule: a matrix above GGUF_FP32_MAX_BYTES (fp16) or any linear (bf16) leaves fp32"""
        if t.fmt != F32_FMT and w.ndim >= 2 and (is_linear or math.prod(w.shape) * 2 > GGUF_FP32_MAX_BYTES):
            return self.o.cast(w, self.dense if is_linear else self.big)
        return w

    def _small_narrow(self, w, fmt: str, min_2d: bool):
        big = math.prod(w.shape) * 2 > SMALL_DENSE_BYTES or (math.prod(w.shape) >= 65536 and (w.ndim == 2 or not min_2d))
        return self.o.cast(w, self.dense) if fmt != F32_FMT and w.ndim >= 2 and big else w

    def _load(self, t, shp, device):
        return self.dequant(self.o.put(t.view(), device), t.fmt, shp)

    def _gguf_dense(self, t, shp, device, is_linear: bool):
        big = shp[0] * shp[1] * 2 > GGUF_FP32_MAX_BYTES if len(shp) == 2 else False
        if len(shp) == 2 and t.fmt not in FLOAT_FORMATS and shp[0] * shp[1] * 4 > _CHUNK_DEQ_BYTES and (is_linear or big):
            w = self.dequant_rows_dense(self.o.put(t.view(), device), t.fmt, shp, self.dense if is_linear else self.big)
        else:
            w = self._load(t, shp, device)
        return self.o.owned(self._narrow(w, t, is_linear))

    def _fp8_b128(self, t, device, native: bool, sdt):
        o = self.o
        if native:                                                  # read in place: e4m3 [R, C] on the device + .fp8_scale
            from .derive import _f32
            w = o.to(o.view(o.put(np.ascontiguousarray(t.view()).reshape(-1).view(np.uint8).copy()), "float8_e4m3fn").reshape(tuple(t.shape)), device)
            w.fp8_scale = o.to(o.contiguous(o.put(_f32(t.parts["scale_inv"]))), device)
            return w
        if sdt == F32_FMT:
            return o.put(fp8_b128_f32(t), device)
        dt = t.meta.get("dense", BF16_FMT)
        return self._small_narrow(self.dequant(o.put(fp8_b128_dense_bytes(t), device), dt, tuple(t.shape)), dt, False)

    def _float(self, t, device, keep: bool, sdt):
        shp = tuple(t.shape)
        if keep:
            return self.o.cast(self._load(t, shp, device), _DTYPE[t.fmt])
        if sdt == F32_FMT:
            f = t.meta.get("f32")
            return self.o.put(f(), device) if callable(f) else self._load(t, shp, device)
        return self._small_narrow(self._load(t, shp, device), t.fmt, True)

    # ---- providers -------------------------------------------------------------------------------------------------------------------------
    def weights(self, ws, device, expert_names=None, raw_fmts=(), linear_names=(), raw_dense_fmts=(), keep_stored=(), fp16_rows=()):
        """name -> weight object the TorchRef family reads, on a GGUF pack."""
        return GgufArrays(self, ws, device, expert_names, raw_fmts, linear_names, raw_dense_fmts, keep_stored, fp16_rows)

    def embed_table(self, t, device):
        """a raw weights.Tensor used as an embedding table -> what TorchRef.embed reads."""
        if t.fmt == "exl3_rows":
            return self.DeviceRows(t, device)
        if t.fmt in FLOAT_OR_FP8_FORMATS and len(t.shape) == 2:
            return self.RowTable(t)
        if t.fmt == NVFP4_FMT and getattr(t, "parts", None):
            return self.nvfp4_dense(t, self.dense, device)
        shp = tuple(t.shape)
        if t.fmt in _ROW_FORMATS and len(shp) == 2 and shp[0] * shp[1] * 4 > _CHUNK_DEQ_BYTES:      # a block-quantised vocabulary table: never whole in fp32
            return self.dequant_rows_dense(self.o.put(t.view(), device), t.fmt, shp, self.dense)
        return self.o.cast(self._load(t, shp, device), self.dense)

    def dense_or_raw(self, ws, device, max_bytes=1 << 31, backend=None, fp8_native=(), keep_stored=(), dtype=None, stored_linears=None):
        """provider on a packed (exl3 / nvfp4 ...) safetensors pack. stored_linears: format -> names whose product reads FP8 / MXFP4 weights as stored"""
        return PackedArrays(self, ws, device, max_bytes, backend, fp8_native, keep_stored, dtype, stored_linears)


class GgufArrays(Provider):
    """GGUF pack -> dense arrays, row tables and expert stacks; None for a name the pack does not store."""
    binds_in_perm = True
    _route_modelopt = None

    def __init__(self, kit, ws, device, expert_names, raw_fmts, linear_names, raw_dense_fmts, keep_stored, fp16_rows=()):
        super().__init__(kit, ws, device)
        self.fp16_rows = set(fp16_rows)          # stored matrices whose input is never rounded to int8
        self._any_expert = expert_names is None
        self.experts, self.raw_fmts, self.linears = set(expert_names or ()), set(raw_fmts), set(linear_names)
        self.raw_dense_fmts, self.keep_stored = set(raw_dense_fmts), set(keep_stored)

    def __call__(self, name: str):
        return super().__call__(name) if name in self.ws else None

    def _route_table(self, name: str, t):
        return self.kit.RowTable(t) if len(t.shape) == 2 and (getattr(t, "ssd", False) or t.shape[0] > _gt.BIG_TABLE_ROWS) else None

    def _route_stack(self, name: str, t):
        if name in self.experts and t.fmt in self.raw_fmts:
            if t.fmt != MXFP4_FMT:
                return t
            from .joined_stack import of_ggml
            if self.kit.joined_experts(t.fmt, self.device) and (st := of_ggml(t)) is not None:
                self.bound[name] = f"{t.fmt}-experts-{st.n_experts}"
                return st
        if name in self.experts or self._any_expert:
            return self.kit.LazyStack(t, self.device)
        if _gt._DRAFT_EXPERTS_Q8 and self.experts and "_exps." in name and t.fmt in BF16_F16_FORMATS:
            return self.kit.Q8DenseStack.from_tensor(t, self.device)
        return None

    def _bind_unpermuted(self, name: str, t):
        return t if self._stays_stored(name, t) else self.kit._load(t, tuple(t.shape), self.device)

    def _apply_in_perm(self, name: str, t, val, perm):
        if val is t:                             # stored bytes: a column permutation crosses their blocks, so the launch gathers its input instead (StoredMatrix rows are untouched)
            t.in_perm = self.kit.o.put(np.asarray(perm).astype(np.int64), self.device)
            return t
        return self.kit._narrow(super()._apply_in_perm(name, t, val, perm), t, name in self.linears)

    def _bind(self, name: str, t):
        if t.fmt in _INT_DT:
            return self.kit.stored(t.view(), t.fmt, tuple(t.shape), self.device, copy=True)
        return super()._bind(name, t)

    def _stays_stored(self, name: str, t) -> bool:
        shp = tuple(t.shape)
        if not (len(shp) == 2 and name in self.linears and t.fmt in self.raw_dense_fmts and self.kit.fq_shape_ok(t, shp)):
            return False
        if name in self.fp16_rows:
            t.fp16_rows = True
        return True

    def _unserved(self, name: str, t):
        k, shp = self.kit, tuple(t.shape)
        if self._stays_stored(name, t):
            return t
        if name in self.keep_stored and t.fmt in BF16_F16_FORMATS and len(shp) == 2:
            return k.o.cast(k._load(t, shp, self.device), _DTYPE[t.fmt])
        return k._gguf_dense(t, shp, self.device, name in self.linears)


class PackedArrays(Provider):
    """packed safetensors pack -> dense tensors on the device, packed ones raw (the kernels read the stored tensor)."""

    def __init__(self, kit, ws, device, max_bytes, backend, fp8_native, keep_stored, dtype, stored_linears=None):
        super().__init__(kit, ws, device)
        self.stored_linears = dict(stored_linears or {})
        self.max_bytes, self.backend = max_bytes, backend
        self.fp8_native, self.keep_stored, self.sdt = fp8_native, keep_stored, serve_dtype(dtype)

    def _bind_missing(self, name: str):
        shards = P.engram_shards(self.ws, name)
        if shards:
            from .rowtable import SsdRowTable
            return SsdRowTable.from_shards(self.ws, {"weight": shards}, threads=16, name=name)
        ud = exl3_ud_prefix(self.ws, name) if self.backend is not None else None
        if ud:                                # 2-matrix EXL3 experts (w1 = up, w2 = down): the expert stack uploads each projection once, as stored
            pre, n = ud
            return PerExpertStack(self.ws, f"{pre}.{{E}}.{'w1' if name.endswith('.up.weight') else 'w2'}.weight", n, self.backend, bind=self)
        pe = P.per_expert_pattern(self.ws, name) if self.backend is not None and ".moe.experts." in name else None
        return (self._joined_experts(name, *pe) or PerExpertStack(self.ws, pe[0], pe[1], self.backend, bind=self)) if pe else None

    def _joined_experts(self, name: str, pattern: str, count: int):
        """gated experts stored one tensor each in FP8 or MXFP4, as one stack in their bytes; None: another format, or no routed kernel reads them here"""
        t = self.ws.get(pattern.format(E=0))
        if len(t.shape) != 2 or not all(pattern.rsplit(".", 2)[0].format(E=0) + f".{r}.weight" in self.ws for r in ("gate", "up", "down")):
            return None
        from . import vendor_input as VI
        from .fp8_pack import fp8_pack
        from .joined_stack import of_packs
        from .pack_bind import _st_prefix
        from kyojin_core.ext.mlx import foreign_pack as FP
        raw = getattr(self.backend, "raw_expert_fmts", ())

        def pack(e):
            t = self.ws.get(pattern.format(E=e))
            pre = _st_prefix(str(getattr(t, "native", "") or ""))
            ck = self._checkpoint(t)
            c = None if pre is None else VI.classify_linear(ck.info(), pre)
            if c is None or c.get("scale") is None and c["fmt"] != "fp8_noscale":
                return None
            if c["fmt"] == MXFP4_FMT:
                return FP.pack_from_safetensors(ck, c)
            return fp8_pack(ck, c, VI._config_block(ck.config)) if c["fmt"].startswith("fp8_") and ck.raw(c["weight"])[0] == "F8_E4M3" else None
        p0 = pack(0)
        if p0 is None or p0.fmt not in raw or not self.kit.joined_experts(p0.fmt, self.device):
            return None
        st = of_packs(name, count, pack)
        if st is not None:
            self.bound[name] = f"{st.fmt}-experts-{count}"
        return st

    def _bind(self, name: str, t):
        if t.fmt in BYTE_PAIR_FORMATS and len(t.shape) == 2:
            from . import nvfp4 as _NV
            t = _NV.composite(self.ws, t) or t
        return super()._bind(name, t)

    def _unserved(self, name: str, t):
        return t

    def _route_exl3_rows(self, name: str, t):
        return self.kit.DeviceRows(t, self.device)

    def _route_table(self, name: str, t):
        """rows read on demand; a disk table in a packed format stays raw, its reader knows the layout"""
        return self.kit.RowTable(t) if not getattr(t, "ssd", False) or t.fmt in (BF16_FMT, F16_FMT, F32_FMT, NGRAM_FMT) else None

    # ---- quantised linears no torch kernel reads as stored: their exact value once on the host, served as a dense fp16 matrix ----
    def _dense_from(self, name: str, tag: str, w):
        self.bound[name] = f"dense-from-{tag}"
        return self.kit.o.cast(self.kit.o.put(np.ascontiguousarray(w, np.float32), self.device), "float16")

    def _checkpoint(self, t):
        ck = self.__dict__.get("_ck")
        if ck is None:
            from .pack_bind import _FdPool, _WsCheckpoint
            ck = self._ck = _WsCheckpoint(self.ws, _FdPool(), self._pack_config(t))
        return ck

    def _stored_fp8(self, name: str, pk):
        """the one-byte matrix on the device, or None when no product reads this pack"""
        from .fp8_block import StoredFp8
        from .fq_formats import FP8_STORED_FORMATS, shape_ok
        if pk is None or pk.fmt not in FP8_STORED_FORMATS or not shape_ok(pk.fmt, pk.n, pk.k):
            return None
        h = StoredFp8.of_pack(pk, lambda a: self.kit.o.to(self.kit.o.put(a), self.device))
        if h is not None:
            self.bound[name] = pk.fmt
        return h

    def _stored_mxfp4(self, name: str, ck, c):
        """nibbles and scale bytes on the device, None when the product does not read this width or a scale leaves its range"""
        from .fp8_block import StoredFp8
        from .fq_formats import shape_ok
        from .joined_stack import MX4_GS, mx4_scales
        from kyojin_core.ext.mlx import foreign_pack as FP
        pk = FP.pack_from_safetensors(ck, c)
        if pk is None or not shape_ok(pk.fmt, pk.n, pk.k) or (s := mx4_scales(pk.meta)) is None:
            return None
        put = lambda a: self.kit.o.to(self.kit.o.put(np.ascontiguousarray(a)), self.device)      # noqa: E731
        self.bound[name] = pk.fmt
        return StoredFp8(pk.fmt, (pk.n, pk.k), put(np.asarray(pk.qs).view(np.uint8).reshape(pk.n, -1)), put(s.reshape(pk.n, -1)), MX4_GS)

    def _route_trained_fp8(self, name: str, t):
        """a 16-bit matrix that ships the FP8 scale it was trained with (flag trained_fp8): one byte a weight on the device"""
        from kyojin_core.ext.mlx import flags
        if name not in self.stored_linears.get("trained_fp8", ()) or flags.value("trained_fp8") != "1":
            return None
        from .pack_descriptor import trained_scale
        from .fp8_pack import trained_fp8_pack
        ck = self._checkpoint(t)
        return self._stored_fp8(name, trained_fp8_pack(ck.f32(t.native), np.asarray(ck.scale_f32(trained_scale(self.ws, t)), np.float32)))

    def _route_st_quant(self, name: str, t):
        """MXFP4, compressed-tensors NVFP4, scaled FP8. A payload without scale companions stays raw: its reader knows the layout"""
        if getattr(t, "ssd", False):
            return None
        from . import vendor_input as VI
        from .pack_bind import _st_prefix
        pre = _st_prefix(str(getattr(t, "native", "") or ""))
        if pre is None:
            return None
        ck = self._checkpoint(t)
        c = VI.classify_linear(ck.info(), pre)
        if c is None or c.get("scale") is None:
            return None
        if name in self.stored_linears.get(FP8_FMT, ()) and c["fmt"].startswith("fp8_") and ck.raw(c["weight"])[0] == "F8_E4M3":
            from .fp8_block import fp16_scales
            from .fp8_pack import fp8_pack
            if c["fmt"] != "fp8_block" or fp16_scales(ck.scale_f32(c["scale"])) is not None:        # else: rounded scales, another matrix than the dense one
                if (h := self._stored_fp8(name, fp8_pack(ck, c, VI._config_block(ck.config)))) is not None:
                    return h
        if c["fmt"] == MXFP4_FMT and name in self.stored_linears.get(MXFP4_FMT, ()) and (h := self._stored_mxfp4(name, ck, c)) is not None:
            return h
        return self._dense_from(name, c["fmt"], VI.load_linear(ck, pre))

    def _route_mlx_quant(self, name: str, t):
        """group-affine words with their scales and biases, one matrix or one expert stack"""
        from .pack_descriptor import mlx_quant_prefix, quant_params
        from .vendor_input import dequant_affine
        pre = mlx_quant_prefix(self.ws, str(getattr(t, "native", "") or ""))
        if pre is None:
            return None
        s, b = self.ws.get(pre + ".scales"), self.ws.get(pre + ".biases") if (pre + ".biases") in self.ws else None
        group, bits, mode, _ = quant_params(self._pack_config(t), pre, t.shape, s.shape, b is not None)
        if mode != "affine":
            raise NotImplementedError(f"{name}: group quantisation mode {mode!r} has no torch reader")
        words = np.ascontiguousarray(t.view()).reshape(-1).view("<u4").reshape(tuple(t.shape))
        s, b = (np.asarray(self.kit.o.host(self.kit._load(x, tuple(x.shape), "cpu")), np.float32) for x in (s, b))
        return self._dense_from(name, f"affine{bits}", dequant_affine(words, s, b, bits, group))

    def _pack_config(self, t) -> dict:
        from .pack_descriptor import PackDescriptor
        return PackDescriptor.raw_config_json(str(t.loc[0])) if t.loc else {}

    def _route_fp8_b128(self, name: str, t):
        return self.kit._fp8_b128(t, self.device, name in self.fp8_native, self.sdt)

    def _route_stored(self, name: str, t):
        if not (len(t.shape) <= 3 and t.nbytes <= self.max_bytes and is_materialized(t)):
            return None
        if t.fmt in FLOAT_FORMATS:
            return self.kit._float(t, self.device, name in self.keep_stored, self.sdt)
        return self.kit.stored(t.view(), t.fmt, t.shape, self.device, copy=True) if t.fmt in INT_FORMATS else None
