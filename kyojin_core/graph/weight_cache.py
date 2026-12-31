# SPDX-License-Identifier: MIT
"""Derived copies of a weight a device backend reads every token, made once: casts, offsets, stored expert bytes, per-dim scales.
The source is kept alive beside its copy (an address is never reused for another tensor). Nothing is cached inside a device-graph capture
(the warm-up run before it fills the cache). `lib` = the device array library."""
from __future__ import annotations

import weakref

from kyojin_core.backends import caps
from kyojin_core.graph.ops import get_ops

F16_LO_SHIFT = 2048.0        # 2**11: the fp16 remainder is stored scaled so it stays a normal fp16 (22 significant bits for the pair)
_F16_PAIR_OK: dict = {}


FLOAT_DTYPES = {"f16": "float16", "bf16": "bfloat16", "f32": "float32"}   # stored float format -> OpTable dtype name


def derived(cache: dict, w, tag, make, *, eager=False, keep_none=True):
    """make() once per (storage, version, shape, dtype, device of w, tag), while the tensor holding that storage lives (weak reference: a freed
    weight's address reused by another tensor never serves the old copy, and a live entry a captured graph reads is never dropped).
    w: one weight, or the tuple of weights the copy is made from. eager: make() cannot run inside a graph capture; a miss there returns None.
    keep_none False: a None from make() is returned, not cached (the next caller asks again)."""
    ws = w if isinstance(w, tuple) else (w,)
    key = (*[(t.data_ptr(), None if t.is_inference() else t._version, tuple(t.shape), t.dtype, t.device) for t in ws], tag)
    hit = cache.get(key)
    if hit is not None and _alive(hit):
        return hit[1]
    if eager and _capturing(ws[0]):
        return None
    y = make()
    if y is None and not keep_none:
        return None
    if len(cache) >= 512:
        for k in [k for k, v in cache.items() if not _alive(v)]:
            del cache[k]
    cache[key] = (tuple(weakref.ref(t if t._base is None else t._base) for t in ws), y)
    return y


def _alive(entry) -> bool:
    return all(r() is not None for r in entry[0])


def _capturing(w) -> bool:
    return caps.on_accel(w) and caps.capturing()


def held(cache: dict, sources: tuple, tag, make=None, *, keep=None):
    """make() once per (the source objects themselves, tag), for arrays with no storage address or version (MLX): the sources are held beside the copy, so
    an id is never reused. make None: the cached value or None. keep(y) False (a lazy op of a compiled trace): returned, not cached."""
    key = (tuple(map(id, sources)), tag)
    hit = cache.get(key)
    if hit is not None and all(a is b for a, b in zip(hit[0], sources)):
        return hit[1]
    if make is None:
        return None
    y = make()
    if keep is None or keep(y):
        cache[key] = (sources, y)
    return y


def _version(w):
    """in-place write counter of a tensor that has one (immutable arrays and inference tensors: None)"""
    return w._version if hasattr(w, "is_inference") and not w.is_inference() else None        # hasattr(w, "_version") itself raises on an inference tensor


def per_weight(o, cache: dict, w, tag, make):
    """make() once per (the weight object or tuple of them, their versions, tag). Not cached where the value cannot settle: inside a device-graph capture or a compiled trace.
    `o` = the OpTable"""
    ws = w if isinstance(w, tuple) else (w,)

    def settled(y):
        if hasattr(ws[0], "data_ptr") and _capturing(ws[0]):
            return False
        try:
            o.eval(y)                                                  # materialised once (a lazy cast re-runs every step)
        except Exception:                                              # noqa: BLE001
            return False
        return True
    return held(cache, ws, (tag, *map(_version, ws)), make, keep=settled)


def joined(o, cache: dict, *ws, dtype=None):
    """[w0; w1; ...] on the row axis (in `dtype`; None: as stored), once per tuple of weights (one product serves them all); inside a compiled trace it is
    not kept. `o` = the OpTable"""
    make = lambda: o.concat(ws if dtype is None else [o.cast(w, dtype) for w in ws])
    if hasattr(ws[0], "data_ptr"):
        return derived(cache, ws, ("joined", dtype), make)
    return per_weight(o, cache, ws, ("joined", dtype), make)


def cast_weight(o, cache: dict, w, dtype, offset=None, *, stored_add: bool = False):
    """w in `dtype` (+ offset), once per weight: a norm / router weight read every token must not cost a cast / add launch per call. The offset is added
    after the cast, or in the stored dtype before it (stored_add). w itself when there is nothing to do."""
    dt = o.dtype(dtype) if isinstance(dtype, str) else dtype
    if not offset and w.dtype == dt:
        return w

    def make():
        if not offset:
            return o.cast(w, dt)
        return o.cast(w + float(offset), dt) if stored_add else o.cast(w, dt) + float(offset)
    return per_weight(o, cache, w, (dt, float(offset or 0.0), stored_add), make)


def norm_weight(o, cache: dict, w, offset, stream=None):
    """the weight an RMSNorm reads: w + offset in fp32, once per weight; w itself without an offset. stream: the 16-bit dtype of a stream that keeps its
    norm weights in it, the offset then added in the stored dtype before the cast"""
    if stream is not None:
        return cast_weight(o, cache, w, stream, offset, stored_add=True)
    return cast_weight(o, cache, w, "float32", offset) if offset else w


def split16(o, w, shift: float):
    """fp32 w as fp16 (hi, lo * shift): w == hi + lo; the remainder is stored scaled so it stays a normal fp16"""
    hi = o.cast(w, "float16")
    return hi, o.cast((w - o.cast(hi, "float32")) * shift, "float16")


def w16_exact(cache: dict, w, dt):
    """w in the 16-bit dtype `dt` when that cast is exact (every value representable: products with a `dt` stream stay exact in fp32), once per weight;
    else None (also for a non-2-D / non-dense weight, and on a miss inside a capture)."""
    if not hasattr(w, "data_ptr") or w.ndim != 2:
        return None
    if w.dtype == dt:
        return w
    tag = ("exact", dt, _version(w))
    hit = held(cache, (w,), tag)
    if hit is None:
        if _capturing(w):
            return None
        w16 = w.to(dt)
        hit = held(cache, (w,), tag, lambda: (w16 if bool((w16.to(w.dtype) == w).all()) else None,))
    return hit[0]


def f16_pair(w):
    """an fp32 weight [N, K] as ONE transient fp16 stack [2N, K] = [hi; lo * 2**11] with w == hi + lo (to ~2**-22 relative): an fp16 operand x
    times it, fp32-accumulated, gives x @ w.T as y[:, :N] + y[:, N:] / 2**11 on the fp16 GEMM units, at the accuracy of the 16-bit router path's fp32
    accumulation (gfx1151 512 x 3072, |logit| <= 16: max error 1.5e-4 vs fp64, the fp32 SGEMM 3.5e-5; that SGEMM runs at ~1.6 TFLOPS)"""
    o = get_ops("torch")
    return o.concat(split16(o, w, F16_LO_SHIFT), 0)


def f16_pair_ok(w) -> bool:
    """the fp32 weight fits fp16's range (|w| < 65504, finite), checked once per weight (one device sync), never during a graph capture"""
    ent = _F16_PAIR_OK.get(id(w))
    if ent is not None and ent[0] is w:
        return ent[1]
    if not str(w.dtype).endswith("float32") or w.ndim != 2 or _capturing(w):
        return False
    ok = bool((w.abs() < 65504.0).all())          # False for NaN and inf too
    _F16_PAIR_OK[id(w)] = (w, ok)
    return ok


class Raw:
    """Device uint8 expert bytes [E, N, row_bytes] with their stored format ('nvfp4' | 'q8_0')."""
    def __init__(self, data, fmt):
        self.data, self.fmt = data, fmt


def raw_bytes(w, dev, cache: dict, lib, allowed_fmts=("nvfp4", "q8_0")):
    """-> (device uint8 [E, N, rb], fmt) for a stored Tensor / Raw in `allowed_fmts`; None otherwise (never reads composite / unsupported tensors)."""
    if isinstance(w, Raw):
        return (w.data, w.fmt) if (w.fmt in allowed_fmts and w.data.device == lib.device(dev)) else None
    if hasattr(w, "view") and hasattr(w, "fmt") and w.fmt in allowed_fmts and not getattr(w, "parts", None):
        key = (w.name, str(lib.device(dev)))
        if key not in cache:
            import numpy as np
            cache[key] = lib.from_numpy(np.ascontiguousarray(w.view())).to(dev)
        return cache[key], w.fmt
    return None


_WIDE: dict = {}
_WIDE_MAX_BYTES = 64 << 20   # per weight: covers routers and SWA compressors, keeps RAM bounded


def widened(o, a, dtype):
    """`a` cast to `dtype`, made once per (array, dtype) for lazy frameworks: a traced step re-reads and re-writes an uncached widening of a weight
    on EVERY token (no constant folding). Inside a trace (eval refused) the plain cast is returned and nothing is cached: the first eager call fills it.
    `o` = the OpTable."""
    if a.dtype == dtype:
        return a
    if getattr(a, "nbytes", 0) > _WIDE_MAX_BYTES:
        return o.cast(a, dtype)
    return cast_weight(o, _WIDE, a, dtype)


class DeviceWeights:
    """pack Tensors (stored bytes) materialised on the device once, cached by name. A backend mixes this in and sets `dev` and `_w = {}`."""
    framework = "torch"

    def W(self, t, dtype=None):
        """device copy of a weight Tensor (cached by name + dtype; default fp32)"""
        if t is None:
            return None
        o = get_ops(self.framework)
        dtype = o.dtype("float32") if dtype is None else dtype
        k = (t.name, dtype)
        v = self._w.get(k)
        if v is None:
            from kyojin_core.weights.array_bind import tensor_f32
            v = self._w[k] = o.cast(tensor_f32(o, t, self.dev), dtype)
        return v

    def Wraw(self, t):
        """device copy of a float weight in its STORED dtype (f16 / bf16 / f32), cached by name: no fp32 shadow. None for other formats."""
        dt = FLOAT_DTYPES.get(t.fmt)
        if dt is None:
            return None
        k = (t.name, "raw")
        v = self._w.get(k)
        if v is None:
            import numpy as np

            from kyojin_core.weights.fastload import to_device
            o = get_ops(self.framework)
            raw = to_device(o, o.put(np.ascontiguousarray(t.view())), self.dev)      # mmap -> device, no host clone
            v = self._w[k] = o.view(raw, dt).reshape(tuple(t.shape))
        return v
