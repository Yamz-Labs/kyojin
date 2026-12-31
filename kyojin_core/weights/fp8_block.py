"""A block-128 scaled fp8 (E4M3) matrix kept in its STORED width: bytes w8 [N, K] + fp32 scale grid [ceil(N/128), ceil(K/128)].
Holder, shape rules, widening and the grouped / plain linear dispatch over an OpTable; the in-place kernel is passed in by the backend."""
from __future__ import annotations

import math

from kyojin_core.graph.group_linear import group_gemm
from kyojin_core.weights.fake_quant import block_scaled


def shape_ok(o, x, w8, scale, groups: int, tmax: int) -> bool:
    """fp32 rows [T <= tmax, G*K] on a block-aligned [G*R, K] byte matrix (R % 4: rows are read four at a time)"""
    R, K = w8.shape[0] // groups, w8.shape[1]
    return (o.dtype_of(x) == "float32" and o.dtype_of(w8) == "uint8" and o.dtype_of(scale) == "float32" and x.ndim == 2
            and w8.shape[0] % groups == 0 and x.shape[1] == groups * K and K % 128 == 0 and R % 4 == 0 and w8.shape[0] % 128 == 0
            and tuple(scale.shape) == (w8.shape[0] // 128, K // 128) and 1 <= x.shape[0] <= tmax)


def dequant(o, w8, scale, dtype=None):
    """the widened weight of the same bytes: fp32 [N, K] (or `dtype`). E4M3 byte read as half bits is 2^-8 of its value."""
    sign = o.cast(w8 >> 7, "uint16") << 15
    hb = (o.cast(w8 & 0x7F, "uint16") << 7) | sign
    out = block_scaled(o.cast(o.view(hb, "float16"), "float32") * 256.0, scale)
    return out if dtype is None else o.cast(out, dtype)


def e4m3_codes(q):
    """float32 values (numpy) -> E4M3 bytes: round to nearest even, clamped at +/- 448 (the largest value). A float32 scaled by 2^-120 has E4M3's exponent
    base, subnormals included, so its code is the rounded top bits."""
    import numpy as np
    b = np.minimum(np.abs(q), np.float32(448.0)) * np.float32(2.0 ** -120)
    b = b.astype(np.float32).view(np.uint32)
    return (((b + 0x7FFFF + ((b >> 20) & 1)) >> 20) | (np.signbit(q).astype(np.uint32) << 7)).astype(np.uint8)


def block_scales(w, block: int = 32):
    """float32 [N, K / block]: the power of two per block that puts the block's largest weight in (224, 448] (a block of zeros: 1)"""
    import numpy as np
    top = np.abs(w.reshape(w.shape[0], -1, block)).max(-1)
    return np.exp2(np.ceil(np.log2(np.where(top > 0, top, 448.0) / 448.0))).astype(np.float32)


def fp16_scales(g):
    """(fp16 scales, factor): g = scales * factor exactly, the largest scale in [64, 128); None when fp16 does not hold them all as normal numbers"""
    import numpy as np
    g = np.asarray(g, np.float32)
    if not (g.size and np.all(np.isfinite(g)) and np.all(g > 0)):
        return None
    p2 = 6 - int(np.floor(np.log2(float(g.max()))))
    v = g * np.float32(2.0 ** p2)
    h = v.astype(np.float16)
    return (h, 2.0 ** -p2) if np.all(h >= np.float16(2.0 ** -14)) and np.array_equal(h.astype(np.float32), v) else None


FIXED_GS = 2.0 ** -12


def fixed_scales(g):
    """fp16 scales with g = scales * FIXED_GS exactly: one global factor for every expert of a stack, whatever each expert's largest scale is. None when a scale
    leaves [2^-26, 2^-5) or needs more than fp16's 11 bits"""
    import numpy as np
    v = np.asarray(g, np.float32) / np.float32(FIXED_GS)
    if not (v.size and np.all(np.isfinite(v)) and np.all(v >= 2.0 ** -14) and np.all(v < 128)):
        return None
    h = v.astype(np.float16)
    return h if np.array_equal(h.astype(np.float32), v) else None


def join_rows(q, s):
    """uint8 [n, k + k / 16]: e4m3 bytes q [n, k], then the fp16 scales s [n, 1] or [n, k / 32] of the row (csrc/weight_readers.cuh, mat_of). None when the
    rows would leave the 16-byte grid (k no multiple of 256): the two arrays stay apart"""
    import numpy as np
    n, k = q.shape
    if k % 256:
        return None
    out = np.zeros((n, k + k // 16), np.uint8)
    out[:, :k] = q
    out[:, k:k + 2 * s.shape[1]] = np.ascontiguousarray(s, "<f2").view(np.uint8)
    return out


class StoredFp8:
    """weight handle of an FP8 matrix [n, k] on the device: e4m3 bytes and fp16 scales [n, 1] (fp8) or [n, k / 32] (fp8b), apart or joined (scale None), and
    one global factor"""

    def __init__(self, fmt, shape, weight, scale, gs: float):
        self.fmt, self.shape, self.parts, self.gs = fmt, shape, {"weight": weight, "scale": scale}, float(gs)

    @classmethod
    def of_pack(cls, pk, put):
        """from a host Pack (weights/fp8_pack), `put` copies an array to the device; None when fp16 does not hold its row scales exactly"""
        import numpy as np
        meta, gs = pk.meta, pk.gscale
        if meta is None:
            meta = np.ones((pk.n, 1), np.float16)
            if np.ndim(gs):
                if (s := fp16_scales(np.asarray(gs).reshape(-1, 1))) is None:
                    return None
                meta, gs = s
        joined = join_rows(pk.qs, meta)
        parts = (put(joined), None) if joined is not None else (put(np.ascontiguousarray(pk.qs)), put(np.ascontiguousarray(meta)))
        return cls(pk.fmt, (pk.n, pk.k), *parts, gs)


class Fp8BlockWeight:
    """the stored pair; `wide(dtype)` is the widened copy (rows above the kernel's row cap), built on first use and kept"""

    __slots__ = ("o", "w8", "scale", "shape", "dtype", "_wide")

    def __init__(self, o, w8, scale):
        self.o, self.w8, self.scale, self.shape, self.dtype, self._wide = o, w8, scale, tuple(w8.shape), w8.dtype, {}

    @property
    def nbytes(self):
        return self.w8.nbytes + self.scale.nbytes

    def widen(self, dtype):
        """the widened matrix, not kept (prompt rows of a plain linear: RAM stays at the stored width)"""
        return dequant(self.o, self.w8, self.scale, dtype)

    def wide(self, dtype):
        if dtype not in self._wide:
            b = self.widen(dtype)
            try:
                self.o.materialize(b)
            except Exception:                         # inside a compile trace: the uncached convert, the cache fills on the first eager call
                return b
            self._wide[dtype] = b
        return self._wide[dtype]


def group_linear(x, w: Fp8BlockWeight, groups: int, kernel, tmax: int):
    """x [T, G*K] -> [T, G*R] in x's dtype: kernel(x, w8, scale, groups) on the stored bytes when shape_ok, else the widened product"""
    o = w.o
    if shape_ok(o, x, w.w8, w.scale, groups, tmax):
        return o.cast(kernel(x, w.w8, w.scale, groups), x.dtype)
    return group_gemm(o, x, w.wide(x.dtype), groups)


def linear(x, w: Fp8BlockWeight, kernel, tmax: int):
    """x [..., K] -> [..., N] on the stored bytes when it applies (<= tmax rows, block-aligned shape), else None. x is read in fp32 (a 16-bit x
    widens exactly); the output takes the dtype of the bf16-widened path it replaces (bf16 for an fp32 x, else x's dtype)."""
    o, K = w.o, x.shape[-1]
    rows = math.prod(x.shape[:-1]) if K else 0
    if not 1 <= rows <= tmax:
        return None
    x2 = o.cast(x.reshape(rows, K), "float32")
    if not shape_ok(o, x2, w.w8, w.scale, 1, tmax):
        return None
    y = kernel(x2, w.w8, w.scale, 1)
    return o.cast(y.reshape(*x.shape[:-1], -1), "bfloat16" if o.dtype_of(x) == "float32" else x.dtype)
