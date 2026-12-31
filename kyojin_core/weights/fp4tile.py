# SPDX-License-Identifier: MIT
"""Decode-friendly "tile" layout of NVFP4 routed experts (default off): geometry and converters over an OpTable (the gathered GEMV: ext/mlx/fp4tile).

Stored layout (foreign_pack): qs uint32 [E, N, K/8] (8 e2m1 nibbles per word, element t = nibble t), meta uint16 [E, N, K/32] (two e4m3 scales per 32-value unit).
Tile layout, ONE array per projection (qs and scales share it; the stored arrays are dropped): for expert e, row group g (32 rows), chunk c (UB units = 32 UB
values of every row of the group) one contiguous block of 576 UB bytes:
    [UB * 32 uint4 : qs   unit u, lane l (= row 32 g + l) at (u * 32 + l)    ]  a simdgroup load instruction reads 512 contiguous bytes, lane = row
    [32 * 2 UB bytes: scale codes of lane l: UB units x (first 16 values, last 16 values)]  one 64 / 128 B contiguous read per chunk
Per word the 8 nibbles are bit-sliced so that a half2 of two e2m1 values costs 3-5 integer ops, no table, no float conversion of the scale:
    pair p (values 2p, 2p + 1 of the word, low / high half): magnitude (3 bits) at [11 - 3p : 9 - 3p], sign at bit 12 + p, of each 16-bit half
    half2 bits = ((w << 3p) & 0x0E000E00) | ((w << (3 - p)) & 0x80008000)  ==  (+-code) * 2^-14 as two exact fp16 values
Scale codes: the e4m3 scale (non-negative; 0x7F -> 0) re-coded as an unsigned E5M3 byte c = (e + 10) << 3 | m3 of 2^e (1 + m3 / 8) (exact, subnormals included), so
    as_type<float>(c << 20) = scale * 2^-117 with no branch; code 0 = scale 0. The three power-of-two factors (2^-14 fp16 codes, 2^-117 scales, 2^100 on x) are one
    final multiply by 2^31.
"""
from __future__ import annotations

import functools

import numpy as np

from kyojin_core.graph.ops import get_ops


ROWS = 32                                    # output rows per row group = lanes of a simdgroup
XSCALE_LOG2 = 100                            # x is staged as float(x) * 2^100: keeps (2^-14 code) * (2^-117 scale) * x in the normal float range
FINAL_LOG2 = 117 + 14 - XSCALE_LOG2          # 31


def tile_ok(n: int, k: int, ub: int = 2, anyk: bool = False) -> bool:
    """n % 32 rows, x staged in float in threadgroup memory (k * 4 <= 24 KiB). Stock: k % 512 == 0 (chunks per simdgroup even). anyk: any k % (32 ub) == 0."""
    base = n % ROWS == 0 and k % (32 * ub) == 0 and k * 4 <= 24 * 1024
    return base and (anyk or k % 512 == 0)


def needs_tail(k: int, ub: int, nsg: int, nmat: int) -> bool:
    return (k // (32 * ub)) % (nsg // nmat) != 0


# ------------------------------------------------------------------------------------------------------------------ converter (stored -> tile)
def _scale_code_table() -> np.ndarray:
    """e4m3 byte -> E5M3 code (see module doc), 256 entries (the sign bit is ignored, 0x7F -> 0 as foreign_metal.e4m3f)."""
    t = np.zeros(256, np.uint8)
    for b in range(256):
        b7 = b & 127
        if b7 == 127:
            continue
        E, m = b7 >> 3, b7 & 7
        if E:
            t[b] = ((E - 7 + 10) << 3) | m
        elif m:
            e = m.bit_length() - 1                      # m * 2^-9 = 2^(e - 9) * (m / 2^e)
            m3 = (m - (1 << e)) << (3 - e)
            t[b] = ((e - 9 + 10) << 3) | m3
    return t


_SC_TAB: dict = {}                                        # OpTable name -> the code table as its array


def _recode_words(o, w):
    """uint32 words of 8 stored nibbles -> bit-sliced words (module doc)."""
    out = o.zeros(w.shape, "uint32", w)
    for t in range(8):
        c = (w >> (4 * t)) & 15
        p, h = t // 2, t % 2
        out = out | ((c & 7) << (9 - 3 * p + 16 * h)) | ((c >> 3) << (12 + p + 16 * h))
    return out


@functools.lru_cache(maxsize=None)
def _compiled(ops: str, fn):
    o = get_ops(ops)
    return o.compile(functools.partial(fn, o))


def to_tile(qs, meta, ub: int = 2, *, ops: str):
    """qs uint32 [E, N, K/8], meta uint16 [E, N, K/32] (stored layout) -> uint32 [E, N/32 * K/(32 ub) * 144 ub] tile layout. Slabs of experts bound the temporaries."""
    o = get_ops(ops)
    if ops not in _SC_TAB:
        _SC_TAB[ops] = o.asarray(_scale_code_table())
    E, N, K8 = qs.shape
    K = K8 * 8
    NG, CH = N // ROWS, K // (32 * ub)
    outs = []
    step = max(1, (256 << 20) // (N * K // 2))                 # ~256 MB of stored qs per slab
    for e0 in range(0, E, step):
        e1 = min(E, e0 + step)
        w = _compiled(ops, _recode_words)(qs[e0:e1])            # [e, N, K/8]
        w = o.permute(w.reshape(e1 - e0, NG, ROWS, CH, ub, 4), 0, 1, 3, 4, 2, 5).reshape(e1 - e0, NG, CH, ub * ROWS * 4)
        sc = meta[e0:e1].view(o.dtype("uint8")).reshape(e1 - e0, N, K // 16)
        sc = _SC_TAB[ops][o.cast(sc, "int32")]                  # [e, N, K/16] codes
        sc = o.permute(sc.reshape(e1 - e0, NG, ROWS, CH, ub * 2), 0, 1, 3, 2, 4).reshape(e1 - e0, NG, CH, ROWS * ub * 2)   # lane-major, UB * 2 bytes per lane
        sc = sc.view(o.dtype("uint32"))                         # [e, NG, CH, 16 ub]
        outs.append(o.concat([w, sc], -1).reshape(e1 - e0, -1))
        o.eval(outs[-1])
    return outs[0] if len(outs) == 1 else o.concat(outs, 0)


_SC_INV: dict = {}


def _unrecode_words(o, w):
    """bit-sliced words -> the stored nibble words (inverse of _recode_words)."""
    out = o.zeros(w.shape, "uint32", w)
    for t in range(8):
        p, h = t // 2, t % 2
        c = ((w >> (9 - 3 * p + 16 * h)) & 7) | (((w >> (12 + p + 16 * h)) & 1) << 3)
        out = out | (c << (4 * t))
    return out


def from_tile(tl, n: int, k: int, ub: int = 2, *, ops: str):
    """tile layout uint32 [E, ...] -> (qs uint32 [E, n, k/8], meta uint16 [E, n, k/32]) in the stored layout (prefill of a tile-layout model: today's wide / fmma kernels read it;
    transient, one layer at a time). Scale codes map back to the e4m3 byte (a NaN 0x7F scale comes back as 0, which decodes the same)."""
    o = get_ops(ops)
    if ops not in _SC_INV:
        fwd = _scale_code_table()
        inv = np.zeros(256, np.uint8)
        for b in range(127):
            inv[fwd[b]] = b
        _SC_INV[ops] = o.asarray(inv)
    E = tl.shape[0]
    NG, CH = n // ROWS, k // (32 * ub)
    qo, mo = [], []
    step = max(1, (256 << 20) // (n * k // 2))
    for e0 in range(0, E, step):
        e1 = min(E, e0 + step)
        t = tl[e0:e1].reshape(e1 - e0, NG, CH, 144 * ub)
        w = o.permute(_compiled(ops, _unrecode_words)(t[..., :128 * ub]).reshape(e1 - e0, NG, CH, ub, ROWS, 4), 0, 1, 4, 2, 3, 5).reshape(e1 - e0, n, k // 8)
        sc = t[..., 128 * ub:].reshape(e1 - e0, NG, CH, 16 * ub).view(o.dtype("uint8")).reshape(e1 - e0, NG, CH, ROWS, ub * 2)
        sc = o.cast(_SC_INV[ops][o.cast(sc, "int32")], "uint8")
        sc = o.permute(sc, 0, 1, 3, 2, 4).reshape(e1 - e0, n, k // 16).view(o.dtype("uint16")).reshape(e1 - e0, n, k // 32)
        o.eval(w, sc)
        qo.append(w); mo.append(sc)
    return (qo[0], mo[0]) if len(qo) == 1 else (o.concat(qo, 0), o.concat(mo, 0))
