# SPDX-License-Identifier: MIT
"""GGUF block decoders: every ggml weight type in DEQUANT -> float32 (numpy, vectorised), the one reference decoder of every backend.

Layouts are those of ggml/src/ggml-common.h + ggml-quants.c (llama.cpp, MIT; read from the reference text, see NOTICE), checked in tests against a
literal transcription of the reference C loops. `dequant(type, raw_blocks, k)` takes rows of stored bytes [.., row_bytes] of `k` elements each.
A type outside DEQUANT raises GgufTypeError naming it: nothing is guessed. Device decoders (torch q8_0 / q4_k / q3_k, Metal kernels) are checked
against this one."""
from __future__ import annotations

import os

import numpy as np

from .ggml import F8_E4M3_B32, TYPES, GgufTypeError
from . import ggml_grids as G
from . import ggml_grids_gen as GG


def bf16_to_f32(u16: np.ndarray) -> np.ndarray:
    """stored bf16 bits (uint16, any shape) -> float32, exact (the one widening: bf16 is the top half of the f32 bits)"""
    return (np.asarray(u16).astype(np.uint32) << 16).view(np.float32)

DEQUANT = ("F32", "F16", "BF16", "Q4_0", "Q4_1", "Q5_0", "Q5_1", "Q8_0", "Q4_K", "Q5_K", "Q6_K", "IQ3_XXS", "IQ3_S", "IQ4_NL", "IQ4_XS", "MXFP4", "NVFP4",
           "Q8_1", "Q2_K", "Q3_K", "Q8_K", "IQ2_XXS", "IQ2_XS", "IQ2_S", "IQ1_S", "IQ1_M", "TQ1_0", "TQ2_0", "F8_E4M3", "F8_E4M3_B32")
ROW_ONLY = ("F8_E4M3", "F8_E4M3_B32")          # decoded by row only (MappedRows, dequant on raw rows): a whole tensor of them is refused by tensor_f32 and the dense load path
                                # (no scale is read with it, so a weight or norm of this type would load silently unscaled: refusing keeps it loud)
KVALUES_IQ4NL = np.array([-127, -104, -83, -65, -49, -35, -22, -10, 1, 13, 25, 38, 53, 69, 89, 113], np.float32)
KVALUES_FP4 = np.array([0, 1, 2, 3, 4, 6, 8, 12, 0, -1, -2, -3, -4, -6, -8, -12], np.float32)       # doubled E2M1 (ggml-common.h kvalues_fp4)


# ---------------------------------------------------------------------------------------------------------------- block decoders
def _f16(b2):
    return np.ascontiguousarray(b2).view("<f2").astype(np.float32)[..., 0]


def _blocks(raw, be, bb, k):
    """raw [.., row_bytes] -> [rows, nb, bb] uint8."""
    r = np.ascontiguousarray(raw)
    return r.reshape(-1, k // be, bb)


def scale_min_k4(s):
    """12-byte K-quant scale block [.., 12] -> (sc, mn) uint8 [.., 8] (get_scale_min_k4)."""
    sc, mn = np.empty(s.shape[:-1] + (8,), np.uint8), np.empty(s.shape[:-1] + (8,), np.uint8)
    sc[..., :4], mn[..., :4] = s[..., 0:4] & 63, s[..., 4:8] & 63
    sc[..., 4:] = (s[..., 8:12] & 15) | ((s[..., 0:4] >> 6) << 4)
    mn[..., 4:] = (s[..., 8:12] >> 4) | ((s[..., 4:8] >> 6) << 4)
    return sc, mn


# The bit fields of the K blocks, element order: read by the float32 decoder below and by every re-layout of the stored bits (ext/mlx/foreign_gguf.to_pack).
def halves(q):
    """nibble bytes [.., n] -> codes [.., 2n]: the low nibbles, then the high ones (byte j = element j | element j + n << 4)"""
    return np.concatenate([q & 15, q >> 4], -1)


def mask_rows(h):
    """32 mask bytes [.., 32] -> uint8 bits [.., 8, 32]: bit u of byte e belongs to element e of 32-unit u (Q3_K), Q5_K: u = 2 g + (high nibble)"""
    return (h[..., None, :] >> np.arange(8, dtype=np.uint8)[:, None]) & 1


def codes2_k(q):
    """the 64 code bytes [.., 64] of a Q2_K / Q3_K block -> 2-bit codes uint8 [.., 8, 32], by 32-unit u = 4 * half + j: bits 2j of byte e of the half"""
    q = q.reshape(q.shape[:-1] + (2, 1, 32))
    c = (q >> (2 * np.arange(4, dtype=np.uint8))[:, None]) & 3
    return c.reshape(c.shape[:-3] + (8, 32))


def codes6_k(B):
    """Q6_K blocks [.., 210] -> 6-bit codes uint8 [.., 8, 32], by 32-unit"""
    ql, qh = B[..., 0:128].reshape(B.shape[:-1] + (2, 2, 32)), B[..., 128:192].reshape(B.shape[:-1] + (2, 1, 32))
    c = np.concatenate([ql & 15, ql >> 4], -2) | (((qh >> (2 * np.arange(4, dtype=np.uint8))[:, None]) & 3) << 4)
    return c.reshape(B.shape[:-1] + (8, 32))


def scales6_q3k(s):
    """12-byte Q3_K scale block [.., 12] -> the 16 6-bit scales as stored (+ 32), uint8 [.., 16], by 16 elements"""
    return halves(s[..., 0:8]) | (((s[..., None, 8:12] >> (2 * np.arange(4, dtype=np.uint8))[:, None]) & 3) << 4).reshape(s.shape[:-1] + (16,))


def iq1m_d(sc):
    """the fp16 bits of an IQ1_M block's d, spread over the top nibbles of its four scale words: uint32 [.., 4] -> uint32 [..]"""
    return (sc[..., 0] >> 12) | ((sc[..., 1] >> 8) & 0x00f0) | ((sc[..., 2] >> 4) & 0x0f00) | (sc[..., 3] & 0xf000)


def ue4m3(b):
    """A plain unsigned E4M3 value (ggml_ue4m3_to_fp32 returns half of it, because its kvalues_fp4 are doubled); 0 and 0x7F decode to 0."""
    b = np.asarray(b, np.uint8)
    e, m = ((b >> 3) & 15).astype(np.int32), (b & 7).astype(np.float32)
    v = np.where(e == 0, np.ldexp(m, -9), np.ldexp(1.0 + m / 8.0, e - 7)).astype(np.float32)
    return np.where((b == 0) | (b == 0x7F), 0.0, v).astype(np.float32)


def _f8_e4m3_tab() -> np.ndarray:
    """the 256 float8 e4m3fn codes -> float32: sign, 4 exponent bits (bias 7), 3 mantissa bits; exponent 0 is subnormal (m * 2^-9); no inf; 0x7F / 0xFF are NaN."""
    b = np.arange(256)
    e, m = (b >> 3) & 15, (b & 7).astype(np.float64)
    v = np.where(e == 0, np.ldexp(m, -9), np.ldexp(1.0 + m / 8.0, e - 7))
    v = np.where((b & 127) == 127, np.nan, v)
    return np.where(b & 128, -v, v).astype(np.float32)


F8_E4M3_TAB = _f8_e4m3_tab()          # GGUF type id 43 (F8_E4M3): value = F8_E4M3_TAB[byte], no scale in the tensor itself
F8_E4M3_TAB0 = np.nan_to_num(F8_E4M3_TAB, nan=0.0)      # same, the NaN codes 0x7F / 0xFF decode to 0 (the kernels' tables and the block scales)


def e8m0(b):
    return np.ldexp(np.float32(1.0), np.asarray(b, np.int32) - 127).astype(np.float32)


_CHUNK_ELEMS = 1 << 22            # rows per decode chunk: bounds the float32 temporaries (about 6 x chunk) and gives the thread pool independent pieces


def dequant(tname: str, raw, k: int) -> np.ndarray:
    """raw uint8 [.., row_bytes] of rows of `k` elements -> float32 [rows.., k].  Rows are independent: big inputs are decoded in row chunks on a
    thread pool (numpy releases the GIL in its array loops); the values are the same as one single call (every row is a function of its own bytes)."""
    r = np.asarray(raw)
    lead = r.shape[:-1]
    nrow = int(np.prod(lead, dtype=np.int64)) if lead else 1
    step = max(1, _CHUNK_ELEMS // max(k, 1))
    if tname in ("F32", "F16", "BF16") or nrow <= step:
        return _dequant_rows(tname, raw, k)
    flat = r.reshape(nrow, r.shape[-1])
    out = np.empty((nrow, k), np.float32)

    def one(i):
        out[i:i + step] = _dequant_rows(tname, flat[i:i + step], k)

    from concurrent.futures import ThreadPoolExecutor
    with ThreadPoolExecutor(max(1, min(8, os.cpu_count() or 1))) as ex:
        list(ex.map(one, range(0, nrow, step)))
    return out.reshape(lead + (k,))


_NO_FRONT_D = frozenset(("MXFP4", "NVFP4", "Q6_K", "Q2_K", "Q3_K", "Q8_K", "IQ1_M", "TQ2_0", "TQ1_0"))


def _dequant_rows(tname: str, raw, k: int) -> np.ndarray:
    if tname not in TYPES_BY_NAME:
        raise GgufTypeError(f"GGUF type {tname}: unknown to this reader")
    if tname not in DEQUANT:
        raise GgufTypeError(f"GGUF type {tname}: its layout is not implemented in kyojin_core.weights.ggml_dequant (supported: {', '.join(DEQUANT)}); "
                            f"not guessed. Re-quantise this tensor to one of those types.")
    lead = np.asarray(raw).shape[:-1]
    _, be, bb = TYPES_BY_NAME[tname]
    if tname in ("F32", "F16", "BF16"):
        r = np.ascontiguousarray(raw)
        if tname == "F32":
            return r.view("<f4").reshape(lead + (k,)).astype(np.float32)
        if tname == "F16":
            return r.view("<f2").reshape(lead + (k,)).astype(np.float32)
        return bf16_to_f32(r.view("<u2")).reshape(lead + (k,))
    if tname == "F8_E4M3":
        return F8_E4M3_TAB[np.asarray(raw)].reshape(lead + (k,))
    if tname == "F8_E4M3_B32":
        B = _blocks(raw, 32, 33, k)
        return (F8_E4M3_TAB[B[..., 1:]] * e8m0(B[..., 0])[..., None]).reshape(lead + (k,))
    B = _blocks(raw, be, bb, k)
    nr, nb = B.shape[:2]
    d = None if tname in _NO_FRONT_D else _f16(B[..., 0:2])[..., None]     # these types keep other bytes there (Q6_K: ql), read as fp16 they gave NaN warnings
    lo = lambda q: (q & 15).astype(np.float32)
    hi = lambda q: (q >> 4).astype(np.float32)
    if tname == "Q4_0":
        q = B[..., 2:18]
        y = np.concatenate([(lo(q) - 8) * d, (hi(q) - 8) * d], -1)
    elif tname == "Q4_1":
        m = _f16(B[..., 2:4])[..., None]
        q = B[..., 4:20]
        y = np.concatenate([lo(q) * d + m, hi(q) * d + m], -1)
    elif tname in ("Q5_0", "Q5_1"):
        o = 2 if tname == "Q5_0" else 4
        m = _f16(B[..., 2:4])[..., None] if tname == "Q5_1" else 0.0
        qh = np.ascontiguousarray(B[..., o:o + 4]).view("<u4")[..., 0].astype(np.uint32)       # [nr, nb]
        q = B[..., o + 4:o + 20]
        j = np.arange(16, dtype=np.uint32)
        xh0 = (((qh[..., None] >> j) << 4) & 0x10).astype(np.float32)
        xh1 = ((qh[..., None] >> (j + 12)) & 0x10).astype(np.float32)
        x0, x1 = lo(q) + xh0, hi(q) + xh1
        if tname == "Q5_0":
            x0, x1 = x0 - 16, x1 - 16
        y = np.concatenate([x0 * d + m, x1 * d + m], -1) if tname == "Q5_1" else np.concatenate([x0 * d, x1 * d], -1)    # Q5_0: no `+ 0.0`, it would turn -0.0 into +0.0
    elif tname == "Q8_0":
        y = B[..., 2:34].view(np.int8).astype(np.float32) * d
    elif tname == "IQ4_NL":
        y = KVALUES_IQ4NL[halves(B[..., 2:18])] * d
    elif tname == "MXFP4":
        dd = e8m0(B[..., 0])[..., None] * 0.5
        y = KVALUES_FP4[halves(B[..., 1:17])] * dd
    elif tname == "NVFP4":
        sc = ue4m3(B[..., 0:4]) * 0.5                                    # [nr, nb, 4]
        v = KVALUES_FP4[halves(B[..., 4:36].reshape(nr, nb, 4, 8))]       # [nr, nb, 4, 16]: byte j -> element j and j + 8 of its 16-sub-block
        y = v * sc[..., None]
    elif tname == "Q4_K":
        dm = _f16(B[..., 2:4])[..., None, None, None]
        sc, mn = scale_min_k4(B[..., 4:16])
        q = B[..., 16:144].reshape(nr, nb, 4, 32)
        qq = np.stack([q & 15, q >> 4], 3).astype(np.float32)             # [nr, nb, 4, 2, 32]
        s = sc.reshape(nr, nb, 4, 2, 1).astype(np.float32)
        m = mn.reshape(nr, nb, 4, 2, 1).astype(np.float32)
        y = d[..., None, None] * s * qq - dm * m
    elif tname == "Q5_K":
        dm = _f16(B[..., 2:4])[..., None, None, None]
        sc, mn = scale_min_k4(B[..., 4:16])
        q = B[..., 48:176].reshape(nr, nb, 4, 32)
        hb = mask_rows(B[..., 16:48]).reshape(nr, nb, 4, 2, 32).astype(np.float32) * 16.0          # u1 = 1 << 2g, u2 = 2 << 2g
        qq = np.stack([q & 15, q >> 4], 3).astype(np.float32) + hb
        s = sc.reshape(nr, nb, 4, 2, 1).astype(np.float32)
        m = mn.reshape(nr, nb, 4, 2, 1).astype(np.float32)
        y = d[..., None, None] * s * qq - dm * m
    elif tname == "Q6_K":
        sc = B[..., 192:208].view(np.int8).reshape(nr, nb, 8, 2, 1).astype(np.float32)
        dd = _f16(B[..., 208:210])[..., None, None, None]
        y = dd * sc * (codes6_k(B).reshape(nr, nb, 8, 2, 16).astype(np.float32) - 32)
    elif tname == "IQ4_XS":
        dd = d[..., 0:1]
        sh = np.ascontiguousarray(B[..., 2:4]).view("<u2")[..., 0].astype(np.uint32)
        sl = B[..., 4:8]
        qs = B[..., 8:136].reshape(nr, nb, 8, 16)
        ib = np.arange(8)
        ls = ((sl[..., ib // 2] >> (4 * (ib % 2))) & 15).astype(np.int32) | (((sh[..., None] >> (2 * ib)) & 3).astype(np.int32) << 4)
        dl = (dd * (ls - 32).astype(np.float32))[..., None]               # [nr, nb, 8, 1]
        y = np.concatenate([KVALUES_IQ4NL[qs & 15], KVALUES_IQ4NL[qs >> 4]], -1) * dl
    elif tname == "IQ3_XXS":
        grid = _grid_bytes(G.IQ3XXS_GRID)
        qs = B[..., 2:66].reshape(nr, nb, 8, 8)
        sas = np.ascontiguousarray(B[..., 66:98]).view("<u4").reshape(nr, nb, 8)
        db = (d * (0.5 + (sas >> 28).astype(np.float32)) * 0.5)[..., None]
        y = np.empty((nr, nb, 8, 4, 8), np.float32)
        ks = np.array(G.KSIGNS_IQ2XS, np.uint8)
        kmask = np.array([1, 2, 4, 8, 16, 32, 64, 128], np.uint8)
        for l in range(4):
            sg = ks[(sas >> (7 * l)) & 127]                                        # [nr, nb, 8]
            g1, g2 = grid[qs[..., 2 * l]], grid[qs[..., 2 * l + 1]]                # [nr, nb, 8, 4]
            gg = np.concatenate([g1, g2], -1).astype(np.float32)
            neg = (sg[..., None] & kmask) != 0
            y[..., l, :] = db * gg * np.where(neg, -1.0, 1.0)
    elif tname == "IQ3_S":
        grid = _grid_bytes(G.IQ3S_GRID)
        qs = B[..., 2:66].reshape(nr, nb, 8, 8)
        qh = B[..., 66:74].reshape(nr, nb, 8)
        sg = B[..., 74:106].reshape(nr, nb, 8, 4)
        sc = B[..., 106:110]
        db = d * (1 + 2 * np.stack([sc & 15, sc >> 4], -1).reshape(nr, nb, 8).astype(np.float32))       # ib32 = 2i -> low, 2i+1 -> high
        db = db[..., None]
        y = np.empty((nr, nb, 8, 4, 8), np.float32)
        kmask = np.array([1, 2, 4, 8, 16, 32, 64, 128], np.uint8)
        for l in range(4):
            i1 = qs[..., 2 * l].astype(np.int32) | ((qh.astype(np.int32) << (8 - 2 * l)) & 256)
            i2 = qs[..., 2 * l + 1].astype(np.int32) | ((qh.astype(np.int32) << (7 - 2 * l)) & 256)
            gg = np.concatenate([grid[i1], grid[i2]], -1).astype(np.float32)
            neg = (sg[..., l, None] & kmask) != 0
            y[..., l, :] = db * gg * np.where(neg, -1.0, 1.0)
    elif tname == "Q8_1":                                                 # d, s (= d * sum q, unused by a decode), 32 x int8
        y = B[..., 4:36].view(np.int8).astype(np.float32) * d
    elif tname == "Q8_K":
        dk = np.ascontiguousarray(B[..., 0:4]).view("<f4")                # [nr, nb, 1]
        y = B[..., 4:260].view(np.int8).astype(np.float32) * dk
    elif tname == "Q2_K":
        d, dm = _f16(B[..., 80:82])[..., None, None, None, None], _f16(B[..., 82:84])[..., None, None, None, None]
        sc = B[..., 0:16].reshape(nr, nb, 2, 4, 2, 1)                     # scale index = 8 * half128 + 2 * j + sub16
        qq = codes2_k(B[..., 16:80]).reshape(nr, nb, 2, 4, 2, 16).astype(np.float32)
        y = (d * (sc & 15).astype(np.float32)) * qq - dm * (sc >> 4).astype(np.float32)
    elif tname == "Q3_K":
        dall = _f16(B[..., 108:110])[..., None, None, None, None]
        dl = dall * (scales6_q3k(B[..., 96:108]).astype(np.int32) - 32).astype(np.float32).reshape(nr, nb, 2, 4, 2, 1)       # scale index = 8 * half128 + 2 * j + sub16
        qq = codes2_k(B[..., 32:96]).astype(np.int32) - np.where(mask_rows(B[..., 0:32]) != 0, 0, 4)
        y = dl * qq.reshape(nr, nb, 2, 4, 2, 16).astype(np.float32)
    elif tname in ("IQ2_XXS", "IQ2_XS", "IQ2_S"):
        kmask = np.array([1, 2, 4, 8, 16, 32, 64, 128], np.uint8)
        ks = np.array(G.KSIGNS_IQ2XS, np.uint8)
        grid = GG.iq2_grid({"IQ2_XXS": "xxs", "IQ2_XS": "xs", "IQ2_S": "s"}[tname])
        if tname == "IQ2_XXS":
            qs = B[..., 2:66].reshape(nr, nb, 8, 8)
            sas = np.ascontiguousarray(qs[..., 4:8]).view("<u4")[..., 0]                          # [nr, nb, 8]
            db = (d * (0.5 + (sas >> 28).astype(np.float32)) * 0.25)[..., None, None]            # [nr, nb, 8, 1, 1]
            gi = qs[..., 0:4].astype(np.int64)
            sg = ks[(sas[..., None] >> (7 * np.arange(4, dtype=np.uint32))) & 127]
        else:
            if tname == "IQ2_XS":
                q16 = np.ascontiguousarray(B[..., 2:66]).view("<u2").reshape(nr, nb, 8, 4)
                gi, sg = (q16 & 511).astype(np.int64), ks[q16 >> 9]
                scb = B[..., 66:74]
            else:
                qs, qh = B[..., 2:34].reshape(nr, nb, 8, 4), B[..., 66:74]
                gi = qs.astype(np.int64) | ((qh[..., None].astype(np.int64) << (8 - 2 * np.arange(4))) & 0x300)
                sg = B[..., 34:66].reshape(nr, nb, 8, 4)
                scb = B[..., 74:82]
            sl = np.stack([scb & 15, scb >> 4], -1).astype(np.float32)                           # [nr, nb, 8, 2]
            db = (d[..., None] * (0.5 + sl) * 0.25)[..., None]                                   # [nr, nb, 8, 2, 1]
            db = np.repeat(db, 2, 3)                                                             # [nr, nb, 8, 4, 1]: l // 2
        neg = (sg[..., None] & kmask) != 0
        y = db * grid[gi].astype(np.float32) * np.where(neg, np.float32(-1.0), np.float32(1.0))
    elif tname == "IQ1_S":
        qh = np.ascontiguousarray(B[..., 34:50]).view("<u2").astype(np.int64)                  # [nr, nb, 8]
        gi = B[..., 2:34].reshape(nr, nb, 8, 4).astype(np.int64) | (((qh[..., None] >> (3 * np.arange(4))) & 7) << 8)
        dl = (d * (2 * ((qh >> 12) & 7) + 1).astype(np.float32))[..., None, None]
        delta = np.where((qh & 0x8000) != 0, np.float32(-0.125), np.float32(0.125))[..., None, None]
        y = dl * (GG.iq1_grid()[gi].astype(np.float32) + delta)
    elif tname == "IQ1_M":
        sc = np.ascontiguousarray(B[..., 48:56]).view("<u2").astype(np.uint32)                  # [nr, nb, 4]
        dm = iq1m_d(sc).astype(np.uint16).view("<f2").astype(np.float32)[..., None, None, None]
        ib = np.arange(8)
        scb = sc[..., ib // 2]                                                                    # [nr, nb, 8]
        lsh = (6 * (ib % 2)).astype(np.uint32)
        dl = np.stack([(scb >> lsh) & 7, (scb >> (lsh + 3)) & 7], -1)                              # [nr, nb, 8, 2]
        dl = np.repeat(dm[..., 0] * (2 * dl + 1).astype(np.float32), 2, -1).reshape(nr, nb, 8, 4, 1)       # l // 2
        qs = B[..., 0:32].reshape(nr, nb, 8, 4).astype(np.int64)
        qh = B[..., 32:48].reshape(nr, nb, 8, 2).astype(np.int64)
        h0, h1 = qh[..., 0], qh[..., 1]
        gi = qs | np.stack([(h0 << 8) & 0x700, (h0 << 4) & 0x700, (h1 << 8) & 0x700, (h1 << 4) & 0x700], -1)
        neg = np.stack([h0 & 0x08, h0 & 0x80, h1 & 0x08, h1 & 0x80], -1) != 0
        delta = np.where(neg, np.float32(-0.125), np.float32(0.125))[..., None]
        y = dl * (GG.iq1_grid()[gi].astype(np.float32) + delta)
    elif tname == "TQ2_0":
        dt = _f16(B[..., 64:66])[..., None, None, None]
        q = B[..., 0:64].reshape(nr, nb, 2, 1, 32)
        sh = (2 * np.arange(4, dtype=np.uint8)).reshape(1, 1, 1, 4, 1)
        y = (((q >> sh) & 3).astype(np.int32) - 1).astype(np.float32) * dt
    elif tname == "TQ1_0":
        dt = _f16(B[..., 52:54])[..., None]
        p3 = np.array([1, 3, 9, 27, 81], np.uint8).reshape(5, 1)
        tern = lambda q: ((q.astype(np.uint16) * 3) >> 8).astype(np.int32) - 1                    # q: uint8 already wrapped mod 256
        a = tern(B[..., 0:32].reshape(nr, nb, 1, 32) * p3).reshape(nr, nb, 160)
        b = tern(B[..., 32:48].reshape(nr, nb, 1, 16) * p3).reshape(nr, nb, 80)
        c = tern(B[..., 48:52].reshape(nr, nb, 1, 4) * np.array([1, 3, 9, 27], np.uint8).reshape(4, 1)).reshape(nr, nb, 16)
        y = np.concatenate([a, b, c], -1).astype(np.float32) * dt
    else:
        raise GgufTypeError(f"GGUF type {tname}: no decoder")
    return np.ascontiguousarray(y.reshape(lead + (k,)), dtype=np.float32)


TYPES_BY_NAME = {v[0]: v for v in list(TYPES.values()) + [F8_E4M3_B32]}


def _grid_bytes(tab):
    return np.array(tab, "<u4").view(np.uint8).reshape(-1, 4)
