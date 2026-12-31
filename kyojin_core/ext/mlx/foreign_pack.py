# SPDX-License-Identifier: MIT
"""Device layout of foreign 4-bit weights (numpy only, no mlx): what the Metal kernels of foreign_metal read, how a source file's bits map into it,
and a CPU decoder / kernel-logic emulation used by the tests.

Pack(fmt, n, k, qs, meta, gscale): n output rows, k inputs, rows contiguous.
  qs    uint8 [n, k/2]; a 16-byte unit = 32 consecutive inputs (k % 32 == 0).
  fmt   qs nibble order inside a unit               meta (per unit unless noted)
  q4_0     H: byte j = element j | element j+16 << 4   float16 d [n, k/32];                     w = (q - 8) d
  iq4_nl   H                                           float16 d [n, k/32];                     w = KVALUES_IQ4NL[q] d
  q4_k     Q: 256 super-block, 4 groups of 64, byte l of group g = element 64g+l | 64g+32+l << 4;
                                                       uint32 [n, k/256*4]: 3 words of the 12-byte 6-bit scale/min block, then half2(d, dmin)
  nvfp4    N: byte b = element 2b | element 2b+1 << 4  uint16 [n, k/32]: two UE4M3 bytes (inputs 0-15, 16-31) ; gscale multiplies the row result
  mxfp4    N                                           uint8 [n, k/32]: one E8M0 byte
  dense    w float16 [n, k] in `qs` (types without a kernel; the loader says so)
All of them: 0.5625 bytes / weight except dense."""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from kyojin_core.weights.ggml_dequant import KVALUES_IQ4NL  # noqa: F401  (the one ggml kvalues_iq4nl table)
from kyojin_core.weights.ggml_dequant import F8_E4M3_TAB0, halves, scale_min_k4
from kyojin_core.weights.formats import E2M1_SIGNED as E2M1  # the one E2M1 table, signed 4-bit codes
from kyojin_core.weights.formats import NIBBLE_FORMATS as FORMATS  # the one stored-format table (names, lane order, k alignment)
from kyojin_core.weights.formats import K_FORMATS as FORMATSK  # flag kstored: GGUF K / IQ blocks read as stored (same bytes, bit fields split per 32-unit; see the K section of foreign_metal)
from kyojin_core.weights.formats import BYTE_FORMATS as FORMATS8  # flag fp8stored: one byte per weight, natural order (see foreign_metal 8-bit section); not in FORMATS
from kyojin_core.weights.formats import LANE_ORDER as LAYOUT, K_ALIGN as KALIGN
from kyojin_core.weights.nvfp4 import global_scale
from kyojin_core.weights.formats import DENSE_FMT, FP8_FMT, FP8B_FMT, LEGACY_FORMATS, MXFP4_FMT, NVFP4_FMT, Q8_0_FMT, unpack_nibbles


FORMATS_L5 = LEGACY_FORMATS                    # in FORMATSK for the kernels; their packs have no 256-super-block (see Pack.__post_init__)
K_META_WORDS = {"q5_k": 4, "q6_k": 5, "iq4_xs": 2, "q3_k": 5, "iq3_s": 4, "iq3_xxs": 1, "q2_k": 5, "iq2_xxs": 1, "iq2_xs": 3, "iq2_s": 5, "iq1_s": 5, "iq1_m": 7}     # uint32 per 256-super-block in `meta`
K_HI_WORDS = {"q5_k": 1, "q6_k": 2, "iq4_xs": 0, "q3_k": 1, "iq3_s": 1, "iq3_xxs": 1, "q2_k": 0, "iq2_xxs": 1, "iq2_xs": 0, "iq2_s": 1, "iq1_s": 0, "iq1_m": 0, "q4_1": 0, "q5_0": 1, "q5_1": 1}   # uint32 per 32-unit in extra["hi"]
K_QS_BYTES = {"q5_k": 16, "q6_k": 16, "iq4_xs": 16, "q3_k": 8, "iq3_s": 8, "iq3_xxs": 8, "q2_k": 8, "iq2_xxs": 4, "iq2_xs": 8, "iq2_s": 4, "iq1_s": 4, "iq1_m": 4, "q4_1": 16, "q5_0": 16, "q5_1": 16}   # bytes of qs per 32-unit


@dataclass
class Pack:
    fmt: str
    n: int
    k: int
    qs: np.ndarray
    meta: np.ndarray | None = None
    gscale: float | np.ndarray = 1.0            # per-tensor (or per-expert array) output scale; nvfp4 only
    extra: dict = field(default_factory=dict)

    def __post_init__(self):
        if self.fmt == DENSE_FMT:
            return
        if self.fmt in FORMATS8:
            if self.k % 32 or self.qs.shape[-2:] != (self.n, self.k) or self.qs.dtype != np.uint8:
                raise ValueError(f"{self.fmt}: qs {self.qs.shape} {self.qs.dtype} != uint8 [{self.n}, {self.k}] with k % 32 == 0")
            return
        if self.fmt in FORMATS_L5:
            nu = self.k // 32           # legacy 32-blocks: no super-block, k % 32 == 0; meta uint32 [n, nu] (q4_1, q5_1: d | m << 16) or [n, ceil(nu / 2)] (q5_0: two fp16 d per word), hi uint32 [n, nu]
            mw = (nu + 1) // 2 if self.fmt == "q5_0" else nu
            hi = self.extra.get("hi")
            if (self.k % 32 or self.qs.shape != (self.n, self.k // 2) or self.qs.dtype != np.uint8 or self.meta.shape != (self.n, mw) or self.meta.dtype != np.uint32
                    or (self.fmt != "q4_1" and (hi is None or hi.shape != (self.n, nu) or hi.dtype != np.uint32))):
                raise ValueError(f"{self.fmt}: bad shapes for n={self.n} k={self.k} (k % 32 == 0, qs uint8 [n, k/2], meta uint32 [n, {mw}], hi uint32 [n, k/32] unless q4_1)")
            return
        if self.fmt in FORMATSK:
            nsb, nu = self.k // 256, self.k // 32
            hi = self.extra.get("hi")
            if (self.k % 256 or self.qs.shape != (self.n, self.k // 32 * K_QS_BYTES[self.fmt]) or self.qs.dtype != np.uint8 or self.meta.shape != (self.n, nsb * K_META_WORDS[self.fmt])
                    or self.meta.dtype != np.uint32 or (K_HI_WORDS[self.fmt] and (hi is None or hi.shape != (self.n, nu * K_HI_WORDS[self.fmt]) or hi.dtype != np.uint32))):
                raise ValueError(f"{self.fmt}: bad shapes for n={self.n} k={self.k} (k % 256 == 0, qs uint8 [n, k/32*{K_QS_BYTES[self.fmt]}], meta uint32 [n, k/256*{K_META_WORDS[self.fmt]}], hi uint32 [n, k/32*{K_HI_WORDS[self.fmt]}])")
            return
        if self.fmt not in FORMATS:
            raise ValueError(f"unknown foreign format {self.fmt}")
        if self.k % KALIGN[self.fmt]:
            raise ValueError(f"{self.fmt}: k={self.k} is not a multiple of {KALIGN[self.fmt]}")
        if self.qs.shape[-2:] != (self.n, self.k // 2) or self.qs.dtype != np.uint8:
            raise ValueError(f"{self.fmt}: qs {self.qs.shape} {self.qs.dtype} != uint8 [{self.n}, {self.k // 2}]")

    @property
    def nbytes(self):
        return self.qs.nbytes + (0 if self.meta is None else self.meta.nbytes) + (self.extra["hi"].nbytes if "hi" in self.extra else 0)


E4M3_TAB = F8_E4M3_TAB0                          # E4M3FN codes -> float32, the NaN codes 0x7F / 0xFF -> 0 (the kernel table)


def pack_native(codes):
    """4-bit codes [.., n] (element order) -> bytes [.., n/2], element 2b low nibble, 2b+1 high."""
    c = np.asarray(codes, np.uint8)
    return np.ascontiguousarray(c[..., 0::2] | (c[..., 1::2] << 4))


def _e4m3(b):
    return E4M3_TAB[np.asarray(b, np.uint8) & 127]                  # unsigned block scale, same as the kernel: 0x7F (the NaN code) scales by 0


def _k4_scales(p):
    """(sc, mn, hd) float32 of a q4_k / q5_k pack: 6-bit sub-block scales / mins [n, nsb, 8] and the (d, dmin) pair [n, nsb, 2]."""
    n, nsb = p.n, p.k // 256
    m4 = np.ascontiguousarray(p.meta).reshape(n, nsb, 4)
    sc, mn = scale_min_k4(np.ascontiguousarray(m4[..., :3]).view(np.uint8))
    return sc.astype(np.float32), mn.astype(np.float32), np.ascontiguousarray(m4[..., 3]).view(np.float16).reshape(n, nsb, 2).astype(np.float32)


def _k4_sb(p):
    """fp16 (scale, bias) per 32-unit [n, k/32] of a q4_k / q5_k pack: d sc and -dmin mn, products clamped to fp16."""
    sc, mn, hd = _k4_scales(p)
    return _h(hd[..., :1] * sc).reshape(p.n, p.k // 32), _h(-hd[..., 1:] * mn).reshape(p.n, p.k // 32)


def _k4_codes(p, hi=False):
    """uint8 codes [n, nsb, 4, 2, 32] of a q4_k pack (4 bits) or, with hi, a q5_k pack (5 bits; hi words [g, hf]: bit e = low-nibble element e of the unit, bit 16 + e = high-nibble one)."""
    n, nsb = p.n, p.k // 256
    q = p.qs.reshape(n, nsb, 4, 32)
    c = np.stack([q & 15, q >> 4], 3)
    if not hi:
        return c
    bits = ((p.extra["hi"].reshape(n, nsb, 4, 2, 1) >> np.arange(32, dtype=np.uint32)) & 1).astype(np.uint8).reshape(n, nsb, 4, 2, 2, 16)
    return c | (bits.transpose(0, 1, 2, 4, 3, 5).reshape(n, nsb, 4, 2, 32) << 4)


def _h(a):
    """float32 -> fp16 saturated at +-65504: a scale or bias product past fp16 must not become inf (same clamp as the kernels)."""
    return np.clip(a, -65504.0, 65504.0).astype(np.float16)


def mq_arrays(p: Pack):
    """MLX-native quantized form of a pack, mapped code for code (no re-quantization): (wq uint32 [n, k bits/32], scales, biases or None, mode, group_size, bits).
    q4_0 / q4_k / q5_k: affine group 32, w = scale q + bias (q4_0: d, -8 d; q4_k, q5_k: d sc, -dmin mn, products rounded to fp16; q5_k codes are 5 bits, packed
    LSB first as one bit stream, MLX's layout for bits=5). nvfp4 / mxfp4: MLX modes of the same bits (the nvfp4 global scale stays outside, in gscale). None for other formats."""
    n, k = p.n, p.k
    bits = 4
    if p.fmt == "q5_k":
        codes = _k4_codes(p, True).reshape(n, k)
        sca, bia = _k4_sb(p)
        stream = np.packbits(((codes[..., None] >> np.arange(5, dtype=np.uint8)) & 1).reshape(n, k * 5), axis=-1, bitorder="little")
        return np.ascontiguousarray(stream).view(np.uint32).reshape(n, k * 5 // 32), sca, bia, "affine", 32, 5
    if p.fmt == "q4_0":
        codes = halves(p.qs.reshape(n, k // 32, 16)).reshape(n, k)
        d = np.ascontiguousarray(p.meta).astype(np.float16)
        s, b, mode, g = d, _h(np.float32(-8) * d.astype(np.float32)), "affine", 32
    elif p.fmt == "q4_k":
        codes = _k4_codes(p).reshape(n, k)
        s, b = _k4_sb(p)
        mode, g = "affine", 32
    elif p.fmt == NVFP4_FMT:
        codes, s, b, mode, g = unpack_nibbles(p.qs), np.ascontiguousarray(p.meta).view(np.uint8).reshape(n, k // 16), None, NVFP4_FMT, 16
    elif p.fmt == MXFP4_FMT:
        codes, s, b, mode, g = unpack_nibbles(p.qs), np.ascontiguousarray(p.meta).reshape(n, k // 32), None, MXFP4_FMT, 32
    else:
        return None
    return np.ascontiguousarray(pack_native(codes)).view(np.uint32).reshape(n, k // 8), s, b, mode, g, bits


# ------------------------------------------------------------------------------------------------------------ MMA kernel input permutation
def unit_base(L: str, u):
    """k of the first weight of unit u (int or array) in lane layout L: "Q" walks a 256 super-block as 4 groups of 64 (kUnitQ of foreign_metal), the others are sequential."""
    return 256 * (u >> 3) + 64 * ((u & 7) >> 1) + 16 * (u & 1) if L == "Q" else 32 * u


def mma_layout(fmt: str) -> str:
    """Lane layout of the simdgroup-matrix kernel: the nibble order of a 4-bit format; 8-bit formats decode like "N"; a K format lane decodes its nibble word ("Q" or "H")."""
    if fmt in FORMATS8:
        return "N"
    return LAYOUT[fmt] if fmt in FORMATS or LAYOUT[fmt] == "Q" else "H"


def xperm_index(fmt, k):
    """int32 [k]: the host gather of the activations of every simdgroup-matrix kernel (mma_source): x_perm[r][u*32 + s*4 + t] = x[r][idx[u*32 + s*4 + t]], where s = the B row of
    the fragment (the lane's k-slot), t = the A tile (kOff of foreign_metal)."""
    L = mma_layout(fmt)
    p = np.arange(32)
    s, t = p // 4, p % 4
    off = 8 * (s >> 1) + 2 * t + (s & 1) if L == "N" else (32 if L == "Q" else 16) * (t >> 1) + 4 * (s >> 1) + 2 * (t & 1) + (s & 1)
    return (unit_base(L, np.arange(k // 32))[:, None] + off).reshape(-1).astype(np.int32)


# ------------------------------------------------------------------------------------------------------------ safetensors (NVFP4 / MXFP4) sources
def pack_from_safetensors(ck, c: dict) -> Pack:
    """ck: vendor_input.Checkpoint, c: vendor_input.classify_linear(...) of an nvfp4 / mxfp4 linear -> Pack (native E2M1 bytes as stored)."""
    tag, shape, w = ck.raw(c["weight"])
    if len(shape) != 2:
        raise ValueError(f"{c['weight']}: expected a 2D packed weight, got {shape}")
    n, kh = shape
    k = kh * 2
    qs = np.ascontiguousarray(w).view(np.uint8)
    stag, sshape, sc = ck.raw(c["scale"])
    sc = np.ascontiguousarray(sc).view(np.uint8)
    if c["fmt"] == NVFP4_FMT:
        if sshape[-1] * 16 != k:
            raise ValueError(f"{c['scale']}: NVFP4 needs one scale per 16 inputs, got {sshape} for k={k}")
        if c["scale2"] is None:
            raise ValueError(f"{c['weight']}: NVFP4 without a global scale tensor")
        g = global_scale(ck.f32(c["scale2"]), c["scale2"], c["inverse_global"])
        g = 1.0 / g if c["inverse_global"] else g
        return Pack(NVFP4_FMT, n, k, qs, np.ascontiguousarray(sc).view("<u2").reshape(n, k // 32), g)
    if sshape[-1] * 32 != k:
        raise ValueError(f"{c['scale']}: this reader serves MXFP4 with one E8M0 scale per 32 inputs, got scale {sshape} for k={k} ({c['detail']})")
    return Pack(MXFP4_FMT, n, k, qs, sc.reshape(n, k // 32))


# ------------------------------------------------------------------------------------------------------------ same-input groups (flag cfmtspeed)
def concat_rows(packs):
    """Several linears that read the SAME input as one matrix of n = sum(n_i) rows: (Pack, rowgs float32 [n]). The bytes of qs / meta are the members' bytes
    one after the other (rows are independent in every layout: nothing is re-ordered, re-scaled or re-quantised); the per-tensor global scale of each member
    becomes the per-row array rowgs that the `rowgs` kernels multiply with where the plain kernels multiply by gs[0]. The returned Pack has gscale 1.0, so
    dequant(pack) * rowgs[:, None] is, row for row, dequant(member_i) bit for bit."""
    p0 = packs[0]
    if p0.fmt == DENSE_FMT or any((p.fmt, p.k) != (p0.fmt, p0.k) for p in packs):
        raise ValueError("concat_rows: members must share one non-dense format and k")
    rg = np.concatenate([np.full(p.n, np.float32(p.gscale), np.float32) for p in packs])
    q = np.concatenate([np.ascontiguousarray(p.qs) for p in packs], 0)
    m = None if p0.meta is None else np.concatenate([np.ascontiguousarray(p.meta) for p in packs], 0)
    return Pack(p0.fmt, int(rg.shape[0]), p0.k, q, m, 1.0), rg
