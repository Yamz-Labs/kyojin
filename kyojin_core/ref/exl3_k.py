# SPDX-License-Identifier: MIT
"""EXL3 bitrate from a trellis width, integer and half-integer (K = KA + 0.5).

A trellis tensor is [kt, nt, w] int16 with w = 16 * K = 8 * k2 (k2 = 2K). Even k2 is an integer K; odd k2 is a half-integer K
(K = 2.5 -> w = 40). `w // 16` silently turns 40 into 2 and decodes garbage: always go through `exl3_k2_from_width`.
"""
from __future__ import annotations

K2_MIN, K2_MAX = 2, 16          # K = 1.0 .. 8.0 (the CUDA / ROCm / Triton range)
HALF_CODE = 128                 # uint8 bitrate code of a half-integer K in the ragged MoE stacks: 128 + k2 (integer K keeps its own value)


class HalfK(float):
    """A half-integer bitrate (2.5, 3.5, ...). Behaves as the float bitrate; str() / format() give the stack code (a valid identifier fragment
    for kernel names and the `K == <code>u` dispatch of the generated Metal); int() refuses (it would be the silent `w // 16` bug again)."""

    __slots__ = ()

    @property
    def k2(self) -> int:
        return int(round(2 * float(self)))

    @property
    def ka(self) -> int:
        return self.k2 // 2

    @property
    def code(self) -> int:
        return HALF_CODE + self.k2

    def __str__(self) -> str:
        return str(self.code)

    __repr__ = __str__

    def __format__(self, spec: str) -> str:
        return format(str(self), spec)

    def __int__(self):
        raise TypeError(f"int() of the half-integer bitrate {float(self)}: use .k2 / .ka")

    __index__ = None


def exl3_k2_from_width(w: int, name: str = "") -> int:
    """2K from the trellis width w = 16 K: w % 8 == 0 (else ValueError naming the tensor), K in [1, 8]."""
    w = int(w)
    if w % 8 or not K2_MIN <= w // 8 <= K2_MAX:
        raise ValueError(f"EXL3 tensor {name or '?'}: trellis width {w} is not 8 * k2 with k2 in [{K2_MIN}, {K2_MAX}] (K = 1.0 .. 8.0 in steps of 0.5)")
    return w // 8


def k_of_k2(k2: int):
    """int K for even k2, HalfK for odd."""
    return k2 // 2 if k2 % 2 == 0 else HalfK(k2 / 2)


def exl3_k_from_width(w: int, name: str = ""):
    """int K (even k2) or HalfK (odd k2) of a trellis width."""
    return k_of_k2(exl3_k2_from_width(w, name))


def code_of(K) -> int:
    """uint8 code of a bitrate in the ragged stacks: K for an integer rate, 128 + 2K for a half-integer one."""
    return K.code if isinstance(K, HalfK) else int(K)


def k_of_code(c: int):
    c = int(c)
    return k_of_k2(c - HALF_CODE) if c >= HALF_CODE else c


def tbits(K) -> int:
    """value of the `BITS` kernel template argument: K, or k2 for a half-integer rate."""
    return K.k2 if isinstance(K, HalfK) else int(K)


# ---- tile layout / width helpers shared by every backend (one place for the 16 x 16 tile arithmetic) ----
TILE = 16                       # a trellis tile covers 16 x 16 weights


def exl3_bpb(K) -> int:
    """int16 words per 16 x 16 tile (the trellis width w): 16 * K, i.e. 16 * KA + 8 for K = KA + 0.5 (HalfK, float or int K all accepted)."""
    return int(round(16 * float(K)))


def exl3_k_value(w: int):
    """plain bitrate of a trellis width as int (integer K) or float (half-integer K); no validation (`w / 16`)."""
    k = w / 16
    return int(k) if float(k).is_integer() else float(k)


def exl3_pack_check(w: int, ranged: bool = True) -> bool:
    """non-raising width test: w % 8 == 0 and (ranged) K in [1, 8]; with ranged=False only w > 0 is required."""
    w = int(w)
    return w > 0 and w % 8 == 0 and (not ranged or K2_MIN <= w // 8 <= K2_MAX)


def exl3_tile_layout(shape) -> tuple:
    """(k_in, n_out, w) of a [kt, nt, w] trellis shape."""
    return int(shape[0]) * TILE, int(shape[1]) * TILE, int(shape[2])
