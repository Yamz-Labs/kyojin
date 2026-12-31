# SPDX-License-Identifier: MIT
# Derived from turboderp-org/exllamav3 (MIT, Copyright (c) 2025 Turboderp); see THIRD_PARTY_LICENSES.
"""EXL3 trellis tile layout in plain integers (no array library): bits per ring position, window starts, tile permutation."""
from __future__ import annotations

import math

MASK_HALF = 0xAAAA  # decode-side fractional mask (odd ring positions carry the extra bit)


def group_bits(K: float, mask: int | None = None) -> list[int]:
    """D(0..15): bits consumed by each of the 16 ring positions of one ring period."""
    ka = int(math.floor(K + 1e-6))
    frac = round(K - ka, 1)
    if mask is None:
        mask = 0 if frac == 0.0 else MASK_HALF
    if frac == 0.0:
        if mask:
            raise ValueError("integer K takes no fractional mask")
        return [ka] * 16
    if frac != 0.5:
        raise ValueError(f"unsupported fractional part {frac} (only .5 is implemented upstream)")
    return [ka + ((mask >> j) & 1) for j in range(16)]


def tile_layout(K: float, mask: int | None = None) -> tuple[list[int], int, int]:
    """-> (starts, L, bpb): window start bit per ring position p (0..255), tile bit length, bits/tile."""
    d16 = group_bits(K, mask)
    bpb = sum(d16)
    if bpb % 2:
        raise ValueError(f"bpb = {bpb} is odd: fractional tiles must be whole 32-bit words")
    L = 16 * bpb
    return [((p // 16) * bpb + sum(d16[:p % 16 + 1]) - 16) % L for p in range(256)], L, bpb


def tile_perm() -> list[int]:
    """Row-major element -> ring position (inverse of quantize.py::tensor_core_perm)."""
    inv = [0] * 256
    for t in range(32):
        r0, c0 = (t % 4) * 2, t // 4
        for j in range(8):          # rows r0, r0 + 1, r0 + 8, r0 + 9 of column c0, then of column c0 + 8
            inv[(r0 + (j & 1) + 8 * ((j >> 1) & 1)) * 16 + c0 + 8 * (j >> 2)] = t * 8 + j
    return inv
