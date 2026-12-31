# SPDX-License-Identifier: MIT
# Derived from turboderp-org/exllamav3 (MIT, Copyright (c) 2025 Turboderp); see THIRD_PARTY_LICENSES.
"""CPU reference decoder of EXL3 trellis tensors, integer and half-integer K, independent of the served kernels: the trellis in integer numpy, the
Hadamard products on the caller's op table (torch or mlx).

  * A tile is 256 weights in `bpb` uint16 words; bits are MSB-first inside each little-endian 32-bit word. Ring position p reads the 16-bit window at
    bit starts[p] (mod the tile) and is the row-major tile element tile_perm()[p] (graph/exl3_layout: the fractional rings too).
  * Tile (kt, nt) lands at rows [16kt, 16kt + 16), columns [16nt, 16nt + 16) of W_hat [k = in_features, n = out_features]: y = x @ W.
  * W = diag(suh) . H128 . W_hat . H128 . diag(svh), H128 the natural-order Sylvester Hadamard / sqrt(128), per 128 x 128 block.
Codebook values round once to fp16 as the kernels do; a fused multiply-add of the kernel can differ on ties."""
from __future__ import annotations

import math

import numpy as np

from kyojin_core.graph.exl3_layout import tile_layout, tile_perm
from kyojin_core.graph.ops import get_ops

CB_PLAIN, CB_MCG, CB_MUL1 = 0, 1, 2
_CODEBOOKS: dict = {}


def codebook(cb: int = CB_MUL1):
    """the 65536 decoded values (numpy fp16) of a codebook, as the kernels decode them (codebook.cuh)"""
    if cb not in _CODEBOOKS:
        from kyojin_core.weights.source import EXL3_CODEBOOKS
        row = next((r for r in EXL3_CODEBOOKS.values() if r["id"] == cb), None)
        if row is None:
            raise ValueError(f"unknown codebook {cb}")
        f16 = lambda u: np.asarray(u, dtype=np.uint16).view(np.float16).astype(np.float32)   # noqa: E731
        x = (np.arange(65536, dtype=np.int64) * row["mul"] + row["add"]) & 0xFFFFFFFF
        if cb == CB_MUL1:
            s = sum((x >> b) & 0xFF for b in (0, 8, 16, 24))
            v = f16(0x6400 + s) * f16(0x1EEE) + f16(0xC931)
        else:
            x = 0x3B603B60 ^ (x & 0x8FFF8FFF)
            v = f16(x & 0xFFFF) + f16(x >> 16)
        _CODEBOOKS[cb] = v.astype(np.float16)
    return _CODEBOOKS[cb]


def decode_block(trellis, cb: int):
    """numpy int16 trellis [kt, nt, bpb] -> W_hat fp16 [16 kt, 16 nt] (no scales, no Hadamard)"""
    kt, nt, words = trellis.shape
    starts, _, bpb = tile_layout(round(words / 16, 4))
    if words != bpb:
        raise ValueError(f"packed width {words} is no EXL3 tile")
    at, perm, values = np.asarray(starts), np.asarray(tile_perm()), codebook(cb)
    word, shift = at >> 5, (48 - (at & 31)).astype(np.uint64)
    out = np.empty((16 * kt, 16 * nt), np.float16)
    for r in range(kt):
        w = np.ascontiguousarray(trellis[r]).view(np.uint32).astype(np.uint64)
        win = (((w[:, word % w.shape[1]] << np.uint64(32)) | w[:, (word + 1) % w.shape[1]]) >> shift) & np.uint64(0xFFFF)
        out[16 * r:16 * r + 16] = values[win][:, perm].reshape(nt, 16, 16).transpose(1, 0, 2).reshape(16, 16 * nt)
    return out


def hadamard128():
    h = np.ones((1, 1))
    for _ in range(7):
        h = np.block([[h, h], [h, -h]])
    return (h / math.sqrt(128)).astype(np.float32)


def dequant(trellis, suh, svh, cb: int = CB_MUL1, out_dtype="float16", o=None):
    """W [in, out] of host arrays, in their array library (`o` = its op table)"""
    o = o or get_ops(type(trellis).__module__.split(".")[0])
    raw = decode_block(o.host(trellis), cb)
    k, n = raw.shape
    if k % 128 or n % 128:
        raise ValueError("EXL3 tensors are 128-divisible on both sides")
    H = o.asarray(hadamard128())
    w = o.asarray(raw.astype(np.float32)).reshape(k // 128, 128, n // 128, 128) @ H      # right transform per 128-column block
    w = o.einsum("ij,bjcl->bicl", H, w).reshape(k, n)                                    # left transform per 128-row block
    return o.cast(w * o.cast(suh, "float32").reshape(k, 1) * o.cast(svh, "float32").reshape(1, n), out_dtype)


def _marker(parts, prefix: str = "") -> int:
    return CB_MUL1 if prefix + "mul1" in parts else CB_MCG if prefix + "mcg" in parts else CB_PLAIN


def dequant_group(tensors, prefix: str, out_dtype="float16"):
    p = prefix + "."
    return dequant(tensors[p + "trellis"], tensors[p + "suh"], tensors[p + "svh"], _marker(tensors, p), out_dtype)


def dequant_parts(o, parts, dtype: str = "float32"):
    """EXL3 parts -> W (out, in); `o` = the op table of the parts"""
    return o.contiguous(dequant(parts["trellis"], parts["suh"], parts["svh"], _marker(parts), dtype, o).T)
