# SPDX-License-Identifier: MIT
"""Routed expert stacks whose format keeps codes and scales apart (FP8 per row or per block, MXFP4), as one stored stack [E, n, k] of joined rows
[codes | scales | zeros to 16 bytes] (fq_formats.joined_row): what the grouped expert kernels read through an address table. Host side, numpy only; the bytes
are made when the stack is uploaded and not kept."""
from __future__ import annotations

import os
from concurrent.futures import ThreadPoolExecutor

import numpy as np

from kyojin_core.weights.formats import FP8_FMT, FP8B_FMT, MXFP4_FMT
from kyojin_core.weights.fp8_block import FIXED_GS, fixed_scales
from kyojin_core.weights.fq_formats import MOE_BLOCK_GROUP, ROWS_MIN_K, joined_row

MX4_GS = 2.0 ** -7                  # global factor of the products, whose scale byte 120 stands for 2^0
MX4_MAX_SCALE = 133                # e8m0 byte: the largest code times 2^(scale - 120) is a finite fp16


def widths_ok(fmt: str, n: int, k: int) -> bool:
    """the kernels read the rows of this matrix, and those of the projection the other way round"""
    return all(v >= ROWS_MIN_K and v % MOE_BLOCK_GROUP[fmt] == 0 for v in (n, k))


def fp8_scales(pk):
    """fp16 scales [n, 1] or [n, k / 32] of a host Pack of FP8 bytes over FIXED_GS, None when fp16 does not hold them exactly"""
    gs = np.asarray(pk.gscale, np.float32).reshape(-1, 1)
    g = np.broadcast_to(gs, (pk.n, 1)) if pk.meta is None else pk.meta.astype(np.float32) * gs
    return fixed_scales(g)


def mx4_scales(s):
    s = np.ascontiguousarray(s).view(np.uint8)
    return s if int(s.max()) <= MX4_MAX_SCALE else None


def mx4_of_ggml(blocks):
    """ggml MXFP4 blocks [.., 17] (scale byte, 16 bytes: value j | value j + 16 << 4) -> (nibbles in natural order [.., 16], scale bytes [..])"""
    q = blocks[..., 1:]
    lo, hi = q & 15, q >> 4
    v = np.concatenate([lo, hi], -1)
    return v[..., 0::2] | (v[..., 1::2] << 4), blocks[..., 0]


class JoinedStack:
    """[E, n, k] of one of JOINED_FMTS. `expert(e)` -> (codes [n, bytes], scales [n, bytes])"""

    def __init__(self, name: str, fmt: str, shape: tuple, expert):
        self.name, self.fmt, self.shape, self.expert = name, fmt, tuple(int(v) for v in shape), expert
        self.stride, self.scale_at = joined_row(fmt, self.shape[2])
        self.n_experts, self.n_out, self.n_in = self.shape
        self.nbytes = self.shape[0] * self.shape[1] * self.stride

    def view(self):
        """uint8 [E, n, stride], made now"""
        out = np.zeros((*self.shape[:2], self.stride), np.uint8)

        def fill(e):
            q, s = self.expert(e)
            s = np.ascontiguousarray(s).view(np.uint8).reshape(self.shape[1], -1)
            out[e, :, :self.scale_at] = np.ascontiguousarray(q).view(np.uint8).reshape(self.shape[1], -1)
            out[e, :, self.scale_at:self.scale_at + s.shape[1]] = s
        with ThreadPoolExecutor(min(16, os.cpu_count() or 4)) as ex:
            list(ex.map(fill, range(self.shape[0])))
        return out

    def dense(self, e: int):
        """expert e as float32 [n, k]"""
        from kyojin_core.weights.formats import dequant_mxfp4
        q, s = self.expert(int(e))
        n, k = self.shape[1:]
        if self.fmt == MXFP4_FMT:
            return dequant_mxfp4(np.asarray(q).reshape(n, k // 2), np.asarray(s).reshape(n, k // 32))
        from kyojin_core.weights.ggml_dequant import F8_E4M3_TAB
        g = np.asarray(s, np.float32).reshape(n, -1) * np.float32(FIXED_GS)
        return F8_E4M3_TAB[np.asarray(q, np.uint8).reshape(n, k)] * np.repeat(g, k // g.shape[1], 1)


def of_packs(name: str, count: int, pack):
    """a stack from `count` host Packs `pack(e)` (one per expert, each read when it is asked for), None when the kernels do not read it: two formats, a width they
    decline, scales out of range"""
    p0 = pack(0)
    if p0 is None or p0.fmt not in (FP8_FMT, FP8B_FMT, MXFP4_FMT) or not widths_ok(p0.fmt, p0.n, p0.k):
        return None
    scales = mx4_scales if p0.fmt == MXFP4_FMT else None

    def expert(e, p=None):
        p = pack(e) if p is None else p
        if p is None or (p.fmt, p.n, p.k) != (p0.fmt, p0.n, p0.k):
            return None
        s = scales(p.meta) if scales else fp8_scales(p)
        return None if s is None else (p.qs, s)
    if any(expert(e) is None for e in range(count)):                 # the scales of every expert, before anything is uploaded
        return None
    return JoinedStack(name, p0.fmt, (count, p0.n, p0.k), expert)


def of_ggml(t):
    """a GGUF MXFP4 stack [E, n, k], None when the kernels do not read it"""
    E, n, k = (int(v) for v in t.shape)
    if not widths_ok(MXFP4_FMT, n, k):
        return None
    raw = np.asarray(t.view()).view(np.uint8).reshape(E, n, k // 32, 17)
    if int(raw[..., 0].max()) > MX4_MAX_SCALE:
        return None
    return JoinedStack(t.name, MXFP4_FMT, (E, n, k), lambda e: mx4_of_ggml(raw[e]))
