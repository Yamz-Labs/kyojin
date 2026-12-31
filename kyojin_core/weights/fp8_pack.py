# SPDX-License-Identifier: MIT
"""Host Pack (ext/mlx/foreign_pack, numpy only) of FP8 E4M3 matrices for the kernels of every card: bytes as stored with a scale per row ("fp8") or per 32 weights
("fp8b"), and 16-bit matrices rounded with the FP8 scale they were trained with."""
from __future__ import annotations

import os
from concurrent.futures import ThreadPoolExecutor

import numpy as np

from kyojin_core.ext.mlx import foreign_pack as FP
from kyojin_core.weights.formats import FP8_FMT, FP8B_FMT
from kyojin_core.weights.fp8_block import e4m3_codes

_FP8B_CACHE: dict = {}


def _fp8b_pack(ck, c, block):
    """Pack "fp8b" of a block-scaled E4M3 linear, or None when its blocks do not fit the 32-weight units (block k-size not a multiple of 32, k % 32).
    meta half [n, k/32] = the block scale of each unit times a power of two 2^p (the largest one lands in [64, 128): no fp16 subnormal, and x256 in the
    wide kernel stays finite); gs = 2^-p per row, exact. Memoised per weight name (the loader asks twice)."""
    key = c["weight"]
    if key in _FP8B_CACHE:
        return _FP8B_CACHE[key]
    _, shp, w8 = ck.raw(c["weight"])
    n, k = int(shp[0]), int(shp[1])
    g = np.asarray(ck.scale_f32(c["scale"]), np.float32).reshape(-1, 1) if np.ndim(ck.scale_f32(c["scale"])) < 2 else np.asarray(ck.scale_f32(c["scale"]), np.float32)
    if g.ndim > 2:                                                # modelopt FP8_PB_WO: [n/bn, 1, k/bk, 1] block grid
        g = g.reshape([d for d in g.shape if d != 1] if sum(d != 1 for d in g.shape) == 2 else (g.shape[0], -1))
    bn, bk = (block if block else (-(-n // g.shape[0]), -(-k // g.shape[1])))
    pk = None
    if k % 32 == 0 and bk % 32 == 0 and -(-n // bn) == g.shape[0] and -(-k // bk) == g.shape[1] and np.all(np.isfinite(g)) and np.all(g > 0):
        rows = np.arange(n) // bn
        units = (np.arange(k // 32) * 32) // bk
        p2 = 6 - int(np.floor(np.log2(float(g.max()))))
        meta = (g[rows][:, units] * np.float32(2.0 ** p2)).astype(np.float16)
        pk = FP.Pack(FP8B_FMT, n, k, np.ascontiguousarray(w8).view(np.uint8).reshape(n, k), meta, np.float32(2.0 ** -p2))
    _FP8B_CACHE[key] = pk
    return pk


def fp8_pack(ck, c, block):
    """Pack of an E4M3 safetensors linear in its bytes, or None (another shape, blocks that straddle the 32-weight units). ck, c, block as stored_rows.st_linear_pack"""
    shp = ck.raw(c["weight"])[1]
    if len(shp) != 2:
        return None
    if c["fmt"] == "fp8_block":                                    # DeepSeek / Qwen-FP8 / GLM / MiniMax layout
        pk = _fp8b_pack(ck, c, block)
        _FP8B_CACHE.pop(c["weight"], None)                         # the memo must not pin the host payload once the linear is built (one resident copy)
        return pk
    if c["fmt"] not in ("fp8_tensor", "fp8_channel", "fp8_noscale") or shp[-1] % 32:
        return None
    sc = np.float32(1.0) if c["fmt"] == "fp8_noscale" else np.asarray(ck.scale_f32(c["scale"]), np.float32).reshape(-1)
    return FP.Pack(FP8_FMT, shp[0], shp[1], np.ascontiguousarray(ck.raw(c["weight"])[2]).view(np.uint8), None, sc if np.ndim(sc) == 0 or sc.size != 1 else np.float32(sc[0]))


def trained_fp8_pack(w, scale):
    """Pack "fp8b" of float32 weights w [n, k] rounded with the scale [n, k / block] they were trained with, or None when a block is no multiple of the
    32-weight unit or a scale is not a positive number. The bytes are rounded against the fp16 scale the kernels read; a scale more than 2^20 under the largest
    (a block of weights near zero, 4e-22 beside 4e-3 in real packs: whole rows, dead units of a squared ReLU) is raised to the smallest normal fp16: it moves a
    weight by less than 2^-30 of the largest scale.
    Judged against fp32 forwards of a 95B hybrid (112 texts x 512): this route sits as close to the fp32 forward of its own weights as bf16 to its own (KL 1.2e-3,
    1.3e-3: near-tie experts that flip); the two weights are 4.4e-3 apart, text loss +0.0006 +- 0.0005. The forward the packs were trained for also rounds the
    inputs: 6.1e-3 from these weights, 8.3e-3 from the bf16 ones. Metal step: no faster than the 11.25-bit copy of the bf16 matrix, hence opt-in."""
    n, k = w.shape
    block = k // scale.shape[1]
    if scale.shape != (n, k // max(block, 1)) or block % 32 or k % block or not (np.all(np.isfinite(scale)) and np.all(scale > 0)):
        return None
    p2 = 6 - int(np.floor(np.log2(float(scale.max()))))
    meta = np.repeat(np.maximum(scale * np.float32(2.0 ** p2), np.float32(2.0 ** -14)).astype(np.float16), block // 32, 1)
    inv = np.float32(2.0 ** p2) / meta.astype(np.float32)
    q = np.empty((n, k), np.uint8)

    def rows(a):
        q[a:a + 512] = e4m3_codes((w[a:a + 512].reshape(-1, k // 32, 32) * inv[a:a + 512, :, None]).reshape(-1, k))
    with ThreadPoolExecutor(min(16, os.cpu_count() or 4)) as ex:
        list(ex.map(rows, range(0, n, 512)))
    return FP.Pack(FP8B_FMT, n, k, q, meta, np.float32(2.0 ** -p2))
