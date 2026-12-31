# SPDX-License-Identifier: MIT
"""Planning of the streaming DSA top-K (backends/tokidx_stream): candidate capacity, tile shapes, sample chunking and the overflow retry.
Plain integers; the kernels and the tensor selection stay with the backend."""
from __future__ import annotations

import math

CAP_MULT = 2          # candidate buffer rows per K, at least
SAMPLE = 16           # 1 key in SAMPLE is scored for the bound
SIGMA = 5.0           # the bound sits this many deviations of the sample count below the K-th best key
CAP_SIGMA = 4.5       # and the buffer ends this many above the expected candidates: an overflow costs its row the exact pass
NONE_KEY = -(1 << 63)
SELECT_MAX_C = 8192   # columns one row lives in registers of one selection program (4 passes on the block)
SCORE_CFG = {"fp32": (16, 128, 4), "fma": (16, 256, 4), "fp16": (32, 128, 8), "split": (32, 128, 8)}   # (row tile, key tile, warps): swept on gfx1151 (tools/sweep_collect.py)

WARPS_32 = {"fp16": 4}   # warps of a mode on warps of 32 threads alone (CUDA): 2048 rows x 128K keys 11.2 ms against 13.3 with 8 (RTX 3090)


def score_cfg(mode: str, hip: bool) -> tuple:
    """(row tile, key tile, warps) of the scoring pass"""
    bm, bn, nw = SCORE_CFG[mode]
    return bm, bn, nw if hip else WARPS_32.get(mode, nw)


def exact_only(N: int, cap: int, S: int) -> bool:
    """nothing to save by sampling: the blockwise exact path takes every row"""
    if N <= cap or N < 8 * S:
        return True
    return False


def chunk_rows(T: int, N: int, S: int) -> int:
    """query rows per chunk: the [rows, N / S] sample scores stay near 2^25 elements"""
    return max(1, min(T, (1 << 25) // max(1, N // S)))


def bound_rank(K: int, S: int) -> int:
    """the largest rank the per-row bound reads in the sorted sample (tokidx_select._bound: mu + SIGMA sqrt(mu) + 8, mu <= K / S + 1), from the shapes"""
    mu = K / S + 1
    return math.ceil(mu + SIGMA * math.sqrt(mu) + 8)


def capacity(K: int, S: int) -> int:
    """candidate slots per row: CAP_MULT * K, or what holds the bound's candidates (S keys per sample rank) CAP_SIGMA deviations up, a power of two"""
    r = K / S + SIGMA * math.sqrt(K / S) + 8
    need = max(CAP_MULT * K, math.ceil(S * (r + CAP_SIGMA * math.sqrt(r))))
    cap = 1 << (need - 1).bit_length()
    return cap if cap <= SELECT_MAX_C else max(CAP_MULT * K, SELECT_MAX_C)
