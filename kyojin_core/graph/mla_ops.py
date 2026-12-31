# SPDX-License-Identifier: MIT
"""MLA / DSA gating shared by the MLX and torch backends (pure Python, no framework import)."""


def gather_dec_ok(S: int, T: int = 4) -> bool:
    """decode / verify rows (T >= 2) over S >= 16384 keys attend over the <= top_k selected keys (gather kernel) instead of the dense masked attention"""
    return T >= 2 and S >= 16384


def fit_cols(o, m, n: int):
    """bool mask [..., K] cut, or padded with False, to n key columns"""
    k = m.shape[-1]
    if k >= n:
        return m if k == n else m[..., :n]
    return o.concat([m, o.zeros((*m.shape[:-1], n - k), m.dtype, ref=m)], -1)


def round_up(n, m: int) -> int:  # n rounded up to a multiple of m
    return -(-int(n) // m) * m


def doubled(have: int, need: int, cap=None, floor: int = 256) -> int:
    """capacity of a store that doubles: >= need, never past `cap` (the rows of the served context) unless need is"""
    new = max(need, have * 2, floor)
    return min(new, max(cap, need)) if cap else new


def regrown(o, buf, cap: int, live: int, axis: int = 0, fill=0):
    """a new buffer of `cap` rows on `axis`: the first `live` rows of `buf`, then `fill` (rows past the live ones stay finite). `live` may sit past the
    buffer (a position-addressed write moves a row counter to its last position + 1): only the rows it holds are copied. The old buffer is untouched."""
    shape, m = list(buf.shape), min(int(live), int(buf.shape[axis]))
    shape[axis] = int(cap)
    new = o.zeros(tuple(shape), buf.dtype, buf)
    new = new + fill if fill else new
    return o.slice_update(new, buf[(slice(None),) * axis + (slice(0, m),)], 0, axis) if m > 0 else new
