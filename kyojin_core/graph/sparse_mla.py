# SPDX-License-Identifier: MIT
"""Sparse-index MLA maths written ONCE over the OpTable (`o` = get_ops(...)): the rotary channel layout of a head and the k-pool indexer's tail
and allow mask (pooling, visibility and scores: graph/kpool_plan.py). Rotations, fused kernels, state layouts and key projections stay on the backends."""
from __future__ import annotations

import numpy as np


def rope_split(o, x, *, dims: int, mode: str, base: float, rot):
    """x [.., hd]; rot(v, base) rotates all of v. neox with dims < hd: the FIRST dims; proportional with dims < hd (Gemma 4): (0..dims/2) paired
    with (hd/2 ..) at inv_freq base^(-2j/hd); else (norm, or every dim): the trailing dims"""
    hd = x.shape[-1]
    if dims == hd:
        return o.cast_like(rot(x, base), x)              # no join with an empty slice: that is a copy launch
    if mode == "proportional" and dims < hd:
        hr, hh = dims // 2, hd // 2
        r = o.cast_like(rot(o.concat([x[..., :hr], x[..., hh:hh + hr]], -1), float(base) ** (dims / hd)), x)
        return o.concat([r[..., :hr], x[..., hr:hh], r[..., hr:], x[..., hh + hr:]], -1)
    if mode == "neox" and dims < hd:
        return o.concat([o.cast_like(rot(x[..., :dims], base), x), x[..., dims:]], -1)
    return o.concat([x[..., :hd - dims], o.cast_like(rot(x[..., hd - dims:], base), x)], -1)


def rotate(o, v, c, s, *, pairs: bool):
    """rotary of v by cos / sin [.., dims / 2], result in v's dtype: interleaved pairs (mode norm) or split halves"""
    h = c.shape[-1]
    t0, t1 = (v[..., 0::2], v[..., 1::2]) if pairs else (v[..., :h], v[..., h:])
    a, b = t0 * c - t1 * s, t0 * s + t1 * c
    return o.cast_like(o.stack((a, b), -1).reshape(v.shape) if pairs else o.concat([a, b], -1), v)


def tail_start(pos, k: int, ending_block: bool):
    """first row of a query row's own tail: the block pos sits in, even when pos ends it (`ending_block`), else the partial block after the last full one"""
    return pos - pos % k if ending_block else (pos + 1) - (pos + 1) % k


_FREQS: dict = {}            # (op table, base, dims, device) -> inverse frequencies


def _inv_freqs(o, base: float, dims: int, device):
    """[dims / 2] inverse frequencies on `device`, copied from the host once: a captured step may not copy from it (a traced step makes its own)"""
    key = (type(o), float(base), int(dims), str(device))
    f = None if o.TRACES else _FREQS.get(key)
    if f is None:
        f = o.to(o.asarray(float(base) ** (-2.0 * np.arange(dims // 2, dtype=np.float64) / dims)), device)
        if not o.TRACES:
            _FREQS[key] = f
    return f


def rope_positions(o, x, pos, *, dims: int, mode: str, base: float):
    """rotary of x [T, H, hd] at positions pos [T], or [T, dims / 2] = per-frequency positions (graph/mrope.py): angles in o.ANGLE, fp32 cos / sin,
    channel layout of rope_split"""
    pp = o.cast(pos, o.ANGLE)
    pp = pp if pp.ndim == 2 else pp[:, None]

    def rot(v, b):
        freqs = _inv_freqs(o, b, dims, o.device_of(x))
        th = pp * freqs[None, :]
        return rotate(o, v, o.cast(th.cos(), "float32")[:, None, :], o.cast(th.sin(), "float32")[:, None, :], pairs=mode == "norm")

    return rope_split(o, x, dims=dims, mode=mode, base=base, rot=rot)
