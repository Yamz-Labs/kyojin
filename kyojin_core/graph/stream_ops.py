# SPDX-License-Identifier: MIT
"""Residual-stream and small post-mix ops written once over the OpTable `o`: the mHC / wide-residual stream plumbing, the VHA head mix
and the multimax logit transform. Backends keep their fused kernels and constant caches and use these for everything else."""
from __future__ import annotations

from .block_math import stream_cast


def _wide(dtype: str) -> str:
    return "float64" if dtype == "float64" else "float32"


def expand_streams(o, x, hc: int):
    """x [T, D] -> [T, hc, D] (read-only view)"""
    return o.broadcast(x[:, None, :], (x.shape[0], hc, x.shape[-1]))


def mean_streams(o, x):
    """mean over the hyper-connection streams, fp32 math, stream dtype out"""
    return o.cast(o.mean_axis(o.cast(x, "float32"), -2), o.dtype_of(x))


def stream_read_gate(o, logit, dtype: str):
    """per-stream read gate [1, S, 1] in the stream dtype"""
    return o.cast(o.sigmoid(o.cast(logit, "float32")), dtype)[None, :, None]


def stream_write_gates(o, write, retention, max_forget: float, dtype: str):
    """(2 sigmoid(write), 1 - max_forget sigmoid(-retention)) [1, S, 1]: rounded to the stream dtype, then widened"""
    w = _wide(dtype)
    up = 2 * o.sigmoid(o.cast(write, "float32"))
    keep = 1 - max_forget * o.sigmoid(-o.cast(retention, "float32"))
    return tuple(o.cast(o.cast(g, dtype), w)[None, :, None] for g in (up, keep))


def stream_write_mix(o, x, u, wr, rt):
    """x [T, S, D] * rt (rounded to the stream dtype) + u [T, D] * wr, one rounding for the sum"""
    dt = o.dtype_of(x)
    w = _wide(dt)
    xr = o.cast(o.cast(o.cast(x, w) * rt, dt), w)
    return stream_cast(o, xr + o.cast(o.cast(u, dt), w)[:, None, :] * wr, dt)


def vha_mix(o, U, V, dtype: str):
    """I + V U^T, folded in the weight dtype, returned in the heads' dtype"""
    return o.cast(o.addmm(o.eye(U.shape[0], U), V, U.T), dtype)


def logit_multimax(o, x, ranges, ts, fp32: bool = False):
    """piecewise-linear + piecewise-quadratic logit transform; every step rounds to the logits dtype.
    fp32: the reference's float32 head buffers (no per-primitive 16-bit rounding)."""
    if fp32:
        x, ranges, ts = o.cast(x, "float32"), o.cast(ranges, "float32"), o.cast(ts, "float32")
    dt = o.dtype_of(x)
    lo, hi = o.relu(ranges[2] - x), o.relu(x - ranges[3])
    out = x
    for t, term in zip(ts, (o.relu(ranges[0] - x), o.relu(x - ranges[1]), lo * lo, hi * hi)):
        out = o.cast(out + t * term, dt)
    return out


def collapse(o, x, pre):
    """sum_i pre[:, i] * x[:, i] over the streams, fp32 math (fp64 stays fp64), stream dtype out. Unrolled: elementwise only, so a
    compiling backend makes it one kernel without a [T, hc, D] product."""
    dt = o.dtype_of(x)
    w = "float64" if "float64" in (dt, o.dtype_of(pre)) else "float32"
    acc = o.cast(pre[:, 0:1], w) * o.cast(x[:, 0, :], w)
    for i in range(1, x.shape[1]):
        acc = acc + o.cast(pre[:, i:i + 1], w) * o.cast(x[:, i, :], w)
    return stream_cast(o, acc, dt)
