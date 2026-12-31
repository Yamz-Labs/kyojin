# SPDX-License-Identifier: MIT
"""Launch folding through a lazy array graph: which operands an array was made of, kept as long as the array lives. No array library: the backend
registers, looks up and runs its own fused kernel."""
from __future__ import annotations

import weakref

# ---- lazy producers: launch folding through MLX's lazy graph -------------------------------------------------------------------------------------------------------
# A producer registers, next to the array it returns, the operands that array is made of (its last elementwise step not applied). A consumer that finds them
# computes its own elementwise step together with that one in one compiled kernel; the producer's array is then not used by anything and is never evaluated.
# Same ops in the same dtypes in the fused kernel: same bits. Nothing to predict: a consumer that does not look keeps the producer's array as before.
#   "raw":    x16 = x.astype(fp16) of a linear's caller          -> (x,)         the quantized matmul input x16 * c becomes one cast-and-scale kernel
#   "scaled": y16 = _scale_out(y, s) of _qmm_gs (and its column slices of a group) -> (y, s)   silu_mul runs the scale of gate and up in its own kernel
#   "pre":    h of silu_mul, also built as h * c of the next linear -> (h * c, c)  _qmm_gs takes the scaled copy
#   "plus":   one fp16 row y out of a trellis product           -> (f,)        f(r) = (y + r, its squares per 128 columns) from the product's own launch
#   "norm":   n = rms_norm(h) * w of such a sum                 -> (h, w, eps, squares | None)   the products of n compute it from h (ext/mlx/norm_fold)
# An entry holds its operands (row-sized activations of the producer's rows) strongly: it leaves the registry the moment its array dies (weakref
# callback). A size-triggered sweep kept up to 256 dead producers' operands alive: a prompt piece's activations stayed allocated until the sweep,
# ~3.5 MB per row of a 64-layer model, one piece per lane in a batch (the 4-lane full-chunk prefill peak).
_LAZY: dict = {}


def _lazy_drop(ref, key):
    reg = _LAZY
    if reg is None:                                  # interpreter shutdown: module globals already cleared
        return
    e = reg.get(key)
    if e is not None and e[0] is ref:                # the key (an id) may already name a newer array
        reg.pop(key, None)


def _lazy_put(a, kind, info):
    key = id(a)
    _LAZY[key] = (weakref.ref(a, lambda r, k=key: _lazy_drop(r, k)), kind, info)
    return a


def _lazy_get(a, kind):
    e = _LAZY.get(id(a))
    return e[2] if e is not None and e[1] == kind and e[0]() is a else None


def carry_norm(src, dst):
    """dst = src.reshape(...): a pending norm of src's one row is one of dst's"""
    e = _lazy_get(src, "norm")
    return dst if e is None or dst is src or dst.shape[-1] != src.shape[-1] else _lazy_put(dst, "norm", (e[0].reshape(dst.shape), *e[1:]))


def _carry(src, dst):
    """dst = src.reshape(...): dst gets src's lazy operands, reshaped the same way (the scales broadcast on the unchanged last axis)"""
    if dst is src:
        return dst
    e = _LAZY.get(id(src))
    if e is None or e[0]() is not src or (dst.ndim and src.ndim and dst.shape[-1] != src.shape[-1]):
        return dst
    kind, info = e[1], e[2]
    return _lazy_put(dst, kind, (info[0].reshape(dst.shape),) + tuple(info[1:]))
