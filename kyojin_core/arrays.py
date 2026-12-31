# SPDX-License-Identifier: MIT
"""Array adapters: common layers (vision, spec, server) move torch / MLX / numpy arrays through these functions and never name a
framework. The framework of an array is read here, once per call (its type's top-level module), and served by one adapter written over its
OpTable (OpArrays, loaded on first use); any other array is handled as numpy (NumpyArrays below).

Adapter interface (every adapter has all of it):
  host_f32(x)          -> float32 numpy copy
  like(rows, h)        -> rows (any array) in h's framework, device and dtype
  index_like(a, like)  -> integer numpy rows `a` as an index array next to `like` (torch: int64 on like's device; mlx: like's dtype)
  expand3(p)           -> p [n] broadcast to [3, n] (a view where the framework has one)
  project_out(y, R, w, cache) -> y - w * (y R^T) R in y's dtype (R: torch fp32 [k, d] directions; cache: a per-site dict that keeps
                         R converted next to y; ablit's refusal-direction ablation; one fused kernel where the framework has one)
  is_fp16(x) / to_fp16_stream(out) -> the 16-bit residual stream of a graph run (2D+ fp32 -> fp16, anything else unchanged)
  copy(x) / concat(xs) / empty(shape, like) -> a private copy (never called on IMMUTABLE arrays) / rows joined on axis 0 / a
                         writable buffer of like's dtype and device
  IMMUTABLE            -> arrays of this framework are values (an edit returns a new array; no defensive copy needed)"""
from __future__ import annotations

import numpy as np


class NumpyArrays:
    IMMUTABLE = False

    @staticmethod
    def copy(x):
        return x.copy()

    @staticmethod
    def empty(shape, like):
        return np.empty(shape, dtype=like.dtype)

    @staticmethod
    def concat(xs):
        return np.concatenate(xs, 0)

    @staticmethod
    def is_fp16(x) -> bool:
        return False                                                   # the fp16 stream contract is a torch one (mlx: per-graph stream dtype)

    @staticmethod
    def to_fp16_stream(out):
        return out

    @staticmethod
    def host_f32(x):
        return np.asarray(x, dtype=np.float32)

    @staticmethod
    def like(rows, h):
        return np.asarray(rows, dtype=h.dtype)

    @staticmethod
    def index_like(a, like):
        return np.ascontiguousarray(a)

    @staticmethod
    def expand3(p):
        p = np.asarray(p)
        return np.broadcast_to(p[None], (3,) + p.shape)

    @staticmethod
    def project_out(y, R, w, cache):
        Rn = cache.get("np")
        if Rn is None:
            Rn = cache["np"] = R.detach().cpu().float().numpy()
        z = np.asarray(y, dtype=np.float32)
        return (z - w * ((z @ Rn.T) @ Rn)).astype(y.dtype)


class OpArrays:
    """the adapter of a framework that has an OpTable (graph/ops.get_ops): written once over its primitives"""

    def __init__(self, framework: str):
        from kyojin_core.graph.ops import get_ops
        o = self.ops = get_ops(framework)
        self.IMMUTABLE = o.TRACES                                      # lazy arrays are values
        self.copy, self.concat, self.host_f32 = o.own_copy, o.concat, o.to_numpy
        self.index_like, self.project_out = o.as_index, o.project_out

    def like(self, rows, h):
        o = self.ops
        return o.cast_like(o.asarray(rows if o.is_tensor(rows) else np.asarray(rows)), h)

    def expand3(self, p):
        return self.ops.broadcast(p[None], (3,) + tuple(p.shape))

    def empty(self, shape, like):
        return self.ops.empty(shape, like.dtype, like)

    def is_fp16(self, x) -> bool:
        o = self.ops
        return o.FP16_STREAM and o.is_tensor(x) and o.is_dtype(x, "float16")

    def to_fp16_stream(self, out):
        o = self.ops
        return o.cast(out, "float16") if o.FP16_STREAM and o.is_tensor(out) and out.ndim >= 2 and o.is_dtype(out, "float32") else out


_LOADED: dict = {}


def of(x):
    """the adapter of x's framework"""
    top = type(x).__module__.split(".")[0]
    a = _LOADED.get(top)
    if a is None:
        from kyojin_core.backends.registry import FRAMEWORKS
        a = _LOADED[top] = OpArrays(top) if top in FRAMEWORKS else NumpyArrays
    return a


def on_host(x) -> bool:
    """x is a host (numpy / plain Python) array, not a framework device array"""
    return of(x) is NumpyArrays


def leaves(obj, is_array, name: str = "", *, skip=(), max_depth: int | None = None, seen: set | None = None):
    """(name, array) of every array reachable from `obj` (dict / list / tuple / object attributes), each object once (by id; `seen` carries over
    several walks: a slab a snapshot shares with the live state is not counted twice). name: the first two keys of its path, 'state.attr'.
    skip: attribute names not followed (weights and specs a state points to). max_depth: levels followed below `obj`."""
    seen = set() if seen is None else seen
    stack = [(obj, name, 0)]
    while stack:
        o, nm, depth = stack.pop()
        if o is None or id(o) in seen or (max_depth is not None and depth > max_depth):
            continue
        if is_array(o):
            seen.add(id(o))
            yield nm, o
            continue
        if isinstance(o, dict):
            kids = [(v, k) for k, v in o.items()]
        elif isinstance(o, (list, tuple)):
            kids = [(v, None) for v in o]
        elif hasattr(o, "__dict__") and not isinstance(o, type):  # duck: a state is an arbitrary object (walk what has attributes)
            kids = [(v, k) for k, v in vars(o).items() if k not in skip]
        else:
            continue
        seen.add(id(o))
        stack.extend((v, nm if k is None or depth > 1 else f"{nm}.{k}" if nm else str(k), depth + 1) for v, k in reversed(kids))
