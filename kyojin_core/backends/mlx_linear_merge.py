# SPDX-License-Identifier: MIT
"""Generic sibling-linear merger for MLXBackend (zero model names): merges linears that read the SAME
input value in the graph (`linear_merge.sibling_sets`) into ONE concatenated weight matrix + zero-copy slices.

Supported weight kinds:
  - dense `mx.array` [out, in] sharing (dtype, in_features)
  - quantized affine dict `{"fmt": "affine4"|"affine8", "w", "scales", "biases", "group_size"}` sharing (fmt, group_size, w.shape[1])
  - block-128 fp8 `Fp8BlockWeight` (bytes + scale grid, rows multiple of 128) sharing in_features: rows and scale rows concatenate

Compile-safe: during `mx.compile` tracing, sibling nodes receive the exact same Python tracer object `x`,
so the first sibling emits ONE fused matmul into the compiled graph and the remaining siblings take zero-copy
column slices of that output. Memory cap: 8192 MB of merged weight copies per backend.
"""
from __future__ import annotations

from kyojin_core.backends.fmt_kind import is_exl3
from kyojin_core.graph import linear_merge_run as _run
from kyojin_core.graph.ops import get_ops

_MAX_BYTES = 8192 << 20
STATS = _run.launch_stats()


class _FusedOps(_run.LaunchOps):
    """EXL3 members on one fused decode / verify launch (ext/mlx/fused_group.Exl3Group, no weight copy)"""
    exact, balance = True, True

    def launch(self, inners, _):
        return self.kernels.Exl3Group(inners)


class _Concat(_run.StackGroup):
    """one product over the concatenated rows"""
    stats, sig_of, held = STATS, _run.SameObject, lambda self, x: None


def _weight_key(w, mx, *, is_mlp=False):
    hit = _run.array_kind(get_ops("mlx"), w)
    if hit is not None:
        return hit
    if (not is_mlp and type(w).__name__ == "ForeignLinear"
            and getattr(w, "_in_perm", None) is None and getattr(w, "_bias", None) is None):
        dev = getattr(w, "dev", None)
        if (dev is not None and dev.E is None and dev.fmt != "dense"
                and getattr(dev, "tl", None) is None and getattr(dev, "cm", None) is None):
            return ("foreign", dev.fmt, int(w.in_features), w.out_dtype, bool(dev.gemv_ok())), int(w.out_features), int(dev.nbytes())
    return None, 0, 0


def _merge_weights(kind, ws, mx):
    if kind[0] == "foreign":
        from kyojin_core.ext.mlx import foreign_linear as FL
        dev = FL.DevPack.grouped([w.dev for w in ws])
        mx.eval(dev.arrays())
        return FL.ForeignLinear.over(dev, ws[0].out_dtype)
    return _run.merge_arrays(get_ops("mlx"), kind, ws)


def _admit(kind, widths) -> bool:
    """a stacked foreign pack must take the same GEMV path as its members"""
    if kind[0] != "foreign":
        return True
    from kyojin_core.ext.mlx import foreign_linear as FL
    return kind[4] == ((kind[2] % 512 == 0) and (sum(widths) % (8 * FL.NBR) == 0))


def _share(weights):
    """Concats.share over a weight provider's cache: each dense member becomes a row slice of the concatenation (MLX: the same buffer, no bytes)"""
    cache = getattr(weights, "cache", None)
    if not isinstance(cache, dict):
        return None

    def share(merged, widths, ws):
        import mlx.core as mx
        if not isinstance(merged, mx.array):
            return None
        held = [[n for n, v in cache.items() if v is w] for w in ws]
        if not all(held):
            return None
        views, lo = [], 0
        for n in widths:
            views.append(merged[lo:lo + n])
            lo += n
        mx.eval(*views)
        for names, v in zip(held, views):
            cache.update(dict.fromkeys(names, v))
        return views
    return share


def plan_concat(backend, graph, weights) -> int:
    """Pre-concatenate compatible sibling MLX weights (rule: graph/linear_merge_run.Concats). -> groups installed on `backend`."""
    import mlx.core as mx
    if mx.default_device() != mx.gpu:
        return 0
    state = backend.__dict__
    port = _run.Concats(state.setdefault("_lin_merge", {}), int(state.get("_lin_merge_bytes", 0)), key_of=lambda w, is_mlp: _weight_key(w, mx, is_mlp=is_mlp),
                        merge=lambda k, ws: _merge_weights(k, ws, mx), make=_Concat, admit=_admit, max_bytes=_MAX_BYTES,
                        share=_share(weights))
    groups = _run.bind(graph, weights, port)
    state["_lin_merge_bytes"] = port.used
    try:
        from kyojin_core.ext.mlx import fused_group as FG
    except ImportError:                                               # no EXL3 kernels
        return len(groups)
    exl3 = _FusedOps(lambda w: w if is_exl3(w) and 1 in getattr(getattr(w, "inner", None), "_g", ()) else None, get_ops("mlx"), STATS, port.table)
    exl3.kernels, exl3.cap = FG, FG.MAX_MEMBERS
    groups += _run.bind(graph, weights, exl3)
    return len(groups)


def lookup(backend, x, weight, single_fn):
    """the output of `weight` from the merged launch of its siblings, None when it has none for x"""
    table = backend.__dict__.get("_lin_merge")
    g = table.get(id(weight)) if table else None
    if isinstance(g, _run.LaunchGroup):
        return g.output(weight, x)
    return None if g is None else _run.serve(table, id(weight), x, lambda merged, v: single_fn(v, merged))
