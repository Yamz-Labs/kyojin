# SPDX-License-Identifier: MIT
"""CED prefill, backend-neutral layout rule, tail choice and per-chunk context (DeepSeek-V4.1 report sections 2.2 and 3.2.2): the vendor's prefill for layer layouts that split into an encoder half and a
decoder half reading ONE shared global KV. Port of kyojin-mac 3c034cdc kyojin_mlx/ced.py onto the native graph engine.

Layout rule (`explain()` on the text config, no model name): even split, midpoint `mid = n // 2`; the midpoint is a KV and index source;
every layer from `mid` on has compress ratio 1; no KV source after `mid`; no Engram layer at or after `mid`; candidate source not before it.

A prompt chunk of `n > tail` rows then runs
  layers < mid   unchanged, all n rows
  layer  mid     compressor + index keys over the n rows (the shared global KV and keys are exact); queries, window, indexer scores,
                 attention, MoE over the last `tail` rows only
  layers > mid   the tail rows only, window attention restarted at the tail start (no history before it)
and the head reads the last row. The approximation: the first tail rows of the decoder half see a window shorter than `sliding_window`.
`tail = sliding_window` (default, what V1 serves) is approximate; `tail = "exact"` (`receptive_rows`) makes the last-row logits and the decoder
window rings equal the exact prefill up to matmul-shape rounding. A cache built with CED depends on the chunk grid: `signature()` names it.

Where it plugs in (op tables with `has_ced`): `graph.mla_dsa.DsaBlock` starts / reads the per-chunk context on the shared DS cache (`cache._ced`), the
midpoint returns the tail rows, and the hc residual blocks cut the stream to the branch's rows when `cut_rows()` says a CED cut is live.

Levers: KYOJIN_CED (default 0) on/off, KYOJIN_CED_TAIL ("" = sliding window, "exact", or a row count >= the window)."""
from __future__ import annotations

from kyojin_core.ext.mlx import flags as _flags
from dataclasses import dataclass

ON = _flags.value("ced") not in ("0", "")                      # default on (it only applies to a CED layout); 0 = exact prefill
TAIL = _flags.value("ced_tail")

STATS = dict(chunks=0, rows=0, rows_cut=0)
_CUT = {"rows": 0}          # tail rows of the live CED chunk between its midpoint and the next chunk's first layer (0 = no cut)


@dataclass(frozen=True)
class Layout:
    mid: int
    n_layers: int
    window: int


def _g(cfg, name, default=None):
    if isinstance(cfg, dict):
        return cfg.get(name, default)
    return getattr(cfg, name, default)


def explain(cfg, mid: int | None = None) -> str | None:
    """None when the layer layout supports CED, else the first reason it does not."""
    n = int(_g(cfg, "num_hidden_layers") or 0)
    window = int(_g(cfg, "sliding_window", 0) or 0)
    ratios = list(_g(cfg, "compress_ratios", ()) or ())[:n]
    kv_src = set(_g(cfg, "kv_source_layer_ids", ()) or ())
    idx_src = set(_g(cfg, "index_source_layer_ids", ()) or ())
    engram = list(_g(cfg, "engram_layer_ids", ()) or ())
    cand = int(_g(cfg, "candidate_source_layer_id", -1) if _g(cfg, "candidate_source_layer_id") is not None else -1)
    if n <= 0:
        return "no layers"
    if mid is None:
        if n % 2:
            return f"{n} layers: no even split"
        mid = n // 2
    if not 0 <= mid < n:
        return f"mid {mid} outside 0..{n - 1}"
    if window <= 0:
        return "no sliding window"
    if mid not in kv_src or mid not in idx_src:
        return f"layer {mid} is not a KV and index source"
    if len(ratios) < n or any(int(r) != 1 for r in ratios[mid:n]):
        return f"layers {mid}..{n - 1} are not all compress ratio 1"
    if any(i > mid for i in kv_src):
        return "a KV source after the midpoint"
    if any(i >= mid for i in engram):
        return "an Engram layer at or after the midpoint"
    if 0 <= cand < mid:
        return f"candidate source {cand} is before the midpoint"
    return None


def layout(cfg, mid: int | None = None) -> Layout:
    why = explain(cfg, mid)
    if why is not None:
        raise ValueError(f"CED prefill is not supported by this layer layout: {why}")
    n = int(_g(cfg, "num_hidden_layers"))
    return Layout(mid=n // 2 if mid is None else mid, n_layers=n, window=int(_g(cfg, "sliding_window")))


def receptive_rows(lay: Layout) -> int:
    """Rows a decoder-half tail needs so that its last `window` rows equal the exact prefill: D * (window - 1) + window, D decoder layers."""
    return (lay.n_layers - lay.mid) * (lay.window - 1) + lay.window


def tail_rows(lay: Layout, tail=None) -> int:
    t = TAIL if tail is None else tail
    t = "" if t is None else str(t).strip()
    if t == "":
        return lay.window
    if t == "exact":
        return receptive_rows(lay)
    v = int(t)
    if v < lay.window:
        raise ValueError(f"CED tail {v} < sliding window {lay.window}: the window ring would miss positions")
    return v


_LAYOUTS: dict = {}


def plan(cfg) -> Layout | None:
    """The layout of this config when CED is on and supported, else None (cached per config object)."""
    if not ON:
        return None
    k = id(cfg)
    hit = _LAYOUTS.get(k)
    if hit is None or hit[0] is not cfg:
        why = explain(cfg)
        hit = (cfg, None if why else layout(cfg))
        _LAYOUTS[k] = hit
    return hit[1]


def states_tail(states) -> int:
    """rows a prompt slice over these states ({slot: state}) may have before CED cuts its decoder half to a tail; 0 = no CED layout"""
    for v in states.values():
        cfg = (getattr(v, "spec", None) or {}).get("mla_dsa")           # a state is any per-kind object, only some carry a spec dict
        if cfg is not None:
            lay = plan(cfg)
            return tail_rows(lay) if lay is not None else 0
    return 0


def signature(cfg=None) -> str:
    """Namespace of prefix snapshots / disk checkpoints: CED caches never mix with exact ones (nor with another tail)."""
    lay = plan(cfg) if cfg is not None else None
    if lay is None:
        return "exact" if cfg is not None or not ON else f"ced1-t{TAIL or 'w'}"
    return f"ced1-m{lay.mid}-t{tail_rows(lay)}"


@dataclass
class Ctx:
    n: int          # rows of the chunk
    s0: int         # position of its first row
    tail: int

    @property
    def s_t(self) -> int:
        return self.s0 + self.n - self.tail


def start(cache, n: int, s0: int, tail: int, global_cut: bool = True) -> Ctx:
    """global_cut=False: the caller cuts each lane's rows itself (ragged multi-lane forward, run_batch_mx): no stream-wide cut for cut_rows()"""
    ctx = Ctx(n=int(n), s0=int(s0), tail=int(tail))
    cache._ced = ctx
    if global_cut:
        _CUT["rows"] = ctx.tail
    STATS["chunks"] += 1
    STATS["rows"] += ctx.n
    STATS["rows_cut"] += ctx.n - ctx.tail
    return ctx


def clear(cache, global_cut: bool = True) -> None:
    if getattr(cache, "_ced", None) is not None:
        cache._ced = None
    if global_cut:
        _CUT["rows"] = 0


def cut_rows(n_stream: int, n_branch: int) -> int:
    """Rows to keep from a residual stream of `n_stream` rows whose branch output has `n_branch` rows: n_branch when a CED cut of that size is
    live (the midpoint returned its tail), else 0 (no cut: a row mismatch outside CED stays an error of the caller)."""
    t = _CUT["rows"]
    return t if t and n_branch == t and n_stream > t else 0


class HalfRead(Exception):
    """raised by the midpoint of a chunk read with `_ced_half`: its shared KV and index keys are written, nothing after it has to run"""


def close_half(states, end: int) -> None:
    """a forward ended by HalfRead: the decoder-half layers stand at `end` like the others (their window rings are stale: the next chunk,
    longer than the tail, rewrites them whole without reading them)"""
    for v in states.values():
        if (getattr(v, "spec", None) or {}).get("mla_dsa") is not None:
            v.n = end
            clear(v.cache)
            v.cache.reset_handoff()
    STATS["halves"] = STATS.get("halves", 0) + 1


def set_on(on: bool) -> None:
    global ON
    ON = bool(on)
    _LAYOUTS.clear()
