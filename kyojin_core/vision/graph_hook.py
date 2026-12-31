# SPDX-License-Identifier: MIT
"""The ONE image hook of the common prefill, for every graph runner (torch CUDA / ROCm TorchGraphRunner, add.wire.GraphRunner on MLX / CPU).

    with graph_hook.applied(runner.ex, vl, n_rows):      # vl = (spans, chunk start) from the engine (Session.vl), or None
        out = runner._run(cache, real_ids)

For a chunk that touches an image span it encodes the touched images (vision.prepare_spans), then installs executor patches for that run
only (graph.exec.Executor.patch: {node id: fn(out) -> out}, composed with any patch already there, e.g. --ablation):
  - "embed": the image rows REPLACE the embeddings at the span positions (vision.overlay);
  - DeepStack layer L (Qwen3-VL semantics: added to the hidden AFTER trunk layer L): the node that produces the residual stream read by
    layer L + 1 (or by the final norm) gets vision.deepstack_add(out, L, ...);
  and wraps the MoE router nodes (graph.exec.Executor.around) whose pack holds an image-row bias `<bias>_vl`: the image rows route with it,
  and the n-gram nodes whose block mutes image rows (graph.spec.ImageRule). Image rows are only ever read through Executor.run (batched and
  compiled steps take text rows), so no pass places an image without these.
The layer -> node map comes from the graph itself (layer nodes are named "l<i>.*", the final norm "final_norm" / "out_norm"); no model name.
A chunk without image rows runs untouched (fused program path included).

Two ways in: runners of engine.Engine call applied(...) around their run (vl from Session.vl); the served pool engines (BatchGraphEngine on
torch, MlxEngine) set Executor.vision = VisionRun(spans, rope) for the request and graph.exec.Executor.run calls run_with_context."""
from __future__ import annotations

import re
from contextlib import contextmanager
from types import SimpleNamespace

import numpy as np

from kyojin_core import arrays
from kyojin_core.graph.fuse_moe import compose
from kyojin_core.graph.spec import CATALOG
from kyojin_core.graph.vision import route_image_rows
from .base import VisionError, deepstack_add, deepstack_layers, overlay, prepare_spans, touches

EMBED = "embed"
FINAL = ("final_norm", "out_norm")
MUTED = frozenset(name for name, b in CATALOG.items() if b.image and b.image.mute)
_LAYER = re.compile(r"^l(\d+)\.")


def layer_outputs(graph) -> dict:
    """{trunk layer L: id of the node producing the residual stream after layer L} (cached on the graph)"""
    hit = getattr(graph, "_vision_layer_out", None)
    if hit is not None:
        return hit
    producer, first_in = {}, {}
    for n in graph.nodes:
        for o in n.outs:
            producer[o] = n
        m = _LAYER.match(n.id)
        if m and int(m.group(1)) not in first_in:
            first_in[int(m.group(1))] = n.ins[0]
    final = next((n.ins[0] for n in graph.nodes if n.id in FINAL), None)
    out = {}
    for L in sorted(first_in):
        v = first_in.get(L + 1, final if L == max(first_in) else None)
        p = producer.get(v) if v is not None else None
        if p is not None and len(p.outs) == 1:
            out[L] = p.id
    try:
        graph._vision_layer_out = out
    except AttributeError:                                         # a frozen graph object: resolve each time (cheap)
        pass
    return out


def patches(graph, spans: list, a: int) -> dict:
    """{node id: fn(out) -> out} for a chunk starting at prompt position a"""
    ids = {n.id for n in graph.nodes}
    if EMBED not in ids:
        raise VisionError("this graph has no 'embed' node: image rows cannot be placed")
    p = {EMBED: lambda out: overlay(out, spans, a)}
    want = deepstack_layers(spans)
    if want:
        lo = layer_outputs(graph)
        missing = [L for L in want if L not in lo]
        if missing:
            raise VisionError(f"DeepStack layers {missing} have no residual-stream node in this graph")
        for L in want:
            p[lo[L]] = (lambda L: lambda out: deepstack_add(out, L, spans, a))(L)
    return p


def route_wraps(ex, spans: list, a: int, n: int) -> dict:
    """{node id: fn(call, ins, kw)} for the router nodes of ex.g on a chunk [a, a + n): the image rows of the chunk route with `<bias>_vl`.
    A tower that declares ROW_BIAS needs that bias on every biased router; without it the pack's images would be routed wrongly."""
    segs = [(max(s.start, a) - a, min(s.end, a + n) - a) for s in spans if s.start < a + n and s.end > a]
    need = any(getattr(getattr(s.vision, "tower", None), "ROW_BIAS", False) for s in spans)
    out = {}
    for node in ex.g.nodes:
        name = node.weights.get("bias", "") if node.block in ("moe_route", "moe_decode") else ""
        if not name.endswith(".bias"):
            continue
        try:
            bias_vl = ex.w(name + "_vl")
        except KeyError:                                          # a plain table as `w`: absent raises instead of None
            bias_vl = None
        if bias_vl is not None:
            out[node.id] = _routed(ex.be, node.block, bias_vl, segs, n)
        elif need:
            raise VisionError(f"image prompt: {name}_vl is missing (the pack has no image-row routing bias)")
    return out


def ngram_wraps(ex, spans: list, a: int, n: int) -> dict:
    """{node id: fn(call, ins, kw)} for the n-gram nodes whose block mutes image rows (graph.spec.ImageRule): the image rows of the chunk
    [a, a + n) keep their input (no residual: their token ids are placeholders, not text)"""
    segs = [(max(s.start, a) - a, min(s.end, a + n) - a) for s in spans if s.start < a + n and s.end > a]

    def keep(call, ins, kw):
        x = ins[0]
        lib = arrays.of(x)
        x0 = x if lib.IMMUTABLE else lib.copy(x)                  # the block may write its input in place
        y = call(*ins, **kw)
        if not lib.IMMUTABLE:
            y = lib.copy(y)
        lead = n - x.shape[0]
        for i, j in segs:
            if j > lead:
                y[max(i - lead, 0):j - lead] = x0[max(i - lead, 0):j - lead]
        return y

    return {node.id: keep for node in ex.g.nodes if node.block in MUTED}


def _routed(be, block: str, bias_vl, segs: list, n: int):
    def route(x, **kw):
        lead = n - x.shape[0]                                     # a node that sees the tail rows of the chunk only
        tail = [(max(i - lead, 0), j - lead) for i, j in segs if j > lead]
        copy = None if arrays.of(x).IMMUTABLE else (lambda v: v.clone() if hasattr(v, "clone") else v.copy())
        return route_image_rows(be.moe_route, x, kw, bias_vl, tail, copy)

    if block == "moe_route":
        return lambda call, ins, kw: route(*ins, **kw)

    def decode(call, ins, kw):                                    # a fused decode site: its composition, with the masked router
        kw = dict(kw)
        experts = kw.pop("experts")
        parts = SimpleNamespace(moe_route=route, **{k: getattr(be, k, None) for k in (experts, "dense_mlp", "add")})
        return compose(parts, *ins, experts=experts, **kw)

    return decode


@contextmanager
def _installed(ex, spans: list, a: int, n: int):
    """encode the images the chunk [a, a + n) touches and put their patches and router wraps on `ex` for one run"""
    spans = [s for s in spans if s.start < a + n and s.end > a]     # the others are read already: asking for their rows would encode again those the cache gave up
    prepare_spans(spans, a, a + n)
    old, old_around = getattr(ex, "patch", None), getattr(ex, "around", None)
    merged = dict(old or {})
    for k, fn in patches(ex.g, spans, a).items():
        merged[k] = _compose(merged.get(k), fn)
    ex.patch, ex.around = merged, {**(old_around or {}), **route_wraps(ex, spans, a, n), **ngram_wraps(ex, spans, a, n)}
    try:
        yield
    finally:
        ex.patch, ex.around = old, old_around or {}


def _compose(old, new):
    if old is None:
        return new
    return lambda out: new(old(out))


@contextmanager
def applied(ex, vl, n: int):
    """install the image patches on executor `ex` for one run of n prompt rows; vl None or a chunk without image rows: no-op"""
    if not vl:
        yield False
        return
    spans, a = vl
    if not touches(spans, a, a + n):
        yield False
        return
    with _installed(ex, spans, a, n):
        yield True


# ---------------------------------------------------------------------------------------------------------------- executor context
class VisionRun:
    """the image context of ONE request on a served executor (graph.exec.Executor.vision), set by the engine once it knows the prefix hit.
    The engine's decoder reads the prompt rows [start, end) first, in order, in runs of any size (prefill chunks, a last row fed with the
    first decode step): the context counts them on the host (no read of the device pos, so a compiled MLX step or a CUDA graph capture is
    never synced). Prompt rows get the overlay / DeepStack patches of the spans they touch and, on an mrope graph, the prompt's rope ids.
    Once the prompt is read, every run (decode, verify, rewound rows) gets rope_pos = pos + the prompt's delta on the device, nothing else."""

    def __init__(self, spans: list, rope=None, start: int = 0, end: int | None = None):
        self.spans, self.rope = list(spans), rope
        self.end = int(end if end is not None else (len(rope) if rope is not None else max((sp.end for sp in self.spans), default=0)))
        self.at = int(start)
        self.delta = rope.delta_at(len(rope)) if rope is not None else 0

    @property
    def done(self) -> bool:
        return self.at >= self.end

    def rope_rows(self, host):
        """int64 [3, n] for the sequence positions `host` (numpy): the prompt's ids inside it, pos + delta beyond"""
        r = self.rope
        if r is None:
            return np.broadcast_to(host[None], (3, host.shape[0])).astype(np.int64)
        L = len(r)
        inside = host < L
        out = np.where(inside[None], r.pos[:, np.minimum(host, max(L - 1, 0))], (host + self.delta)[None])
        return out.astype(np.int64)


def _rows(pos) -> int:
    return int(pos.shape[0]) if hasattr(pos, "shape") else len(pos)


def _to_like(arr, like):
    return arrays.of(like).index_like(arr, like)


def run_with_context(ex, inner, inputs: dict) -> dict:
    """Executor.run when ex.vision is set or the graph wants rope_pos the caller did not give"""
    from kyojin_core.engine.graph_decode_ops import bound
    from .mrope import ROPE_INPUT, text_rows
    pos = inputs.get("pos")
    ctx = ex.vision
    want = ex._rope_in and ROPE_INPUT not in inputs
    if ctx is None:                                               # no image request on this executor: the executor's own delta (spec verify, MTP)
        d = getattr(ex, "rope_delta", 0)
        if want and not hasattr(pos, "dim") and isinstance(d, int):   # MLX / numpy rows: fed here (graph/mrope.fill_from_delta is torch-only)
            inputs[ROPE_INPUT] = text_rows(pos, d)
        return inner(**inputs)                                    # torch: fill_from_delta feeds from ex.rope_delta; 0 = 1-D rope, bitwise
    if ctx.done:                                                  # the prompt is read: pos (+ delta) on 3 axes, device side
        if want:
            inputs[ROPE_INPUT] = text_rows(pos, ctx.delta)
        return inner(**inputs)
    n = _rows(pos)
    a = ctx.at
    ctx.at += n
    if want:
        inputs[ROPE_INPUT] = _to_like(ctx.rope_rows(np.arange(a, a + n, dtype=np.int64)), pos)
    with bound(getattr(ex, "be", None), _mrope_prompt=True):      # prompt rows: an MLX rope looks at their 3 axes (graph/mrope.prepare)
        if not touches(ctx.spans, a, a + n):
            return inner(**inputs)
        with _installed(ex, ctx.spans, a, n):
            return inner(**inputs)
