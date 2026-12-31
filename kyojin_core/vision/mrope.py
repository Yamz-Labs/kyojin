# SPDX-License-Identifier: MIT
"""Multimodal rotary positions (mrope, Qwen2-VL / 2.5-VL / 3-VL / 3.5 rule), the PLUMBING half: position ids, the per-sequence decode
delta, and the rows every runner feeds. The trunk half (rope sections applied in the rope block) belongs to the backends.

API (fixed with the tower / trunk owners):
  - "pos" stays the 1-D sequence index of every graph (KV slot, causal mask). An mrope graph also declares the graph INPUT "rope_pos":
    int64 [3, n] (t / h / w); a graph without it in Graph.inputs never gets it (wants_rope).
  - every runner cache carries rope_delta: int (default 0); snapshot / restore / fork copy it.
  - prefill of a prompt with images: runner.prefill_chunk(cache, ids, vl=..., positions=RopeRows(pos [3, n] of the chunk, delta)); the
    runner sets cache.rope_delta = delta and feeds rope_pos = pos.
  - every other run (text prefill, decode, batch step, verify, draft rows): rope_pos = text_rows(pos, cache.rope_delta), pos + delta on the
    3 axes (a text-only request: delta 0, the 3 axes equal the 1-D pos).

rope_index(T, spans, merge) == HF get_rope_index for images: text rows count on from the last position on all 3 axes; an image of
llm grid (t, h, w) (grid_thw with h, w divided by merge) at start position s takes t-axis s + i, h-axis s + y, w-axis s + x, and the text
after it starts at s + max(t, h, w). The delta of a prefix that ends at row e is max(pos[:, :e]) + 1 - e: it only depends on the prefix,
so a prefix-cache snapshot taken anywhere carries the delta a continuation needs (Session.rope holds the running max)."""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from kyojin_core import arrays

ROPE_INPUT = "rope_pos"


@dataclass(frozen=True)
class RopeRows:
    pos: np.ndarray                      # int64 [3, n]: the mrope ids of the chunk's rows
    delta: int                           # rope_delta of the prefix that ends with this chunk


def _span(s):
    """a vision.base.Span, or (start, grid_thw)"""
    if isinstance(s, tuple):
        return int(s[0]), tuple(int(x) for x in s[1])
    return int(s.start), tuple(int(x) for x in s.plan.grid_thw)


def rope_index(T: int, spans: list, merge: int, newline: bool = False) -> tuple:
    """(pos int64 [3, T], delta) of a prompt of T rows holding the image spans (sorted by start, each n_tokens = t * h * w / merge**2 rows).
    newline: the tower ends every merged row with a newline token, a (w + 1)-th column (HF HYV4VLModel.get_rope_index): n_tokens =
    t * h * (w + merge) / merge**2 rows, frame i at s + i * max(h, w + 1) on all axes, the text after it at s + t * max(h, w + 1)."""
    pos = np.empty((3, T), dtype=np.int64)
    at, cur = 0, 0
    for s in sorted((_span(x) for x in spans), key=lambda x: x[0]):
        start, (t, h, w) = s
        gh, gw = h // merge, w // merge
        if newline:
            gw += 1
        n = t * gh * gw
        block = max(gh, gw) if newline else 1                     # positions between two frames
        if start < at or start + n > T:
            raise ValueError(f"image span [{start}, {start + n}) does not fit the prompt (T={T}, previous end {at})")
        pos[:, at:start] = np.arange(cur, cur + start - at)
        cur += start - at
        ti, yi, xi = np.meshgrid(np.arange(t), np.arange(gh), np.arange(gw), indexing="ij")
        frame = cur + ti.reshape(-1) * block
        pos[0, start:start + n] = frame
        pos[1, start:start + n] = (frame if newline else cur) + yi.reshape(-1)
        pos[2, start:start + n] = (frame if newline else cur) + xi.reshape(-1)
        cur += t * block if newline else max(t, gh, gw)
        at = start + n
    pos[:, at:] = np.arange(cur, cur + T - at)
    return pos, int(pos.max()) + 1 - T if T else 0


class PromptRope:
    """the mrope ids of one prompt, cut per prefill chunk: chunk(a, b) -> RopeRows with the delta of the prefix [0, b)"""

    def __init__(self, pos: np.ndarray):
        self.pos = np.asarray(pos, dtype=np.int64)
        self.run_max = np.maximum.accumulate(self.pos.max(0)) if self.pos.shape[1] else np.zeros(0, np.int64)

    def __len__(self) -> int:
        return int(self.pos.shape[1])

    def delta_at(self, b: int) -> int:
        return int(self.run_max[b - 1]) + 1 - b if b > 0 else 0

    def chunk(self, a: int, b: int) -> RopeRows:
        return RopeRows(self.pos[:, a:b], self.delta_at(b))


def wants_rope(graph) -> bool:
    return ROPE_INPUT in tuple(getattr(graph, "inputs", ()) or ())


def text_rows(pos, delta):
    """rope_pos of text rows: (pos + delta) on the 3 axes, [3, n]. pos: a torch / mx / numpy 1-D int array; delta: int or a per-row array.
    A broadcast view (no copy) where the framework has one."""
    return arrays.of(pos).expand3(pos + delta)


def feed(graph, pos, delta, rows: RopeRows | None, to_dev):
    """the extra executor inputs of one run: {} for a graph without rope_pos (or text rows of delta 0 on a graph that ropes its keys,
    graph/mrope.ropes_keys); else {"rope_pos": the chunk rows (to_dev) or text_rows}"""
    if not wants_rope(graph):
        return {}
    if rows is None and isinstance(delta, int) and not delta:
        from kyojin_core.graph.mrope import ropes_keys
        if ropes_keys(graph):
            return {}
    if rows is not None:
        if rows.pos.shape[1] != (pos.shape[0] if hasattr(pos, "shape") else len(pos)):
            raise ValueError(f"positions cover {rows.pos.shape[1]} rows, the run feeds {len(pos)}")
        return {ROPE_INPUT: to_dev(rows.pos)}
    return {ROPE_INPUT: text_rows(pos, delta)}
