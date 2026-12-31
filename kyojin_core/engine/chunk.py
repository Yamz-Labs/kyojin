# SPDX-License-Identifier: MIT
"""Prefill chunk grid, shared by every serving engine."""
from __future__ import annotations

import bisect

SOLO_ROWS = (8192, 4096)                 # lone-prefill chunk ladder, largest first (a 16384-row chunk panicked the Ultra on MLX V1)
PF_TAIL_ROWS = 512                       # a prompt tail (rows after a mark / over the big chunk) up to this many rows is read WITH the big chunk instead of as a
                                         # tail chunk (which re-pays the per-chunk fixed cost: weight dequant, per-expert GEMM launches: RTX raw-MoE 319-row chunk
                                         # = 248-460 ms, 14.3k kernels) and a prefix grid mark inside that tail is dropped (engine.sched.default_cuts)


def solo_chunk(base: int, free_bytes, row_bytes: float, margin_bytes: float = 0.0, candidates=SOLO_ROWS) -> int:
    """The MemoryPlan decision for the prefill chunk, one for every serving engine: a LONE prefiller (no decoder row shares the
    forward) takes the largest of `candidates` / `base` whose EXTRA transient over the base chunk, (c - base) * row_bytes +
    margin_bytes, fits the free bytes the plan reports; `base` when none does or `free_bytes` is None (unknown). With live
    decoders the caller keeps `base` (today's chunk: the mixed-step budget shares the pass with the decode rows).

    The callers only measure: torch = caps.alloc_free_bytes() (device free + the allocator's cached blocks), PF_BIG_ROW_MIB per
    extra row and PF_BIG_MARGIN_GIB (spec/graph_spec.rocm_solo_rows); MLX = free unified RAM after the load, CHUNK_ROW_BYTES /
    HEAVY_ROW_BYTES per row (server/mlx_engine.budget_chunk: the halving ladder chunk..floor, the floor piece as `base`)."""
    base = int(base)
    if free_bytes is None:
        return base
    for c in sorted({int(x) for x in candidates} | {base}, reverse=True):
        if c > base and (c - base) * float(row_bytes) + float(margin_bytes) <= float(free_bytes):
            return c
    return base


def half_rows(ln) -> int:
    """the rows the lane's next forward has to read more than (Stepper.half_read), 0 = any number"""
    return int(getattr(getattr(ln, "st", None), "half_read", 0) or 0)


def chunk_end(pos: int, L: int, grids=(), cuts=(), step: int = 0, least: int = 0) -> int:
    """end of the prefill chunk that starts at `pos` of an L-token prompt, for every engine: the next absolute multiple of each grid (a
    chunk ends where a fresh prefill's would) and at most `step` rows (> 0: a chunk sized by the free memory, not on a grid); never past
    the next of `cuts` (sorted snapshot points). least: the chunk reads more rows than that (Stepper.half_read): nearer ends are passed over."""
    low = pos + least
    end = min([L] + [(low // g + 1) * g for g in grids] + ([max(pos + step, low + 1)] if step > 0 else []))
    i = bisect.bisect_right(cuts, low)
    return min(end, cuts[i]) if i < len(cuts) else end


def read_prompt(n: int, start: int, plan, forward, fed, marks=(), stop=None) -> tuple:
    """THE prompt loop of every engine: rows start..n in forwards of plan(a) -> end, each run by forward(a, end) and handed to
    fed(out, a, b, done) piece by piece: [b, done) runs up to the next of `marks` (sorted) the forward read past, the last piece ends the forward.
    stop() is asked between two forwards (cancelled, hand-over). -> (the last forward's output, rows read): fewer than n = stopped"""
    a, out = int(start), None
    while a < n:
        end = plan(a)
        out = forward(a, end)
        b = a
        for done in [m for m in marks if a < m < end] + [end]:
            fed(out, a, b, done)
            b = done
        a = end
        if stop is not None and a < n and stop():
            break
    return out, a
