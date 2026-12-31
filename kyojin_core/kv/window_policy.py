"""Sliding-window attention policy, ONE module for mlx / cuda / rocm (no torch, no mlx import: ints and array operators only).

- `first_key(off, T, window)`: first key position a prompt chunk of rows off .. off + T - 1 can see (older keys are dead weight in the score pass).
- `visible(qpos, kpos, window)`: the mask, causal + window, over any array type that supports `<=`, `-`, `<`, `&` (torch tensors, mlx arrays, numpy).
- `keep_rows(window, T)`: rows a rolling key cache keeps after appending T rows.
"""
from __future__ import annotations

def first_key(off, T, window) -> int:
    """first key of a prompt chunk (rows at positions off .. off + T - 1): off - window + 1, 0 = keep all (no window)"""
    if not window:
        return 0
    return max(0, int(off) - int(window) + 1)


def visible(qpos, kpos, window):
    """causal visibility of key kpos from query qpos, limited to the last `window` keys when window > 0 (qpos [T, 1], kpos [1, N])"""
    vis = kpos <= qpos
    if window:
        vis = vis & ((qpos - kpos) < window)
    return vis


SPAN_GAIN = 3      # a store this many times wider than the span is cut to it (window 2048, 8 / 16 rows: 8192 keys 86 / 138 -> 89 / 103 us, 32768 keys 222 / 409 -> 90 / 105)


def span_keys(window, T) -> int:
    """keys that T consecutive rows can see through the window, in steps of 32 (one kernel shape for close row counts)"""
    return -(-(int(window) + int(T)) // 32) * 32


def keep_rows(window, T) -> int:
    return int(window) + int(T)


def ring_spans(p0, T, cap):
    """rows p0 .. p0 + T - 1 written into a ring of `cap` rows (row = position % cap): [(a, b)], the contiguous runs of the chunk that survive
    (only the newest `cap` rows do), oldest first, each run starting at slot (p0 + a) % cap"""
    a = max(0, T - cap)
    cut = min(T, a + cap - (p0 + a) % cap)
    return [(a, cut)] + ([(cut, T)] if cut < T else [])


def tile_keys(q0, q1, n_old, window):
    """keys of [n_old earlier rows | the chunk's own rows] a query tile [q0, q1) of the chunk reads -> (first, end): never the future; the rows left of
    the window only go when no earlier row is needed (always one slice)"""
    first = n_old + (max(0, q0 - window + 1) if window else 0)
    return 0 if n_old and (not window or q0 < window) else first, n_old + q1
