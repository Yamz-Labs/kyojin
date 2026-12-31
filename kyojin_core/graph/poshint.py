# SPDX-License-Identifier: MIT
"""Host copy of a pass's positions. Backends keep host bookkeeping (ring offsets, cache sizes) from the row positions; reading them from the device
array in every stateful node drains the GPU queue each time (no launch-ahead). The executors publish the pass's positions with `enter`, they are copied
to the host ONCE per pass, and host_pos / host_list / host_max answer from that copy: for the array itself, for any view or slice of its torch storage
(batch loops hand each session its rows) and for the slices `part` cut (an array library without torch storage). Any other array falls back to a read. A lazy array is copied at the first question, so a traced pass,
which asks none, never reads.
torch is never imported here: a process without it (the MLX engine) imports the graph package, and a torch tensor can only exist once torch is loaded."""
from __future__ import annotations

import sys
import threading

from kyojin_core.backends import caps

_PASS = threading.local()


def _torch(x) -> bool:
    lib = sys.modules.get("torch")
    return lib is not None and lib.is_tensor(x)


def _listed(x) -> list:
    return x.reshape(-1).tolist()


class _Rows:
    """the positions of the running pass and their host values"""

    def __init__(self, pos):
        self.pos, self.vals, self.flat, self.parts = pos, None, None, {}
        if _torch(pos):
            known = getattr(pos, "host_rows", None)                              # (version, values) of a tensor built from host values: no read
            self.vals = known[1] if known is not None and known[0] == pos._version else _listed(pos)
            if pos.is_contiguous():
                self.flat = pos.reshape(-1)

    def of(self, x):
        """the host values of x, or None when x is not (a part of) these positions"""
        if x is self.pos:
            if self.vals is None:
                self.vals = _listed(x)
            return self.vals
        for (lo, hi), y in self.parts.items():
            if x is y:
                return self.of(self.pos)[lo:hi]
        f = self.flat
        if f is None or not _torch(x) or x.dtype != f.dtype or x.device != f.device or x.numel() == 0 or not x.is_contiguous():
            return None
        at, size = x.data_ptr() - f.data_ptr(), f.element_size()
        lo = at // size
        return self.vals[lo:lo + x.numel()] if at >= 0 and at % size == 0 and lo + x.numel() <= f.numel() else None


def enter(be, pos):
    """publish the positions of a pass that starts -> what `leave` restores. Nothing is published without positions, or for a device tensor under stream
    capture (no host reads there)."""
    prev = getattr(be, "_pos0_hint", None), getattr(_PASS, "rows", None)
    rows = None
    if _torch(pos):
        rows = None if pos.numel() == 0 or (caps.on_accel(pos) and caps.capturing()) else _Rows(pos)
    elif hasattr(pos, "tolist") and pos.size:                              # another array library: copied when asked
        rows = _Rows(pos)
    _PASS.rows, be._pos0_hint = rows, None if rows is None or rows.vals is None else (pos, int(rows.vals[0]))
    return prev


def leave(be, prev) -> None:
    be._pos0_hint, _PASS.rows = prev


def part(x, lo: int, hi: int):
    """x[lo:hi]; a slice of the pass's own positions is remembered (one object per range), so the questions below answer it from the
    host copy: without it every session of a batched pass drains the device queue in every stateful node"""
    rows = getattr(_PASS, "rows", None)
    if rows is None or x is not rows.pos or _torch(x):
        return x[lo:hi]
    y = rows.parts.get((lo, hi))
    if y is None:
        y = rows.parts[lo, hi] = x[lo:hi]
    return y


def _known(pos):
    rows = getattr(_PASS, "rows", None)
    return None if rows is None else rows.of(pos)


def host_list(pos) -> list:
    """the positions as a list of host ints"""
    vals = _known(pos)
    return _listed(pos) if vals is None else vals


def host_pos(pos, i: int = 0) -> int:
    """pos[i] (0: the first row, -1: the last) as a host int"""
    vals = _known(pos)
    return int(pos.reshape(-1)[i] if vals is None else vals[i])


def host_max(pos) -> int:
    vals = _known(pos)
    return int(pos.max() if vals is None else max(vals))


def host_bounds(pos) -> tuple[int, int]:
    vals = _known(pos)
    if vals is not None:
        return int(min(vals)), int(max(vals))
    lo, hi = pos.aminmax()
    return int(lo), int(hi)


def pos0_hint(pos):
    """(pos, its first position as a host int), or None (no positions, not a torch tensor, or a device tensor under stream capture: no host reads there)"""
    if not _torch(pos) or pos.numel() == 0 or (caps.on_accel(pos) and caps.capturing()):
        return None
    return (pos, int(pos.reshape(-1)[0]))


def host_pos0(be, pos) -> int:
    """first position of `pos` as a host int: the executor's hint when `pos` is the hinted tensor, else host_pos"""
    h = getattr(be, "_pos0_hint", None)
    if h is not None and h[0] is pos:
        return h[1]
    return host_pos(pos)
