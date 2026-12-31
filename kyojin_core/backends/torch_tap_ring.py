# SPDX-License-Identifier: MIT
"""The buffer of the host tap ring of a lane (spec/tap_ring): pinned host RAM, one contiguous run of absolute positions [lo, end)."""
from __future__ import annotations

import torch

from kyojin_core.spec.tap_ring import ROWS


class TapRing:
    def __init__(self, rows: int = ROWS):
        self.H, self.buf, self.lo, self.end, self.event = int(rows), None, 0, 0, None

    def clear(self) -> None:
        self.lo = self.end = 0

    def truncate(self, pos: int) -> None:
        """the session rewound to `pos`: rows from there on are no longer its own"""
        self.end = min(self.end, int(pos))
        self.lo = min(self.lo, self.end)

    def put(self, pos0: int, taps) -> None:
        """taps [T, D] of rows pos0 .. pos0 + T - 1: copied on the current stream (a replayed graph's static output is read before the next
        replay overwrites it), an event marks the end of the copy"""
        n = int(taps.shape[0])
        if n <= 0:
            return
        pos0, end = int(pos0), int(pos0) + n
        if self.buf is None or self.buf.shape[1:] != taps.shape[1:] or self.buf.dtype != taps.dtype:
            cuda = taps.is_cuda
            self.buf = torch.empty((self.H, *taps.shape[1:]), dtype=taps.dtype, pin_memory=cuda)
            self.event = torch.cuda.Event() if cuda else None
            self.clear()
        if not self.lo <= pos0 <= self.end or self.end == self.lo:
            self.lo = pos0
        skip = max(0, n - self.H)
        a, k = (pos0 + skip) % self.H, n - skip
        first = min(k, self.H - a)
        self.buf[a:a + first].copy_(taps[skip:skip + first], non_blocking=True)
        if k > first:
            self.buf[:k - first].copy_(taps[skip + first:], non_blocking=True)
        self.end, self.lo = end, max(self.lo, end - self.H)
        if self.event is not None:
            self.event.record()

    def tail(self, pos: int, device):
        """the rows [n, D] of positions pos - n .. pos - 1 on `device`; None unless the run reaches exactly `pos`, the next row to read"""
        if self.buf is None or self.end != int(pos) or self.end <= self.lo:
            return None
        if self.event is not None:
            self.event.synchronize()
        return self.buf[torch.arange(self.lo, self.end) % self.H].to(device)
