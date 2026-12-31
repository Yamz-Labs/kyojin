# SPDX-License-Identifier: MIT
"""The second queue of a captured step on the torch cards (graph/side_queue.py): a stream forked from the capture's own, a parallel branch of the same device graph."""
from __future__ import annotations

import torch

from kyojin_core.backends import caps

_SIDE: dict = {}
_OPEN: list = []                    # the queue a capture forked and has not joined yet


class SideQueue:
    def __init__(self):
        self.main = torch.cuda.current_stream()
        dev = self.main.device_index
        if dev not in _SIDE:
            _SIDE[dev] = torch.cuda.Stream(dev)
        self.side = _SIDE[dev]

    def enter(self):
        _OPEN[:] = [self]
        self.side.wait_stream(self.main)
        torch.cuda.set_stream(self.side)

    def leave(self):
        torch.cuda.set_stream(self.main)

    def join(self):
        self.main.wait_stream(self.side)
        _OPEN.clear()


def unwind():
    """the body of a capture died, maybe between enter() and join(): back on the capture's stream, the side queue joined. A capture ends on the stream it began on, and HIP
    leaves it open while a branch is not joined"""
    if _OPEN:
        q = _OPEN.pop()
        q.leave()
        try:
            q.join()
        except Exception:                                                 # noqa: BLE001 - the capture was already invalid: its end reports it
            pass


def queue():
    """the side queue of the capture that records on the current stream, None outside a capture"""
    return SideQueue() if caps.capturing() else None
