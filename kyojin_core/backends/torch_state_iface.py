"""Torch device primitives (side stream, async pinned host copy) for `kyojin_core.spec.state_iface`.

Loaded lazily from `spec/state_iface.py` only when a torch code path executes so
both modules stay 100% backend-neutral and importable without torch.
"""
from __future__ import annotations


import torch

from . import host_copy

_SIDE = {}


def side_stream(dev):
    """Per-device side stream used for async host snapshot copies."""
    key = (dev.type, dev.index)
    s = _SIDE.get(key)
    if s is None:
        s = _SIDE[key] = torch.Stream(device=dev)
    return s


def to_host(v, pend, side_stream_fn=None, own=False):
    """Copy `v` to pinned host RAM on a per-device side stream, recording an event in `pend`. own: `v` is a private copy, not a live state."""
    if pend is not None:
        try:
            h = torch.empty(v.shape, dtype=v.dtype, pin_memory=True)
        except RuntimeError:
            h = host_copy.own_host(v)
            h._home = v.device
            return h
        try:
            s = (side_stream_fn or side_stream)(v.device)
            cur = torch.accelerator.current_stream(v.device)
            s.wait_stream(cur)
            with s:
                h.copy_(v, non_blocking=True)
                ev = torch.Event(device=v.device)
                ev.record(s)
            if own:
                v.record_stream(s)                         # a private copy: nothing writes it, its memory alone must outlive the read. The card goes on:
                #                                            60 MB of recurrent state take 17 ms to the host (RTX 3090); 32 marks 188 -> 153 ms
            else:
                            cur.wait_event(ev)                             # the live state is written in place by the NEXT prefill chunk: that stream must not run past the copy that reads it (device-side wait, the host is not blocked; without it the mark of a recurrent state was torn: exact-repeat 32K -> degraded answer / hipErrorIllegalAddress on Strix)
            pend.append(ev)
        except Exception:                                  # noqa: BLE001  (CPU / backend without side streams or events: blocking copy)
            h.copy_(v)
        h._home = v.device                                     # the device a restore into a slot with no live tensor puts it back on
        return h
    h = host_copy.own_host(v)
    h._home = v.device
    return h
