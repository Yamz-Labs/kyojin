# SPDX-License-Identifier: MIT
"""Per-owner bookkeeping of the EXL3 routes (no array library): get-or-make caches of bound linears and scratch, the kernel / fallback counters
and the env switches. The backends pass the allocation in; the policy of when to allocate is written here."""
from __future__ import annotations

import os


def cached(d: dict, key, make):
    """d[key], made once by make() (a None result is not kept)"""
    v = d.get(key)
    if v is None:
        v = d[key] = make()
    return v


def grown(d: dict, key, need: int, make, *, size, factor: int = 2, kept: list | None = None):
    """the buffer d[key] holding at least `need` (size(buffer) units), else make(max(need, factor x old size)). `kept` receives the outgrown one:
    a captured device graph may still hold its address (x2 growth: the kept ones sum below the live one)"""
    b = d.get(key)
    if b is None or size(b) < need:
        old = 0 if b is None else size(b)
        if b is not None and kept is not None:
            kept.append(b)
        b = d[key] = make(max(need, factor * old))
    return b


def lru(d, key, make, cap: int):
    """the OrderedDict `d` as an LRU of `cap` entries"""
    v = d.get(key)
    if v is None:
        d[key] = v = make()
        while len(d) > cap:
            d.popitem(last=False)
    else:
        d.move_to_end(key)
    return v


def state(owner) -> dict:
    """the EXL3 cache of one owner (a backend): bound linears by (name, tag) under "lin", served launches / dense fallbacks counted"""
    s = getattr(owner, "_k1", None)
    if s is None:
        s = owner._k1 = {"lin": {}, "kernel": 0, "fallback": 0}
    return s


def stats(owner) -> dict:
    s = state(owner)
    return {"kernel": s["kernel"], "dense": s["fallback"]}


def switched_on(env: str) -> bool:
    """an opt-out switch: on unless the variable is "0" """
    return os.environ.get(env, "1") != "0"


def capture_scratch(flat: dict, capture: dict, kept: list, key: str, need: int, capturing: bool, make, size):
    """a shared scratch of `need` elements. A captured graph writes its buffer on every replay, so it is never freed under it (the one eager
    buffer was: an MTP draft graph at 40 MoE rows kept writing into the freed block, a CudaGroup pointer table later allocated there -> illegal
    address in exl3_mgemm): capture calls have their own buffer, grown x2 with the outgrown ones `kept`; eager ones free on growth"""
    return grown(capture if capturing else flat, key, need, make, size=size, factor=2 if capturing else 1, kept=kept if capturing else None)


def capture_bytes(capture: dict, kept: list) -> tuple:
    """(buffers, bytes) the capture-side scratch holds: the live ones + the outgrown ones kept for their graphs"""
    bufs = list(capture.values()) + kept
    return len(bufs), sum(b.numel() * b.element_size() for b in bufs)


class SideFlag:
    """`with flag:` marks the launches of a forked capture stream, which overlap the main ones and need their own scratch"""

    def __init__(self):
        self.on = False

    def __enter__(self):
        self.on = True

    def __exit__(self, *exc):
        self.on = False


class AHadScratch:
    """the A_had scratch the trellis GEMM / GEMV rotate into: small row counts keep one buffer each, larger ones share `capture_scratch`"""

    def __init__(self):
        self.small, self.flat, self.cap = {}, {}, {}      # flat: eager calls, freed on growth; cap: calls inside a graph capture
        self.kept = []                                     # capture buffers outgrown: the graphs captured on them keep writing there

    def get(self, key, rows: int, kin: int, capturing: bool, make, size):
        if rows <= 16:
            return cached(self.small, (key, rows, kin), lambda: make(rows, kin))
        return capture_scratch(self.flat, self.cap, self.kept, key, rows * kin, capturing, make, size)[:rows * kin].view(rows, kin)

    def capture_bytes(self) -> tuple:
        return capture_bytes(self.cap, self.kept)
