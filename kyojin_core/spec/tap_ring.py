"""The last H verified trunk tap rows of a session, in pinned host RAM, for a draft head that was not fed while its lane decoded plain
(GraphSpec.resume refills a cold head from them). The rows are one contiguous run of absolute positions [lo, end): a write that does not
continue it starts a new run, so a suffix read never crosses a gap or a row of other tokens."""
from __future__ import annotations

ROWS = 512


def needs_taps(gs) -> bool:
    """does this decoder's head lose something by missing rows that the kept rows give back? (it reads taps, restarts cold, and cannot
    take a lane over by itself; a head refused for memory, vram_off, is not fed at all)"""
    dr = getattr(gs, "dr", None)
    if getattr(gs, "vram_off", False) or getattr(dr, "vram_off", False):
        return False
    return bool(getattr(gs, "taps", None)) and getattr(dr, "cold_resume", None) is not None and not getattr(dr, "resumes_cold", False)
