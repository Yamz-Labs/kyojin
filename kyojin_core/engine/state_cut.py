# SPDX-License-Identifier: MIT
"""Cutting a stepper's state back to an earlier row of what it has read (pure: no torch / mlx import), so a prompt that leaves the held conversation near
its end (a reply the chat template re-renders, a dropped reasoning block, an edited message) restarts at the last row that is still valid.

A slot whose rows sit at their position (StateKind.by_row) goes back to ANY row at no cost: nothing is copied, the rows past the cut are masked and written
again. Any other slot (recurrent, short conv, pooled) only goes back to a point where its content was kept: a `cut` = (row, {slot: its snapshot entry}),
noted by every Stepper.snapshot() and carried by the snapshots, references to values (no copy). A third field: the state was half read there
(Stepper.half_read), more rows than that have to be read after it."""
from __future__ import annotations

CUTS_MAX = 8                        # kept points per state (state_iface.lead_snaps_max, the torch pool's rule)


def row_slots(states) -> dict:
    """{slot: its kind} of the slots that can go back to any row (kind None: an empty slot, nothing to cut)"""
    from kyojin_core.engine import state_kinds  # noqa: F401  (registers the kinds of the stepper states)
    from kyojin_core.spec.state_iface import _kind_of
    out = {}
    for k, v in states.items():
        kind = None if v is None else _kind_of(v)
        if v is None or (kind is not None and kind.by_row(v)):
            out[k] = kind
    return out


def spread(cuts: tuple, sizes=None, max_bytes: float = float("inf")) -> tuple:
    """at most CUTS_MAX cuts within max_bytes, the ones that split the rows most evenly. Three stay over max_bytes: the shortest, the newest and the one
    before it (the next turn restarts there when its template re-renders the last reply); () when the newest alone is over max_bytes"""
    cuts = list(cuts)
    while len(cuts) > 3 and (len(cuts) > CUTS_MAX or (sizes is not None and sum(map(sizes, cuts)) > max_bytes)):
        cuts.pop(min(range(1, len(cuts) - 2), key=lambda i: cuts[i + 1][0] - cuts[i - 1][0]))
    return tuple(cuts) if sizes is None or not cuts or sizes(cuts[-1]) <= max_bytes else ()


def note(cuts: tuple, n: int, slots: dict, sizes=None, max_bytes: float = float("inf"), half: int = 0) -> tuple:
    """`cuts` plus the point `n` the state stands at now"""
    return spread(tuple(c for c in cuts if c[0] < n) + ((int(n), slots, *((half,) if half else ())),), sizes, max_bytes) if slots and n > 0 else cuts


def half(cut) -> int:
    """Stepper.half_read of the state at a kept point"""
    return int(cut[2]) if len(cut) > 2 else 0


def snap_half(snap) -> int:
    """Stepper.half_read of the state a Stepper.snapshot() was taken from"""
    return int(snap[4]) if isinstance(snap, tuple) and len(snap) > 4 else 0


def deepest(cuts, n: int):
    """the kept point closest below or at row n for a prompt that is read on past row n, None = none"""
    return max((c for c in cuts if 0 < c[0] <= n - half(c)), key=lambda c: c[0], default=None)
