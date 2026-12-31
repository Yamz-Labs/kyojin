# SPDX-License-Identifier: MIT
"""kyojin_core.engine.marks: where a lone prompt read leaves prefix snapshots (pure, no framework import): read_marks = the interior points,
end_mark = what the prompt's own end keeps. A wave lane places its marks with engine.sched.want_points, on the same grid and turn cut rules."""
from __future__ import annotations

from kyojin_core.engine.sched import grid_points, turn_cut


def end_mark(n: int, points, slots: int, raw: bool, resend: bool = True) -> str:
    """what the prompt's own end (position n) keeps: \"logits\" = the end state with its last logits (one slot, a raw prompt with no turn cut, `resend`:
    an identical re-send reads nothing), \"snap\" = a plain end snapshot (several slots, a prompt <= C with no interior point), \"\" = none"""
    if n in points:
        return ""
    if resend and slots == 1 and raw:
        return "logits"
    if slots > 1 and not points:
        return "snap"
    return ""


def read_marks(n: int, start: int, C: int, n_snaps: int, cuts=()) -> tuple:
    """the lone request's form of the placement while it reads ids[start:] of an n-token prompt: (keep, tcut). keep = the last min(n_snaps, 3)
    multiples of C below n (points <= start included: a prompt that restarts past them still counts them kept), tcut = the deepest turn cut inside
    (start, n) that is not already a kept point (0 = none)"""
    keep = set(grid_points(n, C, min(int(n_snaps), 3)))
    tcut = turn_cut(cuts, start, n)
    return keep, (0 if tcut in keep else tcut)


def disk_row(n: int, cuts=()) -> int:
    """the row of an n-token prompt the disk tier checkpoints, on the solo path and in a wave (0 = none): the deepest turn cut, which the next turn still
    starts with (the generation prompt after it changes: a dropped think block); a prompt without any: one row before its end, so a restore reads that one"""
    return turn_cut(cuts, 0, n) or max(0, n - 1)
