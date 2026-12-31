# SPDX-License-Identifier: MIT
"""Which sequences hold the same first rows, so that a decode step of many can read these rows once (stdlib only).

Every snapshot of a sequence is an origin: a token, and the rows it covers. Whoever restores the snapshot holds the same rows, by value. A sequence carries its origins
as ((token, rows), ..) and a write below `rows` ends that part: `clip`, at every move back of the sequence's end (rows are only written from the end on).
Two sequences with a common token hold the same first min(rows, rows). Growth and the copy a sequence takes before it writes in place keep the values,
so they end nothing. No buffer is held or owned here: the common rows are read from the buffer of a sequence of the step itself, a private copy that
lives as long as that sequence is in the step."""
from __future__ import annotations

import contextlib
from functools import lru_cache

MIN_ROWS = 4096                         # fewer common rows than this stay private
KEEP = 8                                # origins kept from each end of the list: the first ones (the common prompt) and the newest


class Groups(tuple):
    """((sequences, common rows), ..): a plan, told apart from the other parts of a program key by its type"""


def clip(origins: tuple, n: int) -> tuple:
    """the origins of a sequence whose rows from `n` on may be written again"""
    if all(rows <= n for _, rows in origins):
        return origins
    return tuple((t, min(rows, n)) for t, rows in origins if n >= MIN_ROWS)


def mark(origins: tuple, n: int) -> tuple:
    """`origins` with one that covers the `n` rows held now: what a snapshot taken here and the sequence itself both carry"""
    if n < MIN_ROWS or any(rows == n for _, rows in origins):
        return origins
    new = (*origins, (object(), int(n)))
    return new if len(new) <= 2 * KEEP else new[:KEEP] + new[-KEEP:]


def whole(n: int) -> int:
    """the common rows read together: `n` cut to a step of 1/64 to 1/128 of it (1024 at least), so that documents of near lengths run one program"""
    step = 1 << max(10, n.bit_length() - 7)
    return n // step * step


def plan(origins: tuple, ends) -> Groups:
    """origins[i], ends[i]: of sequence i, its origins and its rows -> ((sequences, common rows), ..), each sequence in one group at most, () = all private.
    The group that saves the most reads goes first. A group's common rows are at least half of its longest member: private tails longer than that
    stay with the kernel of private rows"""
    return _plan(origins, tuple(-(-int(e) // 1024) for e in ends))


@lru_cache(maxsize=16)
def _plan(origins: tuple, ends: tuple) -> Groups:
    by: dict = {}
    for i, held in enumerate(origins):
        for token, rows in held:
            if 2 * whole(rows) >= ends[i] * 1024:
                by.setdefault(token, []).append((rows, i))
    by = {t: sorted(x, key=lambda e: (-e[0], e[1])) for t, x in by.items() if len(x) > 1}
    left, out = set(range(len(origins))), []
    while by and len(left) > 1:
        best = (0, (), 0)
        for held in by.values():
            held = [e for e in held if e[1] in left]
            longest = 0
            for k, (rows, i) in enumerate(held, 1):
                rows, longest = whole(rows), max(longest, ends[i] * 1024)
                if rows < MIN_ROWS or 2 * rows < longest:
                    break
                if (k - 1) * rows > best[0]:
                    best = ((k - 1) * rows, tuple(sorted(e[1] for e in held[:k])), rows)
        if not best[0]:
            break
        out.append(best[1:])
        left -= set(best[1])
    return Groups(sorted(out))


class _Reading:
    """the plan of the pass being traced"""
    plan, lanes, used = Groups(), 0, False


_NOW = [_Reading()]


@contextlib.contextmanager
def reading(groups: Groups, lanes: int):
    """a pass over `lanes` sequences whose attention may read by `groups`; yields the record that says whether any layer did (`used`)"""
    old, now = _NOW[0], _Reading()
    now.plan, now.lanes = groups, lanes
    _NOW[0] = now
    try:
        yield now
    finally:
        _NOW[0] = old


def groups(lanes: int) -> Groups:
    """the groups of this pass, () = none, or a call over other sequences than the pass's"""
    now = _NOW[0]
    return now.plan if now.lanes == lanes else Groups()


def used() -> None:
    _NOW[0].used = True
