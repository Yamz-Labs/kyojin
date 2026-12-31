# SPDX-License-Identifier: MIT
"""A state of fixed-size buffers ([k - 1, D] rows of a causal conv, a recurrent matrix): what one call over N sessions needs to read and write it.

`states` = one dict per session (None: nothing kept), or the slot arena's ArenaStates (graph/arena.py: every session's buffer is a row of one tensor,
picked by the device slot table). A block declares the keys in its catalog entry (graph/spec BlockSpec.fixed)."""
from __future__ import annotations

from .arena import ArenaStates


def load(o, states, key: str, shape: tuple, like, in_place: bool = False):
    """the sessions' buffers `key`: a list of [*shape], or [N, *shape] from the arena. A session without one starts from fp32 zeros (in_place: kept as its buffer)"""
    if isinstance(states, ArenaStates):
        if states.at is not None:
            return [states.t[key][states.at].reshape(shape)]
        return o.gather(states.t[key], states.slots, 0).reshape(len(states), *shape)
    out = []
    for st in states:
        buf = None if st is None else st.get(key)
        if buf is None:
            buf = o.zeros(shape, "float32", like)
            if in_place and st is not None:
                st[key] = buf
        out.append(buf)
    return out


def stacked(o, bufs):
    """load()'s result as one [N, *shape]"""
    return bufs if not isinstance(bufs, list) else bufs[0][None] if len(bufs) == 1 else o.stack(bufs, 0)


def row(rows, i: int):
    """rows[i] as a view: an array library with immutable values gathers (one launch) for an integer index, not for a slice"""
    return rows[i:i + 1].reshape(rows.shape[1:])


def store(o, states, key: str, rows, in_place: bool = False) -> None:
    """rows [N, *shape] -> the sessions' buffers: written into them (in_place, arena) or as new values"""
    if isinstance(states, ArenaStates):                            # the padding rows of a bucket share the dummy slot: any winner is fine
        buf = states.t[key]
        if states.at is not None:
            return o.overwrite([buf[states.at]], rows.reshape(1, *buf.shape[1:]))
        o.put_rows(buf, rows.reshape(rows.shape[0], *buf.shape[1:]), states.slots, 0)
        return
    keep = [i for i, st in enumerate(states) if st is not None]
    if in_place and len(keep) == len(states):
        o.overwrite([st[key] for st in states], rows)
        return
    for i in keep:
        states[i][key] = row(rows, i)
