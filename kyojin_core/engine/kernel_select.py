# SPDX-License-Identifier: MIT
"""Backend-neutral kernel-variant selection shared by the Triton and HIP attention ops.

No torch/triton/hip imports: callers pass shape predicates, variant tables, and a tuner lookup.
"""
from __future__ import annotations

from typing import Callable, Iterable, Mapping


def cached_op(cache: dict, device, make_op: Callable):
    """Return the cached op for `device`, building it once via `make_op(device)`."""
    k = str(device)
    if k not in cache:
        cache[k] = make_op(device)
    return cache[k]


def stored_pick(cache: dict, device, make_op: Callable, key) -> str | None:
    """the measured pick of `key`, None = unmeasured (the caller keeps its default route); inside a capture only what is already loaded is read"""
    from kyojin_core import tune
    from kyojin_core.backends import caps
    return tune.lookup_captured(device, cached_op(cache, device, make_op), key, caps.capturing())


def tuner_lookup(device, op, key, tuner=None):
    """Query `tuner.lookup(op, key)` when a tuner is given, else the process-wide `tune.lookup`."""
    if tuner is not None:
        return tuner.lookup(op, key)
    from kyojin_core import tune
    return tune.lookup(device, op, key)


def select_variant(
    enabled: Mapping[str, bool],
    *,
    variants: Iterable[str],
    key_of: Callable[[], tuple],
    lookup: Callable[[tuple], str | None],
    fallback: str | None = "hip",
    none: str | None = None,
) -> str | None:
    """Pick a variant from `enabled` (variant -> bool, in priority order).

    - none enabled -> `none`
    - exactly one enabled -> that variant, with zero tuner overhead
    - both enabled -> `lookup(key_of())`; a measured pick in `variants` wins, else `fallback`
    """
    active = [v for v, ok in enabled.items() if ok]
    if not active:
        return none
    if len(active) == 1:
        return active[0]
    pick = lookup(key_of())
    if pick is not None and pick in variants:
        return pick
    return fallback
