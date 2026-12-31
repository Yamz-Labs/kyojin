# SPDX-License-Identifier: MIT
"""Which routed experts of a layer live in host memory: at load (the pack is larger than the free device memory) and afterwards (a requested context
wins over resident experts). Ids and byte counts only; the backend moves the bytes."""
from __future__ import annotations


def spread(items: list, k: int) -> list:
    """k of `items`, evenly over their order (no router statistics needed)"""
    return sorted({items[int(i * len(items) / k)] for i in range(k)}) if k > 0 else []


def host_split_ids(E: int, frac: float) -> list:
    """the experts of a layer that stay in pinned host memory: `frac` of them, spread evenly over the index range"""
    return spread(range(E), min(E - 1, int(round(max(0.0, frac) * E))))


def host_fraction(remaining: int, avail: int) -> float:
    """fraction of a layer's experts to leave on the host when `remaining` pack bytes are still to place in `avail` device bytes (0 = all fit)"""
    if remaining <= avail:
        return 0.0
    return min(0.9, (remaining - avail) / max(1.0, 0.92 * remaining))        # the experts are ~92 % of what is left to place


def spill_plan(E: int, host: list, k: int):
    """move k more experts of a layer off the device -> (device ids now, moved ids, host ids after, device ids after), None when nothing can move"""
    hs = set(host)
    on_dev = [e for e in range(E) if e not in hs]
    k = min(int(k), len(on_dev))
    if k <= 0:
        return None
    move = spread(on_dev, k)
    new_host = sorted(hs | set(move))
    nh = set(new_host)
    return on_dev, move, new_host, [e for e in range(E) if e not in nh]


def pointer_table(E: int, host: list, dev_base: int, host_base: int, ex_bytes: int) -> list:
    """address of every expert: the ones of `host` (ascending) packed in the host slab, the others packed in the device slab, both in index order"""
    hs, table, at = set(host), [], [dev_base, host_base]
    for e in range(E):
        side = int(e in hs)
        table.append(at[side])
        at[side] += ex_bytes
    return table


def experts_to_spill(nbytes: int, per_expert: int) -> int:
    """experts to move from EVERY layer to release about nbytes (per_expert = bytes one expert holds across all layers)"""
    return -(-int(nbytes) // per_expert)
