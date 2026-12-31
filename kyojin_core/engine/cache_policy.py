# SPDX-License-Identifier: MIT
"""The allocator buffer-cache policy of a runtime with a cache limit: the size after the load, the floor while a request is deep, the temporary
raise around one prefill piece, the memory-pressure thresholds. Pure: the backend reads memory and sets the limit; `k` holds its sizing constants."""
from __future__ import annotations

GiB = 2 ** 30
MiB = 2 ** 20


def pressure_threshold_bytes(k, ram: int) -> int:
    """reclaimable bytes under which a serving process gives memory back: the OS reserve, kept minimal"""
    return max(k.PRESSURE_RESERVE_MIN, int(k.PRESSURE_RESERVE_FRAC * ram))


def v1_cache_bytes(k, weight_bytes: int, recommended_bytes: int = 0, room_bytes: float | None = None) -> int:
    """weights / 10 between a floor (recommended working set / 32, 256 MB .. k.CACHE_FLOOR_MAX_MB) and 16 GiB; the floor when the room left after
    the weights is under k.CACHE_TIGHT_GIB (KV, prefill temporaries and cache all live there); at least room / k.CACHE_ROOM_DIV when the room is
    >= k.CACHE_ROOM_MIN_GIB (the prefill chunk's buffers stay cached)."""
    div = k.CACHE_ROOM_DIV
    floor = max(256, min(k.CACHE_FLOOR_MAX_MB, recommended_bytes / 32 / MiB))
    if room_bytes is not None and room_bytes < k.CACHE_TIGHT_GIB * GiB:
        return int(floor) * MiB
    room = (room_bytes / div / MiB) if (div > 0 and room_bytes is not None and room_bytes >= k.CACHE_ROOM_MIN_GIB * GiB) else 0
    return int(min(16384, max(floor, weight_bytes / 10 / MiB, room))) * MiB


def prefill_want(k, limit, gov: dict, pos_end, deep_tokens: int, free) -> int:
    """limit to use for a prefill piece: the recorded idle limit, raised up to k.PREFILL_CACHE_MAX only when the idle limit is lower, the request is
    not in the long-context regime and k.PREFILL_CACHE_MARGIN stays free after the raise. Cache-limited dense weight decodes (a transient larger
    than the idle cache) run several times faster when the allocator can reuse its buffers across layers. free: () -> bytes or None"""
    if limit is None:
        return 0
    base = int(limit)
    if base >= k.PREFILL_CACHE_MAX:
        return base
    if pos_end is not None and int(pos_end) >= deep_tokens:
        return base
    if gov and int(gov.get("cur", base)) < int(gov.get("base", base)):
        return base
    f = free()
    if f is None:
        return base
    want = min(k.PREFILL_CACHE_MAX, int(f) - k.PREFILL_CACHE_MARGIN)
    return want if want > base else base


def piece_growth(rows: int, measured: tuple, row_bytes: int) -> int:
    """bytes one prompt piece of `rows` rows may add to the wired memory while it runs: the piece measured at load (bytes, rows) scaled by its rows,
    at least GiB (what a short piece still unpacks); `row_bytes` a row when nothing was measured"""
    nbytes, at = measured
    return max(GiB, int(nbytes * min(1.0, rows / at)) if nbytes > 0 < at else int(rows) * int(row_bytes))


def wired_room_limit(limit: int, cache: int, wired: int, ceiling: int, growth: int, floor: int) -> int:
    """the cache limit under which the machine's wired memory stays at or under `ceiling` while `growth` more bytes are in use: everything wired that is
    not this cache (wired - cache), the growth, then what is left for the cache. `limit` when that already fits; never under min(floor, limit)"""
    room = int(ceiling) - (int(wired) - int(cache)) - int(growth)
    return int(limit) if room >= limit else max(room, min(int(floor), int(limit)))


def governed_limit(k, gov: dict, pos_end: int, deep_tokens: int, active) -> int:
    """the limit before a prefill piece ending at absolute position `pos_end`: the floor while the request is at or past deep_tokens, or while the
    weights + KV + full cache would pass 92 % of the recommended working set; a deep request with room left keeps a bounded cache (CAP) instead of
    the bare floor; else the normal limit (a short request on a long-context server is not starved). active: () -> bytes (may raise)"""
    deep = int(pos_end) >= deep_tokens
    if not deep and gov.get("rec"):
        try:
            deep = int(active()) + int(gov["base"]) > 0.92 * gov["rec"]
        except Exception:                                              # noqa: BLE001
            pass
    want = gov["floor"] if deep else gov["base"]
    if deep and gov.get("rec") and want < gov["base"]:
        try:
            if gov["rec"] - int(active()) >= k.CACHE_DEEP_HEADROOM_GIB * GiB:
                want = max(want, min(gov["base"], int(k.CACHE_DEEP_CAP_GIB * GiB)))
        except Exception:                                              # noqa: BLE001
            pass
    return want


def limit_after_load(k, rec: int, active: int, *, large_bytes, arm_floor: bool, deep_tokens: int, ctx_tokens) -> tuple:
    """(limit, rule, governor) once the weights are bound and no explicit limit is set: a model holding >= k.LARGE_MODEL_ACTIVE_BYTES takes the small
    idle default (large_bytes(room); prefill raises it around its pieces), else v1_cache_bytes over the weights. arm_floor (a long served context)
    or a large model arms the governor, not applied (it tightens only while a request is deep or the working set is tight)."""
    large = active >= k.LARGE_MODEL_ACTIVE_BYTES
    if large:
        lim = large_bytes((rec - active) if rec else 0)
        rule = f"large model default {lim / GiB:.0f} GiB idle (free-RAM scaled, 2-8 GiB)"
    else:
        lim, rule = v1_cache_bytes(k, active, rec, (rec - active) if rec else None), "v1 weights/10"
    gov = {}
    if arm_floor or large:
        gov = dict(base=lim, floor=min(lim, v1_cache_bytes(k, active, rec, 0.0)), rec=rec, cur=lim)
        rule += f", floor past {deep_tokens} tokens (ctx {ctx_tokens})" if arm_floor else ""                # a large model armed by size keeps its rule line
    return lim, rule, gov
