# SPDX-License-Identifier: MIT
"""MLX memory readings and buffer-cache calls: what the engine's start-up plan (engine/ctx_plan, engine/startup) and cache policy
(engine/cache_policy) are fed on this machine. CACHE_LIMIT / CACHE_GOV are the one record of the allocator cache bound.

No mlx is imported at module import time.
"""
from __future__ import annotations

import functools
import os
import sys
import time

from kyojin_core.engine import cache_policy, ctx_plan as CP
from kyojin_core.weights.names import family_for
from kyojin_core.engine import kv_budget as KB
from kyojin_core.engine import startup
from kyojin_core.engine.kv_budget import CHUNK_ROW_BYTES
from kyojin_core.kv import packed_slots as _PS
from kyojin_core.engine.runtime_iface import get_runtime
from kyojin_core.ext.mlx import flags as _flags
from kyojin_core.server import mlx_meta as _K
from kyojin_core.server.mlx_meta import (
    BIG_CHUNK,
    CACHE_INFO,
    CHUNK_PROBE_ROWS,
    CTX_MARGIN_BYTES,
    SLOT_FIXED_OVERHEAD,
    TOTAL_CAP_FRAC,
    _UNSET,
    _builder_cfg,
    _measure_prefill_peaks,
    current_kv_format,
    large_model_cache_bytes,
    longctx_cache_cap,
    longctx_cache_tokens,
    pack_weight_bytes,
)


RUNTIME = "mlx"                          # the engine runtime this module budgets (engine/runtime_iface key)
BATCH_MAX_CAP = startup.CAP_SHARED       # unified memory: allow up to 8 auto batch slots when snapshot budget holds (>= 75% of 4-slot)


def _rt():
    return get_runtime(RUNTIME)


CACHE_LIMIT: int | None = None            # the idle/current limit recorded by apply_cache_after_load / cache_gov_update
CACHE_GOV: dict = {}                      # armed by apply_cache_after_load (long served context or large model): base / floor limits, rec working set, current limit
PRESSURE: dict = {"at": None, "on": False, "floor": 0, "limit": None, "previous": 0}    # relieve_pressure: last poll, state, what to restore
PIECE: list = [0, 0]                      # (bytes, rows) of the prompt piece measured at load (note_piece_cost)
PROBE: list = [0, 0, 0]                   # (rows, d1, d2) of the load's chunk probe: the peaks of pieces of `rows` and 2 x `rows` rows
HOT: list = [False]                       # the cache holds a prompt piece's own buffers: nothing but prompt pieces ran since the last one
BESIDE: list = []                         # the last readings of what is wired beside this process's arrays and cache (wired_held_bytes)
BESIDE_READINGS = 16
BASELINE: list = [None]                   # what the machine held wired before this process loaded anything (note_wired_baseline)


def note_piece_cost(nbytes, rows) -> None:
    """engine/stepper_start: the measured transient of one prompt piece of `rows` rows"""
    PIECE[0], PIECE[1] = int(nbytes or 0), int(rows or 0)


def piece_need(rows: int) -> int:
    """the bytes a prompt piece of `rows` rows holds above the loaded state while it runs: the load's probe (a fixed part that any long piece
    pays, plus its rows), or the piece measured for the slot plan when that is larger; without a probe (and for a tiny piece) that measure alone,
    CHUNK_ROW_BYTES a row when there is none"""
    at, d1, d2 = PROBE
    if not (at and d1 and d2) or rows * 8 < at:
        return cache_policy.piece_growth(rows, tuple(PIECE), CHUNK_ROW_BYTES)
    need = max(startup.probe_need(d1, d2, at, rows), int(d1 * startup.CHUNK_PROBE_SAFETY))
    return max(need, cache_policy.piece_growth(rows, tuple(PIECE), CHUNK_ROW_BYTES)) if PIECE[0] else need


def wired_held_bytes() -> int | None:
    """what the machine holds wired apart from the allocator cache; None where it cannot be read. Buffers the allocator has just dropped stay wired
    for a while, so the part that is not this process's arrays is the lowest of the last readings"""
    wired = KB.wired_bytes()
    if wired is None:
        return None
    try:
        active, cache = int(_rt().active_bytes()), int(_rt().cache_bytes())
    except Exception:                                                  # noqa: BLE001  duck: a runtime with no memory reading
        return None
    BESIDE.append(wired - active - cache)
    del BESIDE[:-BESIDE_READINGS]
    return active + min(BESIDE)


def wired_peak_bytes() -> int:
    """the wired memory one prompt piece may reach for a moment: WIRED_PEAK_FRAC of the RAM, WIRED_LIMIT_MARGIN_BYTES under the wired limit"""
    peak, budget = int(_K.WIRED_PEAK_FRAC * _ram_bytes()), system_memory_budget(sys.modules.get("mlx.core"))   # the system's own limit when none is set
    return min(peak, int(budget) - _K.WIRED_LIMIT_MARGIN_BYTES) if budget else peak


def note_wired_baseline(mx) -> None:
    """remember what is wired while nothing is loaded yet (the first load of the process; a reading with arrays already live is not one)"""
    wired = KB.wired_bytes()
    if BASELINE[0] is not None or wired is None:
        return
    try:
        active, cache = int(mx.get_active_memory()), int(mx.get_cache_memory())
    except Exception:                                                  # noqa: BLE001  duck: a runtime with no memory reading
        return
    if active < 1 << 30:
        BASELINE[0] = wired - active - cache


def plan_held_bytes() -> int | None:
    """what a start-up plan counts as taken: this process's arrays on top of what was wired before the load. Both repeat from start to start,
    the wired reading taken right after a load does not (buffers on their way out stay wired for a while). Without a baseline: wired_held_bytes"""
    if BASELINE[0] is None or KB.wired_bytes() is None:
        return wired_held_bytes()
    try:
        return int(_rt().active_bytes()) + BASELINE[0]
    except Exception:                                                  # noqa: BLE001  duck: a runtime with no memory reading
        return None


def piece_rows(rows: int) -> int:
    """the rows of the next prompt pass: `rows`, halved while the pass does not fit under wired_peak_bytes beside everything wired
    now apart from the cache; never under min(WIRED_PIECE_MIN_ROWS, rows). `rows` where wired memory cannot be read"""
    floor = _K.WIRED_PIECE_MIN_ROWS
    held = wired_held_bytes() if rows > floor else None
    if held is None:
        return rows
    room = wired_peak_bytes() - held - _K.WIRED_PIECE_SLACK_BYTES
    while rows > floor and piece_need(rows) > room:
        rows = max(floor, rows // 2)
    return rows


def other_work_ran() -> None:
    """decode rounds ran, or a request was admitted: the next prompt piece finds cached buffers of other sizes than its own"""
    HOT[0] = False


def cache_in_the_way(rows: int) -> bool:
    """True when the cached buffers, a piece of `rows` rows and what is wired besides would pass wired_peak_bytes, should the piece find
    none of them of its sizes (a pass after decode rounds does not)"""
    held = wired_held_bytes()
    if held is None:
        return False
    return held + piece_need(rows) + int(_rt().cache_bytes()) > wired_peak_bytes()


def _wired_tight() -> bool:
    """the weights fill most of a machine whose wired memory can be read: plans come from the wired limit, not from the free memory of the instant"""
    try:
        return KB.wired_bytes() is not None and KB.is_heavy(int(_rt().active_bytes()), _ram_bytes())
    except Exception:                                                  # noqa: BLE001  duck: a runtime with no memory reading
        return False


def plan_free_bytes(mx=None):
    """the free memory a start-up plan is made from. Weights that fill the machine: the wired limit minus plan_held_bytes
    (the reclaimable reading moves by several GiB between two starts, and the slot count, the prompt chunk and the context moved with it);
    else free_unified_bytes"""
    if _wired_tight() and (held := plan_held_bytes()) is not None and (budget := system_memory_budget(sys.modules.get("mlx.core"))):
        return max(0, int(budget) - held)
    return free_unified_bytes(mx)


def state_room_bytes() -> int:
    """bytes the slot and context plans may always give the sequence states of weights that fill the machine: what is left under wired_peak_bytes,
    never under the lower of half the plan's margin and what the wired limit leaves (the margin is kept for bursts, and piece_rows bounds the large one as it comes); 0 else"""
    held = plan_held_bytes() if _wired_tight() else None
    if held is None:
        return 0
    return max(wired_peak_bytes() - held, min(KB.SLOT_MARGIN_MIN // 2, plan_free_bytes() or 0))


def plan_piece(rows: int, transient: int | None) -> tuple:
    """(rows, transient) of the prompt piece the slot and context plans count. Weights that fill the machine: the shortest piece a pass is cut
    to (piece_rows), which every launch can fall back on; else as asked"""
    if not _wired_tight():
        return rows, transient
    rows = min(int(rows), _K.WIRED_PIECE_MIN_ROWS)
    return rows, None if transient is None else min(int(transient), piece_need(rows))


def wired_piece_limit(limit: int, rows: int, floor: int | None = None) -> int:
    """`limit`, or less when a piece of `rows` rows under it would take the machine's wired memory past its ceiling (`limit` where wired memory
    cannot be read). floor None = a prompt piece: its whole transient counts against wired_peak_bytes, and no raise of the cache over
    WIRED_PIECE_CACHE_BYTES is taken without room for it. With a floor (the idle limit): a share of the transient against WIRED_CAP_FRAC"""
    wired = KB.wired_bytes()
    if wired is None or limit <= 0:
        return limit
    if floor is None:
        ceiling, growth, floor = wired_peak_bytes(), piece_need(rows), min(int(CACHE_LIMIT or 0), _K.WIRED_PIECE_CACHE_BYTES)
    else:
        ceiling = int(_K.WIRED_CAP_FRAC * _ram_bytes())
        growth = int(_K.WIRED_GROWTH_SHARE * cache_policy.piece_growth(rows, tuple(PIECE), CHUNK_ROW_BYTES))
    return cache_policy.wired_room_limit(limit, int(_rt().cache_bytes()), wired, ceiling, growth, floor)


def wired_idle_limit(limit: int) -> int:
    """the automatic idle limit, or less when the weights leave no room for it: the cache is wired beside them, and a full one must leave one prompt
    piece (the chunk, not yet measured at load) under WIRED_CAP_FRAC of the RAM. Never under the load's own cache; `limit` where nothing can be read"""
    try:
        if BASELINE[0] is not None and limit > 0 and _wired_tight() and (held := plan_held_bytes()) is not None:   # the same limit on every start
            growth = int(_K.WIRED_GROWTH_SHARE * cache_policy.piece_growth(BIG_CHUNK, tuple(PIECE), CHUNK_ROW_BYTES))
            return cache_policy.wired_room_limit(limit, 0, held, int(_K.WIRED_CAP_FRAC * _ram_bytes()), growth, _K.LOAD_CACHE_BYTES)
        return wired_piece_limit(limit, BIG_CHUNK, floor=_K.LOAD_CACHE_BYTES)
    except Exception:                                                  # noqa: BLE001  duck: a runtime with no cache reading
        return limit


def v1_cache_bytes(weight_bytes: int, recommended_bytes: int = 0, room_bytes: float | None = None) -> int:
    return cache_policy.v1_cache_bytes(_K, weight_bytes, recommended_bytes, room_bytes)


def _ram_bytes():
    return KB.physical_ram_bytes() or 64 * 2 ** 30


def free_unified_bytes(mx=None):
    """what this process can still take: engine/kv_budget.free_unified_bytes (reclaimable memory, at most the GPU working-set room); the one reading"""
    return KB.free_unified_bytes(mx)


def cache_limit_bytes():
    """allocator cache bound: min(RAM/32, 2 GiB) unless KYOJIN_MLX_CACHE_GB (8 GiB of freed small buffers on 256 GB hit the 499000 MTLBuffer limit)"""
    v = _flags.value("mlx_cache_gb")
    return int(float(v) * 2 ** 30) if v else min(_ram_bytes() // 32, 2 << 30)


def prefill_cache_want(mx, pos_end=None) -> int:
    """engine/cache_policy.prefill_want on this machine's readings; no raise under memory pressure"""
    if PRESSURE["on"]:
        return int(CACHE_LIMIT or 0)
    return cache_policy.prefill_want(_K, CACHE_LIMIT, CACHE_GOV, pos_end, longctx_cache_tokens(), lambda: free_unified_bytes(mx))


class prefill_cache_scope:
    """The Metal buffer cache around one prompt piece of `rows` rows: raised while there is room for it (then cleared and set back to the idle limit),
    bounded under the idle limit when the machine's wired memory has no room for the piece beside it."""

    def __init__(self, mx=None, pos_end=None, rows=0):
        self.mx = mx
        self.pos_end = pos_end
        self.rows = int(rows)
        self.bounded = False
        self.saved = None
        self.raised = False
        self._memo = False

    def __enter__(self):
        _PS.enter_dense_memo()
        self._memo = True
        mx = self.mx
        if mx is None:
            try:
                import importlib
                mx = importlib.import_module("kyojin_core.backends.mlx_runtime").try_load_mlx_core()
            except Exception:                                          # noqa: BLE001
                return self
            if mx is None:
                return self
        try:
            cur = CACHE_LIMIT
            want = prefill_cache_want(mx, self.pos_end)
            if want <= 0:
                return self
            run = wired_piece_limit(max(want, int(cur or 0)), self.rows) if self.rows > 0 else max(want, int(cur or 0))
            if self.rows > 0 and not HOT[0] and cache_in_the_way(self.rows):
                _rt().empty_cache()                                    # buffers of other sizes would stay wired beside the piece's own
            if run == int(cur or 0):
                return self
            self.saved = int(cur or 0)
            self.mx = mx
            _rt().set_cache_limit(run)
            self.raised, self.bounded = run > self.saved, run < self.saved
            if self.bounded:
                gb = round(run / 2 ** 30, 2)                         # /health: the pieces the wired ceiling bounded, the lowest cache one ran under
                CACHE_INFO.update(wired_bounded_pieces=CACHE_INFO.get("wired_bounded_pieces", 0) + 1,
                                  wired_cache_min_gb=min(gb, CACHE_INFO.get("wired_cache_min_gb", gb)))
        except Exception:                                              # noqa: BLE001
            self.raised = self.bounded = False
        return self

    def __exit__(self, exc_type, exc, tb):
        if self._memo:
            self._memo = False
            depth = _PS.exit_dense_memo()
        else:
            depth = 1 if _PS.dense_memo_active() else 0
        if depth == 0:
            for mod_name in ("kyojin_core.ext.mlx.attn_prefill", "kyojin_core.backends.mlx_mla_dsa"):
                mod = sys.modules.get(mod_name)
                clear = getattr(mod, "clear_dense_memo", None) if mod is not None else None
                if clear is not None:
                    clear()
        if self.rows > 0:
            HOT[0] = True
        if (self.raised or self.bounded) and self.mx is not None:
            try:
                rt = _rt()
                if self.raised:
                    rt.empty_cache()                                   # a bounded piece keeps its buffers: the next one takes them again
                rt.set_cache_limit(self.saved)
            except Exception:                                          # noqa: BLE001
                pass
        return False


def prefill_piece(pos_end: int, rows: int = 0) -> prefill_cache_scope:
    """the allocator cache around one prompt piece of `rows` rows ending at `pos_end`: the governed idle limit first (long served context), then the
    temporary raise or the wired-memory bound"""
    if CACHE_GOV:
        cache_gov_update(None, pos_end)
    return prefill_cache_scope(None, pos_end, rows)


def cache_gov_update(mx, pos_end: int) -> None:
    """before a prefill piece ending at `pos_end`: engine/cache_policy.governed_limit; rt.set_cache_limit only on a change"""
    global CACHE_LIMIT
    g = CACHE_GOV
    if not g:
        return
    want = cache_policy.governed_limit(_K, g, pos_end, longctx_cache_tokens(), lambda: _rt().active_bytes())
    if PRESSURE["on"]:
        want = min(want, PRESSURE["floor"])
    if want != g["cur"]:
        _rt().set_cache_limit(want)
        g["cur"] = CACHE_LIMIT = want
        CACHE_INFO.update({"cache_limit_gb": round(want / 2 ** 30, 2)})


def _cache_over_limit(rt, limit: int | None) -> bool:
    """True when the runtime reports buffered cache bytes strictly above `limit` (False if unreadable / unsupported)"""
    if limit is None:
        return False
    fn = getattr(rt, "cache_bytes", None)
    if fn is None:
        return False
    try:
        return int(fn()) > int(limit)
    except Exception:                                                  # noqa: BLE001
        return False


IDLE_GIVE_BACK_S = 30.0                  # quiet time before an idle server gives its allocator cache back: an agent that runs a tool for a few seconds
                                         # must not pay it at each turn (under server.engine.KEEP_WARM_S, where the idle beats stop)
IDLE_KEEP_BYTES = 1 << 30                # a cache this small is kept: a decode step takes its buffers from it


def idle_give_back(idle_s: float) -> int:
    """At each beat of a server idle for `idle_s`: past IDLE_GIVE_BACK_S the buffers a prompt left in the allocator cache go back to the system.
    Returns the bytes given back."""
    if idle_s < IDLE_GIVE_BACK_S or not _cache_over_limit(_rt(), IDLE_KEEP_BYTES):
        return 0
    held = int(_rt().cache_bytes())
    _rt().empty_cache()
    return held


def relieve_pressure(prefix=None, wanted=None, stats=None, log=print) -> None:
    """Give memory back while the machine is short of it; nothing changes while it is not. Reads memory at most once per PRESSURE_POLL_S, so a
    caller may ask at every admission, prefill piece and tick. Under the threshold the limit steps down ONE ladder rung per poll (limit, half,
    quarter .. floor); the allocator cache is emptied only when the limit stepped down, cache_bytes exceeds the current limit, or a prefix
    snapshot is evicted (no blind 5s wipes while reclaimable hovers near need). Still under it, prefix snapshots go, least recently used first,
    except those `wanted()` -> (key -> bool) names, and no more bytes of them than are missing (a reading that lags the frees must not empty
    the cache; the next poll takes more). The limit climbs back one step at a time, PRESSURE_HOLD_S after the last short reading and with room
    for the bigger cache; a raise that brings the pressure back doubles that hold."""
    now = time.monotonic()
    if PRESSURE["at"] is not None and now - PRESSURE["at"] < _K.PRESSURE_POLL_S:
        return
    PRESSURE["at"] = now
    free = KB.reclaimable_bytes()
    if free is None:
        return
    need = cache_policy.pressure_threshold_bytes(_K, _ram_bytes())
    if free >= need:
        if PRESSURE["on"] and now - PRESSURE["short_at"] >= PRESSURE["hold"]:
            _raise_limit(free, need, now, log)
        return
    rt = _rt()
    began = not PRESSURE["on"]
    if began:
        _begin_pressure(rt, now)
    elif PRESSURE.get("raised_at") is not None:
        _back_off(now)
    PRESSURE["short_at"] = now
    short = free
    stepped = _lower_limit(rt, short, need)
    cleared = False
    if stepped or _cache_over_limit(rt, PRESSURE["floor"]):
        rt.empty_cache()
        cleared = True
        free = KB.reclaimable_bytes()
    if stepped or began:
        log(f"mlx engine: memory pressure ({KB.fmt_gib(short)} GiB reclaimable < {KB.fmt_gib(need)}): buffer cache limit {KB.fmt_gib(PRESSURE['floor'])} GiB")
    evicted = 0
    if prefix is not None and free is not None and free < need:
        keep = wanted() if wanted is not None else None
        has_victim = any(keep is None or not keep(k) for k in prefix.entries)
        if has_victim and not cleared:
            rt.empty_cache()                                   # try releasing buffered Metal cache before destroying a multi-GiB KV snapshot
            cleared = True
            free = KB.reclaimable_bytes()
        if free is not None and free < need:
            missing, held = need - free, prefix.bytes
            while free is not None and free < need and held - prefix.bytes < missing and prefix.evict_one(keep):
                evicted += 1
                rt.empty_cache()                               # a dropped snapshot's buffers sit in the cache until emptied
                free = KB.reclaimable_bytes()
        if evicted:
            if stats is not None:
                stats["mem_pressure_snaps_evicted"] = stats.get("mem_pressure_snaps_evicted", 0) + evicted
            log(f"mlx engine: memory pressure: {evicted} prefix snapshot(s) evicted, {KB.fmt_gib(free)} GiB reclaimable")
    if (cleared or evicted) and stats is not None:
        stats["mem_pressure_reliefs"] = stats.get("mem_pressure_reliefs", 0) + 1


def _ladder() -> list:
    """the cache limits a pressure episode moves through, highest first: the limit it began under, its halves, the floor"""
    top, floor = PRESSURE["limit"], PRESSURE["bottom"]
    out = []
    while top is not None and top > floor:
        out.append(int(top))
        top //= 2
    return [*out, floor]


def _begin_pressure(rt, now: float) -> None:
    limit = CACHE_LIMIT
    floor = _K.LOAD_CACHE_BYTES if limit is None else min(_K.LOAD_CACHE_BYTES, int(limit))
    again = PRESSURE.get("raised_at") is not None
    hold = PRESSURE.get("hold") if again else None
    PRESSURE.update(on=True, floor=None, bottom=floor, limit=limit, previous=None, hold=hold or _K.PRESSURE_HOLD_S)
    if again:
        _back_off(now)


def _back_off(now: float) -> None:
    """pressure again after a raise: soon after it, the raise caused it (wait twice as long next time); long after, start over"""
    soon = now - PRESSURE["raised_at"] < 2 * PRESSURE["hold"]
    PRESSURE["hold"] = min(2 * PRESSURE["hold"], _K.PRESSURE_HOLD_MAX_S) if soon else _K.PRESSURE_HOLD_S
    PRESSURE["raised_at"] = None


def _set_pressure_limit(rt, want: int) -> None:
    previous = rt.set_cache_limit(want)
    if PRESSURE["previous"] is None:
        PRESSURE["previous"] = previous
    PRESSURE["floor"] = want                               # the limit held now: what the governor may not pass
    if PRESSURE["limit"] is not None:
        _record_limit(want)


def _lower_limit(rt, free: int = 0, need: int = 0) -> bool:
    """step down one ladder rung per pressure poll (none left: nothing); True when the limit changed"""
    cur, steps = PRESSURE["floor"], _ladder()
    below = steps[1:] if cur is None else [x for x in steps if x < cur]
    if len(steps) == 1 and cur is None:
        below = steps
    if not below:
        return False
    _set_pressure_limit(rt, below[0])
    return True


def _raise_limit(free: int, need: int, now: float, log) -> None:
    cur, steps = PRESSURE["floor"], _ladder()
    up = next((x for x in reversed(steps) if x > cur), cur)
    if free < need + max(_K.PRESSURE_RECOVER_BYTES, up - cur):
        return
    PRESSURE["raised_at"] = PRESSURE["short_at"] = now
    if up >= steps[0]:
        _end_pressure(log)
        return
    _set_pressure_limit(_rt(), up)
    log(f"mlx engine: memory pressure easing: buffer cache limit {KB.fmt_gib(up)} GiB")


def _end_pressure(log) -> None:
    limit = PRESSURE["limit"]
    want = CACHE_GOV.get("base", PRESSURE["previous"] if limit is None else limit)
    _rt().set_cache_limit(want)
    PRESSURE["on"] = False
    if limit is not None or CACHE_GOV:
        _record_limit(want)
    log(f"mlx engine: memory pressure over: buffer cache limit {KB.fmt_gib(want)} GiB")


def _record_limit(want: int) -> None:
    global CACHE_LIMIT
    CACHE_LIMIT = want
    if CACHE_GOV:
        CACHE_GOV["cur"] = want
    CACHE_INFO.update({"cache_limit_gb": round(want / 2 ** 30, 2)})


def apply_cache_after_load(mx, log=print, ctx_tokens=None) -> int:
    """after the weights are bound: KYOJIN_MLX_CACHE_GB wins, else engine/cache_policy.limit_after_load over the active memory (= the weights).
    Records the limit for /health. The MemGuard budget counts the cache already."""
    global CACHE_LIMIT
    PRESSURE.update(at=None, on=False, raised_at=None)
    lim = cache_limit_bytes()
    rule = "env KYOJIN_MLX_CACHE_GB" if _flags.value("mlx_cache_gb") else "ram/32"
    if not _flags.value("mlx_cache_gb"):
        try:
            info = _rt().device_info()
        except Exception:                                              # noqa: BLE001
            info = {}
        lim, rule, gov = cache_policy.limit_after_load(
            _K, int(info.get("max_recommended_working_set_size") or 0), int(_rt().active_bytes()), large_bytes=large_model_cache_bytes,
            arm_floor=longctx_cache_cap(ctx_tokens), deep_tokens=longctx_cache_tokens(), ctx_tokens=ctx_tokens)
        if (room := wired_idle_limit(lim)) < lim:
            rule += f", {room / 2 ** 30:.2f} GiB under the wired ceiling"
            lim = room
            if gov:
                gov.update(base=lim, cur=lim, floor=min(gov["floor"], lim))
        CACHE_GOV.clear()
        CACHE_GOV.update(gov)
    _rt().set_cache_limit(lim)
    CACHE_LIMIT = lim
    CACHE_INFO.update({"cache_limit_gb": round(lim / 2 ** 30, 2), "cache_rule": rule})
    log(f"mlx engine: buffer cache limit {lim / 2 ** 30:.2f} GB ({rule})")
    return lim


def _ced_attn_cfg(g):
    """the DSv4 attention config of a graph (the CED layout rule reads it), or None"""
    for v in g.states.values():
        if isinstance(v, dict) and isinstance(v.get("mla_dsa"), dict):
            return v["mla_dsa"]
    return None


def default_chunk(ctx=None):
    """engine/startup.ram_chunk on this machine's RAM. KYOJIN_MLX_CHUNK overrides it (_env_chunk). ctx: unused (kept for the stepper-builder signature)"""
    return startup.ram_chunk(_ram_bytes(), BIG_CHUNK)


def _env_chunk(ctx=None):
    return int(_flags.value("mlx_chunk") or default_chunk(ctx))


def _hc_hybrid_exl3_chunk(ctx=None):
    """engine/startup.ram_chunk_stepped on this machine's RAM (ERNIE-5.5: its own stepper, no load guard); KYOJIN_MLX_CHUNK overrides it"""
    if _flags.value("mlx_chunk"):
        return int(_flags.value("mlx_chunk"))
    return startup.ram_chunk_stepped(_ram_bytes(), BIG_CHUNK)


def total_cap_bytes(ram: int | None = None) -> int:
    return int(TOTAL_CAP_FRAC * (_ram_bytes() if ram is None else ram))


def probe_chunk(chunk: int, free_bytes, run_rows, mx, rows: int = CHUNK_PROBE_ROWS, floor: int = 512, margin: int | None = None,
                total_cap: int | None = None, cache_bytes: int | None = None, warm_rows: int = 0):
    """engine/startup.probe_chunk with this backend's peak reading (mx names the runtime for callers). warm_rows: one discarded piece first:
    the first pass compiles its kernels, which paces the launches, so its peak reads low (DS4.1 1024 rows +1.48 GiB, warm +2.41) and the
    1024/2048 pair then extrapolates as quadratic."""
    if warm_rows and (free_bytes is not None or cache_bytes is not None):
        run_rows(warm_rows)
    asked = chunk
    chunk, need, deltas = startup.probe_chunk(chunk, free_bytes, run_rows, measure=_measure_prefill_peaks, rows=rows, floor=floor,
                                              margin=CTX_MARGIN_BYTES if margin is None else margin, total_cap=total_cap_bytes() if total_cap is None else total_cap,
                                              cache_bytes=cache_bytes)
    if deltas:
        PROBE[:] = rows, int(deltas[0]), int(deltas[1])
    if deltas and _wired_tight():                                      # the same chunk on every start: piece_rows bounds each pass as it runs
        chunk = min(int(asked), _K.WIRED_CHUNK_MIN)
        return chunk, startup.probe_need(deltas[0], deltas[1], rows, chunk), deltas
    return (*startup.bounded_chunk(chunk, need, deltas, rows, wired_room_bytes(), _K.WIRED_CHUNK_MIN), deltas)


def wired_room_bytes() -> int | None:
    """what a prompt piece may take beside the cache floor before the machine's wired memory passes WIRED_CAP_FRAC of the RAM (None where unread)"""
    wired = KB.wired_bytes()
    if wired is None:
        return None
    try:
        held = wired - int(_rt().cache_bytes())
    except Exception:                                                  # noqa: BLE001
        return None
    return int(_K.WIRED_CAP_FRAC * _ram_bytes()) - held - _K.WIRED_CACHE_FLOOR_BYTES


def lane_kv_bytes(cfg: dict | None, cap: int, measured_state_bytes: int = 0, states: dict | None = None, fmt: str | None = None) -> int | None:
    """engine/ctx_plan.lane_bytes with this backend's KV format and per-lane overhead"""
    return CP.lane_bytes(states, cfg, cap, measured_state_bytes, fmt=lambda: fmt or current_kv_format(), overhead=SLOT_FIXED_OVERHEAD)


def graph_states(meta, log=print) -> dict | None:
    """the state specs of the graph the generic stepper builds for this pack (names only: no weight is read, no array is made); None when the
    graph cannot be built here (cfg-only metas, unsupported packs)"""
    path = meta.path
    if not path or not os.path.exists(str(path)):
        return None
    try:
        from kyojin_core.graph import builders
        from kyojin_core.backends.mlx_pack_backend import MlxPackWeights
        cfg = meta.cfg
        mt = cfg.get("model_type") or ""
        g = builders.build(_builder_cfg(cfg), MlxPackWeights(path, family=family_for(mt)).names())
        return dict(g.states or {})
    except Exception as exc:                                            # noqa: BLE001  (the config rule stays)
        log(f"ctx plan: graph states unavailable ({type(exc).__name__}: {exc}); config rule")
        return None


@functools.lru_cache(maxsize=None)
def _sysctl(key: str) -> str:
    """`sysctl -n key`, asked once a process: the call starts a program (2.4 ms) and a prompt piece asks up to three times"""
    import subprocess
    return subprocess.run(["sysctl", "-n", key], capture_output=True, text=True, timeout=5).stdout


def system_memory_budget(mx=None, run=None) -> int | None:
    """engine/ctx_plan.safe_budget of this machine: min(RAM, GPU wired limit (sysctl iogpu.wired_limit_mb as first read; 0 = the system
    default, MLX's max_recommended_working_set_size)). None when neither is readable."""
    run = run or _sysctl

    def num(k):
        try:
            return int((run(k) or "0").strip() or 0)
        except Exception:                                               # noqa: BLE001
            return 0
    wired = num("iogpu.wired_limit_mb") * 2 ** 20
    if wired <= 0 and mx is not None:
        try:
            info = _rt().device_info()
            wired = int(info.get("max_recommended_working_set_size", 0) or 0)
        except Exception:                                               # noqa: BLE001
            wired = 0
    return CP.safe_budget(KB.physical_ram_bytes(), wired)


def states_room(meta, log=print, free_bytes=None, weight_bytes=None, states=None, budget=_UNSET, fmt=None) -> tuple:
    """(declared max ctx, graph state specs, room) before the load: room = the bytes the states may take (free unified memory minus the weights, the
    buffer cache, the default long-context chunk and a margin, at most budget - those), None when unknown (see default_ctx). fmt: the KV format the
    'weights above the free memory' rule costs the states in (default: the env's)."""
    M = CP.declared_max_ctx(meta.cfg) or 32768
    st = graph_states(meta, log=log) if states is None else states
    free = free_unified_bytes() if free_bytes is None else free_bytes
    budget = system_memory_budget() if budget is _UNSET else budget
    room = CP.room_before_load(st, meta.cfg, free, lambda: pack_weight_bytes(meta.path or "") if weight_bytes is None else weight_bytes,
                               cache_limit_bytes() + BIG_CHUNK * CHUNK_ROW_BYTES + CTX_MARGIN_BYTES, budget, lambda: fmt or current_kv_format())
    return M, st, room


def kv_fits(meta, ctx=None, users=None, log=print, **kw):
    """engine/ctx_plan.apply_gate_format's fit test on this machine: fits(fmt) -> True / False / None (unknown: no state specs or no room)
    for `ctx` tokens (None: the declared max) x `users` sequences (None: 1). The states and the room are read once."""
    M, st, room = states_room(meta, log=log, fmt="fp16", **kw)
    return lambda fmt: CP.fits(st, meta.cfg, room, fmt, int(ctx or M), int(users or 1))


def plan_copies(meta, ctx: int, users=None, log=print, **kw) -> int:
    """graph/block_exp.KV_PLANNED on this machine (server/fit.plan_copies' rule): the bytes the KV may grow to in the served format, 0 when the room before the
    load is unknown or cannot hold them"""
    from kyojin_core.graph import block_exp
    _, st, room = states_room(meta, log=lambda m: None, **kw)
    need = CP.served_bytes(st, meta.cfg, int(ctx), users)
    block_exp.KV_PLANNED = need if room is not None and need <= room else 0
    if need and not block_exp.KV_PLANNED:
        log(f"kv plan: {need / 2 ** 30:.1f} GiB not reserved (room unknown or smaller): decode copies keep their own headroom")
    return block_exp.KV_PLANNED


def default_ctx(meta, log=print, free_bytes=None, weight_bytes=None, states=None, budget=_UNSET) -> int:
    """the MLX served context when -c is not given (engine/ctx_plan.default_context on this machine's readings; V1 kyojin-mac autoconfig: the
    pack's declared max context). Weights above the free memory with only growing states: no fit here, MlxEngine._plan_after_load caps after load."""
    M, st, room = states_room(meta, log=log, free_bytes=free_bytes, weight_bytes=weight_bytes, states=states, budget=budget)
    return CP.default_context(st, meta.cfg, room, declared=M, fmt=current_kv_format, log=log)
