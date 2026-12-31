# SPDX-License-Identifier: MIT
"""The ONE start-up plan, every backend: measured bytes in (weights, per-row state, prefill transient, reserve), wanted context and slots ->
context, slots, reserve. The backend only measures (and warms); it hands the readings and the probe callbacks to this module.

  measure_growth  which prefill / growth probe runs, and what stands in when none does
  plan_context    the context and the number of sequences once the weights are resident (after_load)
  plan_batch      the batch slot count, the full-chunk prefill rule, the prefix-snapshot count and byte budget
  prefill_chunk   the prefill piece decided at load: the static rule, then a measured probe
  warm_fit        a backend whose start-up warms its graphs at the context: the largest context that warms, spill, reserve
"""
from __future__ import annotations

import time
import traceback
from dataclasses import dataclass

from kyojin_core.engine import kv_budget as KB
from kyojin_core.engine.chunk import solo_chunk
from kyojin_core.engine.lanes import is_oom

GiB = 2 ** 30
ALIGN = 1024                                                       # planned contexts are multiples of this
FLOOR = 4096                                                       # never plan below this (a smaller fit is reported, not served)
USERS_MAX = 10
CAP_DEFAULT = 4                                                    # default batch slot cap
CAP_SHARED = 8                                                     # unified-memory batch slot cap (kept only when >= SHARED_SNAP_KEEP of the 4-slot snapshot budget remains)
SHARED_SNAP_KEEP = 0.75
SNAP_CAP = 64 * GiB                                                # prefix-cache snapshot pool: never above this (the engine's own bound)
SNAP_SHARE = 0.25                                                  # a planned context leaves this share of its room to the snapshot pool


# ------------------------------------------------------------------ the room
def safe_budget(ram: int | None, wired_limit: int | None) -> int | None:
    """the bytes a server may hold in all (weights + states + buffer cache + prefill transient + margin): min(GPU wired limit, RAM), so that a
    server started without -c never plans past what the machine may wire (12-12: a kernel panic at 249 / 256 GiB wired). The wired limit
    (iogpu.wired_limit_mb) is the OS cap: no further reserve. None when neither is known."""
    caps = [int(x) for x in (ram, wired_limit) if x and int(x) > 0]
    return min(caps) if caps else None


def wait_for_room(need: int, room, ram: int | None, log=print, limit_s: float = 90.0, sleep=time.sleep) -> bool:
    """before the weights are read: is there memory for them (`need` bytes plus 1/32 of the RAM for the buffers of the load)? Too little and a unified-memory
    system compresses the weights already bound: a silent start of several minutes, or a killed server (22/12). Says how much is missing, waits for it (a
    server that just stopped takes up to half a minute to give its memory back), then loads anyway. `room()` = bytes that can be taken now, None = unknown."""
    want, waited, step = int(need) + int(ram or 0) // 32, 0.0, 3.0
    while True:
        r = room()
        if r is None or r >= want:
            if waited:
                log(f"memory for the weights is there after {waited:.0f}s")
            return True
        if waited == 0:
            log(f"NOT ENOUGH MEMORY for the weights: {want / GiB:.0f} GiB wanted, {r / GiB:.0f} GiB can be taken. Close other programs ({(want - r) / GiB:.0f} GiB); "
                f"waiting up to {limit_s:.0f}s")
        if waited >= limit_s:
            log(f"still {(want - r) / GiB:.0f} GiB short: loading anyway, the start may take minutes or the system may stop this process")
            return False
        sleep(step)
        waited += step


def cap_room(room: int | None, budget: int | None, held: int) -> int | None:
    """the room for the states, at most budget - held (held = the weights or the active memory + cache + prefill transient + margin)"""
    if budget is None:
        return room
    safe = int(budget) - int(held)
    return safe if room is None else min(int(room), safe)


def snap_pool(room: int | None) -> int:
    """the prefix-cache snapshot pool a planned context leaves next to its states: SNAP_SHARE of the room, at most SNAP_CAP (12-12: a 124K prompt
    held 8 snapshots = 36.7 GiB the plan did not count)"""
    if room is None or room <= 0:
        return 0
    return int(min(SNAP_CAP, room * SNAP_SHARE))


def room_for_states(free: int | None, held: int, budget: int | None, active: int | None, planned: bool, copy: int) -> tuple:
    """-> (room, snap_pool, room_states): the bytes left after the weights for the sequence states: what is free minus what is held back (allocator cache,
    prefill piece, margin, row cache), never past min(wired limit, RAM) with the weights counted, minus the prefix-snapshot pool a planned context leaves
    room for and the verify copy of the buffers a snapshot still references (None: free memory unknown)"""
    room = cap_room(None if free is None else int(free) - held, budget, (active or 0) + held)
    pool = snap_pool(room) if planned else 0
    return room, pool, None if room is None else room - pool - copy


def after_load(ctx: int, room: int | None, growing_per_token: float | None, lane_bytes: int, *, explicit: bool = False,
               users_max: int = USERS_MAX, transient_per_token: float = 0.0) -> tuple:
    """(ctx, users, limit) once the weights are resident and one sequence state is allocated at its capacity (the fixed buffers are in the
    measured active memory). room = what is still free (minus cache, prefill transient, margin); growing_per_token = the measured slope of the
    states that grow while a prompt is read (compressed / pooled caches): a full `ctx` prompt needs growing_per_token x ctx more.
    An explicit context is kept (limit 'explicit-over' when it does not fit: said in the log); a planned one is lowered to what fits.
    users = 1 + the further sequences (lane_bytes at capacity + their growth) that fit next to it, <= users_max.
    growing_per_token None: some states grow and their slope was not measured (explicit context): users is None and limit 'unmeasured'
    (never a count the states could not hold). transient_per_token = the measured growth of the prefill peak per key already read (an
    per-row prefill intermediates kept alive across pieces, or a growing cache reallocated and copied): the last piece of a full prompt
    needs it x ctx once, next to the states."""
    if room is None:
        return ctx, 1, "unknown"
    if growing_per_token is None:
        return ctx, None, "unmeasured"
    per = growing_per_token + max(0.0, float(transient_per_token or 0.0))
    need = per * ctx
    limit = "fits"
    if need > room:
        if explicit:
            limit = "explicit-over"
        elif per > 0:                                                  # nothing grows: no shorter context frees anything
            ctx = max(FLOOR, int(room // per) // ALIGN * ALIGN)
            need, limit = per * ctx, "memory"
    if room < need:
        limit = "explicit-over" if explicit else "over-budget"           # even the floor context does not fit: said on /health and in the log
    lane = int(lane_bytes) + growing_per_token * ctx
    more = 0 if lane <= 0 else int(max(0, room - need) // lane)
    return ctx, max(1, min(int(users_max), 1 + more)), limit


# ------------------------------------------------------------------ the measurements
@dataclass
class Growth:
    """what a prompt adds while it is read: state bytes per token (`slope`, None = unmeasured) and the prefill peak (`t_fixed` bytes, None =
    the static per-row guess; `t_key` bytes per key already read). explicit_piece: the rows of a measured peak of an explicit context"""
    slope: float | None = 0.0
    basis: str = "none grows"
    t_fixed: int | None = None
    t_key: float = 0.0
    t_basis: str = "static (explicit -c)"
    explicit_piece: int | None = None


def measure_growth(ctx: int, planned: bool, growing: list, modeled, chunk: int | None, big_chunk: int, *, probe, probe_rows, peak, peak_rows) -> Growth:
    """A planned context measures what a long prompt really needs: probe(piece, growing) -> (bytes/token, fixed transient, transient/key) | None,
    on pieces of probe_rows(piece) rows. An explicit context is never lowered: its growth is `modeled` from the pack geometry, and the one real
    prefill piece is measured (peak(peak_rows()) bytes) instead of keeping the static per-row guess in the room."""
    g = Growth()
    why = "probe skipped" if planned else "explicit -c"
    if planned:
        g.t_basis = f"static ({why})"
    if growing:
        g.slope, g.basis = None, f"not measured ({why})"
        if modeled:
            g.slope, g.basis = modeled, f"modeled from the pack geometry ({why}, checked by tools/bench_kv_buffers_mlx.py)"
    if planned:
        piece = max(512, min(int(chunk or big_chunk), ctx // 8))
        got = probe(piece, growing)
        piece = probe_rows(piece)
        if got is not None:
            g_tok, g.t_fixed, g.t_key = got
            g.t_basis = f"measured over {6 * piece} keys (slope kept above twice its standard error)"
            if growing:
                g.slope, g.basis = g_tok, f"measured over {6 * piece} tokens (pieces 2-6)"
    elif growing and chunk:
        try:
            piece = max(1, int(peak_rows()))
            got = peak(piece)
        except Exception:                                              # noqa: BLE001
            got = None
        if got is not None:
            g.t_fixed, g.explicit_piece = int(got), int(piece)
            g.t_basis = f"measured prefill peak for {piece} rows (explicit -c)"
    return g


@dataclass
class ContextPlan:
    ctx: int
    users: int | None
    limit: str
    room: int | None             # the bytes the sequence states may take
    pool: int                    # prefix-snapshot pool left next to them
    lane: int                    # one sequence's fixed buffers + its verify copy
    lane_need: int               # one sequence at `ctx`, growing states included
    pf_transient: int            # the prefill peak of the last piece of a full prompt
    pf_static: bool              # that peak is the static per-row guess


def plan_context(ctx: int, growth: Growth, *, planned: bool, free: int | None, cache: int, active: int | None, budget: int | None,
                 piece_bytes: int, margin: int, row_cache: int, copy: int, state_bytes: int, least_room: int = 0) -> ContextPlan:
    """the context and the sequences that fit once the weights are resident and one sequence state is allocated. piece_bytes: the static guess
    of one prefill piece, used when growth.t_fixed is None; budget: min(wired limit, RAM) (None: unknown); least_room: bytes the states may
    always take (a backend whose weights leave a free reading no meaning)"""
    t0 = int(piece_bytes if growth.t_fixed is None else growth.t_fixed)
    held = KB.plan_held(cache, t0, margin) + row_cache
    _, pool, room = room_for_states(free, held, budget, active, planned, copy)
    if room is not None:
        room = max(room, int(least_room))
    lane = int(state_bytes) + copy
    ctx, users, limit = after_load(ctx, room, growth.slope, lane, explicit=not planned, transient_per_token=growth.t_key)
    return ContextPlan(ctx, users, limit, room, pool, lane, lane + int((growth.slope or 0) * ctx), t0 + int(growth.t_key * ctx),
                       growth.t_fixed is None)


@dataclass
class BatchPlan:
    slots: int
    pf_full: bool                # lanes may read a prompt piece up to the full chunk while nobody decodes
    n_snaps: int
    snap_budget: int | None      # None = count-bounded only; bytes the retained snapshots may hold


def plan_batch(*, mode: str, can_batch: bool, req: int | None, measured: bool, free: int | None, active: int | None, cache: int | None,
               ram: int, lane_bytes: int | None, state_bytes: int, budget: int | None, pf_rows: int, full_rows: int, pf_plan: int | None,
               pf_static: bool, explicit_piece: int | None, measure, log, max_cap: int = CAP_DEFAULT, lane_room: int = 0) -> BatchPlan:
    """the batch slot count that fits unified memory, and what it leaves to the prefix snapshots. measured False = no device to read (slots from
    the request alone). pf_rows / full_rows = the batch prefill piece and the engine chunk; pf_plan = the planned prefill peak (pf_static: it is
    a static guess); measure(rows) -> the real peak of one piece (None: cannot run), asked only when the static per-row guess cuts slots or
    leaves no snapshot at all. lane_room: bytes the lanes may always take, never planned under (a backend whose weights leave a free reading no
    meaning: a GiB of it moved the count by several slots)."""
    if measured and budget is not None and free is not None and active is not None:   # lanes + snapshots stay under min(wired limit, RAM)
        free = min(int(free), max(0, int(budget) - int(active)))
    peak = [None]
    base_pf = max(1, int(pf_rows))

    def transient_for(meas, rows: int = base_pf):                  # measured peak scaled to the rows, a probed plan stays a floor
        return KB.scaled_transient(meas, rows, base_pf, pf_plan, pf_static)

    def plan(want, cap, rows: int = pf_rows):                      # the slot count that fits unified RAM with a rows-row transient
        return KB.plan_slots(want, free, lane_bytes, active_bytes=active or 0, cache_bytes=cache or 0, pf_chunk=rows, cap=cap,
                             transient=transient_for(peak[0], rows), ram_bytes=ram)

    sr = KB.slot_request(mode, can_batch, req, max_cap)
    slots = 1 if sr == 1 else (sr[0] if (not measured and sr[2]) else plan(sr[0], sr[1]))
    if req is not None and req > 1 and slots < req and mode != "off" and can_batch and measured and free is not None:
        # the static per-row transient can cut slots of a model whose real prefill peak is far lower: measure it once
        peak[0] = measure(pf_rows)
        if peak[0] is not None:
            want = req if mode != "on" else max(req, 2)
            slots = plan(want, max(max_cap, want) if mode == "on" else max_cap)
            log(f"measured prefill transient {peak[0] / GiB:.1f} GiB for {pf_rows} rows -> batch slots {slots}")
    if lane_room and lane_bytes and measured and sr != 1:
        slots = max(slots, min(req if req is not None else max_cap, KB.lane_fit(int(lane_room), lane_bytes)))
    if req is not None and req > 1 and slots < req and mode != "off":
        log(f"batch slots {slots} (requested {req}, capped by unified RAM)")
    elif slots > 1:
        log(f"batch slots {slots} (mode={mode}, plan counts a {pf_rows}-row prompt pass)")    # not the served pass: a wave reads up to its own (pf_chunk)
    if measured and free is not None:                              # the one line that audits the plan: every term, the margin rule, what free counts
        log("slot budget " + KB.slot_budget_note(free, active, cache, lane_bytes, state_bytes, transient_for(peak[0]), pf_rows, ram_bytes=ram))
    # while no lane decodes, batch lanes read their prompt in pieces up to the full chunk instead of pf_rows (a joiner prefill at 1024 rows
    # ran at ~330 tok/s). Taken only when the same slot count still fits with a full-chunk transient (a RAM rule, no switch): the transient
    # is one piece, the pieces' activations go with their arrays.
    full = max(1, int(full_rows))
    def _pf_full_for(n_slots: int) -> bool:
        if n_slots <= 1:
            return False
        if not measured or full <= pf_rows:
            return True
        return plan(n_slots, n_slots, full) >= n_slots

    pf_full = _pf_full_for(slots)
    snap = None
    if measured and free is not None:
        heavy = KB.is_heavy(active, ram)
        margin = KB.slot_margin(free)
        per_lane = lane_bytes or state_bytes or 0

        def snap_budget_for(n_slots: int, full_flag: bool) -> int:
            rows = full if full_flag else pf_rows
            transient = KB.snapshot_transient(peak[0], rows, pf_plan, explicit_piece, heavy, KB.CHUNK_ROW_BYTES, KB.HEAVY_ROW_BYTES,
                                              lambda mm: transient_for(mm, rows))
            return KB.snapshot_budget(free, cache, transient, margin, int(n_slots) * per_lane, SNAP_CAP)

        snap = snap_budget_for(slots, pf_full)
        if snap == 0 and peak[0] is None and can_batch:
            # the static per-row guess left no room for any snapshot, i.e. no prefix reuse at all (a 175 GB model on 256 GB: 8192 rows x
            # 10 MiB = 80 GiB guessed, agent replay reused 0 of every turn): measure the real peak once, as the slot plan does
            peak[0] = measure(pf_rows)
            if peak[0] is not None:
                snap = snap_budget_for(slots, pf_full)
                log(f"measured prefill transient {peak[0] / GiB:.1f} GiB for {pf_rows} rows -> snapshot budget {snap / GiB:.1f} GiB")
        if slots > CAP_DEFAULT and req is None and max_cap > CAP_DEFAULT:
            pf4 = _pf_full_for(CAP_DEFAULT)
            snap4 = snap_budget_for(CAP_DEFAULT, pf4)
            if snap4 > 0 and snap < int(SHARED_SNAP_KEEP * snap4):
                log(f"batch slots capped at {CAP_DEFAULT} ({slots} slots would cut snapshot budget {snap4 / GiB:.1f} -> {snap / GiB:.1f} GiB)")
                slots, pf_full, snap = CAP_DEFAULT, pf4, snap4
    if slots > 1:
        log(f"batch full-chunk cooperative prefill {'on' if pf_full else 'off'} (chunk {full})")
    return BatchPlan(slots, pf_full, KB.snapshot_count(slots, snap), snap)


# ------------------------------------------------------------------ the probe session a slot count is measured with
def probe_lengths(ctx: int) -> tuple[int, int] | None:
    """Choose (n1, n2) <= ctx as multiples of 256 (matching packed-KV page boundaries); None when ctx < 512."""
    if ctx < 512:
        return None
    n2 = min(2048, (int(ctx) // 256) * 256)
    n1 = max(256, ((n2 // 2) // 256) * 256)
    if n2 <= n1:
        return None
    return n1, n2


# ------------------------------------------------------------------ the prefill piece decided at load
LONG_CHUNK = 8192                                                  # the long-context layout (CED) reads pieces this long


def ram_chunk(ram: int, big: int) -> int:
    """the static prefill piece of a unified-memory machine: `big` on >= 128 GB (V1 kyojin-mac's long-context chunk; +10 % pf over 512 on Q27
    NVFP4 / Q4_K_M, lower or equal peak), 64 below. The load lowers it when the free memory says so (budget_chunk)."""
    return big if ram >= 128 * GiB else 64


def ram_chunk_stepped(ram: int, big: int) -> int:
    """the piece of a stepper without the load guard: `big` on >= 256 GB (ERNIE-5.5 served on an M5 Ultra 512 GB, ctx 40960: pf 8K 980 -> 1236
    tok/s, 32K 719 -> 1077, decode and peak RSS unchanged vs 512), the measured 512 on 128-255 GB (`big` unmeasured there: ~96 GB of weights), 64 below."""
    return big if ram >= 256 * GiB else 512 if ram >= 128 * GiB else 64


def budget_chunk(chunk: int, free_bytes, floor: int = 512, row_bytes: int = KB.CHUNK_ROW_BYTES) -> int:
    """the memory guard of a default chunk: the MemoryPlan rule shared with torch (engine.chunk.solo_chunk) over the halving
    ladder chunk..floor: the largest piece whose own transient fits the free memory measured after the load, the ladder's end
    when none does; the chunk as asked when free_bytes is None (not macOS / unreadable) or it is already <= floor"""
    chunk = int(chunk)
    if free_bytes is None:
        return chunk
    ladder, c = [], chunk
    while c > floor:
        ladder.append(c)
        c //= 2
    if not ladder:
        return chunk
    return solo_chunk(c, free_bytes, row_bytes, c * row_bytes, ladder)     # c * row_bytes: the ladder's last piece counts in the base


CHUNK_PROBE_ROWS = 1024                 # rows of the first probe piece (the second is 2x)
CHUNK_PROBE_SAFETY = 1.15               # the extrapolated prefill peak is budgeted 15 % higher
CHUNK_PROBE_SPREAD = 1.1                # two starts read one peak this far apart (the temporaries in flight depend on launch timing)
CHUNK_PROBE_NOISE = 256 * 2 ** 20       # below this first-piece delta the growth exponent is not read (linear assumed)


def probe_need(d1: int, d2: int, rows: int, chunk: int, safety: float = CHUNK_PROBE_SAFETY) -> int:
    """the prefill peak above the loaded baseline a `chunk`-row piece needs, from two measured pieces (rows -> d1, 2 rows -> d2 bytes), times
    safety: d(n) = a n + b n^2 through both points (linear transients + score tiles growing with rows^2, mixed exactly). b < 0 (a fixed overhead:
    d2 < 2 d1) -> linear through d2 (overestimates, safe side); a < 0 (d2 > 4 d1) -> pure quadratic through d2; d1 under the noise floor -> linear."""
    R, C = float(rows), float(chunk)
    d1, d2 = max(0.0, float(d1)), max(0.0, float(d2))
    if d1 < CHUNK_PROBE_NOISE or d2 <= 2 * d1:
        need = d2 * C / (2 * R)
    elif d2 >= 4 * d1:
        need = d2 * (C / (2 * R)) ** 2
    else:
        bq = (d2 - 2 * d1) / (2 * R * R)
        al = (4 * d1 - d2) / (2 * R)
        need = al * C + bq * C * C
    return int(need * safety)


def probe_chunk(chunk: int, free_bytes, run_rows, *, measure, rows: int, floor: int, margin: int, total_cap: int, cache_bytes: int | None = None):
    """the measured memory guard of a default chunk (replaces the static per-row constant when that one would cut the chunk): run_rows(n) prefills
    n fresh rows on a throwaway state; measure((rows, 2 rows), run_rows) -> (loaded baseline, peaks above it), which extrapolates the peak of a full
    chunk (probe_need); the chunk halves (down to floor) until it fits free_bytes - margin AND the absolute ceiling total_cap - base (loaded weights
    + chunk peak stay under the leakguard kill line). cache_bytes is only a probe trigger (a small buffer cache below the chunk working set probes
    even when free memory looks ample), never a cap. Returns (chunk, need_bytes_of_that_chunk, (d1, d2)); free_bytes and cache_bytes None: the
    chunk as asked, no probe."""
    chunk = int(chunk)
    if free_bytes is None and cache_bytes is None:
        return chunk, None, None
    base, deltas = measure((rows, 2 * rows), run_rows)
    room = 10 ** 30 if free_bytes is None else int(free_bytes) - int(margin)
    room = min(room, int(total_cap) - base)                        # absolute ceiling: base + chunk peak under the leakguard
    # the size asked for is taken only when the highest reading of another start would still fit, so a reading at the line cannot pick it on one
    # start and not on the next; a smaller one on the reading itself (the margin there would halve a chunk that does fit)
    asked = chunk
    while chunk > floor and probe_need(deltas[0], deltas[1], rows, chunk) * (CHUNK_PROBE_SPREAD if chunk == asked else 1) > room:
        chunk //= 2
    return chunk, probe_need(deltas[0], deltas[1], rows, chunk), tuple(deltas)


def bounded_chunk(chunk: int, need: int | None, deltas, rows: int, room: int | None, floor: int) -> tuple:
    """(chunk, need): the probed chunk halved while it is over `floor` rows and its prefill peak (probe_need of the measured `deltas`) does not fit
    `room` bytes; as it is when nothing was measured or `room` is None"""
    while room is not None and deltas and chunk > floor and need > room:
        chunk //= 2
        need = probe_need(deltas[0], deltas[1], rows, chunk)
    return chunk, need


def prefill_chunk(chunk: int, *, forced: bool, explicit: str | None, long_layout: bool, wide: bool, cache_bytes: int | None, free, row_bytes,
                  probe, probe_rows: int, log=print) -> tuple:
    """-> (chunk the states are built for, the piece the engine must feed or None). forced: the caller set the chunk (kept as it is); explicit:
    the caller's piece for the long layout; wide: light weights on a large machine read at least 2048 rows; free() / row_bytes(): the readings
    after the load; probe(chunk, free, cache_bytes | None) -> (chunk, need, deltas) measures the real peak (probe_chunk on the backend)."""
    if forced:
        return int(chunk), None
    eff = max(int(chunk), 2048) if wide else chunk
    if explicit:
        return int(explicit), int(explicit)
    if long_layout:                                                # the long layout wants long pieces (kyojin-mac autoconfig)
        eff = LONG_CHUNK
    if eff > 512:                                                  # the default long-context chunk: smaller when the memory after the load says so
        free_b = free()
        fit = budget_chunk(eff, free_b, row_bytes=row_bytes())
        tight = cache_bytes is not None and int(cache_bytes) < int(eff) * KB.CHUNK_ROW_BYTES
        if (tight if long_layout else (fit != eff or tight)) and probe_rows and free_b is not None:
            # the static rule would cut, or the buffer cache is below the chunk's working set: measure the real prefill peak
            cbytes = int(cache_bytes) if cache_bytes is not None else 0
            t0 = time.time()
            try:
                pfit, need, ds = probe(eff, free_b, cbytes if tight else None)
                log(f"chunk probe {probe_rows}/{2 * probe_rows} rows +{ds[0] / GiB:.2f}/+{ds[1] / GiB:.2f} GiB -> chunk {pfit} "
                    f"needs {(need or 0) / GiB:.1f} GiB of {(free_b or 0) / GiB:.1f} free, cache {cbytes / GiB:.1f} GiB (static rule {fit}, {time.time() - t0:.1f}s)")
                fit = pfit
            except Exception as exc:                               # noqa: BLE001  (the static rule stays)
                log(f"chunk probe failed ({type(exc).__name__}: {exc}); static rule {fit}")
        if long_layout and not tight:
            fit = eff                                              # the long layout keeps its piece unless the cache limit is below its working set
        if fit != eff:
            c_gb = (int(cache_bytes) if cache_bytes is not None else 0) / GiB
            log(f"prefill chunk {eff} -> {fit} (free {(free_b or 0) / GiB:.1f} GiB, cache {c_gb:.1f} GiB after the load)")
            eff = fit
    return eff, eff if long_layout else None


# ------------------------------------------------------------------ warm-up fit (graphs sized by the context)
class CtxOver(MemoryError):
    """the context plan's out-of-memory: one request at this context does not fit"""


def warm_fit(host, *, fit_ctx, need_gb, reserve_bytes, spill_margin) -> dict | None:
    """warm up at host.ctx; -> None when it warms, else the warm report (server/fit.startup_decision refuses or clamps). On an OOM the largest
    context that warms is searched first and the engine is left warmed at it. The backend's hooks on `host`: warmup(), _reset_session(),
    _kv_fit(n) (raise CtxOver), _warm_error(exc, oom), _set_ctx(n), _alloc(), _free(), _spill() -> spill(bytes) -> moved | None;
    host.ctx_plan is None when no state grows with the request. spill_margin() = bytes a spill keeps free for what loads later."""
    try:
        host.warmup()
        try:
            host._kv_fit(host.ctx)                             # the KV grows with the request: a context one request cannot reach does not fit
        except CtxOver:                                        # the session opened at load holds memory a fresh one does not (q35: 0.3 GiB):
            host._reset_session()                              # read again as a fit-search try does, so the context the search answers is
            host.warmup()                                      # the one a fresh start at it accepts (a fixed point)
            host._kv_fit(host.ctx)
        return None
    except Exception as exc:                                   # noqa: BLE001  (keep TEXT only: the exception's traceback holds the
        host.log("graph engine warm-up failed:\n" + traceback.format_exc())
        rep = host._warm_error(exc, is_oom(exc))               # frames of the failed reserve, i.e. the KV / graph memory it allocated, and
    host._reset_session()                                      # the fit search would then find nothing that fits)
    rep["free_gb"] = host._free()
    if not (rep["oom"] and host.warm_ids):
        return rep
    full, pts, tries = host.ctx, [], [0]

    def attempt(n):                                            # each try starts from a fresh session: a size that warmed before must not
        host._set_ctx(n)                                       # hold its graphs / rows while a larger one is tried (that would under-fit)
        tries[0] += 1
        host._reset_session()
        try:
            host.warmup()
            host._kv_fit(n)
        except Exception:
            host._reset_session()
            raise
        pts.append((n, host._alloc()))
    t0 = time.time()
    try:
        rep["fit"] = fit_ctx(attempt, full, log=host.log)
    except Exception as exc:                                   # noqa: BLE001  (a non-OOM error in a try, or the final re-warm failed:
        host.log("graph engine: ctx fit search failed:\n" + traceback.format_exc())   # refused at start-up, never a dead thread)
        rep.update(oom=False, fit=None, error="fit search failed: " + host._warm_error(exc, False)["error"])
    if rep["fit"] and rep["fit"] < full and _spill_for(host, full, pts, rep["fit"], attempt, reserve_bytes, spill_margin):
        return None
    if rep["fit"] and host.ctx_plan is None:                   # no row-growing KV (_kv_fit kept the reserve already): warm-up does not build the
        try:                                                   # prefill transients nor the lazily created buffers (lm_head, scratch): give them
            res = reserve_bytes()                              # the reserve back from the warmed allocation
            gp = [q for q in pts if q[1] is not None]
            lo_p, hi_p = (min(gp), max(gp)) if gp else (None, None)
            slope = (hi_p[1] - lo_p[1]) / max(1, hi_p[0] - lo_p[0]) if len(gp) > 1 and res > 0 else 0
            drop = int(-(-res // slope) // 1024 + 1) * 1024 if slope > 0 and res > 0 else 0
            if drop and rep["fit"] - drop >= 1024:
                attempt(rep["fit"] - drop)
                host.log(f"ctx fit: {rep['fit']} -> {rep['fit'] - drop} (prefill reserve {res / GiB:.1f} GiB)")
                rep["fit"] -= drop
        except Exception as exc:                               # noqa: BLE001
            host.log(f"ctx fit: reserve step failed ({type(exc).__name__}); keeping {rep['fit']}")
            host._set_ctx(rep["fit"])
            host._reset_session()
            host.warmup()
    rep["search_s"], rep["tries"] = time.time() - t0, tries[0]
    rep["need_gb"] = need_gb(pts, full)
    if rep["fit"] is None:
        host._set_ctx(full)
    return rep


def _spill_for(host, full, pts, fit, attempt, reserve_bytes, spill_margin) -> bool:
    """The requested context does not fit next to the device-resident routed experts: move experts to pinned host memory (the backend's
    spill) instead of cutting the context. Shortfall measured from the fit search (KV bytes per context token x the missing context)
    + the prefill reserve + the drafter's pool margin when speculation is on; one more GiB per retry if the warm-up still runs out.
    True = warmed at `full`; False = nothing to spill or still short (the engine is left warmed at `fit`)."""
    spill = host._spill()
    gp = sorted(q for q in pts if q[1] is not None)
    if spill is None or len(gp) < 2 or gp[-1][0] == gp[0][0]:
        return False
    slope = (gp[-1][1] - gp[0][1]) / (gp[-1][0] - gp[0][0])
    short = int(max(0.0, slope) * (full - fit) + reserve_bytes() + spill_margin())
    moved = 0
    for _ in range(4):
        got = spill(short)
        if got <= 0:
            break
        moved += got
        try:
            attempt(full)
            host.log(f"ctx fit: {full} warms after {moved / GiB:.2f} GiB of routed experts moved to host memory")
            return True
        except Exception as exc:                                   # noqa: BLE001
            if not is_oom(exc):
                raise
            short = GiB
    if moved:
        attempt(fit)
    return False
