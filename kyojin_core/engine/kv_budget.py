# SPDX-License-Identifier: MIT
"""KV budget of a machine from its fixed terms (WP A4). Extracted from kyojin_mlx.serve.engine (d1288543); the device is read through kyojin_core.device, no mlx import."""
from __future__ import annotations

import ctypes
import os

from kyojin_core import device as DEV
from kyojin_core._meminfo import read_meminfo
from kyojin_core.engine.runtime_iface import get_runtime

GIB = 2 ** 30
MIB = 2 ** 20


def fmt_gib(v) -> str:
    """the ONE GiB display of a byte count (one decimal; "n/a" for None)"""
    return "n/a" if v is None else f"{int(v) / GIB:.1f}"


def remaining_bytes(free, *deductions):
    """the ONE "free minus what is already spoken for" rule of every admission / slot / snapshot / fit budget: int(free) - sum of the deductions (None = 0);
    None when free is None. Callers keep their own clamping."""
    return None if free is None else int(free) - sum(int(d or 0) for d in deductions)


class _VmStat64(ctypes.Structure):
    """<mach/vm_statistics.h> vm_statistics64"""
    _fields_ = ([(n, ctypes.c_uint32) for n in ("free", "active", "inactive", "wire")]
                + [(n, ctypes.c_uint64) for n in ("zero_fill", "reactivations", "pageins", "pageouts", "faults", "cow_faults", "lookups", "hits", "purges")]
                + [(n, ctypes.c_uint32) for n in ("purgeable", "speculative")]
                + [(n, ctypes.c_uint64) for n in ("decompressions", "compressions", "swapins", "swapouts")]
                + [(n, ctypes.c_uint32) for n in ("compressor", "throttled", "external", "internal")]
                + [("uncompressed_in_compressor", ctypes.c_uint64)])


_HOST_VM_INFO64 = 4
_MACH: list = []                       # (libSystem, host port, page bytes): mach_host_self() takes a port right per call, so once


def _mach_counts():
    """(the machine's vm_statistics64 counts, page bytes) from host_statistics64 (what `vm_stat` prints, without starting a process); raises when the call fails"""
    if not _MACH:
        lib = ctypes.CDLL("/usr/lib/libSystem.B.dylib")
        lib.mach_host_self.restype = ctypes.c_uint32
        lib.host_statistics64.argtypes = [ctypes.c_uint32, ctypes.c_int, ctypes.c_void_p, ctypes.POINTER(ctypes.c_uint32)]
        _MACH.append((lib, lib.mach_host_self(), os.sysconf("SC_PAGE_SIZE")))
    lib, host, page = _MACH[0]
    st = _VmStat64()
    count = ctypes.c_uint32(ctypes.sizeof(st) // 4)
    if (rc := lib.host_statistics64(host, _HOST_VM_INFO64, ctypes.byref(st), ctypes.byref(count))) != 0:
        raise OSError(f"host_statistics64: kern_return {rc}")
    return st, page


def mach_vm_stat() -> dict:
    """macOS memory in bytes a process can take, by source"""
    st, page = _mach_counts()
    return {"free": (st.free - st.speculative) * page, "file_cache": st.external * page, "purgeable": st.purgeable * page}


def reclaimable_parts() -> dict | None:
    """What a process can still take without pushing anonymous memory out, in bytes, by source: the ONE reading every backend's slot / context / admission
    budget starts from (a torch engine's host side included). macOS (host_statistics64): free + file-backed pages (clean cache the kernel gives back on demand, the
    active ones too: a download or a model read leaves most of its cache ACTIVE, which `inactive` alone missed) + purgeable. Linux: MemAvailable (free + reclaimable page cache + slab). None when unreadable."""
    import sys
    try:
        if sys.platform == "darwin":
            return mach_vm_stat()
        if sys.platform.startswith("linux"):
            return {"free": read_meminfo()["MemAvailable"], "file_cache": 0, "purgeable": 0}
    except Exception: pass
    return None


def wired_bytes() -> int | None:
    """memory the whole machine holds wired (the OS and every process, a unified device's buffers included); None where it cannot be read (not macOS)"""
    import sys
    if sys.platform != "darwin":
        return None
    try:
        st, page = _mach_counts()
    except Exception:  # noqa: BLE001
        return None
    return st.wire * page


def reclaimable_bytes() -> int | None:
    p = reclaimable_parts()
    return None if p is None else sum(p.values())


def free_unified_bytes(device_lib=None) -> int | None:
    """Memory a process can still take on this machine (`reclaimable_parts`), at most the GPU working-set room (recommended working set minus what the
    device holds: `device_lib` when given, else kyojin_core.device). None when it cannot be read."""
    room = reclaimable_bytes()
    if room is None:
        return None
    try:
        if device_lib is not None:
            rt = get_runtime("mlx")
            info = rt.device_info()
            ws, held = int(info.get("max_recommended_working_set_size", 0) or 0), int(rt.active_bytes())
        else:
            ws, held = int(DEV.get().info()["max_recommended_working_set_size"]), DEV.get().active_bytes()
        if ws > 0:
            room = min(room, ws - held)
    except Exception: pass
    return max(room, 0)


def physical_ram_bytes() -> int | None:
    """the machine's RAM in bytes (None when the OS does not say): the ONE reading of every budget / guard"""
    try:
        return int(os.sysconf("SC_PAGE_SIZE")) * int(os.sysconf("SC_PHYS_PAGES"))
    except (ValueError, OSError, AttributeError):
        return None


def reclaimable_pct() -> int | None:
    """reclaimable memory as a percentage of the RAM (the wait a server start does before it loads: `python -m kyojin_core.engine.kv_budget`)"""
    r, ram = reclaimable_bytes(), physical_ram_bytes()
    return None if r is None or not ram else int(100 * r / ram)


def admit_margin(unified: bool, row_bytes: float, mix_rows: int, base: float = 0) -> float:
    """bytes kept free for activations / graph pools when admitting a request: 4 GiB on a unified-memory APU, 1 GiB on a discrete device, never
    under the measured activations of one mixed step at the full row budget (1 GiB < 512 rows x 2.7 MiB on Inkling 2);
    base = the part of them that does not grow with the rows (engine/tick.peak_line)"""
    return max((4096 if unified else 1024) * MIB, float(row_bytes) * mix_rows + base)


BURST_WINDOW_S = 1.25                               # an OOM guard predicts from the fall of free memory over about the last second
BURST_MIN = 512 * MIB                               # an admission that takes less is never paced


class BurstPacer:
    """paces admissions on unified memory by what they take. A wave of followers released together copies a large state each, back to back, and
    their first step allocates on top: an OOM guard that predicts free memory from its fall rate kills the server with gigabytes still free.
    While free memory cannot take the whole waiting wave at once (all of it taken, and predicted to fall as much again, leaving `floor`), one
    admission per window: the steps run in between. Nothing ever waits longer than the window."""

    def __init__(self) -> None:
        self.last = (0.0, 0.0)                      # (end time, bytes taken) of the last admission

    def admitted(self, before: float, after: float, now: float) -> None:
        self.last = (now, max(0.0, before - after))

    def hold(self, free: float, floor: float, waiting: int, now: float) -> bool:
        end, cost = self.last
        return cost >= BURST_MIN and now - end < BURST_WINDOW_S and free - 2 * waiting * cost < floor


def admit_demand(per: float, fixed: float, dper: float, spec_head: bool, new_want: int, active: list, marks: float = 0) -> tuple:
    """-> (kv, hard, need, owed_fix) bytes a queued request adds to the live ones (one rule for every engine; the backend measures the inputs).
    per / dper = KV bytes per row of a trunk / drafter session, fixed = preallocated per-session state (MLA, SWA pool, recurrent, rings),
    new_want = rows the new request will hold, active = [(want_rows, cap_rows, fixed_cap, dr_cap, has_drafter)] of the running requests.
    marks = bytes the prefix marks of all of them still take (counted in kv: a request allocates them whatever session it goes on from),
    hard = KV still to come + fixed state of the queued request and of the unallocated active slots; need = hard + what a prefix snapshot of the fixed
    state takes beyond the marks (decides when kept sessions / the idle solo go)"""
    kv = marks + per * new_want + sum(per * max(0, w - c) for w, c, _, _, _ in active)
    if dper > 0:
        if spec_head:
            kv += dper * new_want
        kv += sum(dper * max(0, w - dc) for w, _, _, dc, has in active if has or dc > 0)
    owed_fix = sum(max(0, fixed - fc) for _, _, fc, _, _ in active)
    hard = kv + fixed + owed_fix
    return kv, hard, hard + max(0, fixed - marks), owed_fix


class NoRoom:
    """admit_ladder's `ops` of an engine with nothing to evict for a queued request: `free` of the units `need` is counted in, `running` = requests in flight"""

    def __init__(self, free: float, running) -> None:
        self.free = self.dev_free = lambda: free
        self.running = lambda: running
        self.kept = self.cached = lambda: 0
        self.solo_over = lambda margin: False
        self.evict_one = lambda spare: False
        self.flush = lambda: None
        self.drop_spec = None
        self.note = self.trace = lambda *a: None


def admit_ladder(need: float, kv: float, hard: float, fixed: float, owed_fix: float, margin: float, ops) -> bool:
    """the ONE admission ladder once the demand is known (the backend answers `ops`): fits -> admit; else spare the kept sessions the request continues
    (continued in place: only the KV it does not hold yet; cloned: all its KV and its own fixed state), evict the others oldest first, then the holders but the best one, drop them all, reset the idle solo session, drop captured spec graphs / flush a fragmented allocator
    cache; the queue head waits only when hard demand does not fit while others run (alone it runs anyway). `ops`: free() / dev_free() / cached() bytes,
    evict (False: admit only what fits without evicting anything), reclaimable() -> bytes evicting everything kept would free, None = unknown,
    kept() count, spare() ids to protect (best source first), in_place() -> bool (the request goes on in the kept session itself, no new state), held() -> KV bytes that session already holds (optional), evict_one(spare) -> bool (False: nothing to evict), drop_kept(), solo_over(margin) -> bool (idle single
    session holding bytes), reset_solo(), flush(), optional drop_spec() (free spec graphs + reclaim dead), running() -> bool, note(key), trace(key, dict). Returns True to admit."""
    mib = lambda v: round(v / MIB)
    evict = bool(getattr(ops, "evict", True))
    flushed = False
    drop_spec = getattr(ops, "drop_spec", None)
    spec_dropped = False

    def flush():
        nonlocal flushed
        ops.flush()
        flushed = True

    def avail():
        return ops.dev_free() if (flushed and ops.cached() > 0) else ops.free()

    def fits(want: float) -> bool:
        if want > avail() - margin:
            return False
        if not flushed and ops.cached() > 0 and ops.dev_free() < want + margin:
            if not evict:                                                           # read-only backfill probe: never flush or trust unverified cached
                return False
            flush()
            return want <= avail() - margin
        return True

    def try_drop_spec() -> bool:
        nonlocal spec_dropped, flushed
        if drop_spec is None or spec_dropped:
            return False
        spec_dropped = True
        drop_spec()
        flushed = True
        ops.note("admit_vram_drop_spec")
        return True

    if fits(need):
        return True
    if ops.kept():
        ops.trace("admit_vram_last", {"need_mib": mib(need), "kv_mib": mib(kv), "fixed_mib": mib(fixed), "owed_fix_mib": mib(owed_fix), "free_mib": mib(avail()), "margin_mib": mib(margin), "kept": ops.kept()})
        keep = list(ops.spare())                                                    # the holders of the request's prefix, best source first
        if keep and ops.in_place():
            reuse = max(0, kv - getattr(ops, "held", lambda: 0)()) + owed_fix        # the rows it holds are not asked for again
        else:
            reuse = kv + owed_fix + (fixed if keep else 0)                          # a clone leaves the kept session and allocates its own fixed state
        if keep and fits(reuse):
            ops.note("admit_vram_reuse_kept")
            return True
        if not evict:
            return fits(hard)
        reclaimable = getattr(ops, "reclaimable", lambda: None)
        got = reclaimable()                                                         # dry run: nothing is given up for a request that still waits
        want = min(hard, reuse if keep else hard)
        if got is not None and ops.running():
            # Verify cached (phantom graph-pool cache must not cause useless kept eviction) and reclaim dead cycles before evicting or giving up.
            short_dev = ops.cached() > 0 and want > ops.dev_free() + got - margin
            if not flushed and (short_dev or want > avail() + got - margin):
                flush()
                if fits(need):
                    return True
                if keep and fits(reuse):
                    ops.note("admit_vram_reuse_kept")
                    return True
                got = reclaimable()
            if got is not None and want > avail() + got - margin and try_drop_spec():     # graphs are no kept session: they go before the queue is left to wait
                if fits(need):
                    return True
                if keep and fits(reuse):
                    ops.note("admit_vram_reuse_kept")
                    return True
                got = reclaimable()
            if got is not None and want > avail() + got - margin:
                ops.note("admit_vram_evict_useless")
                return False
        for spare in (set(keep), set(keep[:1])):                                    # every holder first; the other holders go only if that is short
            while spare and ops.kept() and not fits(need) and not fits(reuse):
                if not ops.evict_one(spare):
                    break
                flush()
                ops.note("admit_vram_drop_one")
            if spare and fits(reuse):                                               # the others made room: the source of the prefix stays
                ops.note("admit_vram_reuse_kept")
                return True
        while not keep and ops.kept() and not fits(need) and ops.evict_one(set()):  # no holder: the oldest go, only as many as the request needs
            flush()
            ops.note("admit_vram_drop_one")
        if not fits(need) and ops.kept():
            ops.drop_kept()
            flush()
            ops.note("admit_vram_drop_kept")
        if fits(need):
            return True
    if not evict:
        return fits(hard)
    if ops.solo_over(margin):
        ops.reset_solo()
        flush()
        ops.note("admit_vram_reset_solo")
        if fits(need):
            return True
    if not fits(hard) and try_drop_spec():
        if fits(need):
            return True
    if not flushed and ops.dev_free() < margin and ops.cached() > (64 * MIB):
        flush()
    if fits(hard) or not ops.running():
        return True
    ops.trace("admit_hold_last", {"hard_mib": mib(hard), "kv_mib": mib(kv), "fixed_mib": mib(fixed), "owed_fix_mib": mib(owed_fix), "free_mib": mib(avail()), "margin_mib": mib(margin), "act": ops.running()})
    return False


class RefusalHold:
    """when a queued request refused for device memory is worth asking again. The ladder is not free (it walks every session and may flush the
    allocator cache) and a serve loop asks before every step, so lanes that decode pay for each refusal. A refusal stands while its `key` (what the
    demand is made of: the request, what it and the running ones still owe, the kept sessions) is the same and the memory is not above the most seen
    at its refusals (the most: the up and down of a decode step is not freed memory); else after a backoff (FIRST, doubled up to MAX), for what neither shows."""
    FIRST, MAX, KEEP = 0.5, 2.0, 16

    def __init__(self) -> None:
        self.seen: dict = {}                        # key -> (most bytes seen, asked again at, delay)

    def holds(self, key, free: float, now: float) -> bool:
        got = self.seen.get(key)
        return got is not None and free <= got[0] and now < got[1]

    def refused(self, key, free: float, now: float) -> None:
        got = self.seen.pop(key, None)
        delay = self.FIRST if got is None else min(self.MAX, 2 * got[2])
        self.seen[key] = (free if got is None else max(free, got[0]), now + delay, delay)
        while len(self.seen) > self.KEEP:           # oldest refusal first
            del self.seen[next(iter(self.seen))]


def admit_unmeasured(per: float, fixed: float, row_bytes: float, fresh: bool):
    """admission before the measures exist: None = they do (ask admit_bytes); else admit while no running request is still unread (`fresh`),
    one at a time, so that its first step gives them"""
    if (per <= 0 and fixed <= 0) or (fresh and row_bytes <= 0):
        return not fresh
    return None


def admit_bytes(per: float, fixed: float, dper: float, spec_head: bool, new_want: int, active: list, *, row_bytes: float, mix_rows: int, base_bytes: float = 0,
                unified: bool = False, dev_free, ops, marks: float = 0) -> bool:
    """admission of a queued request against device memory: admit_demand (bytes needed), admit_margin (reserve for discrete vs shared-memory devices),
    admit_ladder (evict, admit or queue). The backend passes `unified` (runtime.shares_host_memory()), `dev_free(unified)` bytes, and `ops`
    (admit_ladder's, without free / dev_free / held; `ops.asked` = (need, margin) of this request; optional held_kv() -> (trunk, drafter) KV bytes)."""
    kv, hard, need, owed_fix = admit_demand(per, fixed, dper, spec_head, new_want, active, marks)
    ops.dev_free = lambda: dev_free(unified)
    ops.free = lambda: ops.dev_free() + ops.cached()
    margin = admit_margin(unified, row_bytes, mix_rows, base_bytes)
    ops.asked = need, margin

    def held():                                                   # no more than this request's own share of `kv`: a longer chat pays nothing for the others
        trunk, draft = getattr(ops, "held_kv", lambda: (0, 0))()
        return min(trunk, per * new_want) + (min(draft, dper * new_want) if spec_head else 0)
    ops.held = held
    return admit_ladder(need, kv, hard, fixed, owed_fix, margin, ops)


def slot_request(mode: str, can_batch: bool, req, max_cap: int = 4):
    """the ONE rule for the batch slot count before the RAM plan: -> 1 (no batching) | (want, cap, needs_mem). mode off / a stepper that cannot rebuild / an
    explicit single slot outside mode on -> 1; mode on: at least 2 lanes (needs_mem: the RAM plan runs only when the device memory is measurable); auto: the explicit
    request (RAM-capped) or the auto fit up to max_cap"""
    if mode == "off" or not can_batch or (mode != "on" and req == 1):
        return 1
    if mode == "on":
        want = req if (req is not None and req > 1) else max(2, max_cap)
        return want, max(max_cap, want), True
    return req, max_cap, False


def snapshot_transient(measured, rows: int, pf_plan, explicit_piece, heavy: bool, chunk_row_bytes: int, heavy_row_bytes: int, scale) -> int:
    """the prefill transient a snapshot budget leaves room for: the measured peak scaled to `rows` (`scale(measured)`), else the explicit-piece plan scaled
    to the rows, else a static per-row guess (heavy weights: the larger one) never under the planned peak"""
    if measured is not None:
        return scale(measured)
    if pf_plan is not None and explicit_piece:
        return int(pf_plan) * rows // max(1, int(explicit_piece))
    return max(rows * (heavy_row_bytes if heavy else chunk_row_bytes), int(pf_plan or 0))


def scaled_transient(meas, rows: int, base_rows: int, planned, static: bool):
    """prefill transient bytes for `rows` rows: the measured peak (taken at base_rows) scaled to the rows replaces a static per-row guess;
    a probed per-key plan stays a floor unless the plan itself is static. meas None -> the plan (None when there is none)"""
    rows = max(1, int(rows))
    if meas is None:
        return None if planned is None else int(planned)
    m = int(meas) * rows // max(1, int(base_rows))
    if planned is None or static:
        return m
    return max(int(planned), m)


def snapshot_budget(free: int, cache: int, transient: int, margin: int, lane_reserved: int, cap: int) -> int:
    """bytes the prefix-cache snapshots may hold: half of what is left after the fixed terms (plan_held) and the lanes' own states, never above cap"""
    return min(int(cap), max(0, remaining_bytes(free, plan_held(cache, transient, margin), lane_reserved) // 2))


SNAP_ENTRIES = 256                                                           # bookkeeping bound of a byte-budgeted snapshot pool


def snapshot_count(slots: int, budget, floor: int = 8) -> int:
    """how many snapshot entries to keep. No byte budget: max(floor, 2 x slots). With one, SNAP_ENTRIES: the pool bills the real bytes of every
    entry, so the budget alone bounds how many conversations keep their prefix. (A count derived from a full-capacity lane kept 8 entries of
    26-110 MB under a 644 MB budget: 10 agent sessions evicted each other and re-read their history every turn.)"""
    n = max(int(floor), int(slots) * 2)
    return n if budget is None else max(n, SNAP_ENTRIES)


# transient prefill memory budgeted per chunk row, the weights-fill-most-of-RAM variant (GLM-5.3 FP4 on a 256 GB Mac: 7.5 MiB measured, linear in the chunk), and the slot-plan margins
CHUNK_ROW_BYTES = 2 * MIB
HEAVY_ROW_BYTES = 10 * MIB
HEAVY_WEIGHTS_FRAC = 0.6
SLOT_HEADROOM_FRAC = 0.05                                                    # was 0.15 of a free figure that missed the file cache; the floor below is the margin up to 160 GiB reclaimable
SLOT_MARGIN_MIN = 8 * GIB                                                # bytes kept for macOS / the compressor / the allocator's burst above the plan (leakguard's own cap sits above it)


def slot_margin(free_bytes) -> int:
    """the ONE margin of the slot / snapshot plan: max(8 GiB, 5 % of the reclaimable memory)"""
    return max(SLOT_MARGIN_MIN, int(int(free_bytes) * SLOT_HEADROOM_FRAC))


def is_heavy(active_bytes, ram_bytes) -> bool:
    """the weights fill most of the RAM (GLM / ERNIE / DS4.1): the larger static per-row transient applies"""
    ram = int(ram_bytes or 0)
    return bool(active_bytes and ram and active_bytes > HEAVY_WEIGHTS_FRAC * ram)


def plan_held(cache_bytes, transient, margin) -> int:
    """the ONE sum of a plan's fixed terms. The allocator cache and the prefill transient are largely the same buffers (a piece allocates out of
    the cache and gives its buffers back to it): the larger one + the margin, never less than both stacked (a cache full of other sizes then eats
    into the margin, never past `free`). Summing all three left no room for 0.3 GiB lanes next to 198 GiB of weights with 23 GiB free."""
    c, t = int(cache_bytes or 0), int(transient or 0)
    return max(c, t) + max(int(margin or 0), min(c, t))


def slot_plan_terms(free_bytes, cache_bytes, pf_chunk, transient, heavy: bool, margin=None):
    """-> (transient, margin, usable) bytes of the slot plan, the ONE place its terms are subtracted (plan_slots and slot_budget_note read it);
    transient None = the static per-row guess; margin None = slot_margin; margin / usable None when free_bytes is None"""
    tr = int(pf_chunk) * (HEAVY_ROW_BYTES if heavy else CHUNK_ROW_BYTES) if transient is None else int(transient)
    margin = None if free_bytes is None else slot_margin(free_bytes) if margin is None else int(margin)
    return tr, margin, remaining_bytes(free_bytes, plan_held(cache_bytes, tr, margin))


def lane_fit(usable: int, lane_bytes: int) -> int:
    """K + 1 <= usable // lane_bytes: one lane of headroom (engine.st / active snapshot) beside the K batch lanes -> K"""
    return int(usable) // int(lane_bytes) - 1


def plan_slots(
    requested: int | None,
    free_bytes: int | None,
    lane_bytes: int | None,
    *,
    active_bytes: int = 0,
    ram_bytes: int | None = None,
    cache_bytes: int = 0,
    pf_chunk: int = 1024,
    cap: int = 4,
    heavy: bool | None = None,
    transient: int | None = None,
    margin: int | None = None,
) -> int:
    """RAM-safe batch slot count (1 = serial only, >=2 = continuous batching).
    Never OOMs heavy models (GLM / ERNIE / DS4.1): subtracts buffer cache, transient prefill, and headroom margin from `free_bytes`,
    and reserves 1 extra lane for engine.st / snapshot headroom (K + 1 lanes fit in usable RAM)."""
    if requested is not None and int(requested) <= 1:
        return 1
    ram = int(ram_bytes or 0)
    heavy = is_heavy(active_bytes, ram_bytes) if heavy is None else heavy
    max_k = max(1, int(requested)) if requested is not None else max(1, int(cap))
    if free_bytes is None:
        return max_k if (requested is not None and not heavy) else 1
    if lane_bytes is None or lane_bytes <= 0:
        if heavy:
            return 1
        if requested is None or free_bytes < 32 * GIB:
            return 1
        lane_bytes = max(4 * GIB, int(ram * 0.05))
    _, _, usable = slot_plan_terms(free_bytes, cache_bytes, pf_chunk, transient, heavy, margin)   # transient: measured prefill peak above the loaded state (replaces the static per-row guess)
    if usable <= 0:
        return 1
    fit = lane_fit(usable, lane_bytes)
    return max(1, min(max_k, int(fit)))


ROW_CACHE_ENV = "KYOJIN_ROW_CACHE_MB"
ROW_CACHE_DEFAULT_BYTES = 448 * MIB
ROW_CACHE_MAX_BYTES = 4 * GIB


def row_cache_budget_bytes(free_bytes: int | None = None, env=None) -> int:
    """Dynamic app-level row-cache RAM budget (MLX, CUDA, ROCm) in bytes.

    Honors KYOJIN_ROW_CACHE_MB (from `env` mapping when given, else `os.environ`) when set;
    otherwise scales the 448 MiB floor up to min(4 GiB, int(0.10 * free_bytes)), falling back
    to 448 MiB when free RAM is unavailable or non-positive.
    """
    src = os.environ if env is None else env
    raw = src.get(ROW_CACHE_ENV)
    if raw is not None and str(raw).strip() != "":
        try:
            return max(0, int(float(raw) * MIB))
        except (TypeError, ValueError): pass
    if free_bytes is None or int(free_bytes) <= 0:
        return ROW_CACHE_DEFAULT_BYTES
    return max(ROW_CACHE_DEFAULT_BYTES, min(ROW_CACHE_MAX_BYTES, int(0.10 * int(free_bytes))))


def slot_budget_note(free_bytes, active_bytes, cache_bytes, lane_bytes, measured_state_bytes, transient, pf_chunk, *, heavy: bool | None = None, ram_bytes: int | None = None) -> str:
    """one line with every term plan_slots subtracts (GiB), so a capped slot count can be audited from the server log"""
    g = fmt_gib
    heavy = is_heavy(active_bytes, ram_bytes) if heavy is None else heavy
    tr, margin, usable = slot_plan_terms(free_bytes, cache_bytes, pf_chunk, transient, heavy)
    fit = None if (usable is None or not lane_bytes) else lane_fit(usable, lane_bytes)
    return (f"free {g(free_bytes)} GiB (reclaimable memory = free + file cache + purgeable capped by the working-set room; weights that fill a unified machine: the wired limit less what is wired), active {g(active_bytes)}, cache {g(cache_bytes)}, transient {g(tr)}"
            f"{'' if transient is not None else ' (static guess)'}, margin {g(margin)} (max of 8 GiB and 5 % of free), held {g(plan_held(cache_bytes, tr, margin or 0))} (cache and transient share buffers), usable {g(usable)}, lane {g(lane_bytes)} "
            f"(measured state {g(measured_state_bytes)}), fit K+1 -> {fit if fit is not None else 'n/a'}")


if __name__ == "__main__":                                                   # reclaimable percentage of the RAM, for a start script's wait (-1 = unreadable)
    _p = reclaimable_pct()
    print(-1 if _p is None else _p)
