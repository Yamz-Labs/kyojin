# SPDX-License-Identifier: MIT
"""VRAM admission, session/drafter memory accounting, and mixed-step transient memory guard for BatchGraphEngine.

All torch imports are lazy so this module can be imported and tested without torch installed.
"""
from __future__ import annotations

import gc
import sys
import traceback

from kyojin_core._meminfo import host_mem as host_mem_info   # unified-memory APUs: GTT can overcommit into swap
from kyojin_core.engine.decode_plan import snap_state
from kyojin_core.engine.graph_decode_ops import rollback
from kyojin_core.engine.lanes import is_oom
from kyojin_core.engine.pick import mark_picks
from kyojin_core.engine.runtime_iface import get_runtime
from kyojin_core.engine.tick import peak_line, row_cap, step_peak
from kyojin_core.kv import window_rows

VRAM_ROW_MARGIN_BYTES = 768 * 2 ** 20


def _rt():
    return get_runtime("torch")                                        # BatchGraphEngine serves the torch backends (CUDA / ROCm)


def cached_bytes() -> int:
    """CUDA allocator cache: reserved - allocated (held by torch, not by a tensor)."""
    return _rt().cache_bytes()


def session_drafter(sess):
    """Return the drafter attached to a pool session (its active slot drafter or its GraphSpec's head), or None."""
    if not sess:
        return None
    gs = sess.get("gspec")
    return sess.get("dr") or (gs.disk_drafter() if gs is not None else None)


def session_kv_rows(sess):
    """(bytes per KV row, KV rows allocated, fixed bytes) of a pool session.

    Growing stores are those of spec/state_iface.growth_of; every other non-record state tensor (recurrent / conv state, rings,
    a windowed store) is fixed. The window layers that started live are window_kv's. Rows allocated are those of the
    position-addressed stores (a pooled index rounds its capacity differently). Verify history rows are not counted: a session
    that arrives allocates one row, a slot arena holds the rows of the sessions in it, and a per-set verify sizes its own arming.
    """
    from kyojin_core.spec.state_iface import growth_of, rec_keys, store_rows

    is_tensor = _rt().owns_array
    per, cap, pooled, fixed = 0.0, 0, 0, 0
    ex = (sess or {}).get("ex")
    for st in (ex.state if ex is not None else {}).values():
        if not isinstance(st, dict) or window_rows.held(st)[1]:
            continue
        recs = rec_keys(st)
        got_per, rows, bound, keys = store_rows(st)
        if bound is None and keys:
            per += got_per
            if growth_of(st)[2] == 1:
                cap = max(cap, rows)
            else:
                pooled = max(pooled, rows)
        else:
            keys = ()
        for k, t in st.items():
            if not is_tensor(t) or k in keys or k in recs:
                continue
            n = t.numel() * t.element_size()
            if k == "rec" and "_K" in st and t.dim() > 1 and int(t.shape[1]) > 1:
                n //= int(t.shape[1])
            fixed += n
    return per, cap or pooled, fixed


def window_kv(sess):
    """(bytes per row, rows held, window) of a session's window layers on the live store of kv/window_rows, rings they became included"""
    ex = (sess or {}).get("ex")
    got = [h for h in (window_rows.held(st) for st in (ex.state if ex is not None else {}).values() if isinstance(st, dict)) if h[1]]
    return sum(h[0] for h in got), max((h[1] for h in got), default=0), max((h[2] for h in got), default=0)


def drafter_kv(sess):
    """(bytes per KV row, KV rows allocated) of a session's attached drafter (0.0, 0 if none / no KV)."""
    dr = session_drafter(sess)
    if dr is None:
        return 0.0, 0
    f = getattr(dr, "kv_bytes_per_token", None)                        # undeclared (a head on fixed rings, a copy drafter): nothing that grows
    per = float(f() or 0) if f is not None else 0.0
    cap = int(dr.kv_rows() or 0) if per > 0 else 0
    return per, cap


def drafter_fixed(sess) -> int:
    """bytes of context a session's drafter holds whatever its length (a block head's rings, allocated whole when the slot is armed)"""
    f = getattr(session_drafter(sess), "context_bytes", None)
    return int(f()) if f is not None else 0


def session_marks(sess) -> tuple:
    """(bytes the session's prefix marks hold, bytes one mark copies beside window rows, bytes per row of the window layers whose marks stay there: window_rows.ring_bytes) in the
    memory admission reads: the card's, host copies included where the card allocates from the host's RAM"""
    from kyojin_core.spec.state_iface import mark_memory, marks_leave
    ex = (sess or {}).get("ex")
    if ex is None:
        return 0, 0, {}
    stay = {k: st for k, st in ex.state.items() if isinstance(st, dict) and not (st.get("kk") is not None and marks_leave(st["kk"]))}
    return (*mark_memory(sess, _rt().shares_host_memory), window_rows.ring_bytes(stay))


def lane_growth_bytes(sess, target: int) -> int:
    """bytes a session still allocates to hold `target` rows: its KV, its window layers (up to the window) and its drafter's KV"""
    from kyojin_core.spec.state_iface import state_growth_bytes
    ex = (sess or {}).get("ex")
    dper, dcap = drafter_kv(sess)
    return state_growth_bytes(ex.state if ex is not None else {}, target) + int(dper * max(0, target - dcap))


class DraftRoom:
    """Device memory admission of batched drafting, from what the drafted rounds of this engine took. A round may draft only while the free memory holds
    what the live lanes still allocate, the round's own workspace, a graph capture when one is due and the margin of a prompt pass: drafting is
    for speed only, so it never takes memory plain decode needs."""
    MARGIN = VRAM_ROW_MARGIN_BYTES
    ROW_PRIOR, CAPTURE_PRIOR = 4 << 20, 256 << 20                      # bytes per verify row / per capture until a round was measured

    def __init__(self):
        self.row = self.capture = None
        self.work = 0                                                  # the workspace of the last drafted round

    def free(self, dev_free: int, cached: int) -> int:
        """bytes a round can count on: the device's free memory and, of the allocator's cache, only what the last drafted round left there (the next one
        takes it again). The rest of the cache is pieces of prompt passes and graph pools: an allocation or a capture of another size cannot use it."""
        return dev_free + min(cached, self.work)

    def rows(self, free: int, growth: int, capture: bool) -> int:
        """most verify rows (last tokens + drafts) a round may run with `free` bytes left; 0 = none"""
        left = free - self.MARGIN - growth
        if capture:
            left -= self.CAPTURE_PRIOR if self.capture is None else self.capture
        return max(0, int(left // self._row()))

    def _row(self) -> int:
        return max(1, self.ROW_PRIOR if self.row is None else self.row)

    def lack(self, free: int, growth: int) -> int:
        """bytes `free` is short of one verify row beside what the lanes grow by (<= 0: rows(free, growth, False) >= 1)"""
        return self.MARGIN + growth + self._row() - free

    def observe(self, rows: int, a0: int, a1: int, peak: int, built: bool) -> None:
        """a drafted round of `rows` rows: allocated bytes before / after and its peak; built: it captured graphs (what stayed is theirs)"""
        if built:
            self.capture = max(self.capture or 0, a1 - a0)
        else:
            self.work = max(0, peak - max(a0, a1))
            self.row = max(self.row or 0, self.work // max(1, rows))


def device_free():
    """(free bytes of the accelerator, bytes cached by the allocator); None without one"""
    try:
        rt = _rt()
        return (rt.mem_info()[0], cached_bytes()) if rt.accel() else None
    except Exception:                                                  # noqa: BLE001
        return None


def dev_free_bytes(unified: bool, host_mem_fn=host_mem_info) -> int:
    """Device free bytes, capped by Linux MemAvailable on unified-memory APUs."""
    df = _rt().mem_info()[0]
    if unified:
        h = host_mem_fn()
        if h is not None:
            df = min(df, h[0])
    return df


def _cleared(exc) -> None:
    """the failed work's tensors are held by the frames of the error, and of what it was raised from"""
    while exc is not None:
        traceback.clear_frames(exc.__traceback__)
        exc = exc.__context__


def again(fn, free, picks=()):
    """fn() (one that writes no session state: the token picks of `picks`); out of device memory: the picks go back (pick.mark_picks), free() gives
    memory back and it runs once more"""
    back = mark_picks(picks)
    try:
        return fn()
    except Exception as exc:                                           # noqa: BLE001
        if not is_oom(exc):
            raise
        _cleared(exc)
    back()
    gc.collect()
    free()
    return fn()


def tight() -> bool:
    """the device itself has less than the margin of a prompt pass left (the allocator's cache is not counted: it may be pieces)"""
    d = device_free()
    return d is not None and d[0] < VRAM_ROW_MARGIN_BYTES


class Held:
    """what takes the sessions of a pass back to where they were, asked BEFORE it runs. passes = [(executor, rows its session holds, rows it adds)].
    A row-counter KV rewinds by itself (state_iface.pass_rewinds). A state written in place (recurrent, conv) is copied first. A session whose SWA
    ring the pass writes past its slack, or whose state cannot be copied, cannot come back: its executor is in `lost`. No memory for a copy:
    free() and copy again."""

    def __init__(self, passes, free=None):
        from kyojin_core.spec.state_iface import pass_rewinds, ring_rewinds, snapshot_prefix
        self.lost, self.copies = [], []
        for ex, held, rows in passes:
            st = getattr(ex, "state", {})
            if pass_rewinds(st, held, rows):
                continue
            snap = None
            if ring_rewinds(st, held, rows):
                def copy(st=st):
                    return snapshot_prefix(st)
                snap = copy() if free is None else again(copy, free)
            if snap is None:
                self.lost.append(ex)
            else:
                self.copies.append((st, snap))

    def restore(self) -> None:
        from kyojin_core.spec.state_iface import put_back
        for st, snap in self.copies:
            put_back(st, snap)


def retry_on_oom(run, passes, free, rewind=None, restore=None, copy=True):
    """run() one prompt pass over `passes` [(executor, rows its session holds, rows the pass adds)]; out of device memory: the states go back to where
    they were (the states, and an image prompt's read cursor, vision.graph_hook.VisionRun.at), free() gives up what the engine only keeps (held
    prefixes, captured graphs, allocator cache) and the pass runs again, once. The admission
    estimate cannot see every byte of a pass (fresh KV, captures, fragmentation).
    The error that goes up carries `rewound` (every other session is where it was: the caller may run a smaller pass, or the same one later) and
    `lost`, the executors that could not come back (Held): a prompt with no token out, which the caller reads again. A lost session means the pass
    does not run again here.
    copy: a prompt pass copies its in-place states first (Held). False where the pass is far from a full card (the engine's _copy_ahead): a failure
    there names those sessions lost, as a decode step does.
    rewind: puts the passes back in place of a snapshot of the states (a decode step: positions only, nothing copied while the card has room).
    restore: the caller's own counters (session positions), put back with every undo of the states."""
    states = [getattr(ex, "state", {}) for ex, _, _ in passes]
    images = [(v, v.at) for ex, _, _ in passes if (v := getattr(ex, "vision", None)) is not None]
    hold = None
    if rewind is None:
        hold = Held(passes, free) if copy else None
        tensor = getattr(sys.modules.get("torch"), "Tensor", None)
        back = rollback(states, lambda st: snap_state(st, tensor))
    else:
        if tight():
            hold = Held(passes, free)
        back = rewind

    def undo(exc):
        nonlocal hold
        _cleared(exc)
        if hold is None:                                               # nothing copied (a card with room): what rewinds by itself is asked now
            from kyojin_core.spec.state_iface import pass_rewinds
            lost = [ex for (ex, held, rows), st in zip(passes, states) if not pass_rewinds(st, held, rows)]
        else:
            lost = hold.lost
        back()
        if hold is not None:
            hold.restore()
        if restore is not None:
            restore()
        for v, at in images:
            v.at = at                                                  # the rows of an image prompt are counted as they are read
        exc.rewound, exc.lost = True, lost
        return lost
    try:
        return run()
    except Exception as exc:                                           # noqa: BLE001
        if not is_oom(exc):
            raise
        if undo(exc):
            gc.collect()
            free()
            raise
    gc.collect()                                                       # and by reference cycles
    free()
    try:
        return run()
    except Exception as exc:                                           # noqa: BLE001
        if is_oom(exc):
            undo(exc)
        raise


class Headroom:
    """Device memory held back for the allocations that keep a conversation (host park, prefix snapshot): they come when the card is already full
    (running rows, drafter KV, captured graphs). An out-of-memory there gives the reserve back one piece at a time and runs again, then takes back
    what is free; the engine completes it at its next tick, from the kept sessions if it has to."""
    MAX_BYTES = 256 * 2 ** 20
    SHARE = 192                                                        # 1 / SHARE of the device: 128 MiB of 24 GiB
    PIECE = 16 * 2 ** 20

    def __init__(self, dev=None, note=lambda key: None):
        self.dev, self.note, self.held = dev, note, []

    def fill(self) -> bool:
        """True: the whole reserve is held (or there is no accelerator); False: the device has no room for the rest now"""
        rt = _rt()
        if not rt.accel():
            return True
        while True:
            free, total = rt.mem_info()
            if len(self.held) >= min(self.MAX_BYTES, total // self.SHARE) // self.PIECE:
                return True
            if free + rt.cache_bytes() < self.PIECE:                   # asked first: a failed allocation flushes the whole allocator cache
                return False
            try:
                self.held.append(rt.zeros((self.PIECE,), "uint8", self.dev))
            except Exception as exc:                                   # noqa: BLE001  (cached pieces too small)
                if not is_oom(exc):
                    raise
                return False

    def release(self) -> None:
        self.held.clear()

    def run(self, fn):
        """fn(), again with one more piece given back each time it ran out of device memory; fn must be safe to run again"""
        gave = False
        while True:
            try:
                got = fn()
                break
            except Exception as exc:                                   # noqa: BLE001
                if not is_oom(exc) or not self.held:
                    raise
                traceback.clear_frames(exc.__traceback__)              # the failed run's tensors go with its frames
            self.held.pop()
            gave = True
            self.note("headroom_release")
        if gave:
            self.fill()                                                # before a decode step takes what the run left
        return got


def vram_after(a0):
    """(allocated, peak) bytes at the end of the forward begun at vram_begin() = a0; None without one"""
    return None if a0 is None else (_rt().active_bytes(), _rt().peak_bytes())


def vram_begin():
    """CUDA: the allocated bytes before a mixed step (peak counter reset: host-side, no sync); None elsewhere."""
    try:
        rt = _rt()
        if not rt.accel():
            return None
        rt.reset_peak()                                                # host-side, no sync
        return rt.active_bytes()
    except Exception:                                                  # noqa: BLE001
        return None


def measure_step(
    peaks: dict,
    a0,
    rows: int,
    kv_per: float,
    dr_kv_per: float,
    kv_fixed: int,
    fresh_count: int,
    after=None,
    marks: int = 0,
):
    """engine/tick.peak_line -> (bytes per row, base bytes) with this step's device readings; None: tiny slice (< 64 rows), no accelerator, or a
    sample engine/tick.step_peak skips. after: (allocated, peak) bytes read when the forward ended (vram_after), before the prefix snapshots of the
    step copied anything; None = now. marks: bytes the forward itself copied at prefix marks (state_iface.tap_bytes)."""
    if a0 is None or rows < 64:
        return None
    grow = rows * (kv_per + dr_kv_per) + kv_fixed * fresh_count + marks
    a1, top = (_rt().active_bytes(), _rt().peak_bytes) if after is None else (after[0], lambda: after[1])
    peak = step_peak(a0, a1, grow, top)
    return None if peak is None else peak_line(peaks, rows, peak)


def vram_row_cap(
    rows: int,
    n_dec: int,
    row_bytes: float,
    margin_bytes: int = VRAM_ROW_MARGIN_BYTES,
    base: float = 0,
    flush=None,
    unified: bool = False,
    host_mem_fn=host_mem_info,
) -> tuple[int, bool]:
    """engine/tick.row_cap against the free device memory; when that alone does not hold the whole step, flush(short) (the allocator cache is emptied
    if it may give that much back) and it is read again. Returns (rows, was_capped).
    unified: the device allocates from the RAM the system runs on, and a pass takes its memory in one burst. It gets at most half of what is free
    above the margin (the allocator's cache counts as free): an OOM guard that predicts from the fall of free memory (engine/kv_budget.BurstPacer)
    kills a pass that leaves less than it took."""
    if row_bytes <= 0 and base <= 0:
        return rows, False

    def usable():
        if not unified:
            return _rt().mem_info()[0]
        dev = dev_free_bytes(True, host_mem_fn)
        return min(dev, margin_bytes + max(0, dev + cached_bytes() - margin_bytes) // 2)
    try:
        dev = usable()
        short = margin_bytes + base + (rows + n_dec) * row_bytes - dev
        if flush is not None and short > 0 and cached_bytes() > 0:
            flush(short)
            dev = usable()
    except Exception:                                                  # noqa: BLE001
        return rows, False
    return row_cap(rows, n_dec, row_bytes, dev, margin_bytes, base)


def vram_row_reach(rows: int, n_dec: int, row_bytes: float, got: float, base: float = 0, unified: bool = False, host_mem_fn=host_mem_info,
                   margin_bytes: int = VRAM_ROW_MARGIN_BYTES) -> int:
    """the rows vram_row_cap would give once `got` more bytes left the device as host copies. Shared memory: a copy takes of the same RAM what it
    takes off the device, so the host's free bytes bound the gain."""
    rt = _rt()
    free = rt.mem_info()[0] + got
    if unified:
        host = host_mem_fn()
        if host is not None:
            free = min(free, host[0])
        free = min(free, margin_bytes + max(0, free + cached_bytes() - margin_bytes) // 2)
    return row_cap(rows, n_dec, row_bytes, free, margin_bytes, base)[0]
