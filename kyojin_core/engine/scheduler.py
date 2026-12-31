# SPDX-License-Identifier: MIT
"""The ONE framework-neutral scheduler & orchestration layer for every backend (CUDA, ROCm, MLX).

Zero torch, mlx, or numpy imports anywhere (including inside functions); zero backend-name branches.
Provides:
  - `UnifiedRoundMixin`: the tick's own steps (engine/tick.Tick) every engine and MLX wave inherits.
  - Neutral scheduling policies shared by `server/batch_engine.py`, `server/mlx_engine.py`, and `server/mlx_batch.py`:
      * `PrefillShareGate`: prefill/decode wall-time share debt and shared-prefix leader filtering (engine.tick picks the lane).
      * `LongReadGate`: the rows of the packed prompt passes beside decoders, and the same debt for the prompts that take several of them.
      * `PrefillCuts`: cut/mark scheduling and the shared-prefix admission hold.
      * `wanted_prefix_key`, `SnapshotPrefix`: prefix-cache snapshot/reuse.
"""
from __future__ import annotations

import contextlib
import math
import os
import time
import traceback
from typing import Any, Callable, Iterable, Sequence

from kyojin_core._env import OFF_VALUES
from .lanes import bump_stat, bump_stats, can_admit_lane, exc_summary, finish_spec_round
from . import kv_budget, lane_ops, sched
from .chunk import half_rows
from .state_cut import snap_half
from .runtime_iface import get_runtime
from .prefix_cache import Candidate, PrefixCache, PrefixPolicy, common_prefix, prefix_digests
from .prompt_read import tap_tail_cut, tap_tail_owned
from .tick import Tick
from .warm import BURST_LANES, BURST_S, LONG_ROWS, long_prompt, measure_plan, wave_plan

LIVE_MIN = 4096
LIVE_ALIGN = 8       # buckets are whole SIMD rows: a CPU softmax / reduction sums a length that is not a multiple of 8 in another order (not bit-equal to the capacity read)


def live_bucket(n: int, sub: int = 1, lmin: int | None = None) -> int:
    """Smallest live-row bucket >= n: LIVE_MIN * 2^k, optionally subdivided into `sub` steps per octave."""
    lm = LIVE_MIN if lmin is None else lmin
    b = lm
    while b < n:
        b *= 2
    if sub > 1 and b > lm:
        lo = b // 2
        step = max(1, lo // sub)
        b = min(b, lo + -(-(n - lo) // step) * step)
    return -(-b // LIVE_ALIGN) * LIVE_ALIGN


def live_buckets(cap: int) -> list[int]:
    """Ascending live buckets up to `cap` (sub=4), matching Stepper._set_live for n = 1..cap."""
    out, n = [], 1
    while True:
        b = min(live_bucket(n, 4), cap)
        out.append(b)
        if b >= cap:
            return out
        n = b + 1


def flag_refusals(
    changes: dict[str, Any],
    *,
    spec_at_load: bool = True,
    head_bound: bool = False,
    depth_load: int = 0,
) -> dict[str, str]:
    """Pure policy returning `{flag: reason}` for live flag changes that require a server restart."""
    if "KYOJIN_SPEC_DEPTH" in changes:
        if head_bound:
            return {"KYOJIN_SPEC_DEPTH": "the pool MTP head and the slot arena were sized for the load depth"}
        if depth_load:
            v = changes["KYOJIN_SPEC_DEPTH"]
            if v is not None:
                try:
                    n = int(v)
                except ValueError:
                    n = 0
                if n < 1:
                    return {"KYOJIN_SPEC_DEPTH": "a depth >= 1 (KYOJIN_SPEC=0 turns speculation off)"}
                if n > depth_load:
                    return {"KYOJIN_SPEC_DEPTH": f"deeper than the depth bound at load ({depth_load}): the verify widths are warmed only up to it"}
    if "KYOJIN_SPEC" in changes and not spec_at_load and not head_bound:
        v = (changes["KYOJIN_SPEC"] or "1").strip().lower()
        if v not in OFF_VALUES:
            return {"KYOJIN_SPEC": "this server loaded with speculation off: the draft head and its graph taps are bound at load"}
    return {}


class UnifiedRoundMixin(Tick):
    """Single canonical serving tick, lane lifecycle, prefill/decode, and speculative round shared by BatchGraphEngine, Wave, and MlxEngine."""

    lane_store_cls = None                           # an engine gives its backend's store

    @property
    def act(self):
        return getattr(self, "_lanes_set", ())

    @act.setter
    def act(self, value) -> None:
        if (ls := getattr(self, "_lanes_set", None)) is None:
            self._lanes_set = value
        else:
            ls.replace(value)

    def _lanes(self) -> tuple:
        ls = getattr(self, "_lanes_set", None)
        return ls.snapshot() if ls is not None else self._batch_act

    @staticmethod
    def _feed(s):
        return s.rids if getattr(s, "vl", None) else s.ids

    def _push(self, s, t):
        r = s.push(t)
        eng = getattr(self, "engine", self)
        if (gap := getattr(s, "gap", 0.0)) > getattr(eng, "max_step_gap", 0.0):
            eng.max_step_gap = gap
        return r

    def _mix_budget(self) -> int:
        return 0

    def _tick(self):
        gates = [g for g in (getattr(self, "_pf_gate", None), self._long_gate) if g is not None]
        if not gates:
            return Tick._tick(self)
        now = getattr(self, "_clock_now", time.perf_counter)
        for g in gates:
            g.begin_tick()
        t0 = now()
        try:
            return Tick._tick(self)
        finally:
            dt = now() - t0
            for g in gates:
                g.end_tick(dt)

    def _leave(self, ln, reason, extra=None):
        s = ln.s
        fin_extra = lane_ops.park_lane(self, ln, reason, extra)
        if s is not None:
            eng = getattr(self, "engine", self)
            if eng is not self:
                s.reason = reason
            eng._finish(s, reason, fin_extra)

    def lane_store_for(self, ln):
        """the store of a lane's state (backends/lane_store_*.py): the lane's own (a K=1 lane over engine.st), else the host's"""
        st = getattr(ln, "store", None)
        if st is None:
            st = self.__dict__.get("lane_store")
            if st is None:
                st = self.lane_store = self.lane_store_cls(self)
        return st

    _round_end = None                                # (lanes, instant) of the last decode round; None after a prompt read

    def _round_from(self, dec: list) -> float:
        """the instant a decode round of `dec` is priced from: the end of the round before it when the same lanes ran it and no prompt was read since
        (the host work between two rounds, the drafting and a step launched ahead are part of what a token costs), else now"""
        e = self._round_end
        return e[1] if e is not None and e[0] == [id(ln) for ln in dec] else getattr(self, "_clock_now", time.perf_counter)()

    def _round_done(self, lanes: list) -> float:
        t = getattr(self, "_clock_now", time.perf_counter)()
        self._round_end = (lanes, t)
        return t

    def _forward_prefill(self, ln, part, on_chunk):
        self._round_end = None
        return lane_ops.prefill_part(self, ln, part, on_chunk)

    def _slice_marks(self, ln, hn, last: bool):
        lane_ops.mark_slice(self, ln, hn, last)

    def _resume_mark(self, ln):
        lane_ops.mark_resume(self, ln)

    def _forward_mixed(self, dec: list, packed: list):
        self._round_end = None
        return lane_ops.mixed_rows(self, dec, packed)

    def _lane_row(self, out, ln):
        return out[id(ln)]

    def _mixed_end(self, dec: list, packed: list):
        bump_stats(getattr(self, "engine", self).stats, mixed_steps=1, multi_prefill_steps=int(len(packed) > 1))

    def _drafting(self, dec: list) -> bool:
        return self.lane_store_cls is not None and self.lane_store_for(dec[0]).drafting(dec)

    def _spec_round(self, dec: list, prefilling: bool = False):
        if prefilling and not getattr(self, "_spec_during_prefill", False):
            return None
        plan = lane_ops.spec_plan(self, dec)
        if plan is None:
            return None
        if plan is False:
            return ()
        from kyojin_core.spec.round import run_batch
        now = getattr(self, "_clock_now", time.perf_counter)
        t0 = plan.get("t0")
        t0 = now() if t0 is None else t0
        lanes = [id(ln) for ln in dec]
        try:
            res = run_batch(plan["ver"], plan["bc"], plan["items"], **plan["kw"])
            dt = self._round_done(lanes) - t0
            n_d = n_a = n_e = 0
            on_lane = plan["on_lane"]
            for i, (ln, r) in enumerate(zip(dec, res)):
                d_i, a_i = on_lane(i, ln, r, dt)
                n_d += d_i; n_a += a_i; n_e += len(r.emitted)
            fin_kw = plan["fin_kw"]() if callable(plan.get("fin_kw")) else (plan.get("fin_kw") or {})
            self._note_pair(dec, n_e, dt)
            finish_spec_round(plan["stats"], plan["gate"], len(dec), plan["use_spec"], dt, n_d, n_a, n_e, plan["round_key"], plan["time_key"], **fin_kw)
        except Exception as exc:                   # noqa: BLE001
            if (on_err := plan.get("on_error")) is not None:
                on_err(exc); return ()
            raise
        return ()

    def _forward_decode(self, dec: list) -> list:
        lanes, t0 = [id(ln) for ln in dec], self._round_from(dec)
        out = lane_ops.decode_rows(self, dec)
        dt = self._round_done(lanes) - t0
        self._note_pair(dec, len(dec), dt)
        self.lane_store_for(dec[0] if dec else None).plain_ran(dec, 1e3 * dt)
        return out

    def _note_pair(self, dec: list, n_tok: int, dt: float) -> None:
        """a decode round of exactly two lanes: the rate a drafting lone lane is compared with (Engine._company)"""
        h = getattr(self, "rate2u", None)
        if h is not None and len(dec) == 2:
            h.pair_round(n_tok, dt)


class EngineLifecycleMixin(UnifiedRoundMixin):
    """Shared serving-engine lifecycle hooks over the engine's `LaneSet` (`self.act`); a wave engine overrides the lane-holder hooks."""

    _pacer = None                                                    # kv_budget.BurstPacer: what the last admissions took

    def _unified_free(self):
        return None                                                  # free host bytes where the device allocates from host RAM (the engine says)

    def _admit_one(self, s, alone) -> bool:
        before = self._unified_free()
        try:
            return self._admit_lane(s, alone)
        finally:
            if before is not None:
                if self._pacer is None:
                    self._pacer = kv_budget.BurstPacer()
                self._pacer.admitted(before, self._unified_free(), time.monotonic())

    def _admit_lane(self, s, alone) -> bool:
        return not lane_ops.admit_lane(self, s)                       # a failed admission stops this round

    def _busy(self) -> bool:
        return bool(self.act)

    def _drop_live(self) -> list:
        """take every lane off (its backend state released by _release_lane); their requests"""
        live = []
        for sid, ln in list(self.act.items()):
            self.act.pop(sid, None)
            live.append(ln.s)
            try:
                self._release_lane(ln)
            except Exception as exc:                                  # noqa: BLE001
                self.log(f"{self.thread_name}: releasing slot {sid} failed: {exc_summary(exc, 200)}")
        return live

    def _release_lane(self, ln) -> None:
        pass

    ctl = ()                                         # exclusive actions waiting (server.engine.Engine owns the queue)

    def _admit_gate(self) -> tuple[int, int, bool]:
        """(lanes in flight, lane cap, admission blocked) feeding the one `_next_request`; a wave engine overrides."""
        return len(self.act), self.nslots, False

    def _admit_allow(self, s) -> bool:
        """Admission policy hook for a queued request: the engine's live-token cap (`_kv_cap_ok`); a subclass may override."""
        return self._kv_cap_ok(s)

    def _live_lanes(self):
        return getattr(self.act, "values", tuple)()

    def live_kv_tokens(self) -> int:
        return sum(max(len(getattr(ln, "fed", ())), len(ln.s.ids)) for ln in self._live_lanes() if ln.s is not None)

    kv_room_bytes, kv_per_token_bytes = 0, 0.0      # set from the engine's ctx_plan (room, growing bytes/token); 0 = unmeasured
    kv_planned_tokens = 0                           # tokens the RAM slot plan already counted: its lanes x the context each was sized for

    def _kv_token_budget(self) -> int:
        """max(8192, (room - 512 MiB) / bytes-per-token), never under kv_planned_tokens; 0 (no cap) when the plan measured neither.
        The floor: every lane of a RAM-planned batch was sized with its states grown to the full context, so a second, smaller reading of
        the free memory must not queue them (a room of 0.4 GiB capped 8 planned lanes to 8192 live tokens, while a negative room capped nothing)."""
        if not self.kv_room_bytes > 0 < self.kv_per_token_bytes:
            return 0
        return max(8192, self.kv_planned_tokens, int((self.kv_room_bytes - (512 << 20)) / self.kv_per_token_bytes))

    def max_live_kv_tokens(self) -> int:
        """Total live KV-token ceiling computed strictly from real measured memory (`_kv_token_budget()`, 0 when unmeasured)."""
        return self._kv_token_budget()

    def _kv_cap_ok(self, s) -> bool:
        """Wait while lanes are in flight and they plus `s` would exceed the cap (an idle engine admits any request)."""
        cap, live = self.max_live_kv_tokens(), self.live_kv_tokens()
        if not (cap and live):
            return True
        n = len(s.ids)                                                 # counted in KV tokens
        return kv_budget.admit_ladder(n, n, n, 0, 0, 0, kv_budget.NoRoom(cap - live, live))

    _hol = None                                      # [held head, times passed, since]
    _no_evict = False                                # True while a request behind the head is tried: it may not cost a kept session

    def _next_request(self):
        n, cap, blocked = self._admit_gate()
        if blocked or self.ctl:                                        # an exclusive action waits for the lanes in flight: later requests wait for it
            return None
        if can_admit_lane(n, cap, self.q, allow=self._admit_allow):
            self._hol = None
            return self.q.popleft()
        return self._backfill(n, cap)

    def _backfill(self, n: int, cap: int):
        """the head waits (memory, KV cap, coalescing) while lanes run: a request behind it that fits without evicting goes first. A head held for
        memory stops this after HOL_BYPASS_PER_SLOT passes per slot or PF_AGE_HALF_S so lanes drain; a head waiting by choice to share a prefix does not."""
        if n >= cap or len(self.q) < 2 or not self._busy():
            return None
        head, now = self.q[0], time.monotonic()
        coal = getattr(self, "_coalesce_hold", None)
        held_coal = bool(coal is not None and coal(head))
        if not held_coal:
            if self._hol is None or self._hol[0] is not head:
                self._hol = [head, 0, now]
            slots = max(cap, int(getattr(self, "nslots", cap) or cap))
            if self._hol[1] >= HOL_BYPASS_PER_SLOT * slots or now - self._hol[2] >= PF_AGE_HALF_S:
                return None
        self._no_evict = True
        try:
            for i in range(1, min(HOL_WINDOW, len(self.q))):           # by index: other threads append while it is read
                s = self.q[i]
                if self._admit_allow(s):
                    del self.q[i]
                    if not held_coal and self._hol is not None:
                        self._hol[1] += 1
                    bump_stat(self.stats, "admit_backfill")
                    return s
        finally:
            self._no_evict = False
        return None

    def _admit_failed(self, s, exc) -> None:
        self.cur = None
        if not self._busy():
            self._recover()
        super()._admit_failed(s, exc)

    def _recover(self) -> None:
        reset = getattr(self, "_reset_session", None)
        if reset is not None:
            reset()
            return
        try:
            self._reset()
        except Exception:  # noqa: BLE001
            self.fed = []

    warm_report = None           # set when the warm-up failed (server/fit.startup_decision reads it)

    def _warm_up(self):
        """the start-up of every engine: the backend's warm-up (_warm), whose failure becomes a warm_report and never a dead engine thread, then the plan
        read from the warmed state (_after_warm)"""
        try:
            self._warm()
        except Exception as exc:                   # noqa: BLE001
            self.log("engine warm-up failed:\n" + traceback.format_exc())
            self.warm_report = self._warm_error(exc, False)
        self._after_warm()

    def _after_warm(self) -> None:
        pass

    def _warm_error(self, exc, oom: bool) -> dict:
        """the warm_report of a warm-up that raised: no fit, no sizes"""
        return {"ctx": self.ctx, "oom": oom, "error": exc_summary(exc), "fit": None, "need_gb": None, "free_gb": None}

    def _warm_long(self) -> None:
        """the first request of a server reads a real prompt: the prefill pieces, a long position (sparse / windowed attention) and the allocator growth of
        a full chunk are paid here, not on request 1 (a 35B on a Mac: first request 7.6 s, the next ones 2.3 s; 32K on a 3090: chunks 1-2 +0.7 / +0.9 s).
        The backend gives _long_plan() -> (rows, context it may fill) and _read_long(ids). A warm-up extra: it never stops the server."""
        t0 = time.time()
        try:
            ids = long_prompt(self.warm_ids, *self._long_plan())
            if not ids:
                return
            self._read_long(ids)
            if (gate := getattr(self, "_long_gate", None)) is not None:        # the pace of a long pass, before a short one can teach a slower one
                gate.learn_alone(len(ids), time.time() - t0)
            self.log(f"{self.thread_name}: long warm prompt, {len(ids)} rows, {time.time() - t0:.1f}s")
        except Exception as exc:                   # noqa: BLE001
            self.log(f"{self.thread_name}: long warm prompt skipped: {exc_summary(exc, 160)}")

    def _long_plan(self) -> tuple:
        return self.ctx, LONG_ROWS

    def _warm_wave(self) -> None:
        """the first burst of a server, run by the server itself before its port opens: BURST_LANES short requests through the engine's own steps (admission,
        packed prompts, a plain round of every row bucket as the lanes leave by halves, the parking), so the captures, the first-use imports and the
        allocator growth of a wave are not paid by its users. Nothing stays: no kept prefix, no disk checkpoint, no count, no learned cost (_forget_costs).
        A warm-up extra: bounded by BURST_S, a failure is logged, never raised."""
        k = min(int(getattr(self, "nslots", 1)), BURST_LANES)
        if k < 2 or not self.warm_ids or self.q or self.warm_report is not None:
            return
        t0, disk, self.disk = time.time(), self.disk, None
        stats, rates, recent = dict(self.stats), dict(self.rates), list(self._recent)
        hs = []
        try:
            for plan in (*measure_plan(self.warm_ids, self.ctx, sched.pc_min()), wave_plan(self.warm_ids, k, self.ctx)):
                hs += [self.submit(ids, max_new=new) for new, ids in plan]
                while self.q or self._busy():
                    self._guarded_step()
                    if time.time() - t0 > BURST_S:
                        for h in hs:
                            h.cancelled.set()
            self._warm_gap(k)
            self.log(f"{self.thread_name}: warm wave, {k} lanes, {sum(h.session.n_gen for h in hs)} tokens, {time.time() - t0:.1f}s")
        except Exception as exc:                   # noqa: BLE001
            self.log(f"{self.thread_name}: warm wave skipped: {exc_summary(exc, 160)}")
        finally:
            self._drop_held()
            self.disk = disk
            for d, was in ((self.stats, stats), (self.rates, rates)):
                d.clear()
                d.update(was)
            self._recent.clear()
            self._recent.extend(recent)
            self._forget_costs()

    def _warm_gap(self, k: int) -> None:
        """read what drafters that follow a plain round cost it (an engine whose gate prices drafts against plain rounds)"""

    def _forget_costs(self) -> None:
        """the costs the warm wave taught the engine (first runs: too slow to decide anything) are forgotten"""

    def _rebuild_for_flags(self):
        """a flag changed: the backend drops what was built under the old value and opens an empty state (_reopen; False = nothing it can rebuild), then
        the same warm-up as at start-up. A failure is logged and leaves an empty state."""
        t0 = time.time()
        try:
            if self._reopen() is False:
                self.log(f"{self.thread_name}: flags changed, nothing to rebuild for this model: call-time flags only")
                return
            self.warmup()
            self._after_reopen()
            bump_stats(self.stats, retraces=1)
            self.log(f"{self.thread_name}: flags changed, rebuilt + warmed in {time.time() - t0:.1f}s")
        except Exception:                          # noqa: BLE001
            self.log(f"{self.thread_name}: re-warm after a flag change failed:\n" + traceback.format_exc())
            self._recover()

    def _after_reopen(self) -> None:
        pass

    def _fail_live(self, exc) -> None:
        if not self._retry_failed(exc):
            super()._fail_live(exc)

    def _retry_failed(self, exc) -> bool:
        return False                                                  # True: the failed request was queued again, nothing ends

    def _drop_work(self) -> None:
        """what the engine keeps between rounds besides the held prefixes (batched records, pooled lanes)"""

    def _empty_cache(self) -> None:
        with contextlib.suppress(Exception):
            get_runtime(self.runtime_key).empty_cache()

    def _free_retained(self) -> None:
        """after an OOM: the work kept between rounds, every held prefix and the allocator cache go, so what runs next has headroom"""
        for drop in (self._drop_work, self._drop_held, self._empty_cache):
            with contextlib.suppress(Exception):
                drop()

    def flag_refusals(self, changes: dict) -> dict:
        return flag_refusals(
            changes,
            spec_at_load=bool(getattr(self, "spec_at_load", True)),
            head_bound=bool(getattr(self, "_head_bound", False)),
            depth_load=int(getattr(self, "spec_depth_load", (0, 0))[0] or 0),
        )


PF_SHARE = 0.8               # with lanes decoding, prefill ticks get at most this share of the wall time (q27, 3 lanes decoding + a cold 32K
                             # prompt: 0.5 = TTFT 22 -> 46 s; ~1.0, one piece per round = decoders 4 tok/s in all)
PASS_GAP_S = 1.5             # what a prompt pass aims to hold the lanes that decode at most: a pass has a fixed cost (weights unpacked, launches), so it reads as
                             # many rows as this and the memory allow, and the decoders get their share in rounds of their own after it. The fewest rows of a mixed
                             # step may take longer on a slow card (Strix, 2047 rows 3.1 s). Rows/s, 511 -> 2047 rows: 1352 -> 1925 and 4370 -> 7100 in 1.1 and 0.3 s;
                             # 2047 -> 5900 rows: 1890 -> 1975, for a wait of 3 s instead of 1.2
PASS_ALONE_S = 3.0           # the same of a pass with nobody decoding: only a request that shares its prefix waits for its end (PrefillCuts._next_cut)
PF_LONG_S = 30.0             # a prompt whose reading beside decoders takes longer than this (at its own measured pace) is a long read (LongReadGate)
PF_LONG_SHARE = 2 / 3        # the wall share of such a read, PF_SHARE before that: after a pass of T seconds the decoders run T / 2 alone, the read takes 1.5x
                             # (Strix, 130K read beside 7 writers, read s / tok/s per writer: no gate 80 / 1.3, 0.8 = 103 / 4.1, 2/3 = 120 / 6.0, 0.57 = 143 / 6.9)
PF_COLD = 2                  # cold prompts a tick admits
PF_AGE_HALF_S = 30.0         # relative srpt aging: effective rows left = rows_left / (1 + age / PF_AGE_HALF_S)
HOL_WINDOW = 16              # queued requests looked at when the head is held
HOL_BYPASS_PER_SLOT = 2      # times per slot a held head may be passed


def prompt_rows_left(ln) -> int:
    """prompt rows a prefilling lane still has to read: the whole prompt minus what it already read (ln.off: pool lanes, ln.pos: MLX
    lanes) or, when larger, the prefix hit it will restore (ln.pf_hit: set by a backend that resolves its prefix hit lazily)"""
    done = getattr(ln, "off", None)
    if done is None:
        done = getattr(ln, "pos", 0)
    done = max(int(done or 0), int(getattr(ln, "pf_hit", 0) or 0))
    return max(0, len(ln.s.ids) - done)


def order_prefills(pres: list, now: float | None = None) -> list:
    """prefilling lanes in the order they should read their prompts: fewest rows left divided by (1 + age / PF_AGE_HALF_S), so short agent continuations stay ahead of 100K+ pastes while old long prompts still beat fresh long
    prompts and never starve. Stable: ties keep admission order."""
    if len(pres) < 2:
        return list(pres)
    t = time.perf_counter() if now is None else now

    def key(ln):
        t0 = getattr(ln.s, "t_submit", None)
        age = max(0.0, t - t0) if isinstance(t0, (int, float)) else 0.0
        return prompt_rows_left(ln) / (1.0 + age / PF_AGE_HALF_S)

    return sorted(pres, key=key)


PF_WARM_ROWS = 4096          # a prompt with at most this many rows left is "warm" (cached continuation): it never counts against the cold cap


def bound_cold_prefills(pres: list, now: float | None = None) -> list:
    """Admission of prefilling lanes to a tick: cancelled lanes drop at once (no GPU rows for a zombie), then the lanes in
    order_prefills order with every warm lane (<= PF_WARM_ROWS left) and at most PF_COLD cold ones: a batched pass
    water-fills its row budget over its lanes, so 12 fresh 90K prompts read at once all finish at the end of the longest (convoy, 600 s timeouts)."""
    live = [ln for ln in pres if not (c := getattr(getattr(ln.s, "handle", None), "cancelled", None)) or not c.is_set()]
    cap, out = PF_COLD, []
    for ln in order_prefills(live, now):
        if prompt_rows_left(ln) <= PF_WARM_ROWS:
            out.append(ln)
        elif cap > 0:
            out.append(ln)
            cap -= 1
    return out


def last_rows(pres: list) -> list:
    """the prefilling lanes with one prompt row left (the row their first token comes from): about a decode row of work, so no prefill share holds
    them back and they are charged none. Held, a lane's first token waited for the share of its own last long pass (served: 0.6 s)."""
    return [ln for ln in pres if prompt_rows_left(ln) <= 1]


class PrefillShareGate:
    """Neutral prefill/decode wall-time share gate, lane selector, and shared-prefix leader filter.

    With lanes decoding, a tick that ran a prefill slice adds `dt * (1 - pf_share)` to `pf_debt`, while a
    decode-only tick pays back `dt * pf_share` (clamped at 0). Prefill ticks run only while `pf_debt <= 0`.
    """

    def __init__(self, pf_share: float = PF_SHARE) -> None:
        self.pf_share = float(pf_share)
        self.pf_debt = 0.0
        self.pf_ran = False
        self.has_dec = False
        self.tails = False                                        # the lanes last let through only had their last prompt row left
        self.charged_s = 0.0                                      # seconds of this tick that are settled already (a tower step; LongReadGate: a pass)

    def begin_tick(self) -> None:
        self.pf_ran = False
        self.charged_s = 0.0

    def end_tick(self, dt: float) -> None:
        rest = max(0.0, dt - self.charged_s)
        if self.pf_ran:
            self._charge(rest)
        else:
            self._pay(rest)

    def charge(self, dt: float) -> None:
        """`dt` seconds of this tick were prompt work outside a slice (a block of a vision tower): owed like one"""
        self._charge(dt)
        self.charged_s += dt

    def unran(self) -> None:
        """the slice `ran` announced did not run"""
        self.pf_ran = False

    def _charge(self, dt: float) -> None:
        self.pf_debt += dt * (1.0 - self.pf_share)

    def _pay(self, dt: float) -> None:
        self.pf_debt = max(0.0, self.pf_debt - dt * self.pf_share)

    def gate(self, pres: list, dec: list, *, pc_on: bool = False, grain: int = 1) -> list:
        """Apply decoder wall-share debt gate and shared-prefix leader filtering to `pres`."""
        self.has_dec = bool(dec)
        self.tails = self.has_dec and self.pf_debt > 0.0
        if self.tails:
            return last_rows(pres)
        if not self.has_dec:
            self.pf_debt = 0.0
        if pc_on and len(pres) > 1:
            pres = sched.leaders(pres, grain)
        return bound_cold_prefills(pres)

    def ran(self) -> None:
        """a lone prefill slice runs this tick: it is charged when lanes decode beside it"""
        self.pf_ran = self.pf_ran or (self.has_dec and not self.tails)


class LongReadGate(PrefillShareGate):
    """The passes that pack prompt rows beside decoders, by the seconds the passes of this server took.
    rows(): how many a pass reads, all that PASS_GAP_S allows. passed(): every pass owes the decoders their share of its seconds, all other time pays it back (the
    debt, here in seconds of the decoders). ready(): a prompt that one pass cannot end is a long read and waits until nothing is owed. A shorter one starts at once,
    even then; but a pass that began while something was owed makes one long read of those that follow each other, and every prompt waits until it is paid."""

    def __init__(self) -> None:
        super().__init__()
        self.in_a_row = False                                     # the last pass began before the one before it was paid
        self.asked, self.wanted = 0, 0                            # rows the next pass is given (the engine lowers it to what the memory takes), and before that
        self.fits = 0.0                                           # rows that take PASS_GAP_S, by the last full pass beside decoders
        self.alone = 0.0                                          # the same of a prompt read with nobody decoding: faster, so no measure of the passes beside them
        self.alone_rows = 0                                       # the longest pass that sized it

    def begin_tick(self) -> None:
        self.charged_s = 0.0

    def end_tick(self, dt: float) -> None:
        self.pf_debt = max(0.0, self.pf_debt - max(0.0, dt - self.charged_s))

    def charge(self, dt: float) -> None:
        self.charged_s += dt                                      # a tower step is no pass: it owes nothing here, and is no time of the decoders either

    @staticmethod
    def pass_rows(n: int, dt: float, aim: float) -> float:
        """the rows that take `aim` seconds at the pace of a pass of n rows in dt seconds"""
        return n * aim / max(dt, 1e-9)

    def learn_alone(self, n: int, dt: float) -> None:
        """a pass of n rows with nobody decoding took dt seconds. A pass has a fixed cost, so a short one reads fewer rows a second than a long one: it replaces the
        estimate only when it is as long as the longest pass seen, when it read faster than that, or when it ran past PASS_ALONE_S (a slower card: not a short pass)"""
        rate = self.pass_rows(n, dt, PASS_ALONE_S)
        if n >= self.alone_rows or rate > self.alone or dt > PASS_ALONE_S:
            self.alone, self.alone_rows = rate, max(n, self.alone_rows)

    def rows(self, floor: int, cap: int) -> int:
        """rows of a pass beside decoders: `floor` until one was timed, at most `cap`"""
        self.asked = self.wanted = max(floor, min(cap, int(self.fits)))
        return self.asked

    def ready(self, pres: list, dec: list) -> list:
        """the prefilling lanes this tick may advance"""
        if not dec:
            self.pf_debt = 0.0
        if self.pf_debt <= 0.0:
            return pres
        tails = last_rows(pres)
        if self.in_a_row:
            return tails
        rows = lambda ln: (getattr(ln.s, "read_pace", None) or (prompt_rows_left(ln),))[0]       # what it had to read when its first pass began
        return [ln for ln in pres if ln in tails or not self._long(rows(ln))]

    def unshown(self, dec: list, now: float) -> bool:
        """a lane has its first tokens and its client nothing to read yet: the decoders run before the next pass, for at most what a full pass owes them"""
        most = PASS_GAP_S * (1.0 - self.pf_share) / self.pf_share
        return any(getattr(ln.s.handle, "shown", None) is False and now - ln.s.t_first < most and ln.s.handle.nothing_shown(ln.s.n_gen) for ln in dec)

    def _long(self, rows: int) -> bool:
        return rows > self.asked

    def start(self, packed: list) -> list:
        """before a pass: [(session, rows it reads now, rows it had left)]"""
        return [(ln.s, len(part), prompt_rows_left(ln)) for ln, part, _ in packed]

    def passed(self, reads: list, dt: float) -> None:
        """the pass of `reads` held the decoders for dt seconds: each read is charged its part of the rows"""
        if all(left <= 1 for _, _, left in reads):                # only last rows (last_rows): a decode round, nothing owed for it
            return
        n = sum(k for _, k, _ in reads)
        if 2 * n >= self.wanted:                                  # not by a prompt's last rows, nearly all fixed cost. The next full pass corrects this one
            self.fits = self.pass_rows(n, dt, PASS_GAP_S)
        self.in_a_row = self.pf_debt > 0.0
        for s, k, left in reads:
            rows, passes, pace = getattr(s, "read_pace", None) or (left, 0, math.inf)
            s.read_pace = rows, passes + 1, min(pace, dt / n)
            share = PF_LONG_SHARE if passes and rows * s.read_pace[2] > PF_LONG_S else self.pf_share      # a pace from its second pass on: the first may hold a
            self.pf_debt += dt * k / n * (1.0 - share) / share                                             # graph capture
        self.charged_s += dt


class PrefillCuts:
    """Where a prompt slice stops, and who waits for whom to share a prefix: the engine gives _marks_free() (marks need no split),
    _tap_grain(), _feed(s), _prefill_end(lane, budget), act and stats. A lane carries s / off / coal / coal_marked / marked / leads;
    (lane_ops.mark_slice takes the marks)."""

    def _marks_free(self) -> bool:
        return False                                                   # a mark splits the slice

    def _tap_reach(self):
        return None                                                    # rows a slice may end past a mark it read over (state_iface.tap_reach); None = any

    def _coalesce_hold(self, req) -> bool:
        """SHARED-PREFIX COALESCING: True when `req` should wait in the queue because a prefilling lane shares >= `sched.pc_min()` leading
        tokens with it and has not reached the shared point yet (recorded as that leader's `coal`)."""
        if sched.pc_keep() <= 0 or getattr(req, "rope", None) is not None or req.handle.cancelled.is_set():
            return False
        pc_min = sched.pc_min()
        for sl in self.act.values():
            if sl.nxt is not None or sl.coal_marked or getattr(sl.s, "rope", None) is not None:
                continue
            n = PrefixPolicy.wait_point(req.ids, 0, sl.s.ids, sl.off, least=pc_min + int(getattr(sl.s, "cached", 0) or 0))   # pc_min rows the leader has not cached
            if not n:
                continue
            if not sl.coal or n < sl.coal:
                sl.coal = n
            bump_stat(self.stats, "pc_coalesce_wait")
            return True
        return False

    def _slot_cuts(self, lane, a: int, b) -> list:
        """sorted pending prefill cuts strictly in `(a, b)` (or `> a` when `b` is None) of `lane`"""
        a += half_rows(lane) if a == lane.off else 0                      # a half read state: no stop inside the rows its next forward has to read
        return sorted({c for c in self._cut_points(lane) if c and c > a and (b is None or c < b)})

    def _cut_points(self, lane) -> tuple:
        """the rows a mark of `lane` is still due at (0 = none)"""
        cut = max(getattr(lane.s, "cuts", ()), default=0) if sched.pc_keep() > 0 else 0
        return (lane.coal if not lane.coal_marked else 0, cut if not lane.marked else 0, *lane.leads)

    def _next_cut(self, lane) -> int:
        """next prefill split point of `lane` (0 = none)"""
        cuts = self._slot_cuts(lane, lane.off, None)
        if not self._marks_free():
            return min(cuts, default=0)
        g, reach = int(self._tap_grain()), self._tap_reach()
        stop = min((c for c in cuts if (c - lane.off) % g), default=0) if g > 1 else 0
        if cuts and reach is not None and (stop or len(self._feed(lane.s))) - cuts[0] > reach:
            stop = max(c for c in cuts if c - cuts[0] <= reach)        # the last mark from which the first one is still held
        gate = getattr(self, "_long_gate", None)
        if not stop and gate is not None and gate.alone and not any(ln.nxt is not None for ln in self._lanes()):      # a full pass with nobody decoding, and
            stop = next((c for c in cuts if len(self._feed(lane.s)) - c > gate.alone), 0)       # more than PASS_ALONE_S of it past a mark: who shares it starts there
        return stop

    def _sub_cuts(self, lane, a: int, b: int) -> list:
        """split points inside `[a, b)` aligned to the tap grain, when marks are taken in place"""
        if not self._marks_free():
            return []
        g = max(1, int(self._tap_grain()))
        return [c for c in self._slot_cuts(lane, a, b) if (c - a) % g == 0]

    def _ahead(self, lane, n: int) -> list:
        """the slice a lone prefiller feeds after the current one (n rows from lane.off), for SSD row read-ahead; [] at the prompt end"""
        ids, off = self._feed(lane.s), lane.off
        end = off + n
        if end >= len(ids):
            return []
        try:
            lane.off = end
            after = self._prefill_end(lane, self._mix_budget())
        except Exception:                                              # noqa: BLE001  (a read-ahead is only a head start)
            return []
        finally:
            lane.off = off
        return list(ids[end:after])


def prompt_rows_read(ln) -> int:
    """prompt rows a prefilling lane holds: ln.pos (a lane of an MLX wave) or ln.off (every other lane, a lone MLX one included)"""
    return int(getattr(ln, "pos", None) or getattr(ln, "off", 0) or 0)


def waiting_heads(lanes: Iterable[Any], queued_ids: Iterable[Sequence[int]], but=None) -> list:
    """[(ids, rows it holds)] of the prompts still to be read: the prefilling lanes (not `but`) and the queued requests"""
    return [(o.s.ids, prompt_rows_read(o)) for o in lanes if o is not but and o.nxt is None and o.s is not None] + [(q, 0) for q in queued_ids]


def wanted_prefix_key(
    key: tuple[int, Any],
    active_lanes: Iterable[Any],
    queued_ids: Iterable[Sequence[int]],
    *,
    digest_fn: Callable[[Sequence[int], list[int]], list[Any]],
) -> bool:
    """True when any active prefilling lane or queued request still needs snapshot `key = (n, digest)`."""
    n = key[0]
    return any(pos < n < len(ids) and digest_fn(ids, [n])[0] == key for ids, pos in waiting_heads(active_lanes, queued_ids))


class SnapshotPrefix:
    """THE prefix-snapshot cache of a serving engine over a Stepper (snapshot() / restore() / n): what is kept, what is evicted last, and the
    one prompt-reuse cascade of a lane. The engine gives the entry backend (bytes of a snapshot), `_prefix_ns()` (a state is only reused
    under the namespace that read it), `_reset()` (the empty live state) and `_disk_restore_into()`; the cascade itself is lane_ops.reuse_prefix.
    An entry is (prefix ids, snapshot, tap_tail, ns[, last logits]); a lane carries st / fed / fed_ns / tt."""

    solo_resend_point = True     # a 1-slot raw prompt keeps its end state + last logits: an identical re-send reads nothing
    cuts_evict_last = True       # chat turn-cut snapshots are evicted last (_save_snap); False: plain clock order for every entry

    def _init_prefix(self, entries) -> None:
        # any length (block 0), clock eviction; a lone snapshot may use 2x the byte budget (a long conversation keeps its one prefix)
        self.prefix = PrefixCache(entries, 0, math.inf, evict_mode="clock", lone_slack=2.0)
        self.prefix.on_evict = getattr(self, "_on_prefix_evict", None)
        self.pc_on = True
        self.fed, self.fed_ns = [], None   # tokens the live state has read, in order, and the namespace they were read under
        self._cut_keys = set()             # cache keys of the turn-cut snapshots
        self._disk_mark_keys = set()       # cache keys of reusable prompt-end / turn-cut snapshots (excludes prompt+reply states)
        self._whole_lg = None              # the kept last logits of a whole-prompt restore (prefix_starts whole -> the prompt feed)
        self._pc_draft = None              # the drafter prompt state kept with the entry the solo lane restored

    @property
    def n_snaps(self):
        """count cap of the prefix snapshots"""
        return self.prefix.max_entries

    @n_snaps.setter
    def n_snaps(self, v):
        self.prefix.max_entries = int(v)

    @property
    def _snap_budget_bytes(self):
        """byte cap of the prefix snapshots (None = count-bounded only)"""
        return None if self.prefix.budget == math.inf else self.prefix.budget

    @_snap_budget_bytes.setter
    def _snap_budget_bytes(self, v):
        self.prefix.budget = math.inf if v is None else int(v)

    @property
    def snaps(self) -> list:
        """the prefix snapshot entries, least recently used first"""
        return [e[0] for e in self.prefix.entries.values()]

    def _clear_snaps(self) -> None:
        """Drop all retained RAM snapshots (engine thread only)."""
        self.prefix.clear()
        self._cut_keys.clear()
        self._disk_mark_keys.clear()

    def _held_ids(self) -> list:                                       # Engine: slot_tokens / slot_erase read these
        return [self.fed, *(e[0] for e in self.snaps)]

    def _drop_held(self) -> None:
        self._clear_snaps()
        self._reset()

    def _has_longer_disk_mark(self, key, ids) -> bool:
        """True if another live prompt-end / turn-cut snapshot in self.prefix.entries strictly extends `ids[:key[0]]`"""
        n = key[0]
        for other in self._disk_mark_keys:
            if other == key or other[0] <= n or other not in self.prefix.entries:
                continue
            oe = self.prefix.entries[other][0]
            if oe and common_prefix(oe[0], ids) == n:
                return True
        return False

    def _disk_mark_leaves(self) -> list:
        """[(key, entry)] of live prompt-end / turn-cut snapshots not extended by any longer live disk-mark snapshot"""
        live = [(k, self.prefix.entries[k][0]) for k in self._disk_mark_keys if k in self.prefix.entries]
        out = []
        for k, e in live:
            ids, n = e[0], k[0]
            if not any(ok[0] > n and common_prefix(oe[0], ids) == n for ok, oe in live if ok != k):
                out.append((k, e))
        return out

    def _save_snap(self, ids, snap, tap_tail, ns, spare=(), lg=None, cut: bool = False, disk_mark: bool = False) -> None:
        """Keep a snapshot of the state that read `ids` (under prefill namespace ns); the same prefix again replaces it.
        spare: keys the eviction this save triggers takes last. lg: the logits reading ids[-1] returned (entry[4]: the same prompt
        again restores the entry whole, prefix_starts whole=True). cut: `ids` ends at a chat turn cut. disk_mark: reusable prompt-end or
        turn-cut checkpoint eligible for disk leaf flush (never set on post-decode prompt+reply saves).
        cuts_evict_last: every turn-cut snapshot is spared too. The next turn of a chat re-renders the previous reply (an empty think block
        dropped, tool calls re-serialized), so its common prefix is the turn cut: a lane's prompt + reply state, a grid or prompt-end point is
        worth less. At a tight budget plain clock order let each new save evict the oldest entry, another user's cut first (2 batch users,
        budget 2: only the last finisher's cut + state survived, and each next turn's cut evicted the other user's). Now any other entry goes
        first (and for a cut save, the older cuts of its own conversation it supersedes); with only other users' cuts left, a non-cut save is
        the one dropped and a cut save evicts by clock among the cuts (new users still get in)."""
        if not self.pc_on or not ids or ns == "mixed":
            return
        pre = list(ids)
        key = prefix_digests(pre, [len(pre)])[0]
        spare = tuple(spare)
        if self.cuts_evict_last:
            held = PrefixPolicy.evict_last(pre, key, [k for k in self._cut_keys if k in self.prefix.entries], cut)
            # a state save twice as long as a cut (k[0] tokens) costs twice its re-read: that cut does not outlive it. Without the bound, the cuts
            # of finished conversations filled the byte budget for good and a long document was never kept (280K: every request read it whole)
            spare += tuple(k for k in held if cut or 2 * k[0] > len(pre))
        parent = None
        if self.prefix.entries and self.prefix.ns == ns:
            lens = sorted({k[0] for k in self.prefix.entries if 0 < k[0] < len(pre)})
            if lens:
                parent = next((k for k in reversed(prefix_digests(pre, lens)) if k in self.prefix.entries), None)
        e = (pre, snap, tap_tail_owned(tap_tail), ns) + (() if lg is None else (lg,))
        is_mark = cut or disk_mark or key in self._disk_mark_keys
        if is_mark:
            self._disk_mark_keys.add(key)                              # visible during shrink() so an evicted shorter parent sees its replacement
        self.prefix.store(key, e, stale=bool(snap_half(snap)), ns=ns, parent=parent, replace=True, spare=spare)
        self._cut_keys.intersection_update(self.prefix.entries.keys())
        self._disk_mark_keys.intersection_update(self.prefix.entries.keys())
        if cut and key in self.prefix.entries:
            self._cut_keys.add(key)

    def _find_snap(self, ids, ns: str, min_len: int = 0):
        """The entry of the longest proper prefix of `ids` longer than `min_len` read under namespace `ns`, or None."""
        if not self.pc_on:
            return None
        b, e = self.prefix.lookup(ids, self._half_ok(ids), above=int(min_len), ns=ns)
        return e if b else None

    def _half_ok(self, ids):
        """b -> a half read state of ids[:b] can start this prompt: its next forward reads more rows than the tail that state left out (Stepper.half_read)"""
        tail = getattr(self.st, "half_tail", 0)
        return lambda b: len(ids) - b > tail

    def _restore_entry(self, ln, e, taps: bool) -> None:
        """the lane's state takes the snapshot entry `e`"""
        ln.st.restore(e[1])
        ln.fed, ln.fed_ns = list(e[0]), e[3]
        ln.tt = (e[2] if len(e) > 2 else None) if taps else None

    def _peek_snap(self, ln, ids, ns: str) -> int:
        """the length _lane_catch_up would restore into the prefilling lane `ln` (0 = none; nothing is touched)"""
        return self.prefix.peek(ids, above=int(ln.pos), ns=ns, ok=self._half_ok(ids)) if ln.fed_ns == ns and ln.pos < len(ids) else 0

    def _lane_catch_up(self, ln, ids, ns: str, taps: bool) -> int:
        """reuse for a lane already reading `ids`: a snapshot another lane saved past ln.pos since is restored. No save first (what the
        lane read is a prefix of the entry). Returns the rows it did not have to read."""
        if ln.fed_ns != ns or ln.pos >= len(ids) or (hit := self._find_snap(ids, ns, min_len=ln.pos)) is None:
            return 0
        try:
            ln.pc_key = self.prefix.last_key
            self._restore_entry(ln, hit, taps)
        except Exception:                                              # noqa: BLE001  (a failed restore: the lane reads on)
            return 0
        gained, ln.pos = len(hit[0]) - ln.pos, len(hit[0])
        self.stats["pc_hit_snap"] += 1
        return gained

    def prefix_starts(self, ln, ids, taps: bool = True, whole: bool = False):
        """lane_ops.reuse_prefix over a lane's stepper (solo: self.st, batch: its own): the state goes on from what it holds (ln.fed, same namespace), else the
        longest RAM snapshot, else either of them cut back to the last row the prompt shares (_cut_start); what the lane holds is kept as a snapshot first,
        unless the cut only takes the reply off. pc_miss: nothing from RAM while RAM held something. taps False: the lane keeps no
        tap tail. whole (the solo lane): an entry of the whole prompt kept with its last logits is restored as it is (its logits wait in _whole_lg)."""
        ns = self._prefix_ns()
        live = snap = self._whole_lg = ln.pc_key = None
        if ln.st is self.st:
            self._pc_draft = None
        if not self.pc_on:
            return
        n = len(ln.fed)
        if 0 < n < len(ids) - getattr(ln.st, "half_read", 0) and ids[:n] == ln.fed and ln.fed_ns == ns:
            live = Candidate("live", n)
        if whole and self.solo_resend_point:
            e = self.prefix.lookup_whole(ids, ns=ns)
            if e is not None and len(e) > 4:
                snap, self._whole_lg = Candidate("snap", len(ids), e), e[4]
        if snap is None and (e := self._find_snap(ids, ns, min_len=live.tokens if live else 0)) is not None:
            snap = Candidate("snap", len(e[0]), e)
        key = self.prefix.last_key if snap is not None else None
        cut = self._cut_start(ln, ids, ns, taps, PrefixPolicy.longest(live, snap))
        best = PrefixPolicy.longest(live, snap, cut)
        if best is not None and best is not live:
            ln.pc_key = key if best is snap else best.ref[1]
        asked, ln.st.asked = ln.st.asked, len(ids)
        in_place = best is not None and best is cut and best.ref[0] is None
        # a cut that drops at most 1/64 of the prompt keeps no copy of the state for it: 13 GiB at 536K rows against 3488 rows to read
        if not (in_place and PrefixPolicy.reply_only(best.tokens, asked, max(64, asked // 64))) and PrefixPolicy.save_first(ln.fed, ids, ln.fed_ns == ns, free=True):
            held = getattr(ln.st, "_cuts", ())
            self._save_snap(ln.fed, ln.st.snapshot(), ln.tt, ln.fed_ns, spare=(ln.pc_key,) if ln.pc_key is not None else ())
            if in_place:
                ln.st._cuts = held                           # the save noted one more point: it may have pushed out the one this cut goes back to
        if best is None:
            if ln.fed or self.prefix.entries:
                self.stats["pc_miss"] += 1
            return

        def take():
            if best is snap:
                self._restore_entry(ln, best.ref, taps)
                if ln.st is self.st and ln.pc_key is not None:
                    self._pc_draft = self.prefix.last_draft
            elif best is cut:
                if not in_place:
                    self._restore_entry(ln, best.ref[0], taps)
                ln.st.cut(best.tokens)
                ln.fed, ln.tt = list(ids[:best.tokens]), tap_tail_cut(ln.tt, best.tokens)
            self.stats["pc_hit_cont" if best is live or in_place else "pc_hit_snap"] += 1
            return None, best.tokens
        yield best.kind, take

    def _cut_start(self, ln, ids, ns: str, taps: bool, beat):
        """the start a cut gives (engine/state_cut): the lane's state, or a RAM snapshot, taken back to the last row it still shares with `ids`, when it
        reaches further than the candidate `beat`; ref = (entry or None = the lane's own state, its key). A drafter that reads the trunk's taps gets the window
        it arms on: the cut then leaves that many rows to read when the kept taps do not hold them."""
        st, end = ln.st, len(ids) - 1
        dr = getattr(st, "drafter", None)
        win = int(getattr(st, "tap_window", 0) or 128) if taps and dr is not None and getattr(dr, "needs_taps", False) else 0
        least, out = beat.tokens if beat else 0, None
        cands = [(ln.fed, None, ln.tt, None)] if ln.fed and ln.fed_ns == ns else []
        cands += [(e[0], e, e[2], k) for k, (e, *_) in self.prefix.entries.items() if e[3] == ns]
        for held, e, tail, key in cands:
            if min(len(held), end) <= least or held[least] != ids[least]:
                continue
            snap = None if e is None else e[1]
            n = st.cut_point(min(common_prefix(held, ids), end), snap)
            if win and n > least and end + 1 - n < win:
                tt = tap_tail_cut(tail, n)
                if tt is None or tt[0] + tt[2] != n or tt[0] > max(0, end + 1 - win):
                    n = st.cut_point(max(0, end + 1 - win), snap)
            if n > least:
                least, out = n, Candidate("cut", n, (e, key))
        return out

    def prefix_disk_ok(self) -> bool:
        return self._prefix_ns() == self.disk_ns                       # else the prefill mode changed since the tier opened: its files are another mode's

    def prefix_deeper(self, ln, ids, hit, taps: bool = True, **_):
        """a deeper chunk-aligned disk checkpoint into the lane's stepper; one that fails half way leaves the empty state (None)"""
        reached = hit[1] if hit else 0
        if hit is None:
            ln.fresh()
        n, tt = self._disk_restore_into(ln.st, ids, reached)
        if n == reached:
            return hit
        ln.fed, ln.fed_ns, ln.tt = list(ids[:n]), self.disk_ns, tt if taps else None
        return (None, n) if n > 0 else None

    def prefix_checked(self, ln, hit, **_):
        return hit                                                     # a stepper's drafter follows any prefix

    def prefix_empty(self, ln, ids, **_) -> tuple:
        ln.fresh()
        return None, 0
