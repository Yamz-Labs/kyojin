# SPDX-License-Identifier: MIT
"""Framework-neutral lane admission, decode emission, and spec-round bookkeeping (zero torch/mlx imports)."""
from __future__ import annotations

import os
import time

from kyojin_core._env import env_int


def request_pick(sp, make_pick, constrain=None):
    """Return constrained, sampled, or greedy (None) picker for sampling config `sp`."""
    if getattr(sp, "constraint", None) is not None and constrain is not None:
        return constrain(sp.constraint, sp, make_pick)
    return make_pick(sp) if (sp is not None and not sp.greedy) else None


def bump_stat(stats: dict, key: str, delta: int = 1) -> int:
    """Increment integer counter `stats[key]` by `delta` and return the new value."""
    val = stats.get(key, 0) + delta
    stats[key] = val
    return val


def bump_stats(stats: dict, /, **deltas: int) -> None:
    """Increment multiple integer counters in `stats` by the given deltas."""
    for key, delta in deltas.items():
        stats[key] = stats.get(key, 0) + delta


def is_handle_limit(exc) -> bool:
    """a backend ran out of buffer handles ('[metal::malloc] Resource limit (499000) exceeded'): a count of live buffers, not bytes"""
    return "resource limit" in str(exc).lower()


def is_oom(exc) -> bool:
    """a device memory failure (the request ends with reason "memory", the context fit retries smaller): torch's OutOfMemoryError (CUDA / HIP)
    by class name, else the message of any backend (MLX / Metal: malloc, insufficient memory; cudaErrorMemoryAllocation). No framework import."""
    if type(exc).__name__ == "OutOfMemoryError":
        return True
    m = str(exc).lower()
    return not is_handle_limit(exc) and any(k in m for k in ("out of memory", "malloc", "insufficient memory", "memoryallocation"))


def resource_limit_message(exc) -> str:
    """the exact cause of a resource limit: Metal buffer handles, the configured KYOJIN_MEM_BUDGET_GIB (named only when it is set), or the device memory"""
    if is_handle_limit(exc):
        msg = f"Metal buffer resource limit exceeded: {exc}"
        return msg
    if "memory budget" in str(exc).lower() and os.environ.get("KYOJIN_MEM_BUDGET_GIB", "0") not in ("", "0"):
        return f"memory budget (KYOJIN_MEM_BUDGET_GIB={os.environ['KYOJIN_MEM_BUDGET_GIB']}) exceeded: {exc}"
    return f"device out of memory: {exc}" if is_oom(exc) else f"{type(exc).__name__}: {exc}"


def fail_end(exc) -> tuple:
    """(reason, extra) a request ends with when `exc` killed its step: 'memory' on an OOM, else 'error' (engine._finish(s, *fail_end(exc)))"""
    return ("memory" if is_oom(exc) else "error"), {"error": resource_limit_message(exc)}


def exc_summary(exc, limit: int = 300) -> str:
    """Format `'Type: first line'` of exception `exc`, truncated to `limit` characters."""
    return f"{type(exc).__name__}: {(str(exc).strip().splitlines() or [''])[0][:limit]}"


def tokens_left(s) -> int:
    """Return remaining generation budget (`max_new - n_gen`) for request `s`."""
    return s.max_new - s.n_gen


def prompt_left(ln) -> int:
    """Return remaining prompt tokens (`len(ln.s.ids) - ln.off`) for lane/slot `ln`."""
    return len(ln.s.ids) - ln.off


def shared_class_hook(objs, attr: str, *, same_type: bool = False):
    """Return class attribute `attr` shared by every object in `objs`, or None."""
    if not objs:
        return None
    t0 = type(objs[0])
    hook = getattr(t0, attr, None)
    if hook is None:
        return None
    if same_type:
        return hook if all(type(o) is t0 for o in objs[1:]) else None
    return hook if all(getattr(type(o), attr, None) is hook for o in objs[1:]) else None


def bump_lane_spec(ln, drafted: int, accepted: int, rounds: int = 1) -> None:
    """Accumulate speculative round counters on a lane (`sp` list or `spec_rounds`/`draft_n`/`draft_acc` attrs)."""
    sp = getattr(ln, "sp", None)
    if sp is not None:
        sp[0] += rounds
        sp[1] += drafted
        sp[2] += accepted
    else:
        ln.spec_rounds = getattr(ln, "spec_rounds", 0) + rounds
        ln.draft_n = getattr(ln, "draft_n", 0) + drafted
        ln.draft_acc = getattr(ln, "draft_acc", 0) + accepted


def spec_lane_cap_ok(n_lanes: int, *, max_lanes: int | None = None, tight_ram: bool = False, ram_cap: int | None = None) -> bool:
    """Return True when `n_lanes` fits within batch-spec lane caps (and tight-RAM cap when active)."""
    if n_lanes < 1 or (max_lanes is not None and n_lanes > max_lanes):
        return False
    return not (tight_ram and n_lanes > (env_int("KYOJIN_SPEC_RAM_CAP", 8, lo=1) if ram_cap is None else ram_cap))


def spec_lane_depth(n_lanes: int, depth: int, *, max_lanes: int | None = None, tight_ram: bool = False, ram_cap: int | None = None) -> int:
    """most drafts a lane of a batched round of `n_lanes` may verify; 0 = the round runs plain. Under tight RAM the cap's lanes at `depth` set the
    round's verify rows (cap x (1 + depth)): more lanes than the cap share those rows, each with fewer drafts, while a draft a lane still fits"""
    if spec_lane_cap_ok(n_lanes, max_lanes=max_lanes, tight_ram=tight_ram, ram_cap=ram_cap):
        return depth
    if not (tight_ram and spec_lane_cap_ok(n_lanes, max_lanes=max_lanes)):
        return 0
    cap = env_int("KYOJIN_SPEC_RAM_CAP", 8, lo=1) if ram_cap is None else ram_cap
    return max(0, min(depth, cap * (1 + depth) // n_lanes - 1))


def reply_counts(rounds: int, drafted: int, accepted: int, label) -> dict:
    """the speculation counters of one reply, every engine: draft_n / draft_n_accepted / spec_rounds (what app.timings_of reads),
    spec_drafted / spec_accepted, spec_tau = tokens per round, spec = the mode"""
    return {"spec_rounds": rounds, "draft_n": drafted, "draft_n_accepted": accepted, "spec_drafted": drafted, "spec_accepted": accepted,
            "spec_tau": round((accepted + rounds) / max(1, rounds), 3), "spec": label}


def lane_spec_extra(rounds: int, drafted: int, accepted: int, label, *,
                    base: dict | None = None, extra: dict | None = None,
                    override_extra: bool = False) -> dict | None:
    """Build finish-event `extra` merged with speculation counters when `rounds > 0`."""
    spec = reply_counts(rounds, drafted, accepted, label) if rounds else {}
    if not base and not spec and extra is None:
        return None
    return {**(base or {}), **(extra or {}), **spec} if override_extra else {**(base or {}), **spec, **(extra or {})}


def can_admit_lane(active: int, max_lanes: int, queued, *, admits: bool = True, allow=None) -> bool:
    """Return True when a lane slot is free, `queued` is non-empty, and `allow(queued[0])` passes."""
    if not admits or active >= max_lanes or not queued:
        return False
    return True if allow is None else bool(allow(queued[0]))


def bind_lane(ln, s, cached: int, pick, *, pick_attr: str = "pick", t_start: float | None = None):
    """Bind request `s` onto lane/slot `ln` at offset `cached` and return `ln`."""
    s.t_start = time.perf_counter() if t_start is None else t_start
    s.cached = cached
    ln.s, ln.off, ln.nxt = s, cached, None
    setattr(ln, pick_attr, pick)
    return ln


def emit_decode_rows(lanes, toks, stats: dict | None = None, *, only=None, on_lane=None, as_list: bool = False) -> list:
    """Pair decoding lanes with emitted tokens; optionally bump `batch_rounds` / `batch_rows`."""
    out = []
    for ln, tok in zip(lanes, toks):
        if only is not None and id(ln) not in only:
            continue
        if on_lane is not None:
            on_lane(ln)
        out.append((ln, [tok] if as_list else (tok,)))
    if stats is not None:
        stats["batch_rounds"] = stats.get("batch_rounds", 0) + 1
        stats["batch_rows"] = stats.get("batch_rows", 0) + len(out)
    return out


SPIKE = 3.0                             # a round over SPIKE x the running price is a stall (GC, page fault) until a second one in a row says otherwise


def unspiked(sample: float, base: float | None, spiked: bool) -> tuple:
    """(what to fold into the running price `base`, is this a spike): a lone spike gives None, the next in a row counts as SPIKE x base at most,
    so a real change of regime is followed and one stall never is"""
    if base is None or sample <= SPIKE * base:
        return sample, False
    return (SPIKE * base if spiked else None), True


def decode_round(dec, forward, stats: dict | None = None, *, plain_rt: dict | None = None,
                 only=None, on_lane=None, as_list: bool = False, t0: float | None = None) -> list:
    """Run one plain decode forward, update `plain_rt` EMA for multi-lane rounds, and emit lane/token pairs. t0: the instant the round is priced from
    (a step launched ahead: the end of the round before it), None = now."""
    t0 = time.perf_counter() if t0 is None else t0
    toks = forward()
    if plain_rt is not None and stats is not None and len(dec) > 1:
        dt = time.perf_counter() - t0
        stats["batch_plain_rounds"] = stats.get("batch_plain_rounds", 0) + 1
        stats["t_batch_plain_s"] = stats.get("t_batch_plain_s", 0.0) + dt
        pr = plain_rt.setdefault(len(dec), [0, None, False])            # [rounds, price, the last one was a spike]
        pr[0] += 1
        if pr[0] > 1:
            kept, spike = unspiked(dt, pr[1], len(pr) > 2 and pr[2])
            pr[2:] = [spike]
            if kept is not None:
                pr[1] = kept if pr[1] is None else 0.7 * pr[1] + 0.3 * kept
    return emit_decode_rows(dec, toks, stats, only=only, on_lane=on_lane, as_list=as_list)


def fail_lanes(lanes, reason_fn, *, on_lane=None, on_error=None, finish=None) -> list:
    """Snapshot `lanes` and tear each down independently so one lane's cleanup failure never strands the rest.

    Returns the list of `(lane, reason)` pairs processed.
    """
    done = []
    for ln in list(lanes):
        reason = reason_fn(ln) if callable(reason_fn) else reason_fn
        try:
            if on_lane is not None:
                out = on_lane(ln, reason)
                if out is not None:
                    reason = out
        except Exception as exc2:                  # noqa: BLE001
            if on_error is not None:
                on_error(ln, exc2)
        finally:
            if finish is not None:
                finish(ln, reason)
            done.append((ln, reason))
    return done


class LaneSet:
    """Framework-neutral active/idle lane set unifying dict-keyed slots (torch) and wave lanes (MLX)."""

    def __init__(
        self,
        cap: int = 1,
        *,
        factory=None,
        idle: list | None = None,
        reuse_ok=None,
        on_reuse=None,
        on_park=None,
        on_sync=None,
        admits: bool = True,
        lone: bool = False,
    ) -> None:
        self.cap = max(1, int(cap))
        self._factory = factory
        self.idle: list = [] if idle is None else idle
        self._reuse_ok = reuse_ok
        self._on_reuse = on_reuse
        self._on_park = on_park
        self._on_sync = on_sync
        self.admits = bool(admits)
        self.lone = bool(lone)
        self._items: dict = {}

    def _sync(self) -> None:
        if self._on_sync is not None:
            self._on_sync(self)

    def take(self):
        """Pop a reusable lane from `idle` matching `reuse_ok`, else construct one via `factory`."""
        while self.idle:
            ln = self.idle.pop()
            if self._reuse_ok is None or self._reuse_ok(ln):
                if self._on_reuse is not None:
                    self._on_reuse(ln)
                return ln
        if self._factory is None:
            raise RuntimeError("LaneSet.take: idle pool empty and no factory configured")
        return self._factory()

    def admit(self, lane, *, key=None):
        """Register `lane` in the active set (under `key`, or `id(lane)` when unkeyed) and sync."""
        self._items[id(lane) if key is None else key] = lane
        self._sync()
        return lane

    def room(self, queued, *, allow=None) -> bool:
        """True when a lane slot is free, admission is open, `queued` is non-empty, and `allow` passes."""
        return can_admit_lane(len(self._items), self.cap, queued, admits=self.admits, allow=allow)

    def detach(self, *, park: bool = True) -> list:
        """Extract all non-None requests from active lanes, optionally park each lane, clear, and sync."""
        out = []
        for ln in list(self._items.values()):
            s = getattr(ln, "s", None)
            if s is not None:
                out.append(s)
            if park and self._on_park is not None:
                self._on_park(ln, self.idle)
        self._items.clear()
        self._sync()
        return out

    def fail(self, reason_fn, *, lanes=None, on_lane=None, on_error=None, finish=None) -> list:
        """Fault-isolated teardown across `lanes` (defaults to all active lanes)."""
        targets = self._items.values() if lanes is None else lanes
        return fail_lanes(targets, reason_fn, on_lane=on_lane, on_error=on_error, finish=finish)

    def handover(self, *, attr: str = "handover", detach: bool = True):
        """Return `(s, nxt, value)` when the first active lane carries non-None `attr`, else None."""
        ln = self.first()
        if ln is None:
            return None
        val = getattr(ln, attr, None)
        if val is None:
            return None
        if detach:
            self.detach()
        return ln.s, ln.nxt, val

    def remove(self, key_or_lane, *, park: bool = False) -> bool:
        """Remove a lane by key or object identity, optionally parking it, and sync."""
        try:
            by_key = key_or_lane in self._items
        except TypeError:
            by_key = False
        if by_key:
            ln = self._items.pop(key_or_lane)
        elif id(key_or_lane) in self._items and self._items[id(key_or_lane)] is key_or_lane:
            ln = self._items.pop(id(key_or_lane))
        else:
            key = next((k for k, v in self._items.items() if v is key_or_lane), None)
            if key is None:
                return False
            ln = self._items.pop(key)
        self._sync()
        if park and self._on_park is not None:
            self._on_park(ln, self.idle)
        return True

    def pop(self, key, default=None):
        if key in self._items:
            val = self._items.pop(key)
            self._sync()
            return val
        return default

    def clear(self) -> None:
        self._items.clear()
        self._sync()

    def replace(self, mapping) -> None:
        """Replace active entries from `mapping` (dict/LaneSet) or sequence of lanes."""
        if isinstance(mapping, LaneSet):
            self._items = dict(mapping._items)
        elif isinstance(mapping, dict):
            self._items = dict(mapping)
        else:
            self._items = {id(ln): ln for ln in mapping}
        self._sync()

    def first(self):
        return next(iter(self._items.values()), None)

    def snapshot(self) -> tuple:
        return tuple(self._items.values())

    def as_list(self) -> list:
        return list(self._items.values())

    def get(self, key, default=None):
        return self._items.get(key, default)

    def keys(self):
        return self._items.keys()

    def values(self):
        return self._items.values()

    def items(self):
        return self._items.items()

    def __len__(self) -> int:
        return len(self._items)

    def __bool__(self) -> bool:
        return bool(self._items)

    def __iter__(self):
        return iter(self._items)

    def __contains__(self, item) -> bool:
        try:
            if item in self._items:
                return True
        except TypeError: pass
        return any(v is item for v in self._items.values())

    def __getitem__(self, key):
        return self._items[key]

    def __setitem__(self, key, value) -> None:
        self._items[key] = value
        self._sync()

    def __delitem__(self, key) -> None:
        del self._items[key]
        self._sync()


def finish_spec_round(stats: dict, gate, k: int, go: bool, dt: float, n_draft: int, n_acc: int,
                      n_emit: int, round_key: str, time_key: str, *, n_rows: int = 0,
                      ref: bool = True, steady: bool = True, retry: int = 0, shorten=None, **note) -> bool:
    """Record batch spec round stats and update the break-even/adaptive gate; return True if spec was dropped."""
    stats[round_key] = stats.get(round_key, 0) + 1
    stats[time_key] = stats.get(time_key, 0.0) + dt
    stats["batch_spec_drafted"] = stats.get("batch_spec_drafted", 0) + n_draft
    stats["batch_spec_accepted"] = stats.get("batch_spec_accepted", 0) + n_acc
    if n_rows:
        stats["batch_rounds"] = stats.get("batch_rounds", 0) + 1
        stats["batch_rows"] = stats.get("batch_rows", 0) + n_rows
    if gate is None:
        return False
    name = getattr(gate, "name", None)
    dropped = bool(gate.observe(k, go, n_emit, n_draft, dt, steady, ref=ref, **note) if name == "be"
                   else gate.observe(k, go, n_emit, n_draft, dt, steady, retry, shorten))
    if dropped:
        stats["batch_spec_dropped"] = stats.get("batch_spec_dropped", 0) + 1
    return dropped


class StepperLane:
    """one batch lane over its own stepper: the request, what its state holds, its drafter and tap tail (a backend adds fresh())"""
    coal, coal_marked, marked = 0, True, True        # followers wait at prefill time (sched.leaders) and the turn cut is one of `leads`: no mark beside them

    def park(self, idle):                                    # detach: the lane goes back to the pool, unfinished
        self.s = None
        self.fed = []
        self.disk_pending = None
        self.gap_clear()
        idle.append(self)

    def gap_clear(self):                                     # the tap drafter's gap and its re-sync snapshot end
        self.dr_gap0 = self.dr_snap = self.dr_next = None
        self.dr_snap_b, self.dr_cold = 0, False

    def __init__(self, st, spec: bool = False):
        self.st = st
        self.spec = spec             # built with its own drafter + taps (batch_spec_on when it was made)
        self.dr = None               # this request's armed drafter (spec lanes): None = decodes with pad drafts / plain
        self.tt = None               # tap tail (base, [chunks], total) of the taps of fed positions (spec lanes)
        self.sp = [0, 0, 0]          # this request: spec rounds, drafted, accepted
        self.s = None
        self.pc_key = None           # prefix-cache key of the entry this lane restored (its drafter state shortens arm)
        self.pos = 0                 # prompt tokens prefilled
        self.whole = ()              # prompt points whose state has to be whole (Stepper.half_read): turn cuts, forks, the disk row, where a short prompt goes on
        self.disk_pending = None     # (ids, snapshot, tap tail) to checkpoint on the disk tier when this request ends cleanly
        self.fed = []                # tokens currently held in this lane's state
        self.fed_ns = None           # prefill namespace (_pc_ns)
        self.nxt = None              # next token to feed (set once the prompt is read)
        self.pk = None
        self.cp = None               # copy-only lanes: the request's measured controller (spec.policy.SpecController, head=False); its text = prompt + emitted
        self.cp_n = 0                # emitted tokens already in that text
        self.leads = []              # prompt points still ahead where the lane's state is snapshotted, ascending (Wave._prefill_begin)
        self.mt = None               # drafter taps of the lane's rows in the last mixed forward
        self.dr_gap0 = None          # tap drafter kept through plain rounds: the position where its taps stopped (None = in step)
        self.dr_snap = None          # the lane's state snapshot at dr_gap0 (rewind point of the re-sync), freed on re-sync / drop / leave
        self.dr_snap_b = 0           # its bytes (budget accounting)
        self.dr_next = None          # (position, snapshot, bytes) of the next rewind point of a long gap (lane_ops.gap_decision)
        self.dr_cold = False         # the rewind point moved: the re-sync re-primes the drafter
        self.handover = None         # promotion (K=1 lane -> its batch wave); set by the solo lane store
        self.pf_hit_s = None         # the request whose prefix-cache hit this lane already looked up (Wave._prefix_hits)

    off = property(lambda self: self.pos, lambda self, v: setattr(self, "pos", v))   # engine.tick: prompt rows fed
