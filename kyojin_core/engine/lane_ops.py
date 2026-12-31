# SPDX-License-Identifier: MIT
"""The ONE policy body of the lane operations every serving engine runs (pure Python: zero torch / mlx imports).

A host (the torch pool engine, the MLX Wave) calls these from the Scheduler; what differs per backend is only the STATE the lane lives in,
reached through the lane's store (`host.lane_store_for(ln)`, backends/lane_store_*.py): forwards, snapshots and state access, no policy.
"""
from __future__ import annotations

import gc
import time
import traceback

from kyojin_core.engine.kv_budget import SLOT_MARGIN_MIN
from kyojin_core.engine.lanes import bind_lane, bump_lane_spec, bump_stat, exc_summary, is_oom, request_pick


class LaneStore:
    """defaults of a store's optional primitives (a store overrides only what its state needs)"""
    pick_attr = "pick"                                       # the lane's sampler attribute
    retries_admission = False                                # True: an admission out of device memory runs once more after make_room()

    def picker(self) -> tuple:
        """(sampled, constrained) pick makers of admit_lane (lanes.request_pick)"""
        from kyojin_core.server.structured import constrained_pick
        from kyojin_core.spec import sampler
        return sampler.make_pick, constrained_pick

    def opened(self, ln, s, cached: int) -> None:
        pass                                                 # admit_lane: the lane is in the active set

    def mark(self, ln, pos: int, hn, lead: bool) -> None:
        pass                                                 # mark_slice: keep the lane's state after its first `pos` prompt rows (lead: a point before the prompt-end mark)

    def make_room(self) -> None:
        pass                                                 # admit_lane: give up what is only kept for speed

    def shared_base(self, ln) -> None:
        pass                                                 # mark_slice: the mark just taken is a waiting follower's, the prompt-end mark comes beside it

    def flush(self, ln) -> bool:
        return True

    def drop(self, ln) -> None:
        pass

    def release(self, ln) -> None:
        pass

    def lone_round(self, dec: list) -> bool:
        return False

    def spec_ok(self, dec: list) -> bool:
        return False

    def spec_plan(self, dec: list):
        return None

    def drafting(self, dec: list) -> bool:
        return False                                         # True: the next round of `dec` drafts and pays, so a prompt read stays out of its forward

    def fed(self, ln, part) -> None:
        pass

    def prepare(self, dec: list) -> None:
        pass

    def plain_ran(self, dec: list, ms: float) -> None:
        pass                                                 # a plain decode round of `dec` took `ms`, from the end of the decode round before it


def pipeline_plan(n: int, sampler_ok: bool, can_launch: bool, min_left: int, copy_ready):
    """a plain round's pipelining -> (ahead, deeper): `ahead` = the next step may be launched before this one is read (a device law or greedy,
    a launch primitive, a token left after the step in flight, no copy ready: `copy_ready()` is read last, only when the rest allows); `deeper` = a second step may be launched in the same pass (two tokens left).
    `min_left` = the fewest tokens any lane still has to generate"""
    ahead = n >= 1 and sampler_ok and can_launch and min_left > 1 and not copy_ready()
    return ahead, ahead and min_left > 2


RESYNC_MAX = 512             # plain tokens a tap drafter's re-sync replays; a longer stretch moves the rewind point forward and re-primes the drafter
REWIND_FLOOR_BYTES = SLOT_MARGIN_MIN // 4    # what rewind points may hold whatever the snapshot pool: they are the allocator burst the slot plan's margin is kept for


def roll_due(gap0, next0, fed_n: int, win: int) -> bool:
    """a gap whose replay gets long wants its next rewind point (taken `win` rows before it replaces the old one: a replay always covers the window)"""
    return gap0 is not None and next0 is None and fed_n - gap0 >= max(RESYNC_MAX - win, RESYNC_MAX // 2)


# MLX-ONLY: torch drafters are device-drafted from the pool's own taps each round (no ln.dr_gap0 / dr_snap lane snapshot); a plain round leaves no tap gap
def rewind_budget(pool: int | None) -> int | None:
    """bytes the lanes' rewind points may hold together: the prefix-snapshot pool's budget, never under REWIND_FLOOR_BYTES (None = no byte bound).
    A rewind point is no cached prompt: it lasts one plain stretch, and refusing it ends the lane's drafter for the rest of its request. A model that fills
    the memory leaves the pool nothing, so every request lost its drafter at the first plain round (8 lanes: 31-48 MiB refused each)"""
    return None if pool is None else max(int(pool), REWIND_FLOOR_BYTES)


def gap_decision(needs_taps: bool, gap0, fed_n: int, in_flight: bool, has_nxt: bool, has_taps: bool, next0=None, win: int = 0) -> str:
    """a plain round of a lane with a drafter -> 'drop' (the drafter ends), 'keep' (a gap is open: nothing to do), 'open' (snapshot the lane at its tap stop
    so `resync_decision` can rebuild the taps later; no snapshot / over budget: the store answers with a drop), 'mark' (snapshot the next rewind point of
    a long gap), 'promote' (that point has `win` rows behind it: it replaces the old one). next0: the position of the marked point"""
    if not needs_taps:
        return "drop"
    if gap0 is not None:
        if next0 is not None:
            return "promote" if fed_n - next0 >= min(win, RESYNC_MAX) else "keep"
        return "mark" if not in_flight and roll_due(gap0, next0, fed_n, win) else "keep"
    if in_flight or not has_nxt or not has_taps:
        return "drop"                                        # the state is not at len(fed) (a step in flight) / no taps up to here: no clean rewind point
    return "open"


# MLX-ONLY: no tap gap on torch (see gap_decision), so there is no state snapshot to rewind and no fed[g0:] replay
def resync_decision(has_drafter: bool, g0, fed_n: int, has_snap: bool) -> str:
    """before a speculative round, a lane with a gap -> 'skip' (none), 'drop' (the drafter cannot be rebuilt), 'clear' (the lane never ran past its tap
    stop, as when its plain round only read the step in flight of other lanes: nothing to replay), 'replay' (rewind to the snapshot, replay fed[g0:])"""
    if g0 is None:
        return "skip"
    if has_drafter and fed_n == g0:
        return "clear"
    return "drop" if (not has_drafter or fed_n - g0 > 2 * RESYNC_MAX or fed_n < g0 or not has_snap) else "replay"


# MLX-ONLY: torch gates a batched spec round once via spec_lane_cap_ok(max_lanes=pool._batch_spec_maxn()) in batch_engine (no 47 cap, tight-RAM, gap or in-flight step to check)
def wave_precheck(n: int, tight_ram: bool, gap_open: bool, step_in_flight: bool, copy: bool, depth: int = 0):
    """what a wave spec round does before drafting -> 'plain' (a plain round), 'resync' (rebuild the gap lanes' taps first), or None (go on)"""
    from kyojin_core.engine.lanes import spec_lane_cap_ok, spec_lane_depth
    if not (spec_lane_cap_ok(n, max_lanes=47, tight_ram=tight_ram)                  # copy drafts have their own length: the lane cap alone
            or (not copy and spec_lane_depth(n, depth, max_lanes=47, tight_ram=tight_ram))):
        return "plain"
    if gap_open:
        return "plain" if step_in_flight else "resync"       # a step in flight: the lane states are ahead of ln.fed; the plain round reads it, the next plan re-syncs
    return "plain" if copy and step_in_flight else None


def admit_lane(host, s) -> bool:
    """THE admission of a request, every engine: its sampler, a lane (`store.take`), the deepest prefix the lane's state can start from (`store.reuse`: RAM,
    then disk), its image rows, the active set, then what the store arms at once (`store.opened`). A failure ends that request only: the store gives the lane back
    (`store.abandon`) before the reply goes out. Out of device memory on a store that `retries_admission`: the lane goes back, `store.make_room()` gives up
    what is only kept for speed (a prefix fork copies KV rows), and the request is admitted once more. -> True = the request holds a lane"""
    eng, store = getattr(host, "engine", host), host.lane_store_for(None)
    t0, again = time.perf_counter(), store.retries_admission
    while True:
        ln = None
        try:
            pick = request_pick(s.sampling, *store.picker())
            ln = store.take(s)
            cached = store.reuse(ln, s, pick)
            bind_lane(ln, s, cached, pick, pick_attr=store.pick_attr, t_start=t0)
            host._lanes_set.admit(ln, key=getattr(ln, "sid", None))
            store.opened(ln, s, cached)
            return True
        except Exception as exc:                             # noqa: BLE001
            oom = is_oom(exc)
            retry, again = again and oom, False
            eng.log(f"{eng.thread_name}: admission " + (f"out of device memory, run again: {exc_summary(exc, 200)}" if retry else "failed:\n" + traceback.format_exc()))
            eng.cur = None
            end = None if retry else eng._err(s, exc)
            if retry:
                e = exc
                while e is not None:                         # the failed attempt's tensors are held by the frames of the error
                    traceback.clear_frames(e.__traceback__)
                    e = e.__context__
            try:
                if ln is not None:
                    store.abandon(ln, s, oom)
            except Exception as exc2:                        # noqa: BLE001
                eng.log(f"{eng.thread_name}: lane release after a failed admission failed: {exc_summary(exc2, 200)}")
            if not retry:
                eng._finish(s, *end)
                return False
        gc.collect()                                         # outside the handler: the error no longer holds anything
        store.make_room()


def ram_start(eng, ln, ids, **facts):
    """the first start of the prompt `ids` that works out, of those the engine's memory offers (`prefix_starts`: (how, take), best first): (handle, tokens held) | None"""
    for _how, take in eng.prefix_starts(ln, ids, **facts):
        if (hit := take()) is not None:
            return hit
    return None


def reuse_prefix(eng, ln, ids, **facts) -> tuple:
    """THE prefix reuse of a prompt, every engine: the best start in memory, a parked or disk checkpoint deeper than what memory REALLY reached (the @thebigen01 rule),
    the engine's last word on the hit (`prefix_checked`: None = read again), else the empty state. -> (the handle of the state, the prompt tokens it holds)"""
    hit = ram_start(eng, ln, ids, **facts)
    reached = hit[1] if hit else 0
    tiers = [(n, t) for t in (getattr(eng, "park", None), eng.disk) if t is not None and eng.prefix_disk_ok() and (n := t.peek(ids, above=reached))
             and (not hasattr(t, "worth") or t.worth(ids, n, reached))]
    if tiers:
        hit = eng.prefix_deeper(ln, ids, hit, tier=max(tiers, key=lambda x: x[0])[1], **facts)
    if hit is not None:
        hit = eng.prefix_checked(ln, hit, **facts)
    return hit if hit is not None else eng.prefix_empty(ln, ids, **facts)


def image_end(s) -> int:
    """the first prompt row after the last image of request `s` (0: text only)"""
    return max((sp.end for sp in s.vl), default=0) if s.vl else 0


def images_ahead(s, pos: int) -> bool:
    """image rows of `s` are still to be read from prompt row `pos`; False: every later row is text (prefill passes, decode, speculation)"""
    return pos < image_end(s)


def rope_delta(s) -> int:
    """positions - row index of the rows after the images of `s` (mrope packs), else 0"""
    return s.rope.delta_at(len(s.rope)) if s.vl and s.rope is not None else 0


def model_ids(s, ids):
    """`ids` (prompt prefix keys, then generated tokens) as the model read them: the image token over the spans of an image prompt"""
    return [*s.rids[:len(ids)], *ids[len(s.ids):]] if s.vl else ids


def set_vision(ex, s, cached: int) -> None:
    """the image rows / mrope ids of the request now on executor `ex` (graph.exec.Executor.vision: its prompt rows from `cached`), None for text"""
    run = None
    if s.vl:
        from kyojin_core.vision.graph_hook import VisionRun
        run = VisionRun(s.vl, s.rope, start=cached, end=len(s.ids))
    ex.vision = run


# MLX-ONLY: torch sessions keep their delta in the pool (SessionPool.set_rope_delta) and their VisionRun to the end of the prompt (set_vision)
def set_lane_vision(ex, s, cached: int) -> None:
    """the image context of the request now on executor `ex`, its next prompt row being `cached`: the rope delta of its text rows (what a
    batched pass and a compiled step read) and, while image rows are left, their VisionRun (graph.exec.Executor.vision), else None"""
    run = None
    if images_ahead(s, cached):
        from kyojin_core.vision.graph_hook import VisionRun
        run = VisionRun(s.vl, s.rope, start=cached, end=len(s.ids))
    ex.vision, ex.rope_delta = run, rope_delta(s)


def clear_vision(ex) -> None:
    """the request left executor `ex`: nothing of its images stays for the next one"""
    ex.vision, ex.rope_delta = None, 0


def park_lane(host, ln, reason, extra=None):
    """a lane leaves: its spec stats, the store settles its state, a clean end (stop / length) keeps it for the next turn, and so does a cancelled one
    where the store can (keeps_cancelled: the client's next turn has the same history); a failed one is dropped; -> the finish extra"""
    store = host.lane_store_for(ln)
    fin_extra = store.spec_extra(ln, extra)                  # read before the store tears the lane's counters down
    settled = store.flush(ln)
    if reason in ("stop", "length") or (reason == "cancelled" and getattr(store, "keeps_cancelled", None) is not None and store.keeps_cancelled(ln)):
        snap, disk = store.park_facts(ln, settled)
        store.keep(ln, snap, disk)
    else:
        store.drop(ln)
    store.release(ln)
    return fin_extra


def decode_rows(host, dec: list) -> list:
    """one plain decode round of the lanes `dec` (all of one store) -> [(lane, [token, ...])]: the store drops what cannot follow a plain round, then runs the forward"""
    store = host.lane_store_for(dec[0] if dec else None)
    store.prepare(dec)
    return store.decode(dec)


def prefill_part(host, ln, part, on_chunk):
    """one forward over a lane's prompt piece -> its last logits row (None: the lane ended in the store, a failed / cancelled read); then the fed + tap bookkeeping"""
    store = host.lane_store_for(ln)
    t0 = time.perf_counter()
    lg = store.prefill(ln, part, on_chunk)
    if lg is None:
        return None
    note_read(host, store, len(part), t0, lambda: ln.off + len(part) >= len(ln.s.ids))
    store.fed(ln, part)
    return lg


def note_read(host, store, rows: int, t0: float, last) -> None:
    """what a prompt read that began at t0 costs here: every tier weighs a restore against it (restore_cost.RestoreCost). A store whose forward returns while the device still runs
    it (`wait_read`) is timed on the forward that ends a prompt (last()), whose row is read next in any case; the time of a launch would refuse every restore"""
    held = lambda name: t if (t := getattr(host, name, None)) is not None else getattr(getattr(host, "engine", None), name, None)
    if not (tiers := [t for name in ("park", "disk") if hasattr(t := held(name), "note_read")]):
        return
    if (wait := getattr(store, "wait_read", None)) is not None:
        if not last():
            return
        wait()
    seconds = time.perf_counter() - t0
    for tier in tiers:
        tier.note_read(rows, seconds)


def mixed_rows(host, dec: list, packed: list):
    """one forward over the next row of every lane of `dec` and the prompt slices `packed` [(lane, part, is_last)] -> ({id(lane): its last logits row}, the\n    tokens of `dec`), None: it failed and the store ended its lanes. The store's `mixed(lanes, parts, head, n_dec)` runs the rows and returns one row per lane\n    index of `head`; its `picks(dec, rows)` chooses the decoders' tokens"""
    store, n = host.lane_store_for(None), len(dec)
    lanes = [*dec, *(ln for ln, _, _ in packed)]
    parts = [*([ln.nxt] for ln in dec), *(part for _, part, _ in packed)]
    head = [*range(n), *(n + k for k, (_, _, last) in enumerate(packed) if last)]
    t0 = time.perf_counter()
    rows = store.mixed(lanes, parts, head, n)
    if rows is None:
        return None
    if not dec:                                              # prompt rows alone: a decode row beside them would be charged to the read
        note_read(host, store, sum(map(len, parts)), t0, lambda: any(last for *_, last in packed))
    return {id(lanes[i]): row for i, row in zip(head, rows)}, store.picks(dec, rows[:n]) if dec else []


def spec_plan(host, dec: list):
    """the plan of one speculative round (`UnifiedRoundMixin._spec_round` runs it): None = plain decode, False = the round was taken / its error handled"""
    store = host.lane_store_for(dec[0] if dec else None)
    if store.lone_round(dec):
        return False
    if not store.spec_ok(dec):
        return None
    return store.spec_plan(dec)


def spec_round(stats, gate, n: int, rows: int, draft, *, prep=None, plain_ms=None, skip_key=None, on_error=None, gate_kw=None):
    """ONE speculative round of every store -> its plan (the Scheduler runs it: verify, per-lane callbacks, gate / stats close), None = plain decode,
    False = the round's error was handled (`on_error`). The gate (`gate` None: the drafts are given, go): skip -> `prep()` readies the store's state (None: plain)
    -> decide; then the store's `draft(go, state)` sources the drafts and
    returns the plan's fields (None: plain): ver, items, kw, `drafted(i)` / `finish(i, ln, r)` of the lane close, optional bc / fin_kw / rounds / plain_rounds / plain_time / t0 (the
    instant the round is timed from, when it began before the verify pass)"""
    if gate is not None and skip_key and gate.skip(n):
        bump_stat(stats, skip_key)
        return None
    state = prep() if prep is not None else None
    if prep is not None and state is None:
        return None
    go = gate is None or gate.decide(n, rows, plain_ms, **(gate_kw or {}))
    try:
        plan = draft(go, state)
    except Exception as exc:                                 # noqa: BLE001
        if on_error is None:
            raise
        on_error(exc)
        return False
    if plan is None:
        return None
    p = {"bc": None, "fin_kw": None, "rounds": 1, "plain_rounds": "batch_spec_plain_rounds", "plain_time": "t_batch_spec_plain_s", **plan}
    return {"ver": p["ver"], "bc": p["bc"], "items": p["items"], "kw": p["kw"], "fin_kw": p["fin_kw"], "t0": p.get("t0"), "gate": gate, "use_spec": go, "stats": stats,
            "round_key": "batch_spec_rounds" if go else p["plain_rounds"], "time_key": "t_batch_spec_s" if go else p["plain_time"],
            "on_lane": lambda i, ln, r, dt: close_lane(i, ln, r, dt, p["drafted"], p["finish"], p["rounds"]), **({} if on_error is None else {"on_error": on_error})}


def close_lane(i: int, ln, r, dt: float, drafted, finish, rounds: int) -> tuple:
    """a verified lane's round close, one body for every store: the copy drafter sees the outcome, a lane with a drafter counts it,
    then the store's `finish(i, ln, r)` keeps the tokens / ends the lane -> (drafted, accepted) as the round close books them"""
    cp, n = getattr(ln, "cp", None), drafted(i)
    if cp is not None and n:
        cp.observe(r.accepted, len(r.emitted), dt * 1e3, n, captured=True)
    out = (0, 0)
    if getattr(ln, "dr", None) is not None:
        bump_lane_spec(ln, n, r.accepted, rounds)
        out = (n, r.accepted)
    finish(i, ln, r)
    return out


def mark_resume(host, ln) -> None:
    """a prompt pass of the lane just ended at ln.off, short of the prompt's end: the resume marks wanted at or before it (ln.resume,
    sched.resume_points) are taken here as one lead mark, under the lead marks' count and byte limits. Only for a state that cannot rewind"""
    due = getattr(ln, "resume", None)
    if not due or due[0] > ln.off:
        return
    at = ln.off
    while due and due[0] <= at:
        due.pop(0)
    if at < len(ln.s.ids) and at not in ln.s.cuts and host._pc_needs_snapshot():   # a cut there is marked already
        host.lane_store_for(ln).mark(ln, at, None, True)


def mark_slice(host, ln, hn, last: bool) -> None:
    """the marks the prompt rows read so far (ln.off) reached, every engine: the point a waiting follower shares (ln.coal), the points planned ahead
    (ln.leads, sorted; one the read passed without stopping is lost), the deepest turn cut; then the last slice arms the lane's decode"""
    store, at = host.lane_store_for(ln), ln.off
    cut = max(getattr(ln.s, "cuts", ()), default=0)
    if ln.coal and not ln.coal_marked and at == ln.coal:
        store.mark(ln, at, hn, False)
        if cut == at and not ln.marked:
            ln.marked = True
        else:
            store.shared_base(ln)
        ln.coal_marked = True
    while ln.leads and ln.leads[0] <= at:
        if ln.leads.pop(0) == at:
            store.mark(ln, at, hn, True)
    if cut and at == cut and not ln.marked:
        store.mark(ln, at, hn, False)
        ln.marked = True
    if last:
        store.arm(ln, hn)
