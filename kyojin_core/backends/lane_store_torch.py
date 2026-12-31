# SPDX-License-Identifier: MIT
"""LaneStore of the torch paged pool (CUDA / ROCm): a lane is a pool session keyed by `ln.sid`; `host` is the BatchGraphEngine."""
from __future__ import annotations

import contextlib
import time

from kyojin_core.engine import lone, pick, sched
from kyojin_core.engine.lane_ops import LaneStore, pipeline_plan, reuse_prefix, spec_round
from kyojin_core.engine.lanes import bump_stat, decode_round, is_oom
from kyojin_core.engine.pick import mark_picks
from kyojin_core.engine.prefix_cache import PrefixPolicy
from kyojin_core.engine.runtime_iface import get_runtime
from kyojin_core.kv import window_rows
from kyojin_core.kv.live import PAST_CTX
from kyojin_core.spec.binder import MIN_FREE_GIB_DEFAULT, free_vram_bytes, size_need_gib
from kyojin_core.spec.sampler import may_draft, pick_window, target_probs
from kyojin_core.spec.state_iface import head_pick
from kyojin_core.vision.base import Encoded


def _slot_can_draft(sl) -> bool:
    return may_draft(getattr(sl, "pick", None)) and sl.dr is not None and getattr(sl.dr, "slot_head", True)


def _gate(host, dec: list):
    if hasattr(host, "_adapt"):
        return host._adapt(dec)
    gates = getattr(host, "_bs_gates", None)
    return None if not gates else gates.get("adapt")


def device_pending(dec: list, can_draft=None) -> tuple:
    """(pending rows per slot, slots that lag) of a device-drafted round. A drafting slot whose tap queue is not ready or whose context is out of
    step lags: it gets None like a slot that does not draft, the others draft on. A queue that is not ready is not consumed"""
    flags = [sl.dr is not None for sl in dec] if can_draft is None else list(can_draft)
    pend, lagging = [None] * len(dec), []
    for i, (sl, ok) in enumerate(zip(dec, flags)):
        if not ok:
            continue
        if not (hasattr(sl.dr, "queued") and sl.dr.queued() is None):
            pend[i] = sl.dr.pending()
        if pend[i] is None:
            lagging.append(i)
    return pend, lagging


def draft_room(pool, need_gib=None) -> bool:
    """is need_gib of device memory left (None: the floor of one more captured graph; unknown free memory never blocks)"""
    free = free_vram_bytes(getattr(pool, "dev", None))
    return free is None or free >= (size_need_gib() if need_gib is None else need_gib) * (1 << 30)


class TorchLaneStore(LaneStore):
    retries_admission = True

    def __init__(self, host):
        self.host = host

    def make_room(self) -> None:
        """the speculative graphs, the kept sessions and the allocator cache; the plain step's graphs stay (a launched step may run on them)"""
        host = self.host
        host._free_spec_graphs()
        host._free_retained()
        host._bump("oom_retry")

    # ---- admit_lane
    def take(self, s):
        from kyojin_core.server.batch_engine import _Slot
        return _Slot(None, s, None)                          # its session is the one the prefix reuse picks

    def reuse(self, ln, s, pick) -> int:
        """the pool session the prompt starts on"""
        host = self.host
        if not draft_room(host.pool, MIN_FREE_GIB_DEFAULT):  # a full device: the slot's state (drafter ring, forked prefix) goes before the graphs kept for speed
            host._free_spec_graphs()
        lone = not host.act and not host._company()          # the lone hit rules (lead-mark pick, the lone floor, the single session reused)
        rope = s.rope                                        # the delta this request computes (M-RoPE image prompt; text = 0): diagnostic only
        kept, had = {e[0] for e in host.kept}, set(host.pool.sess)
        rows, raised = len(s.ids) + PAST_CTX, host._plan_ctx         # raised: a conversation may be longer than the planning context
        try:
            with host.pool.sized_for(rows) if raised else contextlib.nullcontext():   # a long prompt: a session it opens is sized for it
                sid, cached = reuse_prefix(host, ln, s.ids, lone=lone, share=not lone, pick=pick, rope_delta=rope.delta_at(len(rope)) if rope is not None else 0)
        except BaseException:
            self._drop_orphans(kept, had)                    # no lane holds them yet: abandon() would not see them
            raise
        if raised:
            host.pool.widen(sid, rows)                       # and a session it took over: sized for this request
        s.admit_sid = ln.sid = sid
        ln.keep = sid == host.sid
        host._vision_on(sid, s, cached)
        for o in host.act.values():
            o.s.decode_path = None                           # company: its decode rate is no single-request rate any more
        s.decode_path = "plain" if lone and cached > 0 else None        # a lone prefix hit decoding plain (_note_rates)
        return cached

    def _drop_orphans(self, kept: set, had: set) -> None:
        """a prefix reuse died: a session it took off the kept list or opened belongs to nobody, and would hold its KV and its pool slot for the
        life of the server. It goes (its state may be half set back); the single session, which is never closed, starts over."""
        host = self.host
        for sid in (kept | (set(host.pool.sess) - had)) - {e[0] for e in host.kept} - set(host.act):
            if sid == host.sid:
                host._reset_in_place()
            elif sid in host.pool.sess:
                host.prefix.forget(sid)
                host.pool.close(sid)

    def opened(self, ln, s, cached: int) -> None:
        """the mark due where the state already stands, the lead marks ahead, the lane's drafter"""
        host, sid = self.host, ln.sid
        sess, keep = host.pool.sess.get(sid), sched.pc_keep() > 0
        cut = max(s.cuts, default=0) if keep else 0
        if sess is not None:
            due, lead, ln.marked = PrefixPolicy.standing_mark(s.ids, s.cuts, cached, cut, sess.get("psnap"), sess.get("lead_snaps"))
            if due:
                host._mark(sid, s, due, lead=lead)
        ln.leads = [c for c in sched.mark_plan(s.cuts, cached, keep) if c < cut]
        ln.resume = sched.resume_points(len(s.ids), cached, s.cuts) if keep else []
        if sess is not None:
            window_rows.plan(sess["ex"].state, host._slot_target(ln) + window_rows.VERIFY_ROWS)
        host._init_slot_dr(ln, cached=cached)
        gs = sess.get("gspec") if sess is not None else None
        if ln.dr is not None and ln.dr is not (gs.dr if gs is not None else None):
            host.pool.set_rope_delta(sid, sess["ex"].rope_delta)   # a slot head of its own (_vision_on already set the session's): this request's delta, 0 for text

    def abandon(self, ln, s, oom: bool) -> None:
        host, sid = self.host, ln.sid
        if sid is None:
            return
        host.act.pop(sid, None)
        host.prefix.forget(sid)                              # (a kept session handed out is already off the list; never leave a stale entry)
        if ln.keep:
            host._reset_session()
        else:
            host.pool.close(sid)

    def mark(self, ln, pos: int, hn, lead: bool) -> None:
        self.host._mark(ln.sid, ln.s, pos, lead=lead, hn_last=None if lead else hn)

    def shared_base(self, ln) -> None:
        sess = self.host.pool.sess.get(ln.sid) or {}
        if sess.get("psnap") is not None:
            sess["base_psnap"] = sess.pop("psnap")

    def arm(self, ln, hn) -> None:
        if not ln.marked:
            self.host._mark(ln.sid, ln.s, hn_last=hn)
            ln.marked = True

    # ---- park_lane
    def spec_extra(self, ln, extra):
        from kyojin_core.engine.lanes import lane_spec_extra
        return lane_spec_extra(ln.spec_rounds, ln.draft_n, ln.draft_acc, "batch_spec", base={"spec": "batch"}, extra=extra)

    def flush(self, ln) -> bool:
        host = self.host
        host._lanes_set.remove(ln)
        self._land(ln)
        if host._bs is not None and ln.sid in host._bs["sids"]:
            host._drop_bs()
        host._disarm(ln.sid)                                 # a kept session holds no verify records (its next lone GraphSpec arms its own)
        return True

    def _flying(self):
        """the step launched ahead and not read yet (BatchGraphEngine._flying)"""
        return getattr(self.host, "_flying", None)

    def _land(self, ln) -> None:
        """a lane leaves with a step in flight: the row launched for it is given back; the others still read theirs"""
        host, fl = self.host, self._flying()
        if fl is not None and any(x is ln for x in fl[0]):
            host.pool.give_back(ln.sid)
            if not any(x is y for x in fl[0] for y in host._lanes()):
                host._flying = None

    def park_facts(self, ln, settled: bool) -> tuple:
        return False, False

    def keeps_cancelled(self, ln) -> bool:
        """a cancelled request's session holds whole rows (its prompt so far, then the tokens it wrote): worth a seat from the shortest reusable prefix on"""
        sess = self.host.pool.sess.get(ln.sid)
        return sess is not None and int(sess.get("pos", 0)) >= max(1, sched.pc_min())

    def keep(self, ln, snap: bool, disk: bool) -> None:
        self.host._keep_or_close(ln)                         # kept for the next turn of this conversation

    def drop(self, ln) -> None:
        from kyojin_core.server.batch_slots import _pop_snaps
        pool = self.host.pool
        if not ln.keep:
            pool.close(ln.sid)                               # cancelled / failed: the request's KV is freed with its session
        else:
            _pop_snaps(pool.sess.get(ln.sid))                # cancelled / failed self.sid: release pinned snapshot

    # ---- spec_plan
    def lone_round(self, dec: list) -> bool:
        return self._flying() is None and lone.resume_session(self.host, dec)          # a lone lane decodes on its session's GraphSpec: True = the tick's tokens were taken there

    def spec_ok(self, dec: list) -> bool:
        host = self.host
        if self._flying() is not None:
            return False                                     # its tokens are read first
        dr0 = next((sl.dr for sl in dec if _slot_can_draft(sl)), None)
        if dr0 is not None and getattr(dr0, "depth", None) is not None and host._past_spec_bound(dec, int(dr0.depth) + 1):
            return False
        return host._can_batch_spec(dec)

    def drafting(self, dec: list) -> bool:
        """these lanes' batched drafted rounds won at this width and their graphs are held (same sessions, same executors): no capture, no probe"""
        host, bs = self.host, self.host._bs
        if bs is None:
            return False
        dec = host._compose(dec)
        sids = tuple(sl.sid for sl in dec)
        g = _gate(host, dec)
        return bs["sids"] == sids and all(ex is host.pool.sess[s]["ex"] for ex, s in zip(bs["execs"], sids)) \
            and g is not None and g.won(len(dec)) and self.spec_ok(dec)

    def spec_plan(self, dec: list):
        """the batched verify round of the pool's sessions (device draft + verify graphs); None = plain decode"""
        host = self.host
        from kyojin_core.server import batch_vram
        from kyojin_core.server.batch_engine import BS_STABLE_TICKS, LOST_ROUNDS, _NO_PUSH, batch_draft_for, pick_rows
        from kyojin_core.spec.round import pushed_keep
        from kyojin_core.backends.cuda.graph_decode import BatchGraphDecode
        from kyojin_core.spec.batch_spec import DeviceRows, DeviceVerify, GraphsBuilt, PlainVerify, VerifyGraphs, learn_ranked, spec_fits_delta, spec_kmax, spec_rows_cap
        from kyojin_core.spec import head_ops as HO
        from kyojin_core.spec.policy import BatchLength
        from kyojin_core.spec.round import SpecState
        from kyojin_core.spec.state_iface import arm_states, verify_pass

        sids, t0 = tuple(sl.sid for sl in dec), host._round_from(dec)      # priced as a plain round is: the drafting and the host work since the last round included
        gate = _gate(host, dec)
        if gate is not None:
            gate.lanes(len(dec), [getattr(sl, "s", None) for sl in dec])
        if host._bs_no_fit == sids:
            return None
        can_draft = [_slot_can_draft(sl) for sl in dec]
        active_drs = [sl.dr for sl, ok in zip(dec, can_draft) if ok]
        if not active_drs:
            return None
        drs_all = [sl.dr if ok else None for sl, ok in zip(dec, can_draft)]
        N, depth = len(dec), int(active_drs[0].depth)
        M = depth + 1
        kmax = spec_kmax(N, depth, spec_rows_cap(getattr(host.pool, "be", None)))
        if kmax < 1 or host._past_spec_bound(dec, M):
            return None

        fit = None                                            # verify rows the device memory holds now; None = not accounted (one lane, no accelerator)
        if N > 1:
            # slot-arena graphs serve any sessions of their row bucket (the power of two that holds N) and are not in _bs. A plain graph verifies nothing,
            # and with the arena latched off the round captures per set
            held = getattr(host, "_abad", None) is None and any(N <= b < 2 * N and any(rows > 1 for rows, _ in k["vg"]) for b, k in getattr(host, "_abk", {}).items())
            new = not held if host._bs is None else host._bs["sids"] != sids     # a capture is due: the round wants its full length
            fit = host._draft_rows_reclaimed(new, N * (kmax + 1) if new else 2 * N)
        if fit is not None and fit < 2 * N:                   # not one draft a lane: the graphs held go (this set captures its own again) ...
            host._free_spec_graphs()
            host._reclaim_dead()
            fit = host._draft_rows_free(True)
            if fit < 2 * N:                                   # ... and with still no room the batch decodes plain
                bump_stat(host.stats, "batch_spec_vram_plain")
                self._drop_drafters(dec, keep=True)                    # a dip: the sessions keep their drafters for their next turn
                return None

        def _prep():                                         # the batched graphs of this session set (rebuilt on a change) -> bs, None = plain decode
            bs = host._bs
            host._bs_tick, host._spec_idle = (0, 0), False
            ab = host._arena_bs(dec, sids, M, depth)
            if ab is not None:
                return ab
            arena_gen = getattr(host.pool, "_arena_gen", 0)
            if bs is None or bs["sids"] != sids or bs.get("arena_gen") != arena_gen \
                    or len(bs["drs"]) != len(drs_all) or any(a is not b for a, b in zip(bs["drs"], drs_all)) \
                    or any(bs["execs"][i] is not host.pool.sess[s]["ex"] for i, s in enumerate(sids)):
                if host._bs_built is not None and host._bs_built != sids:
                    host._bs_wait = (sids, host._bs_wait[1] + 1 if host._bs_wait[0] == sids else 1)
                    if host._bs_wait[1] < BS_STABLE_TICKS:
                        bump_stat(host.stats, "batch_spec_set_wait")
                        return None
                host._bs_built, host._bs_wait, host._bs_tick = sids, (None, 0), (1, 0)
                old = bs["sids"] if bs is not None else ()
                host._drop_bs()
                for sid in old:
                    if sid not in sids:
                        host._disarm(sid)
                host._clear_batch_graphs()
                get_runtime("torch").empty_cache()                   # dropped graph pools go back before the next capture
                execs = [host.pool.sess[s]["ex"] for s in sids]
                if not spec_fits_delta(host.pool.g, [(host.pool.sess[sl.sid]["ex"], host._slot_target(sl), sl.dr) for sl in dec], depth):
                    return host._no_fit(sids)
                for ex, dr in zip(execs, drs_all):
                    if dr is not None:
                        dr.ext, dr.depth = 0, depth
                    arm_states(ex.state, M)
                _last, _hl = get_runtime("torch").token_slots(N, str(getattr(execs[0].be, "dev", "cuda")))
                # no arena step between the drafted rounds: it may arm and adopt a session, under graphs captured on its own tensors. A plain
                # round gives the arena back (_spec_plain): an adoption there moves pool._arena_gen, which drops or rebuilds these graphs
                bs = host._bs = {
                    "sids": sids, "execs": execs, "drs": drs_all, "arena_gen": getattr(host.pool, "_arena_gen", 0),
                    "bp": None, "bd": batch_draft_for(active_drs)(drs_all, warmups=1), "last": _last, "hl": _hl,
                }
            host.pool.arena_plain_off = True                         # (a plain round between two drafted ones gave the arena back)
            return bs

        def _draft(use_spec, bs):
            sess = host.pool.sess
            at, out = [int(sess[s]["pos"]) for s in sids], [getattr(getattr(sl, "s", None), "n_gen", 0) for sl in dec]
            hold = batch_vram.Held([(sess[s]["ex"], p, M) for s, p in zip(sids, at)], host._free_for_retry) if batch_vram.tight() else None
            undo.update(at=at, out=out, hold=hold, picks=mark_picks([getattr(sl, "pick", None) for sl in dec]))
            ln = host._bs_len.get((N, kmax))                 # the round times of a width outlive the set of sessions
            if ln is None:
                ln = host._bs_len[N, kmax] = BatchLength(kmax, warm=4 if kmax >= 8 else 2)
            taps, bd = list(host.pool.spec_head[1]), bs["bd"]
            bd.want_ps = True                                # draft probabilities share the rows out (BatchLength.share), slot arena or per set
            bp = bs["bp"]
            if not use_spec and bp is None:
                bp = bs["bp"] = bs["mk_view"](1) if bs.get("arena") else BatchGraphDecode(bs["execs"], warmups=1, rows=1)
            vg = bs.get("vg")
            if vg is None:
                def _make(rows, total):
                    if rows == 1 and bs["bp"] is not None:         # nobody drafts: the plain rounds' own graph
                        return bs["bp"]
                    if bs.get("arena"):
                        return bs["mk_view"](rows, total)
                    return BatchGraphDecode(bs["execs"], warmups=1, rows=rows, wrap=verify_pass if rows > 1 else None, total=total)
                vg = bs["vg"] = VerifyGraphs(_make, bs.get("lanes", N), kmax, held=bs.get("held"), shared=lambda: ln.shared)
            built = GraphsBuilt([*vg.graphs.values(), bp, bd.gf], heads=drs_all if use_spec else ())
            p0s = [int(host.pool.sess[sl.sid]["pos"]) for sl in dec]
            a0 = batch_vram.vram_begin() if use_spec and N > 1 else None
            if use_spec:
                HO.flush_together(drs_all)                        # the rows the last round kept, every session's in one head pass
                pend, lagging = device_pending(dec, can_draft)
                drafting = [ok and i not in lagging for i, ok in enumerate(can_draft)]
                if lagging:                                   # never silent: /v1/stats counts the lanes and the rounds lost to them
                    bump_stat(host.stats, "batch_spec_lane_lagging", len(lagging))
                    if not any(drafting) or not getattr(bd, "SUBSET", False):
                        bump_stat(host.stats, "batch_spec_lagging_plain")
                        return None
                bd.took = built.take                         # a graph the draft pass brings in this round
                def _verify_graph(ks):
                    cap = ln.cap(level, N)
                    new = not vg.has(ks, cap)
                    g, rows, takes = vg.get(ks, cap)
                    return (built.take(g) if new else g), rows, takes
                def _room(kk):
                    return vg.holds([kk] * N, ln.cap(kk, N)) or (draft_room(host.pool) and (fit is None or N * (kk + 1) <= fit))
                plain = host._plain_rt.get(N, [0, None])[1]
                level = ln.pick(None if plain is None else 1e3 * plain, _room)          # the round's length = its row budget
                if fit is not None:
                    level = min(level, fit // N - 1)                                     # at least 1: a round with less room never gets here
                for sl in dec:                                # a ranked draft meets the noise of the positions ahead: draws made elsewhere are spent
                    if (align := getattr(sl.pick, "align", None)) is not None:
                        align(sl.s.n_gen)

                def _plan(ps):
                    nonlocal level
                    # slot-arena graphs are held per row total whatever the sessions, so another length costs no capture: this round's drafts choose it
                    if ps and bs.get("arena"):
                        level = ln.choose(ps, level, _room)
                    return ln.plan(ps, level, drafting)
                bc = DeviceRows(range(N), pend, p0s, [sl.nxt for sl in dec], picks=[sl.pick for sl in dec], drafters=list(drs_all), plan=_plan)
                dv = DeviceVerify(bs["execs"], bd, _verify_graph, bs["last"], bs["hl"], taps)
            else:
                bc = DeviceRows(range(N), None, p0s, [sl.nxt for sl in dec], drafters=list(drs_all))
                dv = PlainVerify(bs["execs"], bp, taps, choose=lambda rows: pick_rows(dec, rows))
            sts, reasons = [SpecState(drafter=dr or _NO_PUSH) for dr in drs_all], [None] * N
            def _left(i):
                bc.drafters[i], sts[i].drafter = None, _NO_PUSH
            def _finish(i, sl, r):
                if use_spec:
                    ln.took(bc.ks[i], r.accepted)
                    learn_ranked(drs_all[i], r.emitted)
                host.pool.sess[sl.sid]["pos"] = p0s[i] + len(r.emitted)
                if i in getattr(dv, "unfed", ()):              # its drafter is behind the session: it decodes plain to its end
                    self._drop_drafters([sl])
                if reasons[i]:
                    host._leave(sl, reasons[i], extra={"spec": "batch_spec"} if use_spec else None)
                else:
                    sl.nxt = r.emitted[-1]
            def _fin_kw():
                n_built = built.count()
                host._bs_tick = (host._bs_tick[0], n_built)
                steady = not n_built and getattr(bd.gf, "seen", 9) >= getattr(bd.gf, "warm", 0)
                if a0 is not None:
                    a1, peak = batch_vram.vram_after(a0)
                    host._draft_room.observe(sum(bc.ks) + N, a0, a1, peak, bool(n_built))
                if use_spec and steady:
                    ln.timed(level, 1e3 * (host._round_end[1] - t0))
                return {"steady": steady, "retry": LOST_ROUNDS, "shorten": lambda: ln.shorten(level)}
            return dict(
                ver=dv, bc=bc, items=[(sl.s, sts[i], sl.nxt, 0, 0) for i, sl in enumerate(dec)],
                kw={"drafts": "device" if use_spec else [[] for _ in dec], "keep": pushed_keep(lambda i, t: host._push(dec[i].s, t), reasons, _left)},
                drafted=lambda i: bc.ks[i], finish=_finish, rounds=use_spec, fin_kw=_fin_kw, t0=t0)
        undo: dict = {}

        def _failed(exc):
            """a drafted round out of device memory: the drafts are only speed. Nothing out yet: the sessions go back, graphs and kept state go,
            and the next tick decodes these rows plain. Else the error goes up"""
            if not is_oom(exc) or "at" not in undo or [getattr(getattr(sl, "s", None), "n_gen", 0) for sl in dec] != undo["out"]:
                raise exc
            from kyojin_core.engine.graph_decode_ops import fix_state_n
            from kyojin_core.graph.sessions import drop_tap_rows
            from kyojin_core.spec.state_iface import pass_rewinds
            hold, passes = undo["hold"], [(host.pool.sess[sl.sid]["ex"], p) for sl, p in zip(dec, undo["at"])]
            if hold.lost if hold is not None else not all(pass_rewinds(ex.state, p, M) for ex, p in passes):
                raise exc
            batch_vram._cleared(exc)
            for sl, (ex, p) in zip(dec, passes):
                host.pool.sess[sl.sid]["pos"] = p
                drop_tap_rows(host.pool.sess[sl.sid], p)
                fix_state_n(ex.state, p)
            if hold is not None:
                hold.restore()
            undo["picks"]()                                        # grammar states and penalized tokens of the lanes the round had got to
            self._drop_drafters(dec)
            host._free_for_retry()
        return spec_round(host.stats, gate, N, M, _draft, prep=_prep, plain_ms=host._plain_rt.get(N, [0, None])[1], skip_key="batch_spec_lost_skip",
                          on_error=_failed)


    # ---- prefill_part
    def wait_read(self) -> None:
        """a prompt forward returns once it is launched: wait for the device (lane_ops.note_read)"""
        get_runtime("torch").synchronize()

    def prefill(self, ln, part, on_chunk):
        host = self.host
        got = host._encode_lane(ln, len(part))               # the lone prefiller's chunk: the same per-lane image rule as a mixed pass
        if got is not Encoded.READY:
            if got is Encoded.PENDING:                        # no slice ran: the decoders owe nothing for it
                host._pf_gate.unran()
            return None
        ahead = host._ahead(ln, len(part)) if getattr(host.pool, "ssd_reads", lambda sid: False)(ln.sid) else []
        with head_pick(len(part) == 1 and ln.pick is None):          # a lone row may be a replay of the decode step, whose greedy program reads the best token
            lg = host.pool.prefill(ln.sid, part, on_chunk=on_chunk, chunk=len(part), **({"ahead": ahead} if ahead else {}))
        host._arena_early(ln, part)
        return lg.reshape(-1)

    # ---- mixed_rows
    def mixed(self, lanes: list, parts: list, head: list, n_dec: int) -> list:
        from kyojin_core.graph.sessions import drop_tap_rows
        from kyojin_core.server import batch_vram
        pool, want = self.host.pool, set(head)
        sess = pool.sess
        items = [(sl.sid, part, i in want) for i, (sl, part) in enumerate(zip(lanes, parts))]

        row_each = all(len(p) == 1 for p in parts)           # may be a replay of the decode step: the head reads as much as these lanes' draws need

        def run():
            a0 = batch_vram.vram_begin()                     # CUDA: allocated bytes before the step (host-side, no sync); None elsewhere
            with head_pick(row_each and pick_window([ln.pick for i, ln in enumerate(lanes) if i in want])):
                return a0, pool.step_mixed(items)
        at = [int(sess[sid]["pos"]) for sid, _, _ in items]

        def restore():                                       # the decode rows went through before an image prefill that failed
            for (sid, _, _), p in zip(items, at):
                sess[sid]["pos"] = p
                drop_tap_rows(sess[sid], p)
        a0, lg = batch_vram.retry_on_oom(run, [(sess[sid]["ex"], p, len(part)) for (sid, part, _), p in zip(items, at)], self.host._free_for_retry,
                                         restore=restore, copy=self.host._copy_ahead(sum(map(len, parts))))
        from kyojin_core.spec.state_iface import tap_bytes
        self.host._mixed_vg = a0, batch_vram.vram_after(a0), 0 if a0 is None else sum(tap_bytes(sess[sl.sid]["ex"].state) for sl, p in zip(lanes, parts) if len(p) > 1)
        return [lg[lanes[i].sid].reshape(-1) for i in head]

    def picks(self, dec: list, rows: list) -> list:
        from kyojin_core.server import batch_vram
        from kyojin_core.server.batch_engine import pick_rows
        return batch_vram.again(lambda: pick_rows(dec, rows), lambda: self.host._free_for_retry(), [sl.pick for sl in dec])   # the rows are read: a full card here ends no reply

    # ---- decode_rows
    def _launch(self, dec: list, toks=None) -> tuple:
        """ONE batched pool forward over every decoding session (toks: the tokens of the last one, still on the device) and each lane's draw, nothing read
        -> (its tokens on the device or None when a lane drew on the host, a call that reads them)"""
        from kyojin_core.backends import torch_sampler
        pool, picks = self.host.pool, [sl.pick for sl in dec]
        nxt = {sl.sid: sl.nxt for sl in dec}
        from kyojin_core.server import batch_vram
        sess = getattr(pool, "sess", None)                        # a pool without sessions has no positions to put back: no second run
        passes = [] if sess is None else [(sess[sl.sid]["ex"], int(sess[sl.sid]["pos"]), 1) for sl in dec]

        def run():
            with head_pick(pick_window(picks)):                   # greedy and min-p lanes: the round reads the top of each row only
                if toks is not None:
                    return pool.decode_batch(nxt, toks)
                return (pool.decode_batch if len(dec) > 1 or pool._graph_ok(1) else pool.decode_round)(nxt)     # one row on a CUDA backend: the captured graph, not eager steps

        def draw():
            return pick.launch_rows(picks, [lg[sl.sid].reshape(-1) for sl in dec], target_probs, torch_sampler)
        if toks is not None:                                      # launched ahead: never run again here, decode() takes it back and reads the step before
            lg = run()
            t, host = draw()
        else:
            lg = run() if sess is None else batch_vram.retry_on_oom(run, passes, self.host._free_for_retry, lambda: self._rows_back(dec, [p[1] for p in passes]))       # a full card at a decode step: give back, run it again
            t, host = batch_vram.again(draw, lambda: self.host._free_for_retry(), picks)
        return t, (get_runtime("torch").read_later(t) if t is not None else lambda: host)

    def _rows_back(self, dec: list, at: list) -> None:
        """the sessions of `dec` stand at rows `at` again (row-counter states: what was written past them is written over)"""
        from kyojin_core.engine.graph_decode_ops import fix_state_n
        from kyojin_core.graph.sessions import drop_tap_rows
        sess = self.host.pool.sess
        for sl, p in zip(dec, at):
            sess[sl.sid]["pos"] = p
            drop_tap_rows(sess[sl.sid], p)
            fix_state_n(sess[sl.sid]["ex"].state, p)

    def _launch_ahead(self, dec: list, toks) -> None:
        """the step after the one in flight, launched on its tokens. Only speed: out of device memory, the sessions go back to the step in flight
        (launch_ok: their states give rows back), memory is given back and nothing is launched; its tokens are read as ever"""
        from kyojin_core.server import batch_vram
        host = self.host
        sess = getattr(host.pool, "sess", None)
        at = None if sess is None else [int(sess[sl.sid]["pos"]) for sl in dec]
        try:
            host._flying = (list(dec), *self._launch(dec, toks))
        except Exception as exc:                                       # noqa: BLE001
            if at is None or not is_oom(exc):
                raise
            batch_vram._cleared(exc)
            self._rows_back(dec, at)
            host._free_for_retry()
            bump_stat(host.stats, "batch_ahead_oom")
            return
        bump_stat(host.stats, "batch_ahead_rounds")

    def _ahead(self, dec: list) -> bool:
        """may the step after the one in flight be launched before that one is read (lane_ops.pipeline_plan)? Not past a prompt that waits, nor for a
        drafter that follows the rows"""
        host = self.host
        ok = getattr(host.pool, "launch_ok", None)
        if ok is None:
            return False
        return pipeline_plan(len(dec), len(dec) > 1 and all(pick.on_device(sl.pick) for sl in dec), all(sl.dr is None for sl in dec),
                             min(sl.s.max_new - sl.s.n_gen for sl in dec),
                             lambda: any(ln.nxt is None for ln in host._lanes()) or not ok([sl.sid for sl in dec]))[0]

    def plain_ran(self, dec: list, ms: float) -> None:
        pool = self.host.pool                                    # an eager round of a set whose graph is still to come is no price
        settling = self.host._bs_wait[0] == tuple(sl.sid for sl in dec)     # held back until the changed set holds: no probe could have taken it
        capable = getattr(pool, "ahead_capable", None)           # structural, not launch_ok: that one also reads the last round's state
        ahead = capable is not None and all(pick.on_device(sl.pick) and (sl.dr is None or getattr(sl.dr, "slot_head", False)) for sl in dec) \
            and capable([sl.sid for sl in dec])                  # (a drafter that is no slot head never leaves its lane: _let_go)
        replayed = pool._plain_replayed if hasattr(pool, "_plain_replayed") else getattr(pool, "_plain", True) is not None
        sess = getattr(pool, "sess", None)
        g = _gate(self.host, dec)
        if g is not None:
            g.ran(len(dec), ms / 1e3, steady=bool(replayed) or not pool._graph_ok(len(dec)),
                  able=not settling and any(_slot_can_draft(sl) for sl in dec), followed=any(sl.dr is not None for sl in dec),
                  ahead=ahead, at=None if sess is None else (tuple(sl.sid for sl in dec), sum(int(sess[sl.sid]["pos"]) for sl in dec) // len(dec)))

    def _let_go(self, dec: list) -> None:
        """a batch that decodes plain and will not draft again (AdaptGate.keeps): its lanes leave their batched drafters, which would follow every row and keep the next step from
        being launched ahead. Their sessions keep the drafter (it holds the prompt's rows): a later request continues or clones it"""
        host = self.host
        if len(dec) < 2 or getattr(host.pool, "launch_ok", None) is None:
            return
        drs = [sl.dr for sl in dec if sl.dr is not None]
        if not drs or not all(dr.slot_head for dr in drs) or not all(pick.on_device(sl.pick) for sl in dec):
            return
        gate = _gate(host, dec)
        if gate is None:
            return
        gate.lanes(len(dec), [getattr(sl, "s", None) for sl in dec])
        if gate.keeps(len(dec)):
            return
        if host._bs is not None:
            host._drop_bs()
        self._drop_drafters(dec, keep=True)

    def _drop_drafters(self, dec: list, keep: bool = False) -> None:
        """the lanes leave their batched drafters and their verify records: they decode plain to their end. keep: the drafter stays on its
        session (no memory is short), behind the rows from here on; it is only read again through can_reuse_prefix, which checks its own tokens"""
        host = self.host
        for sl in dec:
            if sl.dr is not None:
                sl.dr = None
                if not keep:
                    host._drafter_lost(sl)
                host._disarm(sl.sid)

    def decode(self, dec: list) -> list:
        """one plain round: the step in flight (or one launched now) is read, after the next one was launched on its tokens: the device goes from one to the
        next while the host hands the tokens out"""
        host = self.host
        flying, host._flying = self._flying(), None
        if flying is None:
            self._let_go(dec)

        def _step():
            lanes, toks, read = flying or (dec, *self._launch(dec))
            if toks is not None and len(lanes) == len(dec) and all(a is b for a, b in zip(lanes, dec)) and self._ahead(dec):
                self._launch_ahead(dec, toks)
            got = dict(zip(map(id, lanes), read()))
            return [got[id(sl)] for sl in dec]
        return decode_round(dec, _step, host.stats, plain_rt=host._plain_rt, t0=host._round_from(dec) if flying else None)
