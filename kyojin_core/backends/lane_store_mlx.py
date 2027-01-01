# SPDX-License-Identifier: MIT
"""LaneStore of the MLX wave's batch lanes: a lane owns its stepper state (`ln.st`); `host` is the Wave."""
from __future__ import annotations

import contextlib
import time

from kyojin_core.backends.mlx_state import _fresh_state
from kyojin_core.engine import sched
from kyojin_core.engine.chunk import half_rows
from kyojin_core.engine.pick import pick_rows
from kyojin_core.engine.prompt_read import tap_tail_add
from kyojin_core.engine.lane_ops import (LaneStore, clear_vision, gap_decision, images_ahead, model_ids, pipeline_plan, resync_decision, reuse_prefix,
                                      rewind_budget, roll_due, rope_delta, set_lane_vision, spec_round, wave_precheck)
from kyojin_core.backends import mlx_memory
from kyojin_core.spec.sampler import pick_window
from kyojin_core.spec.state_iface import head_pick


def resumes_cold(ln) -> bool:
    """the lane's drafter goes on after plain rounds without the rows it missed (spec/graph_spec.resume): no rewind point, no replay"""
    return bool(getattr(ln.dr, "resumes_cold", False))


def _ahead(lanes: list, toks: list) -> None:
    """the token each lane's state takes in the step just launched (MlxLaneStore.flush)"""
    for ln, t in zip(lanes, toks):
        ln.ahead = t


class MlxLaneStore(LaneStore):
    def __init__(self, host):
        self.host = host
        self._why = None                                     # why the plain round about to run is plain (telemetry; None: no spec round was tried)
        self._gate = None                                    # the gate that keeps the plain rounds going on now (None: no gate asked for them)
        self._run = None                                     # plain rounds it keeps from here (None: to the end of the requests)
        self._gkw = {}                                       # greedy kwarg of the active plain stretch (kept if _fail clears ln.pk)
        self._ref = False                                    # what the last plain round says about the plain price (BreakEvenGate.plain)
        self._drafted = False                                # the last round drafted: the next plain one takes the lane states back, it is no price

    # ---- admit_lane
    pick_attr = "pk"

    def take(self, s):
        ln = self.host.take()
        ln.dr = None
        return ln

    def reuse(self, ln, s, pick) -> int:
        cached = reuse_prefix(self.host.engine, ln, s.ids, taps=self.host.spec)[1]
        if ln.st.ex is not None:
            set_lane_vision(ln.st.ex, s, cached)                  # also over what a pooled lane's last request left
        return cached

    def opened(self, ln, s, cached: int) -> None:
        self.host.engine.stats["batch_admitted"] += 1

    def abandon(self, ln, s, oom: bool) -> None:
        """the lane back to the pool, empty; out of memory: the lane, the pool and the retained snapshots go"""
        w = self.host
        w.lanes.remove(ln)
        with contextlib.suppress(Exception):
            _fresh_state(ln.st)
        if oom:
            w.engine._free_retained()
        else:
            ln.s, ln.fed = None, []
            w.idle.append(ln)

    def mark(self, ln, pos: int, hn, lead: bool) -> None:
        from kyojin_core.spec.lane_rounds import _lane_tail
        self.host.engine.mark_lane(ln, pos, _lane_tail(ln))

    def arm(self, ln, hn) -> None:
        ln.s.t_last = time.perf_counter()
        self.host.arm(ln)

    # ---- park_lane
    def spec_extra(self, ln, extra):
        from kyojin_core.engine.lanes import lane_spec_extra
        return lane_spec_extra(*ln.sp, "batch", extra=extra, override_extra=True)

    def flush(self, ln) -> bool:
        """a pipelined eval holding the lane is materialized: its state then holds one row more than ln.fed, the token the step in flight reads (the one
        that ended the request: a stop token is part of the next turn's prompt), so ln.fed takes it and the state is settled -> True"""
        from kyojin_core.engine.runtime_iface import get_runtime
        pipe = self.host._pipe
        if pipe is not None and ln in pipe[0]:
            get_runtime("mlx").materialize(pipe[1])
            ln.fed.append(ln.ahead)
        return True

    def park_facts(self, ln, settled: bool) -> tuple:
        e = self.host.engine
        return bool(settled and e.pc_on and ln.fed and ln.fed_ns == self.host.ME._pc_ns()), bool(ln.disk_pending is not None and e.disk is not None)   # snapshot only from a settled state in the cache's scope; the one disk checkpoint after the reply

    def keeps_cancelled(self, ln) -> bool:
        """a cancelled request's state holds whole rows (its prompt so far, then the tokens it wrote): worth a snapshot from the shortest reusable
        prefix on. Not a state half read, or one whose rows are not the tokens `ln.fed` names"""
        return getattr(ln.st, "n", None) == len(ln.fed) >= sched.pc_min() and not half_rows(ln)

    def keep(self, ln, snap: bool, disk: bool) -> None:
        """prefix snapshot on a clean or cancelled end, then the lane's disk checkpoint (ONE per request, after its reply: the call the solo lane's _disk_flush makes)"""
        from kyojin_core.spec.lane_rounds import _lane_tail
        engine = self.host.engine
        if snap:
            try:
                engine._save_snap(ln.fed, ln.st.snapshot(), _lane_tail(ln), ln.fed_ns)
            except Exception:                                # noqa: BLE001
                pass
        pend, ln.disk_pending = ln.disk_pending, None
        if pend is not None and disk:
            try:
                engine._disk_flush(pend)
            except Exception:                                # noqa: BLE001
                pass

    def drop(self, ln) -> None:
        ln.disk_pending = None

    def release(self, ln) -> None:
        self.host.lanes.remove(ln)
        pipe = self.host._pipe
        if pipe is not None:                                 # the token in flight for it is nobody's: the next request on this lane is not in that step
            pipe[0][:] = [None if x is ln else x for x in pipe[0]]
        ln.nxt = ln.pk = ln.fed_ns = ln.dr = ln.tt = ln.mt = None
        ln.leads = []
        if ln.st.ex is not None:
            clear_vision(ln.st.ex)
        ln.sp = [0, 0, 0]
        ln.park(self.host.idle)

    # ---- spec_plan
    def _be_gate(self):
        """the engine's break-even gate of the batched rounds (its set lives on the engine: every wave shares its history)"""
        from kyojin_core.spec.policy import batch_gates
        engine = self.host.engine
        gates = engine.__dict__.get("_batch_gates")
        if gates is None:
            gates = engine._batch_gates = batch_gates(be_store=engine.__dict__.setdefault("_batch_be", {}))
        return gates["be"]

    def spec_ok(self, dec: list) -> bool:
        ok = bool(self.host.spec and any(ln.dr is not None for ln in dec))
        self._why = None if ok else "no_head" if self.host.spec else "disabled"
        return ok

    def spec_plan(self, dec: list):
        """a wave round over the lanes' verify adapter (copy drafts / gate / device draft); None = plain decode, False = error handled"""
        w = self.host
        from kyojin_core.engine.lanes import bump_stat, spec_lane_depth, tokens_left
        from kyojin_core.spec.sampler import SampledRows
        from kyojin_core.spec.lane_rounds import _FIXED, _NO_DRAFT, _lane_spec, lane_drafts
        from kyojin_core.spec.batch_spec import learn_ranked, ranked
        from kyojin_core.spec.round import SpecState
        engine, K, t0 = w.engine, len(dec), w._round_from(dec)
        copies, gate = any(ln.cp is not None for ln in dec), None
        all_greedy = all(getattr(ln, "pk", None) is None for ln in dec)
        gkw = {} if all_greedy else {"greedy": False}
        in_flight, rows = getattr(w, "_pipe", None) is not None, 0
        tight = w._tight_ram()
        d_max = w.depth if copies else spec_lane_depth(K, w.depth, max_lanes=47, tight_ram=tight)
        pre = wave_precheck(K, tight, any(getattr(ln, "dr_gap0", None) is not None for ln in dec), False, copies, w.depth)
        if pre == "resync":                                  # the rows a draft round would read again first
            rows = sum(1 if resumes_cold(ln) else len(ln.fed) - ln.dr_gap0 for ln in dec if ln.dr_gap0 is not None)
        if pre == "plain":
            gap = any(getattr(ln, "dr_gap0", None) is not None for ln in dec)
            self._why = "resync_wait" if in_flight and gap else "copy_in_flight" if in_flight and copies else "lane_cap"
            return None                                      # over the lane cap: plain to the end, no gate asks for it
        if not copies:                                       # the engine's shared batch gate (its set lives on the engine: every wave shares its history)
            gate = self._be_gate()
            gate.lanes(K, [ln.s for ln in dec], **gkw)
            run = gate.plain_left(K, **gkw)
            refused = False
            if not run and pre == "resync" and not gate.replay_pays(K, sum(tokens_left(ln.s) for ln in dec), d_max, rows, **gkw):
                run = gate.plain_left(K, **gkw)                     # > 0: the replay waits for a plain price first
                refused, run = not run, run or 1 << 30              # the lanes end plain (their number changes: asked again)
            if run or in_flight:                             # the plain decode of a server without speculation; a step in flight is read before the lanes draft
                self._gate, self._run, self._gkw = gate, max(1, run), gkw
                b = gate.be(K, **gkw)
                self._why = ("replay_refused" if refused else "in_flight" if not run or b is None
                             else "gate_off" if b.state == "off" else "gate_measure")
                bump_stat(engine.stats, "batch_spec_gate_plain")
                return None
        elif in_flight:
            self._why = "copy_in_flight"
            return None
        if pre == "resync":
            now = getattr(w, "_clock_now", time.perf_counter)
            t_r = now()
            if not self.resync(dec):
                return False                                 # a lane's state could not be rebuilt: it ended, the round is over
            if gate is not None and not all(resumes_cold(ln) for ln in dec):
                gate.replayed(1e3 * (now() - t_r), rows)
        for ln in dec:
            _lane_spec(ln.st)
        copy_d = w._copy_drafts(dec) if copies else None
        if copy_d is not None and not any(copy_d):
            self._why = "no_copy"
            return None
        depth = gate.depth(K, d_max, **gkw) if gate is not None else 0
        lk = (K, False) if not all_greedy else K
        length = getattr(gate, "lengths", {}).get(lk) if depth > 0 else None

        def _draft(go, _state):
            drafts, fused = copy_d, False
            if copy_d is None:
                for ln in dec:
                    if ln.dr is not None and (align := getattr(getattr(ln, "pk", None), "align", None)) is not None:
                        align(ln.s.n_gen)                    # its plain rounds drew from another stream (_dev_sampler)
                with ranked([ln.dr for ln in dec], [getattr(ln, "pk", None) for ln in dec]):
                    drafts, fused = lane_drafts(dec, depth, length)
            if any(drafts) and len(drafts) > 1:
                bump_stat(engine.stats, "batch_spec_fused_drafts" if fused else "batch_spec_loop_drafts")
            w.lane_ver.lanes = dec
            w.lane_ver.greedy = all_greedy
            rounds = getattr(getattr(w, "BD", None), "ROUNDS", None)
            v_snap = (
                (sum(rounds._VSEEN.values()), rounds.STAT.get("vtraces", 0), rounds.STAT.get("traces", 0),
                 len(getattr(rounds, "_VNO", ())), len(getattr(rounds, "_VPROGS", ())))
                if rounds is not None and hasattr(rounds, "_VSEEN") and hasattr(rounds, "STAT")
                else None
            )

            def _keep(i, ln, r):                              # the accepted drafts then the bonus token; an unstopped lane carries it into the next round
                nxt, ln.nxt = int(r.emitted[-1]), None
                if gate is not None:
                    gate.took(K, len(drafts[i]), r.accepted, **gkw)
                learn_ranked(ln.dr, r.emitted)
                for t in [*drafts[i][:r.accepted], nxt]:
                    if w._push_tok(ln, t):
                        return
                ln.nxt = nxt

            self._drafted = True

            def _fin_kw():
                steady = True
                if v_snap is not None:
                    now_snap = (sum(rounds._VSEEN.values()), rounds.STAT.get("vtraces", 0), rounds.STAT.get("traces", 0),
                                len(getattr(rounds, "_VNO", ())), len(getattr(rounds, "_VPROGS", ())))
                    steady = now_snap == v_snap
                return {"n_rows": K, "ref": not (any(drafts) and not all(drafts)), "caught": rows, "steady": steady, "greedy": all_greedy,
                        "longest": min(depth, max(map(len, drafts), default=0)) if length is not None else max(map(len, drafts), default=0)}
            return dict(
                ver=w.lane_ver, items=[(ln, SpecState(ln.dr if ln.dr is not None else _NO_DRAFT, _FIXED), ln.nxt, 0, 0) for ln in dec],
                kw={"sample": None if all_greedy else SampledRows([ln.pk for ln in dec]), "drafts": drafts},
                drafted=lambda i: len(drafts[i]), finish=_keep,
                t0=t0, fin_kw=_fin_kw)
        return spec_round(engine.stats, gate, K, 1 + depth, _draft, on_error=lambda exc: w._fail(dec, exc, "decode"), gate_kw=gkw)

    def plain_ran(self, dec: list, ms: float) -> None:
        gate, self._gate, self._run, saved_gkw, self._gkw = self._gate, None, None, self._gkw, {}
        why, self._why = self._why or "not_attempted", None
        self._be_gate().note(len(dec), "plain." + why, all(getattr(ln, "pk", None) is None for ln in dec))
        if gate is not None:
            gkw = saved_gkw if saved_gkw else ({} if all(getattr(ln, "pk", None) is None for ln in dec) else {"greedy": False})
            gate.plain(len(dec), ms, None if self._drafted else self._ref, **gkw)
        self._drafted = False

    # ---- tap drafter across plain rounds (lane count above the spec cap): the decisions are lane_ops.gap_decision / resync_decision
    def gap_drop(self, ln) -> None:
        """the lane's drafter ends for this request (counted batch_spec_dropped); its re-sync snapshot is freed"""
        ln.dr = None
        ln.gap_clear()
        self.host.engine.stats["batch_spec_dropped"] += 1

    def gap_open(self, ln) -> None:
        """a plain round of a lane with a drafter: its taps stop here (a tap drafter cannot skip positions, a DSA / MLA state rewinds only from a snapshot).
        A long stretch moves that rewind point forward; the drafter is then re-primed from the taps of the replay (ln.dr_cold)"""
        w = self.host
        if resumes_cold(ln):                                 # nothing to rewind to
            ln.dr_gap0 = len(ln.fed) if ln.dr_gap0 is None else ln.dr_gap0
            return
        pipe, nxt = w._pipe, ln.dr_next
        act = gap_decision(bool(getattr(ln.dr, "needs_taps", False)), ln.dr_gap0, len(ln.fed),
                           pipe is not None and any(ln is p for p in pipe[0]), ln.nxt is not None,
                           # or a head restarted right here (cold_resume: hb; cold_start: its empty context): no row is missing yet
                           ln.tt is not None or int(getattr(ln.dr, "hb", 0) or 0) == len(ln.fed)
                           or int(getattr(getattr(ln.dr, "state", None), "n_ctx", -1)) == len(ln.fed),
                           None if nxt is None else nxt[0], w.win)
        if act == "drop":
            self.gap_drop(ln)
        elif act == "promote":
            (ln.dr_gap0, ln.dr_snap, ln.dr_snap_b), ln.dr_next, ln.dr_cold = nxt, None, True
        elif act in ("open", "mark"):
            try:
                snap = ln.st.snapshot()
                nb = sum(w.ME._snap_parts(snap).values())
                held = sum(x.dr_snap_b + (x.dr_next[2] if x.dr_next else 0) for x in w._lanes() if x is not ln)   # a marked point replaces the lane's own
                room = rewind_budget(w.engine._snap_budget_bytes)
                if room is not None and nb + held > room:
                    snap = None
            except Exception:                                # noqa: BLE001
                snap = None
            if snap is None:
                self.gap_drop(ln)
            elif act == "mark":
                ln.dr_next = (len(ln.fed), snap, nb)
            else:
                ln.dr_gap0, ln.dr_snap, ln.dr_snap_b = len(ln.fed), snap, nb

    @staticmethod
    def _keys(ln) -> list:
        """the text of a lane's drafter: the rows its state read, then the token handed over (the anchor of the next draft)"""
        return ln.fed + ([] if ln.nxt is None else [ln.nxt])

    def resync(self, dec: list) -> bool:
        """every lane of `dec` with a gap gets its missing taps (rewind to the snapshot, replay ln.fed[dr_gap0:] through the tap-returning prefill forward,
        one forward for all of them, feed the drafter) or loses its drafter. False when the lanes failed after their rewind (their state is unknown: they ended)"""
        from kyojin_core.spec.lane_rounds import _lane_spec
        w, todo = self.host, []
        for ln in dec:
            if ln.dr_gap0 is not None and resumes_cold(ln):  # its next round verifies the pending token alone: the tap row of it anchors the head
                _lane_spec(ln.st)
                ln.dr.reset(model_ids(ln.s, self._keys(ln)))
                ln.tt = None
                ln.gap_clear()
                continue
            act = resync_decision(ln.dr is not None, ln.dr_gap0, len(ln.fed), ln.dr_snap is not None)
            if act == "drop":
                self.gap_drop(ln)
            elif act == "clear":
                _lane_spec(ln.st)                            # the plain round switched the lane to its plain program
                ln.gap_clear()
            elif act == "replay":
                todo.append([ln, ln.dr_gap0, getattr(ln.st, "n", None)])
        if not todo:
            return True
        try:
            for ln, _, _ in todo:
                _lane_spec(ln.st)
                ln.st.restore(ln.dr_snap)
            C = mlx_memory.piece_rows(w._C())
            while (live := [x for x in todo if x[1] < len(x[0].fed)]):
                most = max(1, C // len(live))                # the rows of one pass stay under one prefill chunk
                parts = [ln.fed[pos:pos + min(most, C - pos % C)] for ln, pos, _ in live]
                with mlx_memory.prefill_piece(max(x[1] + len(p) for x, p in zip(live, parts)), sum(map(len, parts))):
                    _, taps = w.BD.batch_prefill([x[0].st for x in live], parts, "none")
                for i, (x, part) in enumerate(zip(live, parts)):
                    ln, t = x[0], taps[i] if taps is not None else None
                    if t is None:
                        raise RuntimeError("drafter re-sync: the replay returned no taps")
                    x[1] += len(part)
                    t_pos = x[1] - len(t)                    # a CED slice returns the taps of its tail rows only
                    if not getattr(ln, "dr_cold", False):
                        ln.dr.resync(model_ids(ln.s, self._keys(ln)), t_pos)
                        ln.dr.feed(t, t_pos - int(getattr(ln.dr, "hb", 0) or 0))
                    ln.tt = tap_tail_add(ln.tt, t, t_pos, w.win)
            for ln, _, n_end in todo:
                if n_end is not None and ln.st.n != n_end:
                    raise RuntimeError(f"drafter re-sync: lane position {ln.st.n} != {n_end} after the replay")
        except Exception as exc:                             # noqa: BLE001  (past the rewind the lane states are not the ones they had: they cannot go on)
            w._fail([x[0] for x in todo], exc, "decode")
            return False
        for ln, _, _ in todo:
            if getattr(ln, "dr_cold", False):                # the rows before the rewind point never reached it: the prompt ingestion, over the replay's taps
                try:
                    keys = self._keys(ln)
                    w.engine._draft_ingest(ln.dr, keys, tail=ln.tt, **(dict(text=model_ids(ln.s, keys), delta=rope_delta(ln.s)) if ln.s.vl else {}))
                except Exception:                            # noqa: BLE001  (the lane state is whole: it goes on without its drafter)
                    self.gap_drop(ln)
                    continue
            ln.gap_clear()
            w.engine.stats["batch_spec_resynced"] += 1
        return True

    # ---- prefill_part
    def prefill(self, ln, part, on_chunk):
        """one forward over the lane's own state; a failure ends the lane only (one session's failure never stops the others) -> None.
        Never run again in place, a Metal resource limit included: the layer states take the rows while the graph is built and st.n moves after the
        eval, so a second pass would read them twice"""
        w = self.host
        w._flush_pipe()
        try:
            end = ln.pos + len(part)
            with mlx_memory.prefill_piece(end, len(part)):
                if ln.s.vl:                                  # the model reads the image token (s.ids are the prefix keys), the vision hook the rows
                    set_lane_vision(ln.st.ex, ln.s, ln.pos)
                    part = ln.s.rids[ln.pos:end]
                nxt = ln.s.ids[ln.pos + len(part):ln.pos + len(part) + w._C()] if (getattr(ln.st, "prefill_ahead_ok", False)
                                                                                  and not images_ahead(ln.s, ln.pos)) else None
                # the rows its next forward reads for certain, up to the next point it stops at: enough of them, and this one may leave the state half read
                n = len(ln.s.ids)
                follow = min((p for p in ln.leads if p > end), default=n) - end if getattr(ln.st, "half_ok", False) and end not in ln.whole else 0
                lg = ln.st.prefill(part, **({"ahead": nxt} if nxt else {}), **({"follow": follow} if follow else {}))
                return () if lg is None and half_rows(ln) else lg     # (): read, no logits yet
        except Exception as exc:                             # noqa: BLE001
            w._fail([ln], exc, "prefill")
            return None

    def fed(self, ln, part) -> None:
        w = self.host
        end = ln.pos + len(part)
        if w.spec and ln.spec and getattr(ln.st, "aux", None):
            rows = getattr(ln.st, "aux_rows", None) or []
            if rows:
                r = rows[0] if len(rows) == 1 else w.mx.concatenate(rows, axis=0)
                ln.tt = tap_tail_add(ln.tt, r, end - int(r.shape[0]), w.win)
        n = len(ln.fed)                                      # an image request: `part` is what the model read, the prefix keys are s.ids
        ln.fed.extend(ln.s.ids[n:n + len(part)] if ln.s.vl else part)
        if ln.s.vl and not images_ahead(ln.s, end) and getattr(ln.st, "ex", None) is not None:
            ln.st.ex.vision = None                           # the last image row is read: from here a text lane (compiled steps, batched passes)

    # ---- mixed_rows
    def mixed(self, lanes: list, parts: list, head: list, n_dec: int):
        """rows of several lanes in one BD.batch_prefill (decode rows first), then each lane's fed tokens and tap tail"""
        from kyojin_core.engine.lanes import bump_stats
        w = self.host
        w._pf_gate.pf_ran = True
        if n_dec and w.spec:                                 # decode rows read in a prompt's forward: plain, no gate asked
            self._be_gate().note(n_dec, "plain.mixed_prefill", all(ln.pk is None for ln in lanes[:n_dec]))
        w._flush_pipe()
        for ln in lanes[:n_dec]:                             # a prefill beside them: their gap's rewind point moves on here too
            if ln.dr is not None and ln.dr_gap0 is not None:
                self.gap_open(ln)
        sampled = any(lanes[i].pk is not None for i in head)
        try:
            with mlx_memory.prefill_piece(max(ln.pos + len(p) for ln, p in zip(lanes, parts)), sum(map(len, parts))):
                out, taps = w.BD.batch_prefill([ln.st for ln in lanes], parts, head, **({"return_logits": True} if sampled else {}))
        except Exception as exc:                             # noqa: BLE001  (a failed pass ends its lanes, the others of the wave go on; no retry: see prefill)
            w._fail(lanes, exc, "mixed" if n_dec else "prefill")
            return None
        for i, (ln, part) in enumerate(zip(lanes, parts)):
            reads, kept = i >= n_dec, taps[i] if taps is not None else None
            a0 = ln.pos if reads else len(ln.fed)
            if kept is not None and int(kept.shape[0]) < len(part):
                a0 += len(part) - int(kept.shape[0])         # a CED slice returns the taps of its tail rows only
            if not reads and ln.dr is not None and ln.dr_gap0 is None and kept is None and ln.cp is None and ln.dr.needs_taps:
                self.gap_drop(ln)                            # no taps for this round: the drafter cannot follow, plain decode (frees its re-sync snapshot)
            ln.fed.extend(part)
            if kept is not None and w.spec and ln.spec and ln.dr_gap0 is None and (reads or ln.dr is not None):
                ln.tt = tap_tail_add(ln.tt, kept, a0, w.win)
            ln.mt = kept
        if n_dec:
            bump_stats(w.engine.stats, batch_rounds=1, batch_rows=n_dec)
        return [out[j:j + 1] if sampled else int(out[j]) for j in range(len(head))]

    def picks(self, dec: list, rows: list) -> list:
        return [self.host._tok(ln, row) for ln, row in zip(dec, rows)]

    # ---- decode_rows
    def prepare(self, dec: list) -> None:
        """a plain round: the lane's drafter cannot follow (its taps are not read; a copy lane reads text: it follows)"""
        from kyojin_core.spec.lane_rounds import _lane_plain
        w = self.host
        for ln in dec:
            if ln.dr is not None and ln.cp is None:
                self.gap_open(ln)
            if w.spec and (ln.dr is None or ln.dr_gap0 is not None or ln.cp is not None):
                _lane_plain(ln.st)                           # no taps to read this round -> the compiled / pipelined plain program

    def _dev_sampler(self, dec: list):
        """the on-device sampler of a plain round whose sampled lanes all have a device law (cached per lane set); None = a greedy wave,
        False = some lane needs the host picker (constraint / penalties / logprobs)"""
        w = self.host
        if all(ln.pk is None for ln in dec):
            return None
        pks = [ln.pk for ln in dec]
        key = tuple((id(ln), id(pk)) for ln, pk in zip(dec, pks))
        c = w._dsamp
        if c is not None and c[0] == key:
            return c[1]
        from kyojin_core.backends.mlx_sampler import wave_sampler
        try:
            if any(pk is not None and getattr(pk, "sp", None) is None for pk in pks):
                raise ValueError("picker without a sampling config")
            ds = wave_sampler([None if pk is None else pk.sp for pk in pks])
        except ValueError:
            ds = False
        w._dsamp = (key, ds, pks)                            # pks held: their ids stay unique while cached
        return ds

    def decode(self, dec: list, _retried: bool = False) -> list:
        mlx_memory.other_work_ran()
        with head_pick(pick_window([ln.pk for ln in dec])):  # greedy and min-p lanes read the top of a row only: the output head may be screened
            return self._decode(dec, _retried)

    def _decode(self, dec: list, _retried: bool) -> list:
        """one plain round of the lanes: the pipelined step in flight is read (and the next one launched) or one batch_step; each lane's own picker"""
        w = self.host
        from kyojin_core.engine.lanes import emit_decode_rows
        from kyojin_core.engine.lanes import is_handle_limit as is_reslimit
        engine = w.engine
        try:
            pipe, run = w._pipe, 1 << 30 if self._run is None else self._run
            ds = self._dev_sampler(dec)
            smp = ds or None                                 # None: greedy wave (argmax) or host-picked lanes
            lk = {} if smp is None else {"sample": smp}      # a greedy wave calls the step / launch exactly as before
            cp_ready = lambda: w.spec and any(ln.cp is not None for ln in dec) and any(w._cp_ready(ln) for ln in dec)   # no step past the one in flight once a copy is ready (engine/lone.LoneRun._plain copy_stop)
            roll = w.spec and any(ln.dr is not None and not resumes_cold(ln) and roll_due(ln.dr_gap0, ln.dr_next and ln.dr_next[0], len(ln.fed), w.win) for ln in dec)   # its snapshot needs a settled state
            can_ahead, deeper = pipeline_plan(len(dec), ds is not False and not roll and not w._mix_waits(), hasattr(w.BD, "batch_launch"), min(min(ln.s.max_new - ln.s.n_gen for ln in dec), run), cp_ready)      # prefilling lanes do not forbid it: every prefill forward resolves the pipe first (_flush_pipe)
            feed_ln = lambda ln: ln.fed.append(ln.nxt)
            if pipe is not None:
                p_lanes, p_am = pipe
                same = len(dec) == len(p_lanes) and all(a is b for a, b in zip(dec, p_lanes))
                nxt_am = w.BD.batch_launch([ln.st for ln in dec], p_am, **lk) if (same and can_ahead) else None
                toks = [int(x) for x in p_am.tolist()]
                if nxt_am is not None:
                    _ahead(dec, toks)
                w._pipe = (list(dec), nxt_am) if nxt_am is not None else None
                self._ref = nxt_am is not None               # a step launched one round ago, the next one launched before it is read: the steady round
                engine.stats["batch_pipe_read"] += 1
                engine.stats["batch_pipe_ahead"] += int(nxt_am is not None)
                return emit_decode_rows(p_lanes, toks, engine.stats, only={id(ln) for ln in dec}, on_lane=feed_ln, as_list=True)
            if can_ahead:
                am = w.BD.batch_launch([ln.st for ln in dec], [ln.nxt for ln in dec], **lk)
                if am is not None:
                    self._ref = None                         # the first step launched ahead: this round fills the pipeline
                    nxt_am = w.BD.batch_launch([ln.st for ln in dec], am, **lk) if deeper else None
                    w._pipe = (list(dec), nxt_am) if nxt_am is not None else None
                    toks = [int(x) for x in am.tolist()]
                    if nxt_am is not None:
                        _ahead(dec, toks)
                    return emit_decode_rows(dec, toks, engine.stats, on_lane=feed_ln, as_list=True)
            can_pipe = ds is not False and hasattr(w.BD, "batch_launch")
            warming = can_ahead and getattr(getattr(w.BD, "ROUNDS", None), "warming", False)
            self._ref = None if warming else (can_ahead or not can_pipe)     # a synchronous round is the plain price only of lanes that never pipeline
            engine.stats["batch_step_rounds"] += 1
            am, lg = w.BD.batch_step([ln.st for ln in dec], [ln.nxt for ln in dec], **lk)
            toks = [int(x) for x in am.tolist()]
            picked = toks
            if smp is None and any(ln.pk is not None for ln in dec):
                from kyojin_core.backends import mlx_sampler
                picked = pick_rows([ln.pk for ln in dec], [lg[i:i + 1] for i in range(len(dec))], None, mlx_sampler, greedy=toks)
            return emit_decode_rows(dec, picked, engine.stats, on_lane=feed_ln, as_list=True)
        except Exception as exc:                             # noqa: BLE001
            w._pipe = None
            if is_reslimit(exc) and (again := w._reslimit_recover(dec, exc, _retried)) is not None:
                return self.decode(again, True)
            w._fail(dec, exc, "decode")
            return []

