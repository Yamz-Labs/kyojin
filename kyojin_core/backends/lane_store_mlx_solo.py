# SPDX-License-Identifier: MIT
"""LaneStore of the MLX K=1 lane (mlx_lone._Solo): the lane runs over the engine's own state `engine.st`; `host` is the (lone) Wave."""
from __future__ import annotations

import time

from kyojin_core.engine import lone
from kyojin_core.engine.lane_ops import LaneStore, reuse_prefix, set_lane_vision
from kyojin_core.engine.stepper_prefix import YIELDED
from kyojin_core.server import mlx_meta
from kyojin_core.spec.sampler import may_draft


class MlxSoloStore(LaneStore):
    def __init__(self, host):
        self.host = host

    # ---- admit_lane
    pick_attr = "pk"

    def take(self, s):
        from kyojin_core.server.mlx_lone import _Solo
        engine = self.host.engine
        return _Solo(engine, s, getattr(engine.st, "ex", None))

    def reuse(self, ln, s, pick) -> int:
        cached = reuse_prefix(self.host.engine, ln, s.ids, whole=not s.vl)[1]
        if ln.vx is not None:
            set_lane_vision(ln.vx, s, cached)
        return cached

    def abandon(self, ln, s, oom: bool) -> None:
        engine = self.host.engine
        self.host._lanes_set.remove(ln)
        ln.release()
        if oom:
            engine._free_retained()   # the retained snapshots go too
        else:
            engine._recover()

    def mark(self, ln, pos: int, hn, lead: bool) -> None:
        self.host.engine.mark_lane(ln, pos, ln.tt)

    def arm(self, ln, hn) -> None:
        """constraint / sampled picker, promotion to batch lane 0, the lone spec arm, else the pipelined plain launcher"""
        w = self.host
        engine, s = w.engine, ln.s
        ln.pk = pk = ln.pk or engine.pick             # constraint: masked rows, plain decode (no drafter below); sampled: device sampler (.sp / .rng feed the host rule)
        if engine._promote_now(s):                           # others wait: this request becomes batch lane 0
            ln.handover = pk
            return
        pick = None if pk is engine.pick else pk
        if (engine.drafter is not None and engine.spec_depth > 0 and engine.pick is w.ME.mx_argmax
                and mlx_meta._spec_on() and may_draft(pick)):
            ln.plain_key = engine._prior_plain(s, pick)
            if ln.plain_key is None:
                ln.spec = w.lone_arm(ln, pick)
                if ln.spec is not None:
                    ln.dr = engine.drafter                   # the first token reaches the drafter on its push
                    return
            else:
                engine.stats["spec_prior_plain"] = engine.stats.get("spec_prior_plain", 0) + 1
                engine.log("mlx engine: spec skipped for this request (BreakEven prior keeps it plain): the next reply line is plain decode")
        s.t_last = time.perf_counter()
        st = engine.st
        if pk is w.ME.mx_argmax:
            ln.launch = st.launch_argmax if st.pipeline_ok() else st.launch_plain if st.aux and st.pipeline_rows_ok() else None   # drafter-bound: the plain program without its taps

    # ---- park_lane
    def spec_extra(self, ln, extra):
        if ln.spec is not None and ln.spec.started:
            extra = {**ln.spec.close(), **(extra or {})}
        return extra

    def park_facts(self, ln, settled: bool) -> tuple:
        return False, False

    def keep(self, ln, snap: bool, disk: bool) -> None:
        pass                                                 # engine.st is the live state: the next request continues it

    def release(self, ln) -> None:
        from kyojin_core.spec.arm import spend_prior
        spend_prior(self.host.engine, ln.plain_key, ln.s.n_gen)
        ln.release()
        self.host._lanes_set.remove(ln)

    # ---- spec_plan
    def lone_round(self, dec: list) -> bool:
        """the lone lane's spec run (engine/lone: its own draft policy, BreakEven, pipelined stretches) runs the whole round; True = taken"""
        w, ln = self.host, dec[0]
        taken = lone.tick(ln.spec, ln, w.lone_round, w._leave)
        if taken and ln.s is not None and not ln.s.done_sent and (ln.spec.leaving or w.engine._promote_now(ln.s)):
            w.engine._lone_sp = (ln.s, [ln.spec.req_rounds, ln.spec.req_drafted, ln.spec.req_accepted])
            ln.spec.close()                                  # BreakEven's end state -> the engine's prior
            self._hand_over(ln)
        return taken

    def _hand_over(self, ln) -> None:
        """others wait: the lone lane goes on as batch lane 0 (its state holds every token but the last one handed over)"""
        from kyojin_core.spec.arm import spend_prior
        spend_prior(self.host.engine, ln.plain_key, ln.s.n_gen)
        ln.handover = ln.pk

    # ---- prefill_part
    def prefill(self, ln, part, on_chunk):
        engine = self.host.engine
        lg = engine._feed_prompt(ln, lambda: self.host._slice_marks(ln, None, False))     # the whole prompt over engine.st, in its own pieces
        if lg is YIELDED:                                    # others wait: batch lane 0 with no token yet, its wave reads the rest of the prompt
            ln.handover = ln.pk or engine.pick
            return None
        if lg is None:
            self.host._leave(ln, "cancelled")
        return lg

    # ---- decode_rows
    def decode(self, dec: list) -> list:
        """the lone lane's plain step: the pipelined launch (the next token already in flight), else step_argmax / step over engine.st"""
        w, ln = self.host, dec[0]
        engine = w.engine
        s, t, pk = ln.s, ln.nxt, ln.pk
        go = engine._promote_now(s)                          # no step past the one in flight, then the lane is handed over
        if go:
            self._hand_over(ln)
        if pk is w.ME.mx_argmax and ln.launch is not None:
            if ln.pend is None:
                ln.pend = ln.launch(t)
                engine.fed.append(t)
            la = ln.launch(ln.pend) if s.n_gen + 1 < s.max_new and not go else None
            u = int(ln.pend.item())
            if la is not None:
                engine.fed.append(u)
            ln.pend = la
        elif pk is w.ME.mx_argmax:
            u = engine.st.step_argmax([t], taps=False) if ln.spec is None else engine.st.step_argmax([t])      # a lane that does not speculate never reads the taps
            engine.fed.append(t)
        else:
            out = engine.st.step([t])
            lg = out[0] if isinstance(out, tuple) else out
            engine.fed.append(t)
            u = pk(lg)
        return [(ln, [u])]
