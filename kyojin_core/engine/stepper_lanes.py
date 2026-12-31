# SPDX-License-Identifier: MIT
"""The lane holder of an engine that drives steppers: the lanes in flight are one transient wave (K = 1 lone lane or K >= 2 batch), and the
EngineLifecycleMixin hooks over it."""
from __future__ import annotations

from kyojin_core.engine import scheduler as _sched_mod
from kyojin_core.spec.arm import is_copy_only, taps_reach


class WaveHolderMixin:
    _wave = None                                                       # the lanes in flight (mlx_batch.Wave: K=1 solo or K>=2 batch), else None

    def _live_lanes(self):
        return self._wave.lanes.values() if self._wave is not None else ()

    def _admit_lane(self, s, alone) -> bool:
        MB = self._wave_mod()
        try:
            if self._wave is not None:                                 # join the wave in flight
                return not self._wave.admit(s)
            if MB.enabled(self) and self._others_waiting():
                self._start_wave(s)                                    # K>=2 batch wave
                return self._wave is None
            self._start_wave(s, K=1)                                   # K=1 solo wave
            return True
        finally:
            self.cur = None

    def _may_admit(self) -> bool:
        return self._wave is None or self._wave.admits

    def _tick(self):
        w = self._wave
        if w is None:
            return
        w._tick()
        if not w.act:
            self._wave = None; w.close(); self._lanes_end()
        elif (ho := w.handover()) is not None:                         # K=1 -> K>=2 promotion
            self._wave = None
            try:
                self._start_wave(ho[0], adopt=ho[1:])
            except Exception as exc:                                  # noqa: BLE001  (in no lane and not `cur` here: nothing else would end it)
                self._batch_act = ()
                self._admit_failed(ho[0], exc)
                self._lanes_end()

    def _start_wave(self, s, adopt=None, K: int | None = None) -> None:
        MB = self._wave_mod()
        self._wave = MB.start(self, s, adopt, K=K)
        if self._wave is None:                                         # s did not get its lane (ended by Wave.admit)
            self._lanes_end()

    def _busy(self) -> bool:
        return self._wave is not None

    def _drop_live(self) -> list:
        w, self._wave = self._wave, None
        return w.detach() if w is not None else []

    def _admit_gate(self) -> tuple[int, int, bool]:
        w = self._wave
        return 0, 1, w is not None and (self._stop or bool(self.ctl) or not w.room(self.q))

    def _next_request(self):
        self.cur = _sched_mod.EngineLifecycleMixin._next_request(self)
        return self.cur

    def _fail_live(self, exc) -> None:
        w = self._wave
        super()._fail_live(exc)
        if w is not None:
            w.release()
        self._lanes_end()

    def _lanes_end(self) -> None:
        """the last lane in flight left (its reply sent): memory figures, then the prompt checkpoint on the disk tier (off TTFT / prefill)"""
        self._mem()
        self._disk_flush()

    def _promote_now(self, s) -> bool:
        """a solo request (between two pieces of its prompt, its prompt read, or between two of its decode rounds) moves into a wave when a
        request is queued (no grace wait)"""
        if not self.q:                                                 # asked every round: no lock while nobody waits
            return False
        MB = self._wave_mod()
        return MB.enabled(self) and not s.handle.cancelled.is_set() and self._others_waiting()

    def _others_waiting(self) -> bool:
        """True iff a request is queued for a wave; never waits (solo requests pay 0 ms TTFT)."""
        with self.cv:
            return not (self._stop or self.ctl) and bool(self._company())

    def _serve(self, s):
        """one request to its end on the calling thread (warm-up and calibration requests): a K=1 mlx_batch.Wave over self.st (and any K>=2
        wave it promotes into), through the serve loop's steps (_drain)."""
        self._start_wave(s, K=1)
        self._drain()

    def _spec_arm(self, s, pick=None):
        """can the K=1 wave lane s speculate (Wave.lone_arm builds its run; pick None = greedy argmax verify; pick = an exact rejection-sampled verify on host
        rows, spec/sampler.py): None when the drafter needs the prompt's taps and the tap tail lacks them (plain decode), and for the
        copy-only drafter outside its controller (arm.controlled, KYOJIN_SPEC_POLICY=0): it drafts nothing there, plain decode is the same text faster. -> True, else None"""
        if is_copy_only(self.drafter) and self._spec_policy(pick) is None:
            return None
        if self.drafter.needs_taps:
            tt = self._tap_tail_chunks()
            need = self.meta.spec_tap_need(len(s.ids), int(self.st.tap_window or 128))
            if not taps_reach(tt, len(s.ids), need):
                return None
        return True
