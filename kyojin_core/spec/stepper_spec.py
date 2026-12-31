# SPDX-License-Identifier: MIT
"""What decides a decoder's speculative rounds, every backend (SpecPolicy: the measured controller, the break-even key, the frozen cost table and its
calibration), and the verify adapter of an engine that drives steppers (EngineSpecMixin: st.prefill / st.step / st.launch_rows1 / st.ex.state). No
array library here: the decoder gives the passes.

SpecPolicy needs of its decoder: drafter, spec_depth (the deepest draft), spec_cost, and the hooks it overrides below.
EngineSpecMixin needs of its engine: runtime_key, st, ctx, fed, stats, log, warm_ids, _be_prior, _calibration_request(ids, n_new) -> Session,
_serve(session), _reset(), _clear_snaps().
"""
from __future__ import annotations


import collections
import time

from kyojin_core.engine.request import Handle, Session
from kyojin_core.engine.runtime_iface import get_runtime
from kyojin_core.spec import policy as P
from kyojin_core.spec.arm import controlled, controller_capable, freeze_cost, spec_controller
from kyojin_core.spec.batch_runner import SessionVerify, lone_verifier, time_rounds
from kyojin_core.spec.state_iface import head_pick


class SpecPolicy:
    """the draft policy and the cost table of one decoder: a session decoder (GraphSpec) or a stepper engine"""

    spec_cost_source = None      # frozen mode: where the frozen table came from

    def _ctl_args(self) -> dict | None:
        """how the measured controller drives this decoder's drafter (spec_controller's keywords); None = it does not. Default: a head that
        drafts its whole block in one pass is read whole (already paid); of a chain head 1, every further draft is bought by its calibrated value;
        no controller for a drafter that gives no confidences"""
        if not controller_capable(self.drafter):
            return None
        head = getattr(self.drafter, "head", None)
        whole = bool(getattr(head, "block", 0)) and getattr(head, "draft_more", None) is None
        return dict(head_depth=max(1, int(self.spec_depth))) if whole else {}

    def _plain_pipe(self, pick) -> bool:
        """do this decoder's plain stretches run pipelined (BreakEven's plain reference)?"""
        return False

    def _spec_policy(self, pick):
        """this decoder's measured controller (spec/arm.spec_controller), None = fixed depth"""
        kw = self._ctl_args()
        return None if kw is None else spec_controller(self.drafter, self.spec_depth, self.spec_cost, self._spec_cost_key(), pick, **kw)

    def _spec_cost_key(self):
        return (type(self.drafter).__name__, int(self.spec_depth))

    def _be_key(self, s, pick, ctl_on: bool):
        """(BreakEvenPrior key of a speculative request, pipelined plain stretches): the gate's verdict is kept per kind of request: greedy or
        sampled, plain stretches pipelined or not, with / without the depth controller, depth, context length band (x2)"""
        pipe = self._plain_pipe(pick)
        return (pick is None, pipe, bool(ctl_on), int(self.spec_depth), P.ctx_bucket(len(s.ids))), pipe

    def _be_sig(self, s):
        """a workload signature for BreakEvenPrior (policy.workload_sig): a long prompt's shared prefix names its cached document, so a
        follow-up on the same document inherits the gate verdict whatever its tail; a short prompt is its own text minus its last 4
        tokens. None when the request has no ids."""
        ids = s.ids
        if ids is None:
            return None
        try:
            return P.workload_sig(ids)
        except Exception:                                            # noqa: BLE001  (a prompt the signature cannot read = no signature)
            return None

    def _calibration_rounds(self, ids, n_new: int):
        """one greedy request of n_new tokens under the learning controller -> its spec rounds [(drafted, host wall ms)]; None = it cannot run"""
        raise NotImplementedError

    def _time_spec_widths(self) -> dict:
        """{T: (verify seconds, draft seconds)} per width T = 1..spec_depth + 1, warm (batch_runner.time_rounds)"""
        raise NotImplementedError

    def _time_plain_token(self):
        """seconds of one pipelined plain token; None = this decoder's plain token is its one-row round (width 1)"""
        return None

    def _calibrated(self) -> None:
        """the timed passes are over: the decoder's state is no request's"""

    def _price_table(self, rounds) -> None:
        """the calibration's prices: every verify width by the same warm pass, not by whichever rounds ran (Mac glm: rows 1 / 2 / 8 measured,
        verify(2) 0.58 < verify(1) 1.0), the draft and the plain token where no controller round timed them, the host's share of a real round"""
        cm, w = self.spec_cost, self._time_spec_widths()
        for T, (ver_s, _) in w.items():
            cm.v[T] = 1e3 * ver_s
        if cm.fill is None and 2 in w and w[2][1] > 0:                 # a fixed-depth drafter: no controller round timed its drafts
            cm.fill = 1e3 * w[2][1]
            last = max(w)
            if last > 2:
                cm.step = max(0.0, 1e3 * (w[last][1] - w[2][1]) / (last - 2))
        pt = self._time_plain_token()
        if pt:
            cm.plain = 1e3 * pt
        res = sorted(max(0.0, wall - cm.round_ms(d)) for d, wall in rounds if d > 0 and cm.round_ms(d) is not None)
        if len(res) >= 5:                                              # what a real round costs beyond its timed draft + verify (host bookkeeping, serial in a spec round)
            cm.host = min(res[len(res) // 2], cm.plain or res[len(res) // 2])

    def freeze_cost(self, ids, n_new: int = 64):
        """KYOJIN_SPEC_POLICY_FROZEN: the policy reads a frozen cost table (spec/policy.freeze_shared: the process's table, the saved / shipped json
        when it covers every verify row this decoder arms, else one greedy calibration request on the warm-up prompt `ids`, then the timed passes of
        _price_table): its depth choices are then a function of (prompt, config, table) only. A calibration reads the wall clock once: two fresh
        servers can quantize to different 2 % steps, so only a shipped table is reproducible across restarts. Every drafting decoder gets one (a
        fixed-depth drafter too: BreakEven then judges the table's ms). -> the table, None = frozen mode off / nothing drafted"""
        def calibrate():
            rounds = self._calibration_rounds(list(ids or ()), int(n_new))
            if rounds is not None:
                self._price_table(rounds)
                self._calibrated()
        t, src = freeze_cost(self.spec_cost, self._spec_cost_key(), int(self.spec_depth), calibrate)
        self.spec_cost_source = src or self.spec_cost_source
        return t


class EngineSpecMixin(SpecPolicy):
    """Verify adapter, break-even prior lookup and calibration request of a stepper engine."""

    sampling_cls = None          # set by the engine: a default (greedy) sampling of one request

    def _step_rows(self, toks, **kw):
        """every step(rows="all") of the spec paths"""
        return self.st.step(toks, rows="all", **kw)

    def _calibration_request(self, ids, n_new: int):
        s = Session(0, ids, n_new, self.sampling_cls(), frozenset(), Handle(self))
        s.handle.session = s
        return s

    @staticmethod
    def lane_verifier(run, again, **kw):
        """the verify round over stepper lanes (batch_runner.SessionVerify)"""
        from kyojin_core.engine import state_kinds  # noqa: F401  (registers the state kinds of rewind_states)
        return SessionVerify(run, again, **kw)

    def _verifier(self, greedy: bool = True, on_taps=None, count: str | None = "spec_", window=False):
        """this engine's verify round: one lane (the engine: .st, .fed), its pass = _step_rows over every row (batch_runner.lone_verifier);
        window: what head_pick takes for a pass whose logits a sampler reads (spec/sampler.pick_window)"""
        from kyojin_core.engine import state_kinds  # noqa: F401  (registers the state kinds of rewind_states)

        def rows_pass(toks, greedy=False):
            with head_pick(window):
                out = self._step_rows(toks, return_argmax=greedy)
            return out if isinstance(out, tuple) else (out, None)
        return lone_verifier(self, rows_pass, lambda toks: rows_pass(toks)[1], greedy=greedy, keep=on_taps, stats=self.stats, count=count)

    def _plain_pipe(self, pick) -> bool:
        rows_ok = self.st.plain_run_ok()
        return bool(pick is None and rows_ok)

    def _prior_plain(self, s, pick) -> tuple | None:
        """the key of a request the engine's BreakEven prior keeps plain whole (its cooldown covers every token the request may generate),
        else None. Such a request skips the speculative path: the engine's plain decode, no drafter feed, no taps (a request decided plain
        costs what plain costs, not plain + the drafter's bookkeeping: Mac 3-14 % at drafted 0). The cooldown is only inherited by the same
        prompt signature: a losing request's verdict must not keep an unrelated prompt plain whole."""
        prior = self._be_prior
        if prior is None or not P.breakeven_enabled() or self.spec_depth <= 0:
            return None
        dr = self.drafter
        ctl_on = (controlled(pick, dr) and controller_capable(dr) and P.policy_enabled())   # = _spec_policy(pick) is not None
        key, pipe = self._be_key(s, pick, ctl_on)
        if ctl_on and not pipe:
            return None                                                # BreakEven is not armed on that path (Wave.lone_arm): no verdict to follow
        return key if prior.plain_left(key, self._be_sig(s)) >= s.max_new - s.n_gen else None

    def _spec_cost_key(self):
        return (self.runtime_key, *super()._spec_cost_key())

    def _freeze_spec_cost(self, n_new=64):
        """freeze_cost of this engine at its warm-up"""
        if self.drafter is None or self.spec_cost.frozen:
            return
        if self.freeze_cost(self.warm_ids, n_new) is not None:
            self.log(f"{self.runtime_key} engine: spec cost table frozen ({self.spec_cost_source}): {self.spec_cost.to_dict()}")

    def _calibration_rounds(self, ids, n_new):
        if not ids:
            return None
        n = min(256, self.ctx // 2)
        self._kept = collections.Counter(self.stats), self.max_step_gap
        self._reset()
        s = self._calibration_request((ids * (n // len(ids) + 1))[:n], n_new)
        self._cal_rounds = []                                          # (drafted, host wall ms) of this request's spec rounds (arm.record_spec_round)
        self._serve(s)
        rounds, self._cal_rounds = self._cal_rounds, None
        return rounds

    def _calibrated(self):
        self._clear_snaps()
        self._reset()                                                  # the timed passes moved the state past what fed records
        self.stats, self.max_step_gap = self._kept

    def _time_spec_widths(self, reps=5) -> dict:
        """{} when there is nothing to verify or the passes would run past the context"""
        dr, depth = self.drafter, self.spec_depth
        if dr is None or depth <= 0 or self.st.ex is None or not self.fed:
            return {}
        if len(self.fed) + (reps + 1) * (depth + 1) * (depth + 2) // 2 + 64 > self.ctx:
            return {}
        ver = self._verifier(on_taps=(lambda i, taps, n0: dr.feed(taps) if taps is not None else None) if dr.needs_taps else None, count=None)
        return time_rounds(lambda: ver, range(1, depth + 2), list(self.warm_ids or self.fed), get_runtime(self.runtime_key).synchronize,
                           time.perf_counter, draft=dr.propose, after=dr.push, reps=reps)

    def _time_plain_token(self, run=16):
        """seconds of one pipelined plain token (Stepper.launch_rows1 launched before the previous token is read, as _plain_run's stretches):
        the median inner token of a `run`-token stretch, the frozen table's plain price. None when the stepper has no such program."""
        st = self.st
        if not self.fed or len(self.fed) + run + 64 > self.ctx:
            return None
        dr = self.drafter
        t_prev = time.perf_counter()
        cur, dts = st.launch_rows1(int(self.fed[-1])), []
        for k in range(1, run + 1):
            am, _ = cur
            nxt = st.launch_rows1(am) if k < run else None
            u = int(am.item())
            if dr is not None:
                dr.push([u])
            now = time.perf_counter()
            dts.append(now - t_prev)
            t_prev = now
            if nxt is None:
                break
            cur = nxt
        inner = sorted(dts[1:-1])
        return inner[len(inner) // 2] if inner else None
