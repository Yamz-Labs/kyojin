# SPDX-License-Identifier: MIT
"""The ONE lone speculative run, every backend: a single decoding lane, its own draft policy, rounds until it finishes or company arrives.

  open_run        arm the run: the draft policy (depth gate / controller / BreakEven / engine prior) and the drafter's prompt ingestion
  tick            one scheduler tick of the lane: cancelled -> leave; else one round; finished -> leave
  turn            THE round: draft -> verify -> commit (spec.round.run_batch over the backend's verify adapter). Every lone run goes through it
  LoneRun.round   one per tick (a runtime that schedules the lane): a pipelined plain stretch, or one turn
  session_run     turn after turn to the end of the request (a session decoder that owns its state): context bound, head out of memory,
                  head catch-up, stop / cancel, the end mark
  copy_run        a decoder without a draft head: plain steps, and a turn whenever a copy of the request's own text is worth it
  resume_session  when a lane may go on on its session's decoder, and how it goes back to the batch when company arrives
The backend gives draft, verify and commit; what is emitted, when the run stops and who it hands over to is decided here.

A session decoder (session_run) gives: dr, taps, depth, min_rate, vdepth, pend, vram_off, clock(), head_later(), _spec_policy(pick), _be_key(run, pick, ctl),
_be_sig(run), _ncap(), verifier(p0, pick, cooling, off, step), sync(), last_row(taps), draft_oom().
A decoder without a head (copy_run) gives: copy, clock(), sync(), plain_step(tok, p, pick), copy_verifier(p, pick), _ncap().
"""
from __future__ import annotations

import time

from kyojin_core.engine.lanes import bump_lane_spec, bump_stat, tokens_left
from kyojin_core.graph.tree_rows import rows_for
from kyojin_core.kv.live import PAST_CTX
from kyojin_core.spec.adapt import CooldownDepth, PolicyDepth, RateDepth
from kyojin_core.spec.arm import TapQueue, close_extra, engine_prior, record_plain_step, record_spec_round
from kyojin_core.spec.policy import draft_policy
from kyojin_core.spec.round import SpecState, run_batch, truncate_at_stop
from kyojin_core.spec.sampler import draws_tree, may_draft, pick_window, sampled_spec
from kyojin_core.spec.tree import DraftTree, tell, widen, width
from kyojin_core.engine.pick import mark_picks


def turn(dp, dr, sst, verifier, tok: int, left: int, *, room: int, ctx_len: int = 0, req=None, hold: bool = False, catch_up=None,
         on_oom=None, sample=None, keep=None):
    """the ONE round of a lone run: the policy's drafts, the verify of [tok] + drafts, the commit, the emitted tokens back to the policy
    -> (what was verified: the drafts or their DraftTree, RoundResult). verifier(drafts) -> the backend's run_batch adapter, None = no verify for these drafts (RoundResult None). on_oom(): the draft (or the head's catch-up) did not fit;
    the trunk's state is untouched, so the round goes on without drafts (None: the error goes up)"""
    try:
        d = dp.round(dr, left, hold=hold, catch_up=catch_up)
    except Exception as e:
        if on_oom is None or "out of memory" not in str(e).lower():
            raise
        del e
        on_oom()
        d = []
    ver = verifier(d)
    if ver is None:
        return d, None
    rows = getattr(ver, "tree_rows", 0)
    ran = ver.launched(tok) if rows else None                  # the tree whose pass was queued behind this very draft
    row = widen((dr, dp), tok, d, rows, left=left, choose=getattr(dp, "tree_rows", None), ran=ran,
                width=getattr(ver, "tree_width", None)) if rows else d       # the drafter's alternatives beside its chain
    if row is not ran:
        getattr(ver, "forget", int)()
    res = run_batch(ver, None, [(req, sst, tok, room, ctx_len)], drafts=[row], sample=sample, keep=keep)[0]
    dp.push(res.emitted)
    learn = getattr(getattr(dr, "head", None), "learn_drawn", None)
    if learn is not None:                                       # a ranked draft: what the target drew teaches the head how far to trust it
        learn(res.emitted)
    return row, res


class Rounds:
    """THE bookkeeping of a lone run's rounds, every decoder: the clock, the policy's observation, the counters around one `turn`. A run gives dp (its
    draft policy), clock() and what differs: captures() (graph captures so far: a round that moves it is not a timing reference), settle()
    (device work the round's time includes), tally(drafted, accepted, verifier) (its counters)"""
    t0 = 0.0
    caught = 0                                                      # head catch-up rows flushed in this round
    ahead_s = 0.0                                                   # host wall spent in verify_ahead during this round (attributed to verify, not draft)
    _last_ahead_s = 0.0

    def captures(self) -> int:
        return 0

    def settle(self) -> None:
        """every round ends in a host read"""

    def spec_round(self, dr, sst, verifier, tok: int, left: int, **kw):
        """one timed turn -> (drafts, RoundResult | None, its verifier)"""
        at = {}

        def verify(d):
            at["n"], at["t"] = self.captures(), self.clock()
            at["ver"] = verifier(d)
            return at["ver"]
        self.t0, self.caught, self.ahead_s = self.clock(), 0, 0.0
        d, r = turn(self.dp, dr, sst, verify, tok, left, **kw)
        ahead_s = self._last_ahead_s = self.ahead_s
        ver = at["ver"]
        if r is None:
            return d, None, None
        self.settle()
        now = self.clock()
        n, rows = (d.levels, dict(rows=len(d))) if isinstance(d, DraftTree) else (len(d), {})
        ctl_s = now - at["t"]
        if ahead_s and getattr(self.dp, "ctl", None) is None:
            ctl_s += ahead_s                                        # controller paths already account for draft/ahead inside propose_conf/extend_conf
        built, ran = self.captures() != at["n"], len((getattr(ver, "rows", None) or [()])[0])
        if (pads := not built and not rows and ran > n + 1):         # a chain run at a wider pass (verify_width): the price of that width, not of its own
            self.dp.price(ran, 1e3 * ctl_s)
        self.dp.observe(n, len(r.emitted), r.accepted, 1e3 * (now - self.t0), ctl_ms=1e3 * ctl_s, captured=built or pads, built=built,
                        caught=self.caught, draft_ms=round(max(0.0, (at["t"] - self.t0) - ahead_s) * 1e3, 3),
                        verify_ms=round(((ver.t_commit - ver.t_verify) + ahead_s) * 1e3, 3), ahead_ms=round(ahead_s * 1e3, 3), **rows)
        self.tally(n, r.accepted, ver)
        return d, r, ver


class DecoderRounds(Rounds):
    """rounds over a session decoder `dec`: its clock, its captures, its counters"""

    def clock(self):
        return self.dec.clock()

    def captures(self):
        return self.dec._ncap()

    def tally(self, drafted, accepted, ver):
        dec = self.dec
        dec.rounds += 1
        dec.vrounds += bool(drafted)
        dec.drafted += drafted
        dec.acc += accepted


_NO_PUSH = type("_NoPush", (), {"push": lambda self, toks: None})()      # drafter stand-in of a one-row sampled step (picker cannot draft)


def tell_trees(dr, ex, reads: bool) -> None:
    """a lone run starts: the drafter reads runners-up only when this request's passes (`reads`) and this target can verify a tree of them"""
    tell(dr, bool(reads and rows_for(width(), ex, 0)))


class SessionRun(DecoderRounds):
    """the rounds of a session decoder after the first token (`first` follows the prompt `ids`), one turn each until the request ends.
    taps = the prefill's last chunk of features (None: resumed, the head holds them); ctx_bound: no draft once the context would pass it (0 = none)"""

    def __init__(self, dec, ids, first: int, taps, n_new: int, stop, pick, *, ctx_bound: int):
        self.dec, self.n_new, self.stop, self.pick, self.taps = dec, n_new, set(stop), pick, taps
        self.hist, self.out, self.n_prompt = list(ids) + [first], [first], len(ids)
        self.ids = ids                                              # the prompt (the break-even key reads its length)
        self.samp = sampled_spec(pick)                              # sampled + drafting: the fixed-depth path, rejection-sampled verify
        self.ctx_bound, self.off_said = ctx_bound, False
        self.last_h, self.last_pos = None, len(ids)

    def _arm(self):
        dec, pick = self.dec, self.pick
        tell_trees(dec.dr, dec.ex, draws_tree(pick))
        self.pol = pol = dec.pol_last = dec._spec_policy(pick)
        # ONE draft policy (spec.policy.DraftPolicy): fixed depth with the tokens-per-round cool-down / controller / BreakEven over the
        # whole speculative path; the plain decode here is the one-row round itself (its rounds are BreakEven's plain references)
        dp = draft_policy(CooldownDepth(dec.depth, dec.min_rate), dec.depth, ctl=pol, drafts=pick is None or self.samp, one_row_plain=True,
                          prior=engine_prior(dec), key=dec._be_key(self, pick, pol is not None)[0], sig=dec._be_sig(self))
        dp.reset(self.hist)
        self.dp, self.sst = dp, SpecState(drafter=dec.dr, adapt=dp)
        dec.be_last = dp.be

    def _catch_up(self):
        """the head catches up on the rows plain rounds queued (one multi-row pass) before drafting / before a copy round feeds it"""
        dec, pol = self.dec, self.pol
        if not dec.pend.rows:
            return
        dec.pend.flush(dec.dr)
        ab = getattr(dec.dr, "absorb", None)
        if pol is not None and ab is not None:   # a lazy head: commit the backlog now, not inside the timed draft
            tc = dec.clock()
            rows = ab()
            if rows:
                dec.sync()
                cms = 1e3 * (dec.clock() - tc)
                pol.obs_catch(rows, cms)
                self.t0 += cms / 1e3            # BreakEven judges the round, not the backlog its probe inherits (the controller's split)

    def round(self) -> list:
        """one turn -> the emitted tokens"""
        dec, dp, pick, hist = self.dec, self.dp, self.pick, self.hist
        left = self.n_new - len(self.out) - 1
        bound = 1 if dec.vram_off else self.ctx_bound               # 1 = always past the bound: plain rounds, the head is not fed
        off = bool(bound) and len(hist) + dec.vdepth + 1 > bound    # past the verified context: one-row steps only, the head is not fed
        if off and not self.off_said:
            self.off_said = True
            dec.ctx_off += 1
            if not dec.vram_off:
                print(f"[kyojin] spec off: ctx {len(hist) + dec.vdepth + 1} > {bound} (SPEC_MAX_CTX)", flush=True)
        step = pick is not None and not self.samp                   # sampled, no drafting: a one-row round whose draw is the pick's; the head is never fed
        free = draws_tree(pick) and not off
        dec.arm_ahead(dp.next_rows if free else 0, left, pick if free else None)

        def oom():                                                  # a long prompt absorbed at once: the request goes on in plain rounds, never fails
            nonlocal off
            off = self.off_said = True
            dec.draft_oom()

        def verifier(d):
            # a plain round (cool-down, BreakEven, the controller's off rounds, off): the head's rows wait in pend
            return dec.verifier(len(hist) - 1, pick if self.samp or step else None, dp.plain, off, step)

        # sampled without drafting: one-row steps; off: plain rounds the policy is not asked about
        _, r, ver = self.spec_round(dec.dr, SpecState(drafter=_NO_PUSH, adapt=dp) if step else self.sst, verifier, self.out[-1], left, room=left + 1,
                                    ctx_len=len(hist), hold=off or step, catch_up=self._catch_up, on_oom=oom,
                                    keep=lambda i, e: truncate_at_stop(e, self.stop)[0])
        if ver.last is not None:
            self.last_h, self.last_pos = ver.last
        return r.emitted

    def run(self, emit=None) -> list:
        dec, taps, n_new, out, hist = self.dec, self.taps, self.n_new, self.out, self.hist
        quit_ = False
        if taps is not None:
            quit_ = bool(emit is not None and emit(out[:]))         # the first token out before the head reads the last forward's rows
            dec.head_later()
            dec.dr.state.n_ctx = self.n_prompt - dec._hb - int(taps.shape[0])      # long prompt: only the last prefill chunk of features is fed (the head window is short)
            dec.dr.feed(taps)
            dec.dr.push(out[:])
        self._arm()
        dec.sync()
        t0 = time.time()
        if taps is not None and dec.taps and int(taps.shape[0]) > 0:
            self.last_h = dec.last_row(taps)
        try:
            while not quit_ and len(out) < n_new and out[-1] not in self.stop:
                em = self.round()
                hist += em
                out += em
                if emit is not None and emit(em):
                    quit_ = True
        finally:
            dec.arm_ahead(0, 0)                                     # the head is shared: its next draft, another request's, must not meet this one's noise
        if (self.pick is None or self.samp) and self.last_h is not None:
            dec.pend.flush(dec.dr)
            mp = None if (dec._hb and getattr(dec.dr, "cold_resume", None) is None) else getattr(dec.dr, "mark_prefix", None)
            if mp is not None and not self.off_said and len(out) <= n_new and self.last_pos == len(hist) - 1:   # off: the head missed rows, no mark
                mp(self.last_pos, self.last_h)
        dec.sync()
        dec.t_decode += time.time() - t0
        self.dp.close()                                             # BreakEven's end state -> the engine's prior
        dec.pstats = self.dp.stats()
        return out[:n_new]


class CopyRounds(DecoderRounds):
    """the copy rounds of a decoder without a draft head"""

    def __init__(self, dec, ctl, pick=None):
        self.dec, self.pick, self.dp = dec, pick, draft_policy(PolicyDepth(1), 0, ctl=ctl, drafts=False)
        self.sst = SpecState(drafter=_NO_PUSH, adapt=self.dp)

    def settle(self):
        self.dec.sync()

    def round(self, tok: int, p: int, left: int):
        """the turn at position p, None = no copy after all"""
        return self.spec_round(self.dec.copy, self.sst, lambda d: self.dec.copy_verifier(p, self.pick) if d else None, tok, left, room=left + 1, ctx_len=p)[1]


def copy_run(dec, out: list, n_prompt: int, n_new: int, stop, emit, pick, ctl) -> list:
    """the decode of a decoder without a draft head, after the first token (in `out`): plain steps, and with a copy controller `ctl` a turn
    whenever it values a copy above the plain step. pick None = greedy"""
    rounds = None if ctl is None else CopyRounds(dec, ctl, pick)
    quit_ = bool(emit is not None and emit(out[:1]))
    while not quit_ and len(out) < n_new and out[-1] not in stop:
        p = n_prompt + len(out) - 1
        if ctl is not None:
            left = n_new - len(out) - 1                            # a round emits up to len(copy) + 1 tokens
            if ctl.copy_ready(left):
                r = rounds.round(out[-1], p, left)
                if r is not None:
                    em = truncate_at_stop(r.emitted, stop)[0]
                    out += em
                    quit_ = bool(emit is not None and emit(em))
                    continue
            t1 = dec.clock()
        out.append(dec.plain_step(out[-1], p, pick))
        if ctl is not None:
            ctl.cost.obs_verify(1, 1e3 * (dec.clock() - t1))       # the plain step the copy has to beat (its token sync included)
            ctl.push(out[-1:])
        quit_ = bool(emit is not None and emit(out[-1:]))
    return out


def emit(eng, s, tok: int) -> bool:
    """one token of the lone run to its request; False = the request is over (s.reason)"""
    s.reason = s.push(tok)
    eng.max_step_gap = max(eng.max_step_gap, s.gap)
    return s.reason is None


class LoneRun(Rounds):
    """the speculative run of one lone request (pick None = greedy argmax verify; else an exact rejection-sampled verify with `samp`)"""

    caught = property(lambda self: self.pend.caught, lambda self, n: setattr(self.pend, "caught", n))      # a full queue flushes by itself: counted too

    def captures(self) -> int:
        """programs this stepper traced so far: a round that traced one is no price of its width"""
        return int(getattr(self.eng.st, "stats", {}).get("traced", 0))

    def __init__(self, eng, s, pick, *, clock, concat, samp=None):
        self.eng, self.pick, self.dr, self.started, self.clock = eng, pick, eng.drafter, False, clock
        dr = self.dr
        self.needs_taps = bool(dr.needs_taps)
        tell_trees(dr, eng.st.ex, draws_tree(pick))
        depth = eng.spec_depth
        s.t_last = clock()
        self.req_drafted = self.req_accepted = self.req_rounds = 0
        self.ph0 = (eng.stats.get("spec_draft_ms", 0.0), eng.stats.get("spec_verify_ms", 0.0), eng.stats.get("spec_feed_ms", 0.0))
        self.req_wall = {"spec": [0.0, 0], "tapped": [0.0, 0], "bare": [0.0, 0]}   # host wall ms / tokens per kind of round: where a request's time went (the reply's gate note)
        self.req_plain_ph = [0.0] * 5                              # plain stretch host ms: launch / wait / bookkeeping / emit, tokens (the gate note)
        self.req_plain = 0                                         # of the rounds: pipelined plain tokens (_plain): BreakEven off / cold gate / prior cooldown
        # Adaptive per-request depth gate for drafters without a confidence head (e.g. DSpark rnn):
        # avoids slowing down hard/random prose while keeping full speed on predictable code/chat.
        head = dr.head
        use_gate = depth > 0 and head is not None and bool(head.use_depth_gate)
        self.pend = TapQueue(concat)                               # .caught: head catch-up rows flushed in this round (BreakEven trace)
        self.ctl = ctl = eng._spec_policy(pick)                    # the shared measured policy (conf drafters); the gate above stays for the others
        be_key, pipe = eng._be_key(s, pick, ctl is not None)       # pipe: BreakEven's plain stretches run pipelined, as plain greedy decode does
        engine_prior(eng)                                          # the gate's state carried across this engine's requests
        if ctl is None and eng.spec_depth_fixed:
            depth = eng.spec_depth_fixed
        dp_cost = eng.spec_cost.sampled() if pick is not None and hasattr(eng.spec_cost, "sampled") else eng.spec_cost
        self.dp = draft_policy(RateDepth(depth) if use_gate and ctl is None else PolicyDepth(depth), depth, ctl=ctl, pipe=pipe, one_row_plain=False,
                               prior=eng._be_prior, key=be_key, cost=dp_cost, sig=eng._be_sig(s))
        text = eng._feed(s)                                         # what the model reads: a drafter embeds and copies it (an image's virtual ids are prefix keys)
        self.dp.reset(text)
        self.text_has_first = False
        self.leaving = False                                       # others wait: a plain stretch was cut short for the lane to be handed over
        self.be = self.dp.be
        self.eff_d = 0
        self.ver = eng._verifier(greedy=pick is None, on_taps=self.taps if self.needs_taps else None,
                                 **({} if pick is None else {"window": pick_window([pick])}))
        if not draws_tree(pick):                                    # a grammar: its draws follow one text
            self.ver.tree_of = None
        if hasattr(dr, "ahead"):                                    # greedy rounds: the verify pass is built while the drafts are computed
            raw_ahead = eng.st.verify_ahead if pick is None and hasattr(eng.st, "verify_ahead") else None
            if raw_ahead is None:
                dr.ahead = None
            else:
                def _timed_ahead(*args, _fn=raw_ahead, **kw):
                    ta = self.clock()
                    try:
                        return _fn(*args, **kw)
                    finally:
                        self.ahead_s += self.clock() - ta
                dr.ahead = _timed_ahead
        self.sst = SpecState(dr, self.dp, greedy=pick is None, sampled_ok=True)
        self.samp = samp
        # prompt taps go into the drafter BEFORE the first token: that is prompt ingestion, so TTFT / prefill pays it, not decode (a
        # full-attention head reads every prompt row: fed after the first token it cost ~1.4 s of "decode" at 8K)
        if self.needs_taps and s.max_new > 1:
            eng._draft_ingest(dr, s.ids, **(dict(text=text, delta=s.rope.delta_at(len(s.rope)) if s.rope is not None else 0) if s.vl else {}))
        else:
            dr.reset(text)

    def taps(self, i, kept, n0):                                   # the verify's kept rows' taps: the tap tail, then the head (queued after a plain round)
        if kept is None:
            return
        self.eng._append_taps(kept, n0)
        if self.eff_d == 0:
            self.pend.add(self.dr, kept)
        else:
            self.dr.feed(kept)

    def round(self, ln, st, cover_frac):
        """one round (the lane's last token handed over in ln.nxt): a pipelined plain stretch on `st` or one draft + verify; the emitted
        tokens handed over. Returns the finish reason, or None to go on"""
        eng, s = self.eng, ln.s
        dp = self.dp
        left = tokens_left(s)
        if left <= 0:
            return "length"
        if not self.text_has_first:                                # the controller's text was reset on the prompt: the first token (the prefill's) joins it before any copy lookup
            dp.push([ln.nxt])
            self.text_has_first = True
        run = dp.plain_run()
        if run:
            ln.nxt, stopped = self._plain(s, st, ln.nxt, run, cover_frac())
            return s.reason if stopped else None

        def verifier(d):
            self.eff_d = len(d)                                    # 0: a one-row round (its taps wait in pend)
            return self.ver

        # a controller times its own draft steps (fill / step) into spec_cost
        rank = getattr(getattr(self.dr, "head", None), "rank_with", None)
        if rank is not None:
            rank(self.pick)
        try:
            _, res, _ = self.spec_round(self.dr, self.sst, verifier, ln.nxt, left, room=left, req=s, sample=self.samp, catch_up=self._catch_up)
        finally:
            if rank is not None:
                rank(None)                                          # the head is shared: another lane's draft must not meet this one's noise
        em = res.emitted
        w = self.req_wall["spec"]
        w[0] += (self.clock() - self.t0) * 1e3
        w[1] += len(em)
        for tok in em:
            ln.nxt = tok
            if not emit(eng, s, tok):
                return s.reason
        return None

    def _catch_up(self):
        self.pend.flush(self.dr)

    def tally(self, drafted, accepted, ver):
        record_spec_round(self.eng, drafted, accepted, self.t0, ver.t_verify, ver.t_commit, ver.t_fed, ahead_s=self._last_ahead_s)
        self.req_rounds += 1
        self.req_drafted += drafted
        self.req_accepted += accepted

    def _plain(self, s, st, t, run, cover_frac):
        """`run` plain tokens (BreakEven off / measuring plain) pipelined: step k + 1 is launched before step k is read (st.launch_rows1,
        the one-row round's program), so the device never waits for the host: plain greedy decode's rate, not one synced round per token.
        Taps queued for the head's catch-up, each token reported to BreakEven. The clock starts before the first launch (which may wait for
        the device) and only the run's inner tokens are the plain reference: the first one pays the pipeline fill, the last one reads a step
        the previous read already waited for (~0.4 ms on ERNIE Mac, against ~33 ms per token: as a reference it made plain look 30 % faster
        than it runs and turned spec off where it won, #126 trace).
        Returns (the last emitted token, not fed; stopped). A stop token's row is already read (fed records it), as in plain decode."""
        eng, now_ = self.eng, self.clock
        dp = self.dp
        left = tokens_left(s)
        run = max(1, min(int(run), left))
        if run * 1.0 >= cover_frac * left:
            run = left                                             # the cool-down covers most of what is left: plain (tap-less, bare) to the end instead of a tap-capturing stretch (+2.1 ms/token on Ink2 Mac) then a probe
        self.pend.caught = 0
        n0 = st.n
        # the run is the rest of the request: it never drafts again, so no taps and no drafter / controller feed (the plain program, as
        # an engine without a drafter). The tap tail then ends before these rows: the next request re-taps its prompt (gap = restart).
        bare = (run >= left and st.aux)
        if bare:
            def launch(x):
                return st.launch_plain(x), None
        else:
            launch = st.launch_rows1
        stop = dp.copy_stop()                                      # copy-only controller: the stretch ends once a copy is ready (the launched step is its last)
        t_prev, k = now_(), 0
        cur = launch(t)
        eng.fed.append(t)
        while True:
            k += 1
            am, taps = cur
            n1 = st.n
            t_a = now_()
            nxt = launch(am) if k < run else None                  # launched BEFORE this token is read: the device runs it meanwhile
            t_b = now_()
            u = int(am.item())
            t_c = now_()                                           # read the launched array itself: a new view node (reshape / index) would queue behind the next step's frontier and hold the read (+1.2 ms/token ds41 Mac)
            if nxt is not None:
                eng.fed.append(u)
            if self.needs_taps and taps is not None:
                eng._append_taps(taps, n0)
                self.pend.add(self.dr, taps)
            if not bare:
                self.dr.push([u])
                dp.push([u])                                       # the controller's text (its n-gram lookup) stays the request's
                if nxt is not None and stop is not None and stop():
                    run = k + 1                                    # no step past the one in flight: its token ends the stretch, then the copy round
            if nxt is not None and not self.leaving and eng._promote_now(s):
                run, self.leaving = k + 1, True
            now = now_()
            dp.observe_plain((now - t_prev) * 1e3, ref=(1 < k < run and not self.pend.caught), caught=self.pend.caught, run=run, k=k)
            self.pend.caught = 0
            w = self.req_wall["bare" if bare else "tapped"]
            w[0] += (now - t_prev) * 1e3
            w[1] += 1
            self.req_rounds += 1
            self.req_plain += 1
            record_plain_step(eng, (now - t_prev) * 1e3)
            t_prev = now
            t_d = now_()
            ph = self.req_plain_ph
            ph[0] += (t_b - t_a) * 1e3                             # host: launching the next step
            ph[1] += (t_c - t_b) * 1e3                             # waiting for this token (the device)
            ph[2] += (t_d - t_c) * 1e3                             # host: taps / push / observe / stats
            if not emit(eng, s, u):
                return u, True
            ph[3] += (now_() - t_d) * 1e3                          # emit
            ph[4] += 1
            if nxt is None:
                return u, False
            cur, n0 = nxt, n1

    def close(self) -> dict:
        """the run's end: its counts for the reply, BreakEven's end state -> the engine's prior"""
        self.pend.flush(self.dr)
        return close_extra(self.eng, self.dr, self.dp, self.ctl, (self.req_rounds, self.req_drafted, self.req_accepted), self.req_plain, self.req_wall,
                           self.req_plain_ph, self.ph0)


def tick(run, ln, advance, leave) -> bool:
    """one scheduler tick of the lone lane on its run: cancelled -> leave; else one round (advance(ln) -> finish reason | None). False = no
    run (the lane decodes plain)"""
    if run is None:
        return False
    run.started = True
    if ln.s.handle.cancelled.is_set():
        leave(ln, "cancelled")
    else:
        reason = advance(ln)
        if reason is not None:
            leave(ln, reason)
    return True


def resume_session(eng, dec: list) -> bool:
    """a lone decoding lane (no other lane, nobody queued to join it) decodes on its session's own decoder (one fused draft + verify pass per
    step instead of the batched draft + verify graphs: 2 graphs + a host sync, 43 vs 57 tok/s at 1u). The lane's prefill, hit rules and marks
    stay the lane's own; this only continues the decode from its state (cached = every row but the last token) until the request ends or company
    arrives (the slot then goes on in the batch with its drafter). True = the slot's tokens of this tick were taken here."""
    def no(k):                                                     # /v1/stats: lone_gs_no_<reason> counts why a lone decode stayed on the batch path
        bump_stat(eng.stats, k)
        return False
    if len(dec) != 1:
        return False
    if len(eng.act) != 1 or eng._company():
        return no("lone_gs_no_company") if len(eng.act) == 1 else False
    sl = dec[0]
    s, sid = sl.s, sl.sid
    ss = eng.pool.sess.get(sid) or {}
    gs = ss.get("gspec") or (eng.pool.decoder(sid) if ss else None)
    if gs is None or not gs.drafts or s.vl or s.rope is not None or not s.out or getattr(gs, "oom_off", False):     # out of memory: plain on the lane
        return no("lone_gs_no_pack")
    if gs.dr is not None and sl.dr is not None and sl.dr is not gs.dr:
        gs.dr = sl.dr                                              # the lane's drafter holds this prompt's rows: the session's decoder drafts from it (one head per session)
        gs._hb = int(getattr(sl.dr, "hb", sl.hb) or 0)
        if (attach := getattr(gs.dr, "attach_trunk", None)) is not None:
            attach(gs.ex)
    hist = list(eng._feed(s)) + list(s.out)
    if int(ss.get("pos", -1)) != len(hist) - 1 or len(hist) + 2 > eng.pool.max_ctx:
        return no("lone_gs_no_pos")
    n0 = s.n_gen

    def widen():                                                 # for the rows about to be used, not the reply's limit (no max_tokens: all the room left)
        if eng._plan_ctx:
            eng.pool.widen(sid, len(hist) + (s.n_gen - n0) + min(tokens_left(s), eng.reserve_ahead) + PAST_CTX)

    widen()
    h = s.handle
    s.reason = None

    back = [mark_picks([sl.pick])]                                 # what the pick had advanced at the last token sent

    def push(toks):
        eng.rate2u.lone_round(len(toks))                         # this run's rate, read by the company rule below
        for t in toks:
            r = eng._push(s, t)
            if r:
                s.reason = r
                return True
        back[0] = mark_picks([sl.pick])
        widen()                                                  # this run may pass the planning context
        return h.cancelled.is_set() or eng._company()              # company: leave this path after the round, finish in the batch

    eng._drop_batch_graphs(sid)
    a0, d0, r0 = gs.acc, gs.drafted, gs.vrounds
    eng.rate2u.lone_reset()
    try:
        out = gs.resume(hist, max(1, tokens_left(s)) + 1, stop=s.stop_ids, emit=push, pick=sl.pick, reserve_ahead=eng.reserve_ahead,
                        fed=gs.dr is None or sl.dr is gs.dr, tail=lambda: eng.pool.tap_tail(sid, len(hist) - 1))
    except Exception as exc:                                       # noqa: BLE001  (rows: the prompt and the tokens sent, but the last)
        if s.reason or not eng._lone_failed(sl, gs, len(hist) - 1 + (s.n_gen - n0), exc):
            raise
        back[0]()
        return True
    eng.rate2u.lone_reset()
    if out is None:                                                # the head does not fit next to the trunk: the lane's own rounds
        return no("lone_gs_no_head")
    ss["pos"] = len(hist) - 1 + (s.n_gen - n0)                     # rows read: the prompt, the tokens before this run, this run's but the last
    bump_stat(eng.stats, "lone_gs_runs")
    st = ss["spec_stats"] = dict(accepted=gs.acc - a0, drafted=gs.drafted - d0,
                                 verify_rounds=gs.vrounds - r0, spec=type(gs).__name__, policy=dict(gs.pstats or {}))
    eng._note_spec(st)
    bump_lane_spec(sl, st["drafted"], st["accepted"], st["verify_rounds"])     # one reply, one count: batched and lone rounds add up
    reason = s.reason or ("cancelled" if h.cancelled.is_set() else None)
    if reason:
        s.reason = None
        spec = "sampled" if sl.pick is not None else st.get("spec")
        eng._leave(sl, reason, extra={"spec": spec})
        return True
    dr = gs.dr if (may_draft(sl.pick) and eng.pool._batch_spec_ok()) else None
    if dr is not None and dr.slot_head:                            # company: on in the batch, its drafter kept
        dr.ext = 0
        ss["dr"] = dr
        sl.dr = dr
        sl.hb = int(getattr(dr, "hb", 0) or 0)                     # the frame the head is in now (a cold resume above shifts it)
    else:
        ss.pop("dr", None)
        sl.dr = None
    eng._disarm(sid)                                               # the lone round's records: a batched verify arms them again when it runs
    sl.nxt = s.out[-1]
    return True
