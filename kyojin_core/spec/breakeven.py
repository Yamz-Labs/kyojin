"""Measured break-even gate (BreakEven) and its engine-level memory (BreakEvenPrior) for speculative decoding.

Pure-Python state machine with zero torch/mlx/numpy imports:
  - BreakEvenPrior  per-engine cache of gate end states, cooldowns, and measured plain round walls across requests.
  - BreakEven       per-request gate comparing measured speculative tok/ms against measured plain tok/ms, with cooldowns,
                    probe cost budgets, cold-start gating, outlier clipping, and optional frozen-model evaluation.
  - workload_sig    prompt-prefix signature scoping off verdicts to the measured document / short prompt.
  - ctx_bucket      power-of-two context-length bucket for BreakEvenPrior keys.
  - be_over_policy  whether BreakEven arms over a SpecController (pipe engines only).
"""
from __future__ import annotations

from kyojin_core._env import env_on

import math
import sys



def _ema_update(old: float | None, value: float, alpha: float) -> float:
    """Exponential moving average step; seeds directly when `old` is None."""
    return value if old is None else (1.0 - alpha) * old + alpha * value


SIG_KEEP = 512        # tokens of a long prompt's shared prefix that name its workload
SIG_LONG = 1024       # a prompt at least this long is a cached document + a short question / rep line


def workload_sig(ids) -> int:
    """Workload signature of a request for BreakEvenPrior. Follow-up requests on the same cached document (a prompt of at least
    SIG_LONG tokens) share the signature of its first SIG_KEEP tokens whatever their tail (new question, bench rep line, a template
    line after the document): the gate's verdict was measured on that document. A shorter prompt uses all but its last 4 tokens, so
    two unrelated short prompts never share a verdict."""
    t = [int(x) for x in ids]
    if len(t) >= SIG_LONG:
        t = t[:SIG_KEEP]
    elif len(t) > 4:
        t = t[:-4]
    return hash(tuple(t))


def _sig_matches(rec, sig) -> bool:
    """True when `rec` has no signature, `sig` is None, or both match."""
    return sig is None or rec.get("sig") is None or rec.get("sig") == sig


class BreakEvenPrior:
    """engine-level memory of BreakEven: the gate state a request ends in (on / off with the cooldown tokens left / probe), its cooldown
    length and its measured plain round wall, per key (the engine picks it: greedy vs sampled, pipelined plain or not, context bucket).
    The next request of the same key starts where the last one stopped instead of re-learning: a lost verdict keeps it plain for the rest
    of the cooldown, then it probes; a won one starts drafting with the plain reference already known. Without it a short request pays
    min_rounds spec rounds + the plain measure + the probes before going plain (128-token requests at tau ~1.1: -13..-24 % vs plain).
    The cooldown keeps doubling across requests up to cool_max, so a steadily losing engine probes ~probe rounds per cool_max tokens.

        prior = BreakEvenPrior()                           # one per engine
        be = BreakEven(prior=prior, key=k)                 # starts from the key's last state
        ...
        be.close()                                         # the request's end state -> prior"""

    def __init__(self):
        self.v = {}

    def get(self, key):
        return self.v.get(key)

    def put(self, key, rec):
        self.v[key] = rec

    def plain_left(self, key, sig=None) -> int:
        """tokens the key's last verdict still keeps plain (its cooldown left after a lost run, 0 = draft or probe): a request no longer than it
        can skip the speculative path whole (no drafter feed, no taps: the engine's plain decode), then spend() its tokens. A verdict belongs
        to the text it was measured on: a different `sig` (the request's prompt prefix) starts on instead of inheriting the cooldown, the plain
        reference pms still carries across the context bucket."""
        rec = self.v.get(key)
        if not rec or rec.get("state") != "off":
            return 0
        if not _sig_matches(rec, sig):
            return 0
        return int(rec.get("left") or 0)

    def spend(self, key, n: int):
        """a request of `n` tokens served plain on the key's cooldown: the cooldown runs down by them (0 left: the next request probes)"""
        rec = self.v.get(key)
        if rec and rec.get("state") == "off":
            rec["left"] = max(0, int(rec.get("left") or 0) - max(0, int(n)))

    def clear(self):
        self.v.clear()


def ctx_bucket(n: int) -> int:
    """a context-length bucket for BreakEvenPrior keys: the plain round wall and the spec/plain ratio move with the context (x2 steps)"""
    return max(0, int(n)).bit_length()


BE_COOL = 32                                                   # BreakEven's first cooldown (tokens)
BE_BUILT = 16                                                  # rounds in a row that may each have built a graph and stay unjudged: past them the build is what a round costs here
BE_FIRST = 2.0                                                  # a batched width's first drafted round this much slower than its second is first use, not a price
BE_CLEAR = 0.85                                                # under this share of the plain rate a loss is no noise
BE_PROBE_LONG = 4                                               # an unclear probe goes on, this many times its least length at most


def _default_cool() -> int:
    pol = sys.modules.get("kyojin_core.spec.policy")
    if pol is not None and getattr(pol, "BE_COOL", BE_COOL) != BE_COOL:
        return int(pol.BE_COOL)
    return int(BE_COOL)


class BreakEven:
    """measured break-even gate of a speculative request that SpecController does not drive (a drafter without confidences, a sampled
    request, the MLX engine's fixed-depth / depth-gate paths): drafting runs until the measured spec rate (decayed tokens / decayed wall ms of its
    rounds, draft + verify + rewind + feed) CLEARLY loses to the measured plain rate (1 / wall ms of a one-row round of the same request). The verdict
    is policy.SpecGain's, the one AdaptGate uses too: clear = beyond 2 standard errors and the deadband `margin` (0.03); unclear keeps what the gate
    does now. After a clear loss: plain rounds for a cooldown of `cool` tokens, then a probe of at least `probe` spec rounds (the first one is not
    judged: it pays the head's catch-up on the cooled rows), longer while unclear; a probe that does not clearly win doubles the cooldown (up to
    cool_max), one that wins brings drafting back. A narrow first loss keeps only a share of the cooldown (policy.spec_clarity, doubled with each
    further loss), the probe after an unclear one adds to its rounds, and a plain price that moved so that the rounds that lost now clearly win ends
    it at once. The plain rate is measured by plain_n plain rounds after min_rounds spec rounds, then plain_n - 1 every plain_every spec rounds (and
    every cooled round).
    Low-acceptance text (ERNIE DSpark Mac, tau 1.97 < break-even ~2.3: -23 % vs plain) falls back to plain speed; predictable text keeps spec.

        be = BreakEven()                    # one per request
        draft = be.go()                     # this round: True = draft, False = a plain one-row round
        ...                                 # the round
        be.observe(drafted, emitted, ms)    # drafted 0 = a plain round (whatever the reason); ms = the round's wall

    An engine that runs consecutive plain rounds pipelined (the next one launched before this one is read: MLX plain greedy decode) asks
    plain_run() for the plain rounds ahead, runs them as one pipelined run and reports each with ref=False for the first and the last one (the
    first pays the pipeline fill, the last reads a step already waited for: ~0 ms), so the reference is the pipelined plain rate the engine
    reaches when it stops drafting; such an engine asks plain_n >= 4 (a re-measure of plain_n - 1 >= 3 tokens keeps one inner token).

    Over a SpecController (it picks the depth of each round, 0 included, from measured acceptance x cost, but only against its own
    one-row rounds, which still pay the speculative path: synced readback, all-row taps, head feed), the engine reports every round of
    the speculative path with spec=True (a depth-0 one included): spec is then judged as a whole against the pipelined plain path (Mac
    sweep c310dfc6, tau 1.1-1.3: GLM 17.9 vs 38.7 plain, Q27 28.7 vs 41.7, Inkling 2 54.0 vs 70.6, ERNIE 27.3 vs 33.6).

    A probe is not free: its rounds pay the head's catch-up and break the pipelined plain run (Mac Inkling 2 1K, tau ~1.05: ~300 ms per
    probe, a 128-token request with a probe 59 tok/s vs 69 without). The gate measures each probe's excess wall over the plain rounds of
    the same tokens (pcost) and keeps every cooldown after a clear loss long enough that probing costs at most `budget` of the plain time it
    covers: cooldown >= pcost / (budget x plain ms), up to cool_cap. A won probe halves the cooldown instead of resetting it, and drafting
    that keeps winning halves it again at each plain re-measure.

    Defaults: cool 32 tokens (BE_COOL), cool_max 256, probe 4 rounds, margin 0.03, budget 0.03 (0 = no probe-cost floor), cool_cap 8 x
    cool_max tokens; kill KYOJIN_SPEC_GATE=0. A pipelined engine (pipe) uses 0.005: its sync spec rounds cost ~25 % over plain
    (10.0 vs 7.7 ms on Mac Qwen4 12-18) and a probe every 300 tokens at 3 % turned 128-token requests into 0.985 x plain."""

    def __init__(self, cool=None, cool_max=None, probe=None, min_rounds=None, plain_every=64, lam=0.95, lam_plain=0.7, margin=None, plain_n=2,
                 prior=None, key=None, budget=None, cool_cap=None, model=None, sig=None, width=1):
        self.width = max(1, int(width))                              # tokens a plain round brings (the lanes of a batched round): cooldowns count rounds, prices are per token
        self.model = model                                           # a frozen CostModel: every round is judged at its modelled ms, not its wall
        self.sig = sig                                               # workload signature (prompt prefix): an off verdict is only carried for the same text
        self.cool0 = self.cool = int(cool) if cool is not None else _default_cool()
        self.cool_max = max(self.cool0, int(cool_max) if cool_max is not None else 256)
        self.budget = float(budget) if budget is not None else 0.03
        self.cool_cap = max(self.cool_max, int(cool_cap) if cool_cap is not None else 8 * self.cool_max)
        self.out_k = 3.0         # a spec round is judged at most out_k x the typical round (0 = off): one stall (an SSD / system hiccup, 240 ms in a 45 ms round) must not end drafting
        self.rm = None                                               # typical spec round ms: follows down at once, up by at most 25 % a round
        self.pcost = None                                            # EMA excess wall ms of a probe over plain rounds of its tokens
        self.ball = self.ball_tok = 0.0                              # this probe's whole wall / tokens (its first round included)
        self.probe = int(probe) if probe is not None else 4
        self.min_rounds = int(min_rounds) if min_rounds is not None else 6
        self.plain_every, self.lam, self.lam_plain = int(plain_every), float(lam), float(lam_plain)
        from kyojin_core.spec import policy                          # the shared verdict (policy imports this module: not at the top)
        self._pol, self.lam = policy, float(lam)
        self.margin = float(margin) if margin is not None else policy.SPEC_BAND
        self.plain_n = max(2, int(plain_n))
        self.state = "on"                                            # on | off (cooldown) | probe
        self.g = policy.SpecGain(self.lam)                           # the judged spec rounds: decayed tokens / ms and their spread
        self.off_pms, self.losses, self.k = None, 0, None            # the plain price of the last off, losses since the last win, drafts a lane
        self.unclear = False                                         # the last probe found nothing clear: the next one adds to its rounds
        self.debt, self.run_off, self.run_of = 0.0, False, None      # the current losing run (_recent_loss), and the requests its off is about
        self.n_spec = self.since_plain = self.want_plain = self.left = self.bn = 0
        self.pms = None                                              # EMA wall ms of a plain round
        self.last_plain = 0.0                                        # wall ms of the last priced plain round
        self.built = [0, 0]                                          # plain / spec rounds in a row that built a graph
        self.pre = None                                              # (fastest, slowest) spec round wall before the first plain measure
        self.n = dict(be_off=0, be_probes=0, be_probe_won=0, be_off_rounds=0, be_plain_measures=0)
        self._cold = 0.5 if env_on("KYOJIN_SPEC_GATE") else 0.0
        self.prior, self.key = (prior, key) if prior is not None else (None, None)
        self.n["be_prior"] = 0
        rec = self.prior.get(self.key) if self.prior is not None else None
        if rec:
            self._resume(rec)

    def _resume(self, rec):
        """start from the state the key's last request ended in (BreakEvenPrior): the plain reference (and probe cost, cooldown length) belong
        to the context bucket and carry; an off/probe verdict belongs to the text it was measured on, so a different `sig` starts drafting on
        its first round instead of inheriting the cooldown (a losing cached-prefix or passkey request must not keep the next, unrelated prompt
        plain whole)"""
        self.n["be_prior"] = 1
        self.pms = rec.get("pms") or None
        same = _sig_matches(rec, self.sig)
        if same:
            self.pcost = rec.get("pcost") or None
            self.cool = min(max(self.cool0, int(rec.get("cool") or self.cool0)), self.cool_max)
        st = rec.get("state")
        if same and st == "off" and int(rec.get("left") or 0) > 0:
            self.state, self.left = "off", int(rec["left"])
        elif same and st in ("off", "probe"):                         # the cooldown ran out at the end of the last request: probe now
            self._probe()
        elif self.pms is not None:                                   # won (or a new text with the bucket's plain reference): draft from round 1
            self.n_spec = 0

    def close(self):
        """the request is over: its end state -> the prior (no-op without one). A request too short to measure anything leaves it unchanged."""
        if self.prior is None:
            return
        if self.state == "on" and self.pms is None:
            return
        if getattr(self, "_cold_only", False) and self.n_spec == 0 and self.n["be_probes"] == 0:
            return                                                   # the cold gate's verdict covers its own request only: it must not keep the next one plain whole (Mac q27: rep 1 plain 43 tok/s, reps 2/3 spec 54-102)
        st = self.state
        if st == "off" and self.n.get("be_cold") and self.sig is None:
            # a cold request's loss (the cold gate, then probes on its own low-predictability text) is a verdict on that text, not on the
            # engine: with no workload signature (sig None) the next request could be any text, so it drafts from its first round, the
            # plain reference and the cooldown length known, and turns off on its own measured loss. Carried as a cooldown, it kept the
            # next (predictable) request plain: Mac q27 8K with faster plain-in-spec rounds, the cold request's last probe lost and rep 1
            # ran 15-73 of its 127 tokens plain (sim 87 -> 75, served 114.6 -> 48.6). With a signature (policy.workload_sig) the verdict
            # belongs to the shared document prefix: the same-document follow-up inherits the cooldown like any other measured loss.
            st = "on"
        self.prior.put(self.key, dict(state=st, left=int(self.left) if st == "off" else 0, cool=int(self.cool), pms=self.pms,
                                      pcost=self.pcost, sig=self.sig))

    @property
    def tok(self):
        return self.g.tok

    @property
    def ms(self):
        return self.g.cost

    def plain_rate(self):
        return 1.0 / self.pms if self.pms else None

    def spec_rate(self):
        return self.tok / self.ms if self.ms > 0 else None

    def plain_run(self) -> int:
        """plain rounds known to come next (0 = this round drafts): the cooldown's tokens left, or the plain rate measurement's rounds"""
        if self.state == "off":
            return max(1, int(self.left))
        if self.state == "on" and self.want_plain > 0:
            return int(self.want_plain)
        return 0

    def go(self) -> bool:
        """True = draft this round"""
        if self.state == "off":
            return False
        return self.state == "probe" or self.want_plain <= 0

    def cold_gate(self, ps) -> bool:
        """cold-start gate (confidence 0.5; KYOJIN_SPEC_GATE=0 = off): a request that has measured nothing yet (no plain reference: no prior record, fewer than
        min_rounds spec rounds) and whose FIRST draft's confidence is below the threshold goes plain at once, instead of paying min_rounds spec-path
        rounds (~2x a pipelined plain token each) to learn it: low-predictability text (DS4.1 Mac 8K, 32 tokens, accept 29%: -21% vs plain)"""
        thr = self._cold
        if thr <= 0 or not ps or self.state != "on" or self.pms is not None or self.n_spec > 0 or self.built[1] > 0:
            return False
        if float(ps[0]) >= thr:
            return False
        self.n["be_cold"] = self.n.get("be_cold", 0) + 1
        self._off("first draft under the cold confidence")
        self._cold_only = True                                       # an off state with no spec round behind it: one draft's confidence, not a measured loss
        return True

    def _recent_loss(self, emitted: float, ms: float) -> None:
        """the losing run of a batched width (policy.losing_run): over one typical round the width is off, whatever the long rates still say: they
        carry the wins of earlier requests (served 8 lanes: repeated text had left them so far ahead that 9 rounds at half the plain rate were
        drafted before the long rate crossed it). From min_rounds rounds on, like judge()"""
        if self.width < 2 or not self.rm or self.n_spec < self.min_rounds:
            return
        self.debt = self._pol.losing_run(self.debt, ms, emitted * self.pms, self.rm, BE_CLEAR)

    def reopen(self) -> None:
        """off on a losing run is a verdict on the requests that ran it: with none of them left, draft again (the long rates were kept; the run
        rule judges the new ones within a few rounds)"""
        self.state, self.left, self.run_off, self.losses = "on", 0, False, 0
        self.n["be_reopen"] = self.n.get("be_reopen", 0) + 1
        self._say("on", "the losing run's requests are gone")

    def _say(self, state: str, reason: str) -> None:
        gain, se = self.g.read(self.pms) if self.g.n else (None, math.inf)
        w = self.width
        self._pol.spec_log(w, self.k, state, reason, self.g.n, self.pms * w if self.pms else None, self.g.cost / self.g.w if self.g.n else None,
                           gain, se)

    def _probe(self, reason: str = "cooldown over"):
        self._say("probe", reason)
        self.run_off = False
        self.state, self.bn, self.ball, self.ball_tok = "probe", 0, 0.0, 0.0
        if not self.unclear:                                         # a probe is judged on its own rounds, and on those of unclear probes before it
            self.g = self._pol.SpecGain(self.lam)
        self.unclear = False
        self.n["be_probes"] += 1

    def _now_wins(self, price: float) -> bool:
        """the rounds that lost clearly win against the plain price of now: the price moved since the verdict, which is stale"""
        if not (price and self.off_pms and self.g.n):
            return False
        return (self.g.verdict(price, band=self.margin)[0] == "win"
                and self.g.verdict(self.off_pms, band=self.margin)[0] != "win")

    def cost_cool(self) -> int:
        """the shortest cooldown whose plain time pays the measured probe within the budget (0 = no probe measured / no budget)"""
        if not (self.pcost and self.pms and self.budget > 0):
            return 0
        return min(self.cool_cap, int(math.ceil(self.pcost / (self.budget * self.pms * self.width))))

    def _off(self, reason: str = "inherited from a lost width", gain: float | None = None):
        """gain: of the verdict that turns drafting off (None = no measured margin: the whole cooldown)"""
        self.losses += 1
        share = min(1.0, self._pol.spec_clarity(gain) * 2 ** min(self.losses - 1, 4))
        self.state, self.left = "off", max(self.cool0, int(math.ceil(max(self.cool, self.cost_cool()) * share)))
        self.off_pms = self.pms
        self.run_off = bool(self.rm and self.debt > self.rm)          # turned off by the losing run: reopen() for other requests
        self.debt = 0.0
        self.n["be_off"] += 1
        self._say("off", reason)

    def clearly_lost(self) -> bool:
        """off on measured rounds far under the plain rate"""
        sr = self.spec_rate()
        return self.state == "off" and bool(sr and self.pms) and sr * self.pms < BE_CLEAR

    def observe(self, drafted, emitted, ms, ref=True, spec=None, **note):
        """spec: True = a round of the speculative path whatever its depth, False = a plain round, None = drafted > 0.
        note built: the round captured (or warmed) a graph, a cost paid once: it is no price, neither of drafting nor of a plain round,
        unless BE_BUILT rounds of its kind in a row did (a graph that is never kept, or always run eagerly)"""
        built = bool(note.get("built")) and self.model is None       # frozen verdicts must not depend on what was captured
        if self.model is not None:                                   # frozen mode: the same rounds always get the same verdicts
            x = self.model.plain if not (int(drafted) > 0 if spec is None else spec) else self.model.round_ms(int(drafted))
            ms = ms if x is None else x
        return self._observe(drafted, emitted, ms, ref, spec, caught=note.get("caught", 0), tokens=note.get("tokens"), built=built)

    def _observe(self, drafted, emitted, ms, ref=True, spec=None, caught=0, tokens=None, built=False):
        """caught: head catch-up rows this round paid (the engine's note): a spec round that carries them is not judged, as a probe's first round
        (Mac Hy4 32K: the first drafting round after a won depth-0 probe caught up 49 rows, 78 ms for 2 tokens, and turned the gate off again)"""
        ms, emitted = float(ms), int(emitted)
        kind = int(int(drafted) > 0 if spec is None else bool(spec))
        self.built[kind] = self.built[kind] + 1 if built else 0
        built = built and self.built[kind] <= BE_BUILT
        if not kind:                                                 # a plain round: the reference rate, the cooldown
            priced = ms > 0 and emitted == 1 and ref and not built
            if priced:
                if self.pms is None and not self.n.get("be_prior") and self.out_k > 0 and self.pre and self.pre[1] > self.out_k * self.pre[0]:
                    # a cold request (no prior) whose rounds so far hold one over out_k x the fastest: they paid this context's first uses and
                    # are no evidence (Mac Hy4 32K: two 92-95 ms rounds of six, the rest ~25 ms; judged 48 ms/tok vs plain 26: off for 32 tokens)
                    self.g, self.n_spec = self._pol.SpecGain(self.lam), 0
                    self.n["be_cold_outlier"] = self.n.get("be_cold_outlier", 0) + 1
                self.pms = _ema_update(self.pms, ms, 1.0 - self.lam_plain)
                price, self.last_plain = min(self.pms, ms, self.last_plain), ms     # two rounds in a row: one stall is no new price
                self.n["be_plain_measures"] += 1
            self.want_plain = max(0, self.want_plain - 1)
            if self.state == "off":
                self.n["be_off_rounds"] += 1
                self.left -= max(1, emitted)
                if self.left <= 0:
                    self._probe()
                elif priced and self._now_wins(price):
                    self.n["be_price_moved"] = self.n.get("be_price_moved", 0) + 1
                    self._probe("the plain price moved")
            return
        if self.state == "off" or built:                             # a round drafted while off (not driven by go()) or one that built a graph: no judgement
            return
        if int(drafted) > 0:
            self.k = int(drafted) / self.width
        if self.pms is None and ms > 0:                              # the spec rounds before the first plain measure: the fastest wall
            self.pre = (ms, ms) if self.pre is None else (min(self.pre[0], ms), max(self.pre[1], ms))
        if tokens is not None:                                       # the round's calibrated tokens: what its drafts were worth, without the luck of the draw
            emitted = float(tokens)
        raw = ms
        if self.out_k > 0 and ms > 0:
            if self.rm is None:
                self.rm = raw = ms
            else:
                raw, ms = ms, min(ms, self.out_k * self.rm)
                self.rm = ms if ms < self.rm else min(ms, 1.25 * self.rm)
        if self.state == "probe":
            self.bn += 1
            self.ball += raw; self.ball_tok += emitted
            if self.bn > 1:                                          # the first probe round pays the head's catch-up on the cooled rows
                self.g.add(emitted, ms)
            if self.bn > self.probe:
                v, gain, _ = self.g.verdict(self.pms, band=self.margin) if self.pms else ("win", None, 0.0)
                if v == "unclear" and self.bn <= BE_PROBE_LONG * self.probe:
                    return
                if self.pms:                                         # the probe's excess wall over plain rounds of its tokens
                    c = max(0.0, self.ball - self.ball_tok * self.pms)
                    self.pcost = _ema_update(self.pcost, c, 0.5)
                self.unclear = v == "unclear"
                if v == "win":
                    self.state, self.losses = "on", 0                # the rates go on from the probe's
                    self.n_spec, self.cool = self.min_rounds, max(self.cool0, self.cool // 2)
                    self.n["be_probe_won"] += 1
                    self._say("on", "probe: win")
                else:                                                # a loss, or nothing clear: the gate stays as it was, off
                    self.cool = min(2 * self.cool, self.cool_max)
                    self._off("probe: " + v, gain)
            return
        if int(caught or 0) > 0:                                      # the round paid the head's catch-up on rows a plain stretch queued: not judged
            self.n["be_caught_skip"] = self.n.get("be_caught_skip", 0) + 1
            if self.pms and self.pcost is None and self.width > 1:    # lanes replay their missed rows in one pass: what the next probe pays too
                self.pcost = max(0.0, raw - emitted * self.pms)
            return
        if self.width > 1 and self.n_spec == 1 and self.ms > BE_FIRST * ms:   # a batched width's first round was BE_FIRST x its second: the first use of its
            self.g, self.debt = self._pol.SpecGain(self.lam), 0.0             # shapes (no trace shows it on an eager pass; under out_k x, so never clipped):
            self.rm = ms                                                      # no evidence (Mac DS4.1 10 lanes: 337 ms then 134, off at +2 % while at +23 %)
            self.n["be_first_dropped"] = self.n.get("be_first_dropped", 0) + 1
        self.g.add(emitted, ms)
        self.n_spec += 1
        self.since_plain += 1
        if self.pms is None:
            if self.n_spec >= self.min_rounds and self.want_plain <= 0:
                self.want_plain, self.since_plain = self.plain_n, 0
            return
        if self.since_plain >= self.plain_every and self.want_plain <= 0:
            self.want_plain, self.since_plain = self.plain_n - 1, 0  # the plain rate drifts with the context: re-measured now and then
            self.cool = max(self.cool0, self.cool // 2)              # drafting kept winning: the next loss starts from a shorter cooldown
        self._recent_loss(emitted, ms)
        self.judge()

    def judge(self, most: int = 0) -> None:
        """off when the measured spec rate clearly loses to the plain rate, or on a losing run. most: the tokens of a round that keeps every draft;
        when even the fastest round seen would clearly lose with them, there is no need to draft until min_rounds"""
        v, gain, _ = self.g.verdict(self.pms, band=self.margin)
        if self.n_spec >= self.min_rounds and v == "loss":
            reason = "clear loss"
        elif most and self.pre and most * self.pms / self.pre[0] < 1.0 - self.margin:
            reason, gain = "every draft kept would lose", None
        elif self.rm and self.debt > self.rm:
            reason, gain = "losing run", None
        else:
            return
        if self.width > 1 and not self.n["be_probes"] and self.rm and self.g.n:
            # no probe seen yet: its rounds will lose what the last ones lost, after a replay: one forward at least
            self.pcost = (self.pcost or self.rm) + (self.probe + 1) * self.rm * max(0.0, 1.0 - self.pms * self.tok / self.ms)
        self._off(reason, gain)

    def stats(self):
        s: dict = dict(self.n)
        s["be_state"] = self.state
        s["be_plain_ms"] = round(self.pms, 3) if self.pms else None
        sr = self.spec_rate()
        s["be_spec_ms_per_tok"] = round(1.0 / sr, 3) if sr else None
        s["be_probe_ms"] = round(self.pcost, 3) if self.pcost is not None else None
        return s


def be_over_policy(ctl, pipe=False) -> bool:
    """BreakEven arms over the depth controller (on a pipe engine only).
    The controller prices its depths against its own rounds; BreakEven compares the whole speculative path with measured plain rounds.
    A pipe engine (MLX: plain stretches pipelined, the controller's depth-0 round still pays the speculative path) needs it: Mac sweep
    c310dfc6 GLM 17.9 vs 38.7 plain. On a one-row-plain engine (torch graph step) the controller's depth-0 round IS the plain round, so
    it already judges against the real plain cost and BreakEven only adds short noisy probes that cut paying stretches: RTX Inkling 2 1u
    (810aafe4+3fd2e1a2) prose 1K 101.7 with it vs 104.6 without (plain 102.9), prose 8K 114.5 vs 127.9 (tau 2.64 vs 3.00)."""
    if ctl is None:
        return True
    return bool(pipe)
