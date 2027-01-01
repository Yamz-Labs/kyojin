"""Speculative draft controller of the shared spec path (GraphSpec): the draft count of every round from MEASURED acceptance and MEASURED cost.

No model constants: every number the choice reads is measured on the running request / hardware.
  acceptance  per request: a_j = P(draft j accepted | drafts < j accepted). Two estimates, both decayed counts with a weak prior:
              by position (EMA of accept at draft position j), and, for a head with a confidence (propose_conf: top-1 probability per draft),
              by confidence bin (calibration: what the head's p really buys on this text). A conf head reads a_j = calib(p_j); a head without
              one reads the position table. n-gram copies (when the lookup source finds the current suffix earlier) have their own position table.
  cost        CostModel, per decoder (it is the hardware's, context drift tracked): verify_ms(rows) per row count (wall of the round's pass + rewind +
              feed; the rows-1 entry is the plain step), head fill ms (first draft stage) and ms per extra draft step. Wall around launches that end
              in a host sync (the round's argmax / the head's draft read), clock = backend hook `be.spec_clock()` (seconds) else time.perf_counter;
              rounds that captured a graph are not observed, an observation is clipped at 3 x the estimate. Seeded by GraphSpec.warmup when run.
  choice      renewal reward: with R = the request's tokens per ms (max of the measured spec-round rate and the plain rate), a round of d drafts
              is worth E(d) - R * C(d), E(d) = 1 + sum_{j<=d} prod_{i<=j} a_i, C(d) = draft cost still to pay + verify_ms(d + 1). The head drafts
              its own depth (one host read), the controller keeps extending one device step at a time while the best extended value (future a =
              calib of the last draft's p) beats the best value so far, then keeps the argmax d (0 allowed: the drafts are dropped).
  off gate    spec rounds run until their measured rate (decayed tokens / decayed ms incl. draft) clearly loses to the plain step's
              (1 / verify_ms(1)) under SpecGain / spec_verdict over >= 8 judged rounds (isolated spikes dropped via unspiked); then plain steps,
              with a probe burst of head rounds every `probe` plain steps (doubles while the probe loses, up to probe_max), so a request whose
              text becomes predictable comes back. Copies still run while off when their own estimate pays.
Greedy verify is unchanged: the text is the target's greedy text whatever the controller drafts.

Config (settings read at every generate(), so an A/B switches it in one process): KYOJIN_SPEC_POLICY=0 kills the controller (fixed depth: the head's own
depth every round, the former path); maxd = deepest draft (verify rows armed up to MAXD + 1, fixed when the decoder is built);
ng_match / ng_k / ng_cmin = the lookup source (0 = none; cmin: witness cut, see CopyIndex).
The remaining fields (decay, prior weight, probe) are estimator settings, not tuned per model."""
from __future__ import annotations

import heapq
import math
import os
import time
import weakref

from kyojin_core import settings

from kyojin_core.engine.lanes import unspiked
from .breakeven import (
    BE_COOL,
    SIG_KEEP,
    SIG_LONG,
    BreakEven,
    BreakEvenPrior,
    _ema_update,
    _sig_matches,
    be_over_policy,
    ctx_bucket,
    workload_sig,
)
from .copy_index import CopyIndex
from .head_ops import sure
from .tree import widths

DEFAULTS = dict(maxd=7, ng_match=16, ng_k=7, ng_cmin=3,
                lam=0.9, lam_gate=0.95, w0=2.0, prior=0.5, probe=8, probe_max=64, probe_len=2)
EDGES = (0.0, 0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 0.95, 0.98, 1.0)       # confidence bins (finer near 1, where heads sit)


def policy_enabled() -> bool:
    """the measured controller; kill flag KYOJIN_SPEC_POLICY=0 = the fixed head depth"""
    return settings.get("KYOJIN_SPEC_POLICY")


def frozen_mode():
    """KYOJIN_SPEC_POLICY_FROZEN: None = adaptive (wall-clock feedback every round); "1" = the decoder's cost table is calibrated at warm-up
    (a short generation on the warm-up prompt), then frozen and quantized, and the controller reads modelled ms instead of the wall clock:
    its choices are a function of (prompt, config, frozen table) only, so greedy text is reproducible; a path (*.json) = load that table when
    the file exists, else calibrate, freeze and save it there (the same table across restarts / machines of one class)."""
    v = settings.get("KYOJIN_SPEC_POLICY_FROZEN") or ""
    if v.lower() in ("", "0", "off", "false", "no"):
        return None
    return v if (v.endswith(".json") or os.sep in v) else "1"


FROZEN_Q = 0.02                    # frozen costs are kept as multiples of 2 % of the plain step: warm-up timing noise below that does not change a choice
_SHARED = {}                       # decoder key -> frozen table (one per process: every session of a pool reads the same costs)
COST_SOURCE = {}                   # decoder key -> where its frozen table came from (shown by /health as spec_cost_source)


def freeze_shared(cost, key, need, calibrate):
    """KYOJIN_SPEC_POLICY_FROZEN: give `cost` (a CostModel) the frozen table of decoder `key`; every verify row in `need` must be covered. In order:
      1. the process's table (another session / engine of this decoder already froze one);
      2. KYOJIN_SPEC_POLICY_FROZEN=<path>.json that exists and covers `need` (a shipped table): loaded, no clock read at all;
      3. calibrate() (a greedy generation with the learning controller on this cost model), the rows of `need` no round measured interpolated,
         then CostModel.freeze (saved to the path of 2 when one is named, temp file + rename, never over an existing file).
    Shared by GraphSpec (torch) and MlxEngine. Returns (table, source), (None, None) when frozen mode is off."""
    import json
    mode = frozen_mode()
    if not mode:
        return None, None
    if key in _SHARED:
        cost.load(_SHARED[key])
        return cost.to_dict(), COST_SOURCE.get(key)
    for src in (mode if mode != "1" else "",):
        if src and os.path.exists(src):
            with open(src) as f:
                t = json.load(f)
            if set(need) <= {int(r) for r in t.get("verify", {})}:
                cost.load(t)
                _SHARED[key] = cost.to_dict()
                COST_SOURCE[key] = src
                return cost.to_dict(), src
    calibrate()
    if cost.v:
        for r in sorted(need):
            if r not in cost.v:
                est = cost.verify(r)
                if est is not None:
                    cost.v[r] = est
    t = _SHARED[key] = cost.freeze()
    src = COST_SOURCE[key] = "warm-up calibration"
    if mode != "1" and not os.path.exists(mode):
        tmp = f"{mode}.{os.getpid()}.tmp"
        with open(tmp, "w") as f:
            json.dump(t, f)
        os.replace(tmp, mode)
    return t, src


def capped_config(dr, cap) -> dict:
    """policy_config with the depth ceiling set to the pack's horizon (block / MTP chain of `dr`), never above `cap` (>= 1): the one
    controller config of every engine (GraphSpec, MlxEngine)."""
    c = policy_config()
    c["maxd"] = max(1, min(draft_cap(dr, int(c["maxd"])), int(cap)))
    return c


def load_shared_cost(cost, key) -> None:
    """frozen mode: a decoder that was not warmed reads the process's frozen table of `key` (when another session froze one)"""
    if frozen_mode() and not cost.frozen:
        t = _SHARED.get(key)
        if t is not None:
            cost.load(t)


def policy_config(**over) -> dict:
    """the defaults, then `over`. KYOJIN_SPEC_LOOKUP=0: no copy source"""
    c = dict(DEFAULTS)
    if not settings.get("KYOJIN_SPEC_LOOKUP"):
        c["ng_match"] = 0
    c.update(over)
    return c


class Rate:
    """decayed Bernoulli estimate with a prior: (s + w0 * prior) / (n + w0); decay() every round (observed or not), so an entry no round
    reaches any more drifts back to its prior and gets tried again"""
    __slots__ = ("n", "s", "prior", "w0", "lam")

    def __init__(self, prior, w0, lam):
        self.n = self.s = 0.0
        self.prior, self.w0, self.lam = float(prior), float(w0), float(lam)

    def add(self, x):
        self.n += 1.0
        self.s += float(x)

    def decay(self):
        self.n *= self.lam
        self.s *= self.lam

    def get(self, prior=None):
        return (self.s + self.w0 * (self.prior if prior is None else prior)) / (self.n + self.w0)


class CostModel:
    """measured ms: verify(rows), head fill, per extra draft step. Per-row EMA; an observation also moves the other rows by a fraction of its residual
    (the context grows: every row count gets slower together); unmeasured rows are interpolated / extrapolated from the measured ones.
    Warm-up seeds (seed()) are a prior with a common bias (a throwaway prompt, clocks not ramped, the timing of the seed loop): a seeded row's
    first real observation replaces it, and the rows still seeded only are rescaled by the median measured / seed ratio, so a row count the
    controller never picked does not keep the warm-up's price. verify() is a monotone envelope: a pass is never priced above a measured pass
    with more rows (the same launches over a superset of rows). A row that stands above a wider one and was not run for STALE passes is out of date
    (_stale): priced on the line of the wider rows until its next pass, which replaces it."""
    STALE = 16                                  # passes of other widths after which a price above a wider pass is no longer believed

    def __init__(self, alpha=0.25, common=0.5):
        self.v, self.fill, self.step = {}, None, None
        self.plain = None                       # frozen table only: ms of one pipelined plain token (BreakEven's modelled plain reference)
        self.host = None                        # frozen table only: ms the host adds to a spec round beyond its timed draft + verify (bookkeeping, accept rule, observe: serial, a pipelined plain token hides it)
        self.a, self.cm = float(alpha), float(common)
        self.seeded, self.s0, self.ratios = set(), {}, []
        self.doubt = set()                      # seeded rows whose first pass was far over the seed: not believed until a second one
        self.prov = set()                       # provisional cold first observations (rows / "fill" / "step"): the second one replaces them
        self.passes, self.last = 0, {}          # verify passes observed, and the index of each row count's last one
        self.frozen = False
        self.gate_hint = None                   # probe interval when the last request on this decoder ended with drafting off (measured loss), else None: the next request starts off and probes at once

    def seed(self, table):
        """{rows: seconds} (GraphSpec.warmup) -> initial verify table; never overrides a measured row"""
        if self.frozen:
            return
        for r, s in table.items():
            if isinstance(r, int) and r not in self.v and s > 0:
                self.v[r] = 1e3 * float(s)
                self.seeded.add(r)
                self.s0[r] = self.v[r]

    _sampled = None

    def sampled(self):
        """the table of this decoder's sampled rounds, kept across requests: it starts from this one's prices as seeds (the first real pass replaces
        them) and never writes back. A frozen table learns nothing: it serves both"""
        if self.frozen:
            return self
        t = self._sampled
        if t is None:
            t = self._sampled = CostModel(self.a, self.cm)
            t.fill, t.step = self.fill, self.step
        t.seed({r: ms / 1e3 for r, ms in self.v.items()})             # rows this table priced since; a row already there stays
        return t

    def _first_measure(self, rows, ms):
        """a seeded row's first observation: the measurement replaces the seed, the other seed-only rows follow the median measured / seed ratio.
        Bounded like the EMA (at most 3 x the seed): a first pass that pays a one-off (a kernel built or a graph captured at its first use) would
        otherwise price that row and, through the ratio, every seed-only row"""
        if rows > 1 and ms > 1.5 * self.v[rows] and rows not in self.doubt:     # far over its seed: a one-off until the next pass says the same
            self.doubt.add(rows)
            return
        self.seeded.discard(rows)
        ms = min(float(ms), 3.0 * self.s0[rows])
        self.ratios.append(ms / self.s0[rows])
        f = sorted(self.ratios)[len(self.ratios) // 2]
        self.v[rows] = ms
        for r in self.seeded:
            self.v[r] = self.s0[r] * f

    _COST_FIELDS = ("fill", "step", "plain", "host")

    def _mark_frozen(self):
        self.seeded, self.s0, self.ratios, self.prov = set(), {}, [], set()           # a frozen table is all fact: no seed-only or provisional row left out of verify()'s envelope
        self.frozen = True

    # ---- frozen mode (KYOJIN_SPEC_POLICY_FROZEN): no observation moves the table any more
    def freeze(self, q=FROZEN_Q):
        """quantize to multiples of q x the plain step (rows 1; else the cheapest row) and stop learning. Units become 'plain steps': every choice
        compares tokens to R x C with R in tokens per the same unit, so a common scale never changes a choice."""
        if self.frozen:
            return self.to_dict()
        base = self.v.get(1) or (min(self.v.values()) if self.v else None)
        if base:
            qv = lambda x: max(q, round(float(x) / base / q) * q)
            self.v = {r: qv(x) for r, x in self.v.items()}
            for k in self._COST_FIELDS:
                val = getattr(self, k)
                if val is not None:
                    setattr(self, k, qv(val))
        self._mark_frozen()
        return self.to_dict()

    def to_dict(self):
        return {"verify": {str(r): round(x, 6) for r, x in sorted(self.v.items())},
                **{k: getattr(self, k) for k in self._COST_FIELDS}, "frozen": self.frozen}

    def load(self, d):
        """a frozen table (to_dict / a saved json): replaces the measured one"""
        self.v = {int(r): float(x) for r, x in d["verify"].items()}
        for k in self._COST_FIELDS:
            val = d.get(k)
            setattr(self, k, None if val is None else float(val))
        self._mark_frozen()

    def round_ms(self, drafted):
        """modelled ms of a round that drafted `drafted` tokens: verify(drafted + 1) + the draft (fill + step per further token); None without a table"""
        v = self.verify(int(drafted) + 1)
        if v is None:
            return None
        return v + ((self.fill or 0.0) + (self.step or 0.0) * (int(drafted) - 1) + (self.host or 0.0) if int(drafted) > 0 else 0.0)

    def _ema(self, old, x):
        return _ema_update(old, x if old is None else min(x, 3.0 * old), self.a)

    def _cap(self, rows, ms):
        """a pass of `rows` rows never costs more than `rows` one-row passes (each row is at worst its own weight read): a sample above that paid a one-off
        inside the pass (a graph captured, a kernel built or tuned at its first use at that shape, a clock ramp) and must not price the row, nor, through the
        common residual, every other row (Strix GLM 32K: verify(2) 163 ms vs a 44 ms step, verify(8) 797 ms: 88 % of rounds shut off by a gate
        that read costs 3-18 x the real ones)"""
        one = self.v.get(1)
        if rows > 1 and one and 1 not in self.seeded and 1 not in self.prov:
            return min(float(ms), rows * one)
        return float(ms)

    def obs_verify(self, rows, ms):
        if self.frozen:
            return
        if not ms > 0:                                          # a zero / negative / NaN timing is no measurement (it would wedge the EMA at 0)
            return
        ms = self._cap(rows, ms)
        stale = self._stale(rows)
        self.passes += 1
        self.last[rows] = self.passes
        if rows in self.seeded:
            return self._first_measure(rows, ms)
        old = self.v.get(rows)
        if stale:
            self.v[rows] = min(ms, 3.0 * old)
            return
        if old is None:
            est = self.verify(rows) if self.v else None
            self.v[rows] = ms if est is None else min(ms, 3.0 * est)
            self.prov.add(rows)
            return
        if rows in self.prov:                                   # the first pass of an unseeded shape was cold: the next one replaces it (an EMA keeps ~1/2 of a 5x outlier for a depth the controller then never picks, so never re-measures it)
            self.prov.discard(rows)
            self.v[rows] = min(ms, 3.0 * old)                   # bounded like the EMA: a capture / pause spike as the second pass must not price the row
            return
        new = self._ema(old, ms)
        res = new - old
        self.v[rows] = new
        for r in self.v:
            if r != rows:
                self.v[r] = max(1e-6, self.v[r] + self.cm * res)

    def _obs_draft(self, k, ms):
        """one timed draft stage, k = "fill" | "step": a cold first one is provisional, the second replaces it"""
        if self.frozen or not ms > 0:
            return
        old = getattr(self, k)
        if old is None:
            self.prov.add(k)
        elif k in self.prov:
            self.prov.discard(k)
            old = None
        setattr(self, k, self._ema(old, ms))

    def obs_fill(self, ms): self._obs_draft("fill", ms)

    def obs_step(self, ms): self._obs_draft("step", ms)

    def fill_price(self):
        """the head fill as the depth choice prices it: a provisional (cold first) fill is free until the next one measures it (the choice must draft once to get that measure)"""
        return 0.0 if "fill" in self.prov else self.fill

    def step_price(self):
        """one more draft of an open chain, by the same rule: priced cold, it would never be bought again and never corrected"""
        return 0.0 if "step" in self.prov else self.step

    def verify(self, rows):
        if rows in self.prov:                                   # a cold first pass: priced flat at the nearest confirmed other row (optimistic, as for an unmeasured row) so the depth choice runs it once more and measures it
            c = self.v[rows]
            oth = [r for r in self.v if r != rows and r not in self.prov] or [r for r in self.v if r != rows]
            if oth:
                lo = [r for r in oth if r < rows]
                c = min(c, self.v[max(lo) if lo else min(oth)])
        else:
            c = min(self._verify(rows), self._next_rows(rows)) if rows in self.seeded else self._verify(rows)   # provisional rows never anchor an interpolation / extrapolation: a cold wide pass would otherwise price out the first draft, and with no draft its row is never re-measured (latched at d=0)
        if c is None:
            return c
        seeded = rows in self.seeded or (rows not in self.v and bool(self.seeded))
        hi = [x for r, x in self.v.items() if r > rows and (seeded or r not in self.seeded)]
        c = min(c, min(hi)) if hi else c
        return min(c, self._line_below(rows)) if self._stale(rows) else c

    def _wider(self, rows):
        return sorted(r for r in self.v if r > rows and r not in self.seeded and r not in self.prov)

    def _stale(self, rows):
        """a price that a wider measured pass contradicts, not run for STALE passes. The envelope alone made every narrower draft as dear as the wider one,
        so the wider one always won and the narrow price was never read again (block head, slow first passes: 3 drafts in 293 of 329 rounds). Row 1 is
        left out: it is the plain step, never extrapolated from wider passes"""
        if self.frozen or rows <= 1 or rows not in self.v or rows in self.prov or self.passes - self.last.get(rows, 0) < self.STALE:
            return False
        return any(self.v[r] < self.v[rows] for r in self._wider(rows))

    def _line_below(self, rows):
        """the line through the two nearest wider measured rows, never under the proportional share of the nearest"""
        ks = self._wider(rows)
        a = ks[0]
        share = self.v[a] * rows / a
        if len(ks) == 1:
            return share
        b = ks[1]
        return max(share, self.v[a] - max(0.0, self.v[b] - self.v[a]) / (b - a) * (a - rows))

    def _next_rows(self, rows):
        """the most a row count no round ran yet is priced at: each row past the widest measured pass costs what the last measured one added,
        and never more than a wider seeded or measured row. The warm-up times a width once: a price it read too high was never tried, so never
        corrected (Mac block head: rows 3-6 kept at 42-50 ms for 900 rounds, really 31-47: one draft a round)"""
        wider = [x for r, x in self.v.items() if r > rows and r not in self.prov] if rows in self.seeded else []
        cap = min(wider) if wider else math.inf
        ks = sorted(r for r in self.v if r < rows and r not in self.seeded and r not in self.prov)
        if len(ks) < 2:
            return cap
        a, b = ks[-2:]
        return min(cap, self.v[b] + max(0.0, self.v[b] - self.v[a]) / (b - a) * (rows - b))

    def _verify(self, rows, v=None):
        if v is None:
            v = {r: x for r, x in self.v.items() if r not in self.prov}
        if rows in v:
            return v[rows]
        if not v:
            return None
        ks = sorted(v)
        lo = [k for k in ks if k < rows]
        hi = [k for k in ks if k > rows]
        if lo and hi:
            a, b = lo[-1], hi[0]
            return v[a] + (v[b] - v[a]) * (rows - a) / (b - a)
        if not lo:                                              # fewer rows than any measured: optimistic (proportional), the first use measures it
            return v[ks[0]] * rows / ks[0]
        if len(ks) == 1:
            return v[ks[0]]                                     # more rows than the one measured: flat (optimistic), the first use measures it
        a, b = (ks[-2], ks[-1]) if lo else (ks[0], ks[1])
        sl = max(0.0, (v[b] - v[a]) / (b - a))
        return max(1e-6, v[a] + sl * (rows - a))


def expected(a):
    """E[tokens] of drafts with conditional acceptances a[0..d-1] (the bonus token included) for d = 0 .. len(a)"""
    out, reach, e = [1.0], 1.0, 1.0
    for x in a:
        reach *= x
        e += reach
        out.append(e)
    return out


# V1 v1.8.9's keep test (tools/qwen/spec_policy.py ProductRule thv 0.3), on the head's own top-1 probabilities: draft i > 0 is kept only if
# reach_i = p_0 * ... * p_i >= KEEP_REACH. The measured controller keeps its cost choice below this cap and stops extending a chain whose
# reach fell under it. Only the keep test is ported: V1's extension tiers (0.6, and 0.95 / 0.85 past depth 3) cut the deep drafts that pay
# on code (q27 RTX code 32K -14 %, tau 4.3 -> 3.3) while the controller's measured price of a deep row already decides extension.
KEEP_REACH = 0.3


def _drafter_block(dr):
    return getattr(dr, "block", None) or getattr(getattr(dr, "head", None), "block", None)


def draft_cap(dr=None, maxd=7):
    """horizon of the draft length choice (best_draft_len): what a pack's drafter proposes in ONE verify pass.
    A block drafter: its block's drafts (DFlash2 16-token block -> max_draft 15/16, DSpark rnn 8-token block -> block - 1);
    an MTP chain / a copy drafter (no block): the policy's maxd (the head proposes `depth`, the measured choice extends the chain
    one paid `step` at a time). Never one constant across packs."""
    if dr is not None:
        md = getattr(dr, "max_draft", None) or getattr(getattr(dr, "head", None), "max_draft", None)
        if md:
            return max(1, int(md))
        blk = _drafter_block(dr)
        if blk:
            return max(1, int(blk) - 1)
    return max(1, int(maxd))


def best_draft_len(cost, acc, s1, cap, step=None, fill=None):
    """the measured draft length of a speculative round, shared by every drafter geometry and backend:
    net tokens per second = expected tokens per pass / (draft cost + verify cost):
        expected tokens(d) = 1 + sum_{j<=d} prod(acc[:j])      (the verified target token + the accepted drafts; acc[j] = P(draft j accepted | the ones before were))
        draft cost(d)      = fill + step * max(0, d - s1)      (one head fill / block pass makes s1 drafts; each chain draft past s1 costs `step`)
        verify cost(d)     = cost.verify(d + 1)                (CostModel rows, measured at warm-up and per round)
    The plain step is 1 token / verify(1). Returns argmax d in 0..cap (0 = plain: no length beats the plain step) and cap when the
    cost table cannot price row 1 yet (before warm-up: the pack's own cap is the horizon)."""
    cap = max(0, int(cap))
    if cost is None or cap <= 0:
        return cap
    v1 = cost.verify(1) if 1 in cost.v else None               # never extrapolated from wider passes (SpecController._v1)
    if not v1:
        return cap
    fl = float((cost.fill_price() or 0.0) if fill is None else fill)
    st = float((cost.step_price() or 0.0) if step is None else step)
    acc = list(acc or ())
    rp = 1.0 / float(v1)
    best_d, best_r, run, reach = 0, rp, 1.0, 1.0
    for d in range(1, cap + 1):
        reach *= float(acc[d - 1]) if d - 1 < len(acc) else (float(acc[-1]) if acc else 0.0)
        run += reach
        vm = cost.verify(d + 1)
        if vm is None:
            vm = float(v1) * (d + 1)                           # an unmeasured wide row is never free: at worst d + 1 plain steps
        c = fl + st * max(0, d - int(s1)) + float(vm)
        if c <= 0:
            continue
        r = run / c
        if r > best_r * (1.0 + 1e-9):
            best_d, best_r = d, r
    return best_d


def tier_keep(ps, maxd, min_reach=None):
    """(drafts kept, may draft deeper) for head probabilities ps: keep while reach >= min_reach (default KEEP_REACH; depth 1 always kept), up to maxd"""
    th = KEEP_REACH if min_reach is None else float(min_reach)
    reach, keep = 1.0, 0
    for i, p in enumerate(ps):
        reach *= float(p)
        if i > 0 and reach < th:
            return keep, False
        keep = i + 1
        if keep >= maxd:
            return keep, False
    return keep, True


BLIND_WINDOW = 4096          # a sliding-window head cannot attend to a matched continuation older than its window
WHOLE_PROBE = 16                                                     # rounds between two drafts past the measured length (_whole_len)
NG_CHAIN = 16                # earlier occurrences of the suffix n-gram examined per lookup (newest first)
NG_SUFFIX_CAP = 64           # backward agreement cap (suffix length) when ranking earlier occurrences
NG_SKIP_RUN = 6              # copied tokens in a row that make a mismatch one replaced token inside a copied text


def _ncap(obj):
    """graph capture / eager warm-up count of an object's graphs (a round that captured is not a cost sample)"""
    g = getattr(obj, "_g", None)
    if not isinstance(g, dict):
        return 0
    n = 0
    for x in g.values():
        x = x[0] if isinstance(x, tuple) else x
        n += int(getattr(x, "n_capture", 0)) + int(getattr(x, "n_eager", getattr(x, "seen", 0)))
    return n


class CopyGate:
    """Whether copy-context priority drafts pay for the package (the Loom CopyGate rule, gs-rco 5b58d311): compare copied
    and drafting-only rounds by output tokens per millisecond, in alternating runs (copy: 24 rounds
    until both rates are known, then 56; draft-only: 8). A copied round that measures slower ends the run and grows the
    draft-only penalty 16 -> 32 -> ... 512; faster copies clear it. Only rounds that offered a copy are observed; the
    first round of a run settles (the drafter catches up after copied tokens) and is not measured."""

    kFirstCopyRun, kCopyRun, kPlainRun = 24, 56, 8
    kMinSamples, kFirst, kMax = 4, 16, 512
    kMargin, kAlpha = 0.98, 0.1

    def __init__(self):
        self._s = dict(copy=[0.0, 0], plain=[0.0, 0], copying=False, settling=False, left=0, penalty=0)

    @staticmethod
    def _known(w):
        return w["copy"][1] >= CopyGate.kMinSamples and w["plain"][1] >= CopyGate.kMinSamples

    def allow(self) -> bool:
        w = self._s
        if w["left"] == 0:
            w["copying"] = not w["copying"]
            w["left"] = (self.kPlainRun + w["penalty"]) if not w["copying"] else (self.kCopyRun if self._known(w) else self.kFirstCopyRun)
            w["settling"] = True
        w["left"] -= 1
        return w["copying"]

    def observe(self, copied, tokens, ms):
        w = self._s
        if w["settling"] or ms <= 0.0:
            w["settling"] = False
            return
        b = w["copy"] if copied else w["plain"]
        rate = float(tokens) / ms
        b[0] = _ema_update(b[0] if b[1] else None, rate, self.kAlpha)
        b[1] += 1
        if not copied or not self._known(w):
            return
        if w["copy"][0] < self.kMargin * w["plain"][0]:
            p = w["penalty"] * 2 if w["penalty"] else self.kFirst
            w["penalty"] = max(self.kFirst, min(self.kMax, p))
            w["left"] = 0
        else:
            w["penalty"] = 0


class SpecController:
    """one per generate() call (per-request acceptance state; `cost` is the decoder's). Per round:
        mode = decide(left)          'head' | 'ng' | 'plain'
        d = draft(dr, left)          the drafts of that mode (head: confidence chain + deep steps chosen by value; ng: the copy span, or the copy cut by value for a copy-only controller)
        ... the caller verifies, then push(emitted) and observe(accepted, emitted, round_ms, captured)"""

    def __init__(self, cfg=None, head_depth=3, cost=None, conf=True, clock=None, head=True):
        c = self.c = cfg or policy_config()
        self.maxd, self.s1 = max(1, int(c["maxd"])), max(1, int(head_depth))
        self.conf = bool(conf)
        self.head = bool(head)                                   # False = copy-only (a pack without a draft head): a round is a copy that pays, else plain
        self.cost = cost if cost is not None else CostModel()
        self.clock = clock or time.perf_counter
        lam, w0, pr = float(c["lam"]), float(c["w0"]), float(c["prior"])
        lamr = max(lam, 0.97)                                    # acceptance tables: a longer window than the rate (they are per position / bin)
        self.pos = [Rate(pr, w0, lamr) for _ in range(self.maxd)]
        self.cal = [Rate(0.5 * (EDGES[i] + EDGES[i + 1]), w0, lamr) for i in range(len(EDGES) - 1)]
        self.cal_tail = [Rate(0.5 * (EDGES[i] + EDGES[i + 1]), w0, lamr) for i in range(len(EDGES) - 1)]   # k>=1: first-position calibration never poisons tail (and vice versa)
        self.ngp = [Rate(pr, w0, lamr) for _ in range(self.maxd)]
        self.copy = Rate(pr, w0, lamr)                              # copy-span acceptance (blind-zone assist), separate from neural position tables
        self.ng = (CopyIndex(c["ng_match"], min_match=int(c["ng_match"]), min_draft=int(c["ng_cmin"]),
                             chain=NG_CHAIN, suffix_cap=NG_SUFFIX_CAP)
                   if (c["ng_match"] > 0) else None)
        self._assist_n = None                                     # number of leading drafts that are neural (rest are a copied span)
        self.cgate = CopyGate()                                   # copy-context priority: copied vs head-only round throughput
        self._started = False                                     # a request's first speculative step copies nothing (prompt lookup rule)
        self._copy_src = -1                                       # source continuation start of this round's copy (for the divergence checkpoint)
        self._copy_offered = False; self._copy_copying = False; self._copy_denied = False; self._copy_width = 1
        self._skip, self._run = -1, 0                             # source position after a replaced token; copied tokens in a row
        self.lam = lam
        self.tok = self.ms = 0.0                                 # decayed tokens / ms of head rounds (draft included): R
        lg = float(c["lam_gate"])
        self.gain, self.bgain = SpecGain(lg), SpecGain(lg)       # the off gate's longer window with its spread; that of a running probe burst
        self.judged = 0                                          # head rounds counted by the gate (excluding captured / padded / lone spikes)
        self._gbase, self._gspike = None, False                  # unspiked baseline for head round ms (drops isolated stalls, keeps slowdowns)
        self.off, self.wait, self.probe, self.burst, self.btok, self.bms = False, 0, int(c["probe"]), 0, 0.0, 0.0
        hint = None if self.cost.frozen else getattr(self.cost, "gate_hint", None)
        if self.head and hint and self._v1():                    # the last request on this decoder ended with drafting off (it measured a loss): start off and probe at once, not after >= 8 unconditioned head rounds
            self.off, self.probe, self.wait = True, int(hint), int(hint)
        self.by_clock = True                                     # what shut drafting last: the measured rate (True) or this text's acceptance table
        self.exp_tok = None                                      # calibrated tokens of this round's kept drafts, the verified one included (None: no confidences)
        self.own_gate = True                                     # False: BreakEven switches this request off and on (yield_gate)
        self.mode, self.cand, self.ps, self.dms, self._dcap, self._lead = None, [], [], 0.0, False, 0.0
        self.kept = Rate(1.0, 4.0, 0.95), Rate(1.0, 4.0, 0.95)   # chains, trees: tokens accepted / tokens the drafter's probabilities promised
        self._tree, self.cur, self._last = None, [], []          # what this round's tree promises, the head's chain, the last round's tokens
        self.n = dict(ng_rounds=0, head_rounds=0, deep_rounds=0, plain_rounds=0, off_rounds=0, probes=0, ng_drafted=0, head_drafted=0, ng_acc=0, head_acc=0,
                      catch_n=0, catch_rows=0)
        self.pos_n = {"head": [0] * self.maxd, "ng": [0] * self.maxd}      # raw per-draft-position counts: reached (drafted and checked) / accepted
        self.pos_a = {"head": [0] * self.maxd, "ng": [0] * self.maxd}
        self.catch_ms = 0.0                                      # head catch-up after off rounds (GraphSpec, drafter absorb): its own field, never fill / dms
        self.hist_d = []                                         # drafts kept per head round (tests / stats)

    def yield_gate(self):
        """BreakEven is armed over this controller: it is the one off switch. With both, a probe of BreakEven asked a controller that was off
        itself: its rounds drafted nothing, so no probe could win and the request stayed plain to its end"""
        self.own_gate, self.off, self.wait, self.burst = False, False, 0, 0

    # ---- text
    def reset(self, ids):
        if self.ng is not None:
            self.ng.reset(ids)
        self._started = False
        self._copy_src = self._skip = -1
        self._run = 0
        self._copy_offered = self._copy_copying = self._copy_denied = False

    def push(self, toks):
        self._last = list(toks)
        if self.ng is not None:
            self.ng.push(toks)

    # ---- estimates
    def _calib(self, p):
        p = min(max(float(p), 0.0), 1.0)
        for i in range(len(EDGES) - 1):
            if p <= EDGES[i + 1]:
                return i
        return len(EDGES) - 2

    def _acal(self, j, p):
        """acceptance of draft j with confidence p: its bin's measured rate (k=0 and tail have separate confidence tables), shrunk toward
        the larger of p and what position j measured (optimistic: with p alone an under-confident head was never tried at low p and its bins
        never learnt it; with the position mean alone a confident deep draft was undervalued and never extended)"""
        tab = self.cal if j <= 0 else self.cal_tail
        return tab[self._calib(p)].get(max(float(p), self.pos[min(j, self.maxd - 1)].get()))

    def _a_pos(self, d, tab):
        return [tab[j].get() for j in range(d)]

    def _v1(self):
        """the plain step's cost: cost.verify(1) (the monotone envelope) once row 1 is in the table, else None. Never extrapolated from wider
        passes: a 4-row pass / 4 makes plain look cheap and the gate would stop drafting (test_spec_controller: ..._do_not_poison_cost_or_gate)"""
        return self.cost.verify(1) if 1 in self.cost.v else None

    def _R(self):
        """tokens per ms the request gets now (the opportunity cost of a ms)"""
        v1 = self._v1()
        rp = 1.0 / v1 if v1 else 0.0
        rs = self.tok / self.ms if self.ms > 0 else 0.0
        return max(rp, rs)

    def _best(self, a, base, extra=0.0, step=0.0, have=None):
        """argmax_d E(d) - R * (base + extra(d) + verify(d + 1)) over d = 0 .. len(a); extra(d) = step * max(0, d - have)"""
        R, e = self._R(), expected(a)
        bd, bv = 0, None
        for d in range(len(a) + 1):
            vm = self.cost.verify(d + 1)
            if vm is None:
                vm = 0.0
            c = base + vm + (step * max(0, d - have) if have is not None else 0.0)
            val = e[d] - R * c
            if bv is None or val > bv + 1e-12:
                bd, bv = d, val
        return bd, bv

    def _head_value(self, k):
        """pre-draft value of a head round (position table, the whole draft cost to pay)"""
        f = self.cost.fill_price() or 0.0
        st = self.cost.step_price() or 0.0
        a = self._a_pos(min(k, self.maxd), self.pos)
        return self._best(a, f, step=st, have=min(self.s1, k))

    def measured_len(self, k=None):
        """the measured draft length of this round (best_draft_len): net tokens per second from this decoder's cost table
        (warm-up + per-round verify rows / fill / step) and its per-position acceptance table; a constant depth only until the
        table has its first row (warm-up). Every drafter geometry uses it: MTP heads (3 + paid extensions), DSpark rnn blocks,
        DFlash 16-token blocks. KYOJIN_SPEC_GATE=0 (no measured-rate switch): the full depth horizon k."""
        kk = self.maxd if k is None else max(0, min(int(k), self.maxd))
        if not settings.get("KYOJIN_SPEC_GATE"):
            return kk
        return best_draft_len(self.cost, self._a_pos(kk, self.pos), self.s1, kk)

    gtok = property(lambda self: self.gain.tok)                  # decayed tokens / ms of the gate's window
    gms = property(lambda self: self.gain.cost)

    def _spec_rate_ok(self):
        if not self.own_gate or not settings.get("KYOJIN_SPEC_GATE"):
            return True                                              # --no-spec-gate, or BreakEven holds the switch: the measured-rate off switch never fires
        v1 = self._v1()
        if not v1 or self.judged < 8:
            return True
        return self.gain.verdict(v1)[0] != "loss"                    # "unclear" keeps drafting on: noise never switches it off

    def obs_catch(self, rows, ms):
        """the head committed `rows` backlog rows (off / plain rounds) in ms, before draft(): counted apart, the probe is judged on a steady round"""
        self.n["catch_n"] += 1
        self.n["catch_rows"] += int(rows)
        self.catch_ms += float(ms)

    # ---- the round
    def copy_ready(self, left=1 << 30) -> bool:
        """copy-only controller (head=False): the current suffix has a copy to verify (decide() may still keep the round plain on value);
        a pipelined engine runs plain stretches until this holds"""
        return not self.head and bool(self._ng_pick(min(int(left), self.maxd)))

    def _blind_assist(self, neural, neural_ps, all_ps, k):
        """Fold a prompt-lookup span into a neural draft round when the head is in its >4K blind zone (sliding-window attention cannot
        reach the earlier occurrence). An agreeing first draft extends the neural chain; an uncertain first draft is replaced by the copy
        span. Returns (drafts, confidences) and sets `_assist_n` to the neural prefix length (rest is copy, calibrated apart)."""
        if self.ng is None:
            return neural, neural_ps
        L = len(self.ng.ids)
        if L <= BLIND_WINDOW:
            return neural, neural_ps
        cap = min(int(k), self.maxd, 9)
        if cap < 2:
            return neural, neural_ps
        mi = self.ng.match_info(cap, int(self.c["ng_cmin"]))
        if not mi:
            return neural, neural_ps
        draft, age, suffix = mi
        if not draft or len(draft) < 2 or age <= BLIND_WINDOW or suffix < 4:
            return neural, neural_ps
        neural = list(neural)
        if neural and draft[0] == neural[0]:
            n = min(len(draft), cap)
            if n <= len(neural):
                return neural, neural_ps
            agreed = 1
            while agreed < len(neural) and agreed < n and neural[agreed] == draft[agreed]:
                agreed += 1
            self._assist_n = agreed
            pc = self.copy.get()
            return list(draft[:n]), list(neural_ps[:agreed]) + [pc] * (n - agreed)
        cmin = int(self.c["ng_cmin"])
        if all_ps and all_ps[0] < 0.65 and suffix >= max(5, cmin) and len(draft) >= max(1, cmin) and self.copy.get() > max(float(all_ps[0]), 0.5):
            n = min(len(draft), cap, 8)
            if n >= 2:
                self._assist_n = 0
                return list(draft[:n]), [self.copy.get()] * n
        return neural, neural_ps

    def _copy_lookup(self, k):
        """the lookup of this round: CopyIndex.match_info, else the source of the last copy past the one token the text replaced
        there (a renamed name in a repeated text); that resume counts as a match of ng_match tokens"""
        ng = self.ng
        mi = ng.match_info(int(k), int(self.c["ng_cmin"]), min_match=int(self.c["ng_match"]))
        if (mi and mi[0]) or not 0 <= self._skip < ng.size:
            return mi
        return ng.ids[self._skip:self._skip + int(k)].tolist(), ng.size - self._skip, int(self.c["ng_match"])

    def _copy_span(self, k):
        """the lookup span that copy-context priority would verify now: CopyIndex.match_info(k, ng_cmin), i.e. the
        gufo rule (matched context >= ng_match, continuation >= ng_cmin, or a shorter resume near the divergence
        checkpoint) with the witness cut applied."""
        if self.ng is None or k <= 0:
            return None
        cmin = int(self.c["ng_cmin"])
        mi = self._copy_lookup(k)
        if not mi:
            return None
        draft, age, suffix = mi
        if not draft or len(draft) < max(1, cmin):
            return None
        return list(draft), age, suffix

    def _copy_measured_ok(self):
        """a lookup that has already copied and lost to the head stops taking priority; until copy or head has measured
        (two first-position outcomes), copy priority may probe. Keeps an under-confident head's prose acceptance from being
        replaced by a stale 0.5 copy prior."""
        nn, na = self.pos_n["ng"][0], self.pos_a["ng"][0]
        if nn < 2:
            return True
        cr = na / nn
        if cr < 0.5:
            return False
        hn, ha = self.pos_n["head"][0], self.pos_a["head"][0]
        if hn >= 2 and cr < 0.8 * (ha / hn):
            return False
        return True

    def _copy_priority(self, k):
        """copy-context priority (replaces the b0b7690e1 lookup kill): a lookup span of length >= ng_cmin is verified in
        place of / ahead of the head drafter; the head drafts only when no span qualifies or the measured copy gate /
        acceptance guard has turned copies off."""
        span = self._copy_span(k)
        if span is None or self.ng is None:
            return []
        self._copy_offered = True
        if not self._copy_measured_ok() or not self.cgate.allow():
            self._copy_denied = True
            return []
        self._copy_copying = True
        self._copy_src = self.ng.size - span[1]                  # source continuation start = current end - age
        c = list(span[0])
        return c

    def _ng_pick(self, k):
        """the copy this round would verify ([] = none, or it does not pay: its value <= the plain step's, or below the head round's)"""
        if self.ng is None or k <= 0:
            return []
        ng = self.ng
        mi = self._copy_lookup(min(k, int(self.c["ng_k"])))
        c = list(mi[0]) if mi else []
        if not c:
            return []
        age = int(mi[1]) if mi else 0
        d, v = self._best(self._a_pos(min(len(c), self.maxd), self.ngp), 0.0)
        hv = None if (self.off or not self.head) else self._head_value(k)[1]
        pv = 1.0 - self._R() * (self._v1() or 0.0)
        out = c[:d] if (d > 0 and v > pv and (hv is None or v >= hv)) else []
        if out:
            self._copy_src = ng.size - age
        return out

    def decide(self, left):
        """'head' / 'ng' / 'plain' for this round"""
        k = min(int(left), self.maxd)
        self.mode, self.cand = None, []
        self._copy_offered = self._copy_copying = self._copy_denied = False
        self._copy_src = -1
        if k <= 0:
            self.mode = "plain"
            return self.mode
        first = not self._started
        self._started = True
        if not self.head:                                        # copy-only: no head round to run, no gate / probe to keep
            c = [] if first else self._ng_pick(k)
            if c:
                self.mode, self.cand = "ng", c
                return self.mode
            self.mode = "plain"
            return self.mode
        if not first:
            c = self._copy_priority(k)
            if c:
                self.mode, self.cand = "ng", c
                return self.mode
        if 1 not in self.cost.v and self.n["head_rounds"] >= 8 and not self.n["plain_rounds"]:
            self.mode = "plain"                                  # no plain step measured yet (no warm-up): measure one, the gate needs it
            return self.mode
        if self.off:
            if self.burst > 0 or self.wait >= self.probe:
                if self.burst == 0:
                    self.burst, self.btok, self.bms, self.wait = int(self.c["probe_len"]), 0.0, 0.0, 0
                    self.bgain = SpecGain(self.gain.lam)
                    self.n["probes"] += 1
                self.mode = "head"
            else:
                self.wait += 1
                self.mode = "plain"
                self.n["off_rounds"] += 1
            return self.mode
        self.mode = "head"
        if not self.conf and not self.measured_len(k):
            self.n["plain_len_rounds"] = self.n.get("plain_len_rounds", 0) + 1   # no draft length beats the plain step at the measured cost: this is a plain round
            self.mode = "plain"
            if self.own_gate:                                    # ... and the off state, whose probes measure the acceptance again: a plain round alone never would
                self._shut(False)
        return self.mode

    def _shut(self, measured: bool):
        """drafting off: plain rounds, a probe burst every `probe` of them. measured: the rounds lost by the clock, the next request on this
        decoder starts off too (a verdict of the acceptance table is about this text only)"""
        self.off, self.wait, self.burst, self.by_clock = True, 0, 0, measured
        if measured:
            self.cost.gate_hint = self.probe

    def _timed_call(self, dr, fn):
        n0 = _ncap(dr)
        t0 = self.clock()
        res = fn()
        return res, 1e3 * (self.clock() - t0), _ncap(dr) == n0

    def _record_draft_time(self, dt, ok, obs=None):
        if ok:
            if obs is not None:
                obs(dt)
        else:
            self._dcap = True
        self.dms += dt

    def _whole_len(self, dr, k: int) -> int:
        """drafts of a round whose length is chosen before they are read (0: draft by draft, on their probabilities). A head that pays each draft alone gives up
        its probabilities and gets one run of the chain, one host read and a verify pass launched behind it. Not on the first head round (a cold request
        may still turn plain on its first probability) nor past the window where a copy may replace the drafts"""
        ok = getattr(dr, "whole_ok", None)
        if self.off or not self.n["head_rounds"] or self.s1 != 1 or not settings.get("KYOJIN_SPEC_GATE") or ok is None or not ok():
            return 0
        if self.ng is not None and not self._copy_denied and len(self.ng.ids) > BLIND_WINDOW:
            return 0
        d = self.measured_len(k)
        return min(k, d + 1) if d and self.n["head_rounds"] % WHOLE_PROBE == 0 else d      # one draft more now and then: its position keeps a measured acceptance

    def _draft_whole(self, dr, k: int) -> list:
        cm = self.cost
        (toks, ps), dt, ok = self._timed_call(dr, lambda: sure(*dr.propose_conf(k, whole=True)))
        self._record_draft_time(dt, ok)
        price = (cm.fill or 0.0) + (cm.step or 0.0) * max(0, len(toks) - 1)
        if cm.fill is not None:                                      # the read of the drafts waited while the pass behind them was being submitted: that is verify time
            self.dms, self._lead = price, 0.0 if cm.frozen else dt - price
        if cm.frozen:
            self._dcap = False
        self.ps, self.cur = list(ps), list(toks)
        if toks:
            self.exp_tok = expected([self._acal(j, p) for j, p in enumerate(ps)])[-1]
        for key, x in (("head_rounds", 1), ("head_drafted", len(toks))):
            self.n[key] += x
        self.n["whole_rounds"] = self.n.get("whole_rounds", 0) + 1
        self.hist_d.append(len(toks))
        return self.cur

    def draft(self, dr, left):
        k = min(int(left), self.maxd)
        self.ps, self.dms, self._dcap, self._lead = [], 0.0, False, 0.0
        self._assist_n = self.exp_tok = None
        if self.mode == "ng":
            d = list(self.cand)
            self.n["ng_rounds"] += 1; self.n["ng_drafted"] += len(d)
            return d
        if self.mode != "head" or k <= 0:
            return []
        if dr is None:
            return []
        cm = self.cost
        if not self.conf:                                            # a head with confidences pays its first s1 drafts whatever is asked and buys every draft by its own confidence: the text's mean length is no bound
            ml = self.measured_len(k)                                # the measured length (net tok/s = accepted / (draft + verify)) bounds this round
            k = min(k, max(ml, self.s1) if self.off else ml)         # a probe drafts whatever the table says: it is there to correct it
            if k <= 0:
                self.n["plain_len_rounds"] = self.n.get("plain_len_rounds", 0) + 1
                return []
        if self.conf:
            if (w := self._whole_len(dr, k)):
                return self._draft_whole(dr, w)
            (toks, ps), dt, ok = self._timed_call(dr, lambda: sure(*dr.propose_conf(min(k, self.s1))))
            self._record_draft_time(dt, ok, cm.obs_fill)
            toks, ps = list(toks), list(ps)
            n_first = len(toks)
            a = [self._acal(j, p) for j, p in enumerate(ps)]
            deep = False
            mr = 0.0 if _drafter_block(dr) else None
            now = None                                               # _best(a, 0.0) of the current chain; reset when `a` grows
            while len(toks) < k and len(toks) == len(a) and toks:
                have = len(toks)
                if not tier_keep(ps, k, min_reach=mr)[1]:            # V1 rule: the chain's reach no longer pays a deeper draft (block drafters already paid the full block)
                    break
                fut = a[-1]                                          # the chain's next draft: as calibrated as the last one, capped by what that depth measured
                ext = a + [min(fut, self.pos[j].get()) for j in range(have, k)]
                if now is None:
                    now = self._best(a, 0.0)
                vnow = now[1]
                dx, vx = self._best(ext, 0.0, step=cm.step_price() or 0.0, have=have)
                if dx <= have or vx <= vnow:
                    break
                (t2, p2), dt, ok = self._timed_call(dr, lambda: sure(*dr.extend_conf(dx - have)))
                if not t2:
                    break
                self._record_draft_time(dt, ok, lambda ms: cm.obs_step(ms / len(t2)))
                deep = True
                toks += list(t2); ps += list(p2)
                a += [self._acal(have + i, p) for i, p in enumerate(p2)]
                now = None
            if cm.frozen:                                            # modelled draft ms: no wall clock in a frozen controller's state
                self.dms, self._dcap = (cm.fill or 0.0) + (cm.step or 0.0) * (len(toks) - n_first), False
            d = (now if now is not None else self._best(a, 0.0))[0]
            d = min(d, tier_keep(ps, k, min_reach=mr)[0])            # V1 rule caps sequential chains; block drafters let the cost model pick depth
            forced = False
            if d == 0 and toks and ps and self.head and (self.off or self.n["head_rounds"] == 0):     # a probe drafts whatever the table says: with no draft it measures nothing
                d, forced = 1, True                                  # a fresh request does one depth-1 probe when the shared table says 0: a cold first request can confirm a
                # stale verify(2) (two 1-draft rounds, one rejected and paying the rewind) and every later request would otherwise read d=0 forever without re-measuring row 2
            self.n["deep_rounds"] += deep
            out, out_ps = toks[:d], ps[:d]
            if not self._copy_denied:
                out, out_ps = self._blind_assist(out, out_ps, ps, k)
            if forced and not self.n["head_rounds"] and len(out) == 1 and 2 in cm.v and 2 not in cm.prov:
                cm.prov.add(2)                                       # this probe's measurement replaces the stale row 2 instead of an EMA that keeps it poisoned
            self.ps = out_ps
            if self._assist_n is None:
                self.exp_tok = expected([self._acal(j, p) for j, p in enumerate(out_ps)])[-1]
        else:
            d, _ = self._head_value(k)
            d = max(1, min(d, self.s1))                              # a head round drafts (the gate decides plain rounds)
            out, dt, ok = self._timed_call(dr, lambda: list(dr.propose(d))[:d])
            self._record_draft_time(dt, ok, cm.obs_fill)
            if cm.frozen:
                self.dms, self._dcap = cm.fill or 0.0, False
        self.n["head_rounds"] += 1; self.n["head_drafted"] += len(out)
        self.hist_d.append(len(out))
        self.cur = out
        return out

    def tree_rows(self, gain, most, own) -> int:
        """the width of this round's draft tree, 0 = its chain: argmax over tree.widths and the chain of E(tokens) - R * verify(rows), as _best does over
        depths. gain[i] = the drafter's probability that its i-th best row is kept, own[i] = that of the chain's i-th token: their sum is what a pass
        accepts, times what the rounds measured against it (`kept`: a head that scores its positions apart promises trees too much)"""
        self._tree = None
        if self.mode != "head" or self._assist_n is not None or not self.conf:
            return 0
        R, best = self._R(), None
        for w, e in [(0, sum(own))] + [(w, sum(gain[:w - 1])) for w in widths(most)]:
            val = self.kept[w > 0].get() * e - R * (self.cost.verify(w or len(own) + 1) or 0.0)
            if best is None or val > best[0]:
                best = val, w, e
        self._tree = self.kept[best[1] > 0], best[2], own
        return best[1]

    def tree_ran(self, promised, own) -> None:
        """the round reads a tree chosen before its draft: what that tree promised is what observe() measures"""
        self._tree = self.kept[1], promised, own

    def _resume_past(self, accepted, drafted, copied):
        """after a round (its tokens pushed): a copy that stopped after NG_SKIP_RUN kept tokens on a token the text replaced goes on after it"""
        src, self._skip = self._copy_src, -1
        if not copied or src < 0:
            self._run = 0
            return
        stop, run = src + accepted, self._run + accepted
        replaced = (accepted < drafted and run >= NG_SKIP_RUN and stop < self.ng.size and self.ng.ids[stop] != self.ng.ids[-1])
        if replaced:
            self._skip = stop + 1
        self._run = run if accepted >= drafted else 0

    def observe(self, accepted, emitted, round_ms, drafted, captured=False, rows=None):
        """after the round: accepted drafts, emitted tokens, wall ms of the pass (+ rewind / feed; the draft is timed by draft()), rows - 1 drafted.
        rows: the pass read a draft tree of that many rows. The chain's tables then learn how far the text followed the chain the head put first,
        whichever of its tokens the tree held"""
        mode, width = self.mode, int(rows or drafted + 1)
        planned, self._tree = self._tree, None
        if mode == "head" and planned:
            kept, promised, own = planned
            kept.decay()
            kept.n += promised
            kept.s += accepted
        if rows is not None and mode == "head":
            for k, x in (("tree_rounds", 1), ("tree_rows", width), ("tree_acc", accepted)):
                self.n[k] = self.n.get(k, 0) + x
            on = next((j for j, (a, b) in enumerate(zip(self.cur, self._last)) if a != b), min(len(self.cur), len(self._last)))
            accepted, drafted = on, len(self.cur) if on < len(self._last) else on
            if planned:                                             # a tree round measures the chain's promise too: read on chain rounds only, it stays believed whole while trees win
                chains = self.kept[0]
                chains.decay()
                chains.n += sum(own[:drafted])
                chains.s += on
        cg_offered, cg_copying, cg_width = self._copy_offered, self._copy_copying, self._copy_width
        dcap, self._dcap = self._dcap, False
        round_ms, self._lead = None if round_ms is None else round_ms + self._lead, 0.0
        if mode == "ng" and self.ng is not None and self._copy_src >= 0:
            self.ng.checkpoint(self._copy_src, drafted, accepted)       # gufo divergence checkpoint (short resume gate)
        self._resume_past(accepted, drafted, mode == "ng")
        self._copy_src = -1
        if self.cost.frozen:                                         # modelled ms (the frozen table): the same round always costs the same
            round_ms, captured, dcap = self.cost.verify(width) or 0.0, False, False
        if not captured and round_ms is not None:
            self.cost.obs_verify(width, round_ms)
        if mode in ("head", "ng") and drafted > 0:
            tab = self.ngp if mode == "ng" else self.pos
            decay = list(tab)
            if mode == "head":
                decay += self.cal + self.cal_tail + self.ngp + [self.copy]
            for r in decay:
                r.decay()
            neural_n = drafted if (mode == "ng" or self._assist_n is None) else min(self._assist_n, drafted)
            for j in range(min(drafted, accepted + 1)):
                outcome = 1.0 if j < accepted else 0.0
                if j < self.maxd:
                    self.pos_n[mode][j] += 1
                    self.pos_a[mode][j] += j < accepted
                if mode == "ng":
                    if j < self.maxd:
                        self.ngp[j].add(outcome)
                elif j >= neural_n:
                    self.ngp[min(j, self.maxd - 1)].add(outcome)
                    if j == neural_n:
                        self.copy.add(outcome)
                else:
                    self.pos[j].add(outcome)
                    if self.conf and j < len(self.ps):
                        ct = self.cal if j <= 0 else self.cal_tail
                        ct[self._calib(self.ps[j])].add(outcome)
            self.n[mode + "_acc"] += accepted
        if mode == "head" and not (captured or dcap):
            ms = (round_ms or 0.0) + self.dms
            self.tok = self.tok * self.lam + emitted
            self.ms = self.ms * self.lam + ms
            kept, self._gspike = unspiked(ms, self._gbase, self._gspike)
            if kept is not None:
                self._gbase = kept if self._gbase is None else 0.8 * self._gbase + 0.2 * kept
                self.gain.add(emitted, kept)
                self.judged += 1
            if self.off:                                             # probe burst
                # a burst is a few rounds: it is judged on what its drafts were worth by their calibrated probabilities, not on the luck of the draw
                got = emitted if self.exp_tok is None or rows is not None or not drafted else float(self.exp_tok)
                self.btok += got; self.bms += ms
                if kept is not None:
                    self.bgain.add(got, kept)
                self.burst -= 1
                if self.burst <= 0:
                    v1 = self._v1()
                    pv, pg, _ = self.bgain.verdict(v1) if (v1 and self.bgain.n > 0) else ("unclear", None, math.inf)
                    if v1 and pg is not None and (pv == "win" or (pv == "unclear" and pg >= 1.0)):
                        self.off, self.probe = False, int(self.c["probe"])
                        self.cost.gate_hint = None
                        self.tok, self.ms = self.btok, self.bms     # the rates restart from the probe (the old ones said "off")
                        self.gain, self.judged = self.bgain, self.bgain.n
                    else:
                        self.probe = min(2 * self.probe, int(self.c["probe_max"]))
                        if self.by_clock:
                            self.cost.gate_hint = self.probe if pv == "loss" else None
            elif not self._spec_rate_ok():
                self._shut(True)
        elif mode == "plain":
            self.n["plain_rounds"] += 1
        if cg_offered:
            ms = (round_ms or 0.0) + (self.dms if mode == "head" else 0.0)
            self.cgate.observe(mode == "ng" and cg_copying, emitted, ms)
        self._copy_offered = self._copy_copying = self._copy_denied = False
        self.mode = None
        return mode

    def stats(self):
        s = dict(self.n)
        s["verify_ms"] = {r: round(v, 2) for r, v in sorted(self.cost.v.items())}
        s["fill_ms"] = round(self.cost.fill, 2) if self.cost.fill else None
        s["step_ms"] = round(self.cost.step, 2) if self.cost.step else None
        s["cost_frozen"] = self.cost.frozen
        s["catch_ms"] = round(self.catch_ms, 2)
        s["pos_acc"] = [round(r.get(), 3) for r in self.pos]
        s["pos_reached"], s["pos_accepted"] = dict(self.pos_n), dict(self.pos_a)      # raw: accept rate of position j = accepted[j] / reached[j]
        return s


def _breakeven_on() -> bool:
    return settings.get("KYOJIN_SPEC_GATE")


def breakeven_enabled() -> bool:
    """KYOJIN_SPEC_GATE (default on; 0 = off): the measured break-even gate (BreakEven) on the rounds no SpecController drives. Off in
    frozen mode (KYOJIN_SPEC_POLICY_FROZEN): its wall-clock switches would make the drafted rows a function of timing; there draft_policy
    arms the modelled gate instead (BreakEven judging the frozen table's ms) when the table prices a plain token."""
    return _breakeven_on() and frozen_mode() is None


class DraftPolicy:
    """ONE draft policy of a speculative request, every engine (torch GraphSpec, MlxEngine; run_batch through the depth protocol):
    what each round drafts, from three parts that were wired per engine:
      depth  the depth source (spec/adapt: PolicyDepth fixed, RateDepth gate, CooldownDepth tokens-per-round cool-down) when no
             controller drives the round; it is also SpecState.adapt's protocol (next_depth / update), so run_batch plans and updates
             through this object;
      ctl    the measured controller (SpecController: decide / draft / push / observe) when the drafter gives confidences;
      be     BreakEven over either (go / plain_run / observe / close), armed by draft_policy().
    Two engine facts set the rest: pipe = the engine runs plain stretches pipelined (MLX plain greedy decode: BreakEven's plain stretches
    come as plain_run()), one_row_plain = the engine's plain decode IS a one-row round (torch graph step), so a controller's depth-0
    rounds are plain references for BreakEven; otherwise they are speculative-path rounds (spec=True).

        pol = draft_policy(depth_src, max_depth, ctl=ctl, pipe=..., one_row_plain=..., prior=..., key=...)
        pol.reset(ids)
        n = pol.plain_run()                        # pipe engines: > 0 = run n plain tokens pipelined, each reported by observe_plain
        d = pol.round(dr, left, hold, catch_up)    # this round's drafts; pol.plain: a plain round (the head's rows wait)
        ...                                        # verify, accept, commit; pol.update(accepted, len(d)) (run_batch does it)
        pol.push(emitted); pol.observe(len(d), len(emitted), accepted, round_ms, ctl_ms)
        pol.close(); pol.stats()"""

    def __init__(self, depth, ctl=None, be=None, pipe=False, one_row_plain=True, cost=None):
        self.depth, self.ctl, self.be = depth, ctl, be
        self.cost, self.draft_ms = cost, None                          # what a fixed depth cuts its trees by: the measured pass prices, its last draft's ms,
        self.kept, self.promised = (1.0, 1.0), None                    # the drafts its trees kept against the sum of their probabilities (a head may promise too much)
        if ctl is not None and be is not None and hasattr(ctl, "yield_gate"):
            ctl.yield_gate()
        self.pipe, self.one_row_plain = bool(pipe), bool(one_row_plain)
        self.plain = self.be_plain = False

    # -- the depth protocol (spec.round.SpecState.adapt): run_batch plans and updates through it
    def next_depth(self, room=1 << 30, ctx_len=0, concurrency=1):
        return self.depth.next_depth(room=room, ctx_len=ctx_len, concurrency=concurrency)

    def update(self, accepted, drafted=None):
        """after a round: the depth source learns from it (a controller-driven round is the controller's: observe())"""
        if self.ctl is None:
            self.depth.update(accepted, drafted)

    # -- the request
    def reset(self, ids):
        if self.ctl is not None:
            self.ctl.reset(ids)

    def push(self, toks):
        """the request's new tokens (the controller's n-gram text stays the request's, plain stretches included)"""
        if self.ctl is not None:
            self.ctl.push(toks)

    def plain_run(self) -> int:
        """plain tokens to run now as one pipelined stretch (pipe engines, BreakEven off or measuring plain); 0 = this round goes through round().
        A copy-only controller on a pipe engine: plain to the end of the request unless a copy is ready now (the stretch stops on copy_stop)"""
        be = self.be
        if self.pipe and be is not None and not be.go():
            return be.plain_run()
        ctl = self.ctl
        if self.pipe and ctl is not None and not getattr(ctl, "head", True):
            return 0 if ctl.copy_ready() else 1 << 30
        return 0

    def copy_stop(self):
        """predicate a pipelined plain stretch checks after each token (copy-only controller): end the stretch, a copy is ready; else None"""
        ctl = self.ctl
        return ctl.copy_ready if (self.pipe and ctl is not None and not getattr(ctl, "head", True)) else None

    def round(self, dr, left, hold=False, catch_up=None) -> list:
        """this round's drafts ([] = no draft). hold: the engine keeps the round plain (context bound, a cool-down of its own): nothing
        is asked. catch_up(): called right before drafting (the head catches up on the rows a plain stretch queued). After the call,
        self.plain = a plain round (the head's rows wait for the catch-up), self.be_plain = BreakEven kept it plain (the controller sits
        it out: not decided, not observed)."""
        self.be_plain, self.plain = False, True
        if hold:
            return []
        be_off = self.be is not None and not self.be.go()
        if self.ctl is not None:
            if be_off:
                self.be_plain = True
                return []
            if self.ctl.decide(left) == "plain":
                return []
            self.plain = False
            if catch_up is not None:
                catch_up()
            d = list(self.ctl.draft(dr, left))[:max(0, int(left))]
            if d and self.be is not None and self.be.cold_gate(getattr(self.ctl, "ps", None)):
                self.be_plain, self.plain = True, True                # a cold request whose first draft is not confident: plain (pipelined) from now
                return []
            return d
        k = self.depth.next_depth()                                  # asked first: a gate / cool-down counts its rounds
        if be_off:
            self.be_plain, k = True, 0
        self.plain = k <= 0
        if not self.plain and catch_up is not None:
            catch_up()                                                 # the round's rows feed the head: it catches up first (even with no room to draft)
        k = min(k, int(left))
        if k <= 0:
            return []
        return list(dr.propose(k))

    def tree_sources(self, depth):
        """the controller's copy index beside the head's own candidates (spec/tree.widen)"""
        ng = getattr(self.ctl, "ng", None)
        return [], (ng.branches(depth) if ng is not None else [])

    next_rows = 0                                                      # the width the last round's draft asked for: what a pass launched before the next draft is read takes

    def tree_rows(self, gain, most, own, ran: int = 0) -> int:
        """the pass width of a draft tree (spec/tree.widen's `choose`): the controller's measured choice; 0 = the chain.
        A fixed depth's whole block becomes a tree of at most the rows that chain would take: the width with the most tokens per ms by the measured prices (none: all
        the rows, so the pass costs the same and holds the likeliest ones); a cut block stays a chain. The best rows may be one text: the round is then that chain.
        ran: the width of the tree this round already verifies: the choice is then the next round's"""
        if self.ctl is None:
            w = len(own) + 1
            if len(own) < getattr(self.depth, "max_depth", w) or w not in widths(most):
                self.promised, self.next_rows = sum(gain[:ran - 1]) if ran else None, 0
                return 0
            if self.cost is not None and not self.cost.frozen and self.cost.v and self.draft_ms:
                k = self.kept[0] / self.kept[1]
                w = max((n for n in widths(most) if n <= w), key=lambda n: (1.0 + k * sum(gain[:n - 1])) / (self.draft_ms + self.cost.verify(n)))
            self.promised, self.next_rows = sum(gain[:(ran or w) - 1]), w
            return w
        w = self.next_rows = self.ctl.tree_rows(gain, most, own)
        if ran:
            self.ctl.tree_ran(sum(gain[:ran - 1]), own)
        return w

    def observe(self, drafted, emitted, accepted, ms, ctl_ms=None, captured=False, rows=None, **note):
        """after the round: BreakEven judges its wall `ms`, the controller its own pass `ctl_ms` (not on a round BreakEven kept plain).
        rows: the rows of the draft tree the pass read (None: a chain, drafted + 1 rows)"""
        if drafted:
            self.draft_ms = note.get("draft_ms")
            if self.promised:
                self.kept, self.promised = (0.95 * self.kept[0] + accepted, 0.95 * self.kept[1] + self.promised), None
        if self.be is not None:
            exp = getattr(self.ctl, "exp_tok", None) if drafted and not self.be_plain else None
            self.be.observe(drafted, emitted, ms, tokens=exp, spec=True if (not self.be_plain and not self.one_row_plain and (self.pipe or self.ctl is not None)) else None, **note)
        if self.ctl is not None and not self.be_plain:
            kw = {} if rows is None else {"rows": rows}
            return self.ctl.observe(accepted, emitted, ms if ctl_ms is None else ctl_ms, drafted, captured=captured, **kw)
        if self.cost is not None and not self.be_plain and not captured and ctl_ms is not None:
            self.cost.obs_verify(int(rows or int(drafted) + 1), ctl_ms)
        return None

    def price(self, rows, ms):
        """a pass of `rows` rows took ms, whatever its round drafted"""
        cost = getattr(self.ctl, "cost", None) or self.cost             # a sampled request's controller reads its own table
        if cost is not None:
            cost.obs_verify(int(rows), ms)

    def observe_plain(self, ms, ref=True, **note):
        """one token of a pipelined plain stretch (plain_run): a plain reference unless ref=False (the stretch's fill / last read)"""
        if self.be is not None:
            self.be.observe(0, 1, ms, ref=ref, **note)

    def close(self):
        """the request is over: BreakEven's end state -> the engine's prior"""
        if self.be is not None:
            self.be.close()

    def stats(self) -> dict:
        return {**(self.ctl.stats() if self.ctl is not None else {}), **(self.be.stats() if self.be is not None else {})}


def draft_policy(depth, max_depth, ctl=None, drafts=True, pipe=False, one_row_plain=True, prior=None, key=None, cost=None, sig=None) -> DraftPolicy:
    """the one arming rule: BreakEven watches a request that drafts (max_depth > 0, drafts) when KYOJIN_SPEC_GATE is on; over a
    controller only where the engine reaches its plain reference (pipelined plain stretches, or a plain decode that is the one-row
    round) and be_over_policy allows it (by default: pipe engines only). A pipelined engine measures plain over 4 tokens (one inner token per re-measure).
    Frozen mode with a frozen `cost` that prices a plain token: the same gate judges modelled ms (BreakEven(model=cost)) and starts every
    request fresh (no prior): its verdicts are a function of the request's tokens, so the floor guard stays and the text stays reproducible."""
    be = None
    model = cost if (cost is not None and getattr(cost, "frozen", False) and getattr(cost, "plain", None) and frozen_mode()) else None
    on = breakeven_enabled() or (model is not None and _breakeven_on())
    if drafts and int(max_depth) > 0 and on and (ctl is None or ((pipe or one_row_plain) and be_over_policy(ctl, pipe))):
        be = BreakEven(plain_n=4 if pipe else 2, prior=None if model is not None else prior, key=None if model is not None else key, model=model, sig=sig,
                       budget=0.005 if pipe else None)
    return DraftPolicy(depth, ctl=ctl, be=be, pipe=pipe, one_row_plain=one_row_plain, cost=cost if policy_enabled() else None)


# --- the one verdict of the batched-round gates (AdaptGate here, BreakEven in spec/breakeven) -----------------------------------------------
SPEC_Z, SPEC_BAND = 2.0, 0.03          # a verdict is clear beyond SPEC_Z standard errors AND beyond this deadband
SPEC_CLOSE, SPEC_CLARITY = 0.15, 0.125  # a loss of this share of the time is a clear one; the least share of its wait a narrow loss keeps
SPEC_LAM = 0.95                         # what a round weighs against the next one (a lone request's gate; a batched width keeps them all)


class SpecGain:
    """What drafting is judged on, over its judged rounds only (the caller leaves out captures, first uses and replays). A round brought `tokens`
    tokens in `cost` time; `price` = the time of one token in a plain round, in the same unit, applied when READ: the rounds are always compared
    with the plain price of now. gain = the plain time of the tokens / their drafted time (> 1: drafting pays). se = its standard error (ratio
    estimator) from the spread of the rounds; lam < 1 forgets old rounds."""

    def __init__(self, lam: float = SPEC_LAM):
        self.lam, self.n = lam, 0
        self.w = self.w2 = self.tok = self.cost = self.tt = self.tc = self.cc = 0.0

    def add(self, tokens: float, cost: float) -> None:
        a = self.lam
        self.n += 1
        self.w, self.w2 = a * self.w + 1.0, a * a * self.w2 + 1.0
        self.tok, self.cost = a * self.tok + tokens, a * self.cost + cost
        self.tt, self.tc, self.cc = a * self.tt + tokens * tokens, a * self.tc + tokens * cost, a * self.cc + cost * cost

    def read(self, price: float, spread: float = 0.0, weight: float = 0.0) -> tuple:
        """(gain, se) against `price`. spread, weight: a prior spread of the tokens of a round, worth `weight` rounds, so that a few alike rounds are
        not taken for certainty"""
        if not (price and self.cost > 0):
            return None, math.inf
        g = price * self.tok / self.cost
        dof = self.w - self.w2 / self.w + weight
        if dof <= 1e-9:
            return g, math.inf
        ss = max(0.0, price * price * self.tt - 2.0 * g * price * self.tc + g * g * self.cc) + weight * (price * spread) ** 2
        return g, math.sqrt(ss / dof * self.w2) / self.cost          # sqrt(var / n_eff) / mean cost, n_eff = w^2 / w2

    def verdict(self, price: float, spread: float = 0.0, weight: float = 0.0, band: float = SPEC_BAND) -> tuple:
        """("win" | "loss" | "unclear", gain, se)"""
        g, se = self.read(price, spread, weight)
        return spec_verdict(g, se, band), g, se


def spec_verdict(gain: float | None, se: float, band: float = SPEC_BAND) -> str:
    """"unclear" keeps whatever a gate is doing now: noise never switches drafting on or off"""
    if gain is None:
        return "unclear"
    edge = max(SPEC_Z * se, band)
    return "win" if gain > 1.0 + edge else "loss" if gain < 1.0 - edge else "unclear"


def losing_run(debt: float, took: float, plain: float, typical: float, share: float) -> float:
    """The abrupt loss the long gain is too slow for (it carries the earlier wins), both gates: `share` of the drafted time beyond what the same
    tokens take plain, never under 0 (share < 1: a loss inside 1 - share never adds up, noise pays itself back), at most half a typical drafted
    round a round (one stall is no run). Each gate says how long a run it takes"""
    return max(0.0, debt + min(share * took - plain, 0.5 * typical))


def spec_clarity(gain: float | None) -> float:
    """the share of its usual wait a lost width waits before its next probe: a narrow loss is probed again soon, a clear one (or unknown) is not"""
    return 1.0 if gain is None else min(1.0, max(SPEC_CLARITY, (1.0 - gain) / SPEC_CLOSE))


def spec_log(width: int, k, state: str, reason: str, rounds: int, plain_ms=None, draft_ms=None, gain=None, se=None) -> None:
    """one line per change of state of a gate. plain_ms / draft_ms: one plain / drafted round"""
    def f(v, d=2):
        return "-" if v is None or not math.isfinite(v) else f"{v:.{d}f}"
    print(f"[kyojin] spec gate: width={width} K={f(k, 1)} -> {state} ({reason}) rounds={rounds} plain_ms={f(plain_ms)} draft_ms={f(draft_ms)} "
          f"gain={f(gain, 3)} se={f(se, 3)}", flush=True)


# --- batched-round cost gate (one description for every engine's stepped batch speculative path) -------------------------------------
# `ad` is one width's record {t_spec, t_plain, rate, cool, back}: ms of a spec / plain round (EMA), accepted+1 tokens per slot per spec round
# (EMA), cooldown rounds left, next cooldown. `lost` = [smallest N whose spec round lost to plain, plain rounds left before a retry].

def _owners_reopen(holder, judging: bool, lost_run: bool, requests) -> bool:
    """Shared request-owner check for BreakEvenGate and AdaptGate: record live requests while judging; once off on a losing run,
    return True when every request from that run has left."""
    reqs = [r for r in requests if r is not None]
    if judging:
        try:
            ws = weakref.WeakSet(reqs)
        except TypeError:
            ws = None
        if isinstance(holder, dict):
            holder["run_of"] = ws
        else:
            holder.run_of = ws
        return False
    was = holder.get("run_of") if isinstance(holder, dict) else holder.run_of
    return bool(lost_run and was is not None and was.isdisjoint(reqs))


class AdaptGate:
    """SpecPolicy of the batched round, rule "adapt". One interface with BreakEvenGate:
    skip(N) -> bool (a plain round, nothing readied) | decide(N, M, plain_ema) -> use spec? | observe(...) after the round.
    Every width (1 lane included) starts PLAIN and drafts earn their place with a probe. Both the probe and a width that
    drafts are judged by the shared verdict (SpecGain) of their priced rounds against the plain price of now, with PRIOR_ROUNDS of a spread derived
    from the draft and lane counts: a clear win turns drafting on, a clear loss turns it off, and an unclear one keeps what the width does now (a
    probe goes on, TRIES rounds at most, then stays plain and leaves its sum to the next probe). A probe also ends once its net loss reaches SLACK
    plain rounds; another draft length tried after a loss (BatchLength.shorten) starts a new sum. A probe cut off by another width's keeps its sum. A
    drafting width also goes plain on a losing run (losing_run) of SLACK plain rounds. The first probe of a width is due as soon as its plain price is
    known, once, unless the nearest narrower judged width lost clearly (verify cost per lane only grows with the lanes): that one waits like a lost
    width. A later one: at once when the plain price has moved so that the rounds that lost now clearly win; else when SHARE of the width's plain time
    pays for the gross time of every lost probe so far and for this one; or after a wait of plain rounds, RETRY_S (doubled after each further probe) x
    the clarity of the last loss (spec_clarity), once LOSS_SHARE of the plain time covers the NET time the lost probes cost and GROSS of it the whole
    time of the probes. A round with a capture is no price, no verdict and no cost of the probe; so is
    the probe's first round after one. A probe whose drafted rounds do not run (TRIAL_IDLE plain rounds in a row) expires.
    Drafters that follow a plain round keep it from being launched ahead, so a price read from such rounds is a ceiling (served 8 lanes: 35-37 ms followed,
    23-26 ms launched ahead; drafts 16 % "faster" than the first were 5 % slower than the second). A width that has run no round without them is priced
    t_plain - gap, gap = the ms a followed round costs more than one launched ahead on this server (`gaps`, by width: read where one width ran both
    ways, the nearest width's for one that did not; the warm-up measures it, `calibrating`). No gap read at all: no price, so no verdict; the drafters go
    after HOLD, and the rounds without them give the width its price.
    A probe's TRIES count its judged rounds only; its captures count apart, to CAP_TRIES, so they never take priced rounds from it.
    KYOJIN_SPEC_GATE=0: rounds are timed and counted, and nothing is ever refused, skipped or cooled down."""
    name = "adapt"
    SHARE, STEADY, TRIES, HOLD = 0.01, 2, 32, 1.0     # STEADY / TRIES: priced rounds of a probe, least / most. HOLD: seconds of plain rounds the lanes keep their drafters for, waiting for a round that drafts
    UNPRICED_STEADY = 6                               # steady unpriced rounds tolerated while t_plain is still None
    UNSTEADY_MAX = 12                                 # steady=False warmup rounds tolerated while t_plain is still None (if capture never finishes)
    CAP_TRIES = 16                                    # capture / warming rounds one probe takes at most: a graph captured again and again ends it
    TRIAL_IDLE = 16                                   # plain rounds in a row after which a probe whose drafted rounds do not run expires
    RETRY_S = 60.0                                    # seconds of plain rounds after which a lost / expired width is probed again, budget or not
    NEAR_ROWS = 1024                                  # contexts this many rows apart, or a quarter, price a round alike
    GAP_ROUNDS = 5                                    # followed rounds of a width a calibration reads before the drafters go
    CLOSE = SPEC_CLOSE                                # the margin of a probe that captures end
    PRIOR_ROUNDS = 2                                  # weight, in rounds, of the derived spread
    LOSS_SHARE, GROSS = 0.02, 0.10                    # most of the plain time probes may have lost (net) / taken (whole) before a retry after its wait
    SLACK = 10                                        # plain rounds of time lost at which a probe (net) or a drafting width's run (beyond SPEC_BAND) ends

    def __init__(self, ad: dict | None = None, clock=time.perf_counter, gaps: dict | None = None):
        self.ad = {} if ad is None else ad                             # width -> record (batch_gate_new)
        self.clock, self.t0, self.held = clock, None, 0.0
        self.trial = None                                              # the width on probe
        self.drafting = False                                          # the last round drafted, and drafts pay there
        self.gaps = {} if gaps is None else gaps                       # width -> seconds a followed plain round costs over one launched ahead
        self.calibrating = False                                       # plain rounds only, followed then not: the gap is being read
        self.ran_ahead = None                                          # of a calibration: could a followed round have been launched ahead

    def enabled(self) -> bool:
        """KYOJIN_SPEC_GATE (default on; 0 = off): may measured times turn drafting off"""
        return bool(settings.get("KYOJIN_SPEC_GATE"))

    def _rec(self, N: int, M: int = 1) -> dict:
        ad = self.ad.get(N)
        if ad is None:
            ad = self.ad[N] = batch_gate_new(M)
            ad["width"] = N
        return ad

    def ran(self, N: int, s: float, steady: bool = True, able: bool = True, followed: bool = False, ahead: bool = True,
            at: tuple | None = None) -> None:
        """a plain round of N lanes took s seconds. The price is the low median of the last steady ones: a capture among them moves nothing, and a round that
        warms a graph up (steady False) is no price. able False: a lane of the round has no drafter, so it could not have drafted. followed: a drafter followed the round, so it was not launched ahead:
        slower than the plain round drafts must beat, a price only while the width has none. ahead: without its drafters this batch would be launched ahead
        (False: a followed round is as fast as its plain rounds get, its price is no ceiling). at: (the lanes that ran it, their mean context rows): the gap is
        read between rounds of the same lanes at close contexts, never across two batches; so is the price"""
        ad = self._rec(N)
        if self.calibrating:
            self.ran_ahead = bool(self.ran_ahead) or (followed and ahead)
        price, spike = s, False
        if steady:                                                     # a width without a price yet is held to its neighbour's
            base = ad["t_plain"] if ad["t_plain"] is not None else (self._near(N) or {}).get("t_plain")
            price, spike = unspiked(s, base, ad.get("spike_plain", False))
            ad["spike_plain"] = spike
        was = ad.get("at")
        moved = was is not None and abs(at[1] - was[1]) > max(was[1] // 4, self.NEAR_ROWS) if at is not None else False
        if steady and at is not None and (was is None or at[0] != was[0] or moved):
            ad["at"], ad["old"] = (at if was is None or moved else (at[0], was[1])), was is not None    # (a drift is measured from where the evidence was read) other lanes or much longer ones: their rounds only from here; the price and the
            if moved:
                ad["old_rows"] = True
            ad["last"], ad["clean"], ad["fol"], ad["free"] = [], [], [], []   # gap read before serve until these give one
        last = ad.setdefault("last", [])
        if steady and price is not None and not (followed and ad["t_plain"] is not None and not ad.get("old")):
            last.append(price)
            del last[:-9]
        if len(last) > 2:
            ad["t_plain"], ad["lent"] = sorted(last)[(len(last) - 1) // 2], False    # the low median: of few rounds, half slow ones are no price
            if ad.pop("old", False):
                ad.pop("t_ahead", None)                               # the other batch's: price() would put it first
                if ad.pop("old_rows", False):
                    ad["g"] = None                                    # drafted rounds at another context length would read against the new price
        if steady and price is not None and not (followed and ahead):  # nothing slowed this round: the price drafts have to beat
            clean = ad.setdefault("clean", [])
            clean.append(price)
            del clean[:-9]
            if len(clean) > 2:
                ad["t_ahead"], ad["lent"] = sorted(clean)[(len(clean) - 1) // 2], False
        if steady and price is not None and ahead:                     # the two ways a round of this width runs, and what they differ by
            side = ad.setdefault("fol" if followed else "free", [])
            side.append(price)
            del side[:-9]
            fol, free = ad.get("fol", []), ad.get("free", [])
            if len(fol) > 2 and len(free) > 2:
                self.gaps[N] = max(0.0, sorted(fol)[len(fol) // 2] - sorted(free)[len(free) // 2])
        if steady:
            ad["plain_s"] = s
            if ad["t_plain"] is None:
                ad["unpriced"] = ad.get("unpriced", 0) + 1
            ad["bank"] = ad.get("bank", 0.0) + s
        elif ad["t_plain"] is None:
            ad["unsteady"] = ad.get("unsteady", 0) + 1
        if self.trial == N and not ad.get("win"):
            ad["idle"] = ad.get("idle", 0) + 1
            if ad["idle"] >= self.TRIAL_IDLE:
                self._expire(N, ad)
        if self.trial != N:                                            # a probe goes on: its graphs may wait for the set of lanes to hold
            self.drafting = False
        if steady and able and ad["t_plain"] is not None and self.enabled() and self.open(N):        # only a round a probe could have taken waits for one
            self.held += s
            if self.held > self.HOLD:                                  # no round could draft: the drafters go, and the wait is paid like a probe
                ad["win"], ad["probed"], ad["spent"] = None, True, ad.get("spent", 0.0) + self.SHARE * ad.get("bank", 0.0)
                ad["probe_bank"], ad["probes"] = ad.get("bank", 0.0), ad.get("probes", 0) + 1
                self.held, self.trial = 0.0, None

    def price(self, ad: dict) -> float | None:
        """seconds of the plain round that drafts have to beat; None: not known"""
        if ad.get("t_ahead"):
            return ad["t_ahead"]
        if ad["t_plain"] is None or not self.gaps:
            return None
        n = ad.get("width", 0)
        price = ad["t_plain"] - self.gaps[min(self.gaps, key=lambda m: (abs(m - n), -m))]
        return price if price > 0.0 else None

    def _due(self, ad: dict) -> bool:
        t = ad["t_plain"]
        if t is None or self.price(ad) is None:
            return False
        if not ad.get("probed"):
            if not self._lost_below(ad.get("width", 0)):
                return True
        elif self._now_wins(ad):
            return True
        bank = ad.get("bank", 0.0)
        if self.SHARE * bank >= ad.get("spent", 0.0) + 2 * self.STEADY * ad.get("rows", 4) * t:
            return True
        return (bank - ad.get("probe_bank", 0.0) >= self._wait(ad)
                and self.LOSS_SHARE * bank >= ad.get("lost_s", 0.0) and self.GROSS * bank >= ad.get("spent", 0.0))

    def _read(self, ad: dict, price: float | None = None) -> tuple:
        """(verdict, gain, se) of the width's judged rounds against `price` (default: the plain price of now)"""
        g = ad.get("g")
        if g is None:
            return "unclear", None, math.inf
        N = ad.get("width", 1)
        spread = ad.get("g_k", 0) / N / (2.0 * math.sqrt(N))                    # the most the mean tokens of N lanes of 0..k accepted drafts can spread
        return g.verdict(self.price(ad) if price is None else price, spread, self.PRIOR_ROUNDS)

    def _now_wins(self, ad: dict) -> bool:
        """the rounds that lost clearly win against the plain price of now: the price moved since the verdict, which is stale"""
        was = ad.get("off_price")
        if ad.get("win") or not was or ad.get("g") is None or ad["g"].n < self.STEADY or self.price(ad) is None:
            return False
        return self._read(ad)[0] == "win" and self._read(ad, was)[0] != "win"

    def _lost_below(self, N: int) -> bool:
        """did the nearest narrower width that was judged lose clearly: the gain to expect at N lanes is under 1 (verify cost per lane only grows)"""
        n = max((n for n, a in self.ad.items() if 0 < n < N and a.get("probed")), default=None)
        return n is not None and self.ad[n].get("win") is False and self._read(self.ad[n])[0] == "loss"

    def _say(self, N: int, ad: dict, state: str, reason: str) -> None:
        _, gain, se = self._read(ad)
        g, price = ad.get("g"), self.price(ad)
        spec_log(N, ad.get("g_k", 0) / N if g else None, state, reason, g.n if g else 0, None if price is None else 1e3 * price,
                 1e3 * g.cost / g.w if g else None, gain, se)

    def _wait(self, ad: dict) -> float:
        """seconds of plain rounds from the last probe to the next one"""
        back = min(max(ad.get("probes", 1) - 1, 0), 4)
        return self.RETRY_S * 2 ** back * ad.get("clarity", 1.0)

    def _probe_over(self, ad: dict, win: bool) -> None:
        """the books of a probe that ends: a loss (or no verdict) pays its net time and sets the clarity of the next wait"""
        if not win:
            total, price = ad.get("probe_net", 0.0), self.price(ad)
            if total > 0.0 and price is not None:
                ad["lost_s"] = ad.get("lost_s", 0.0) + total * price
            verdict, gain, _ = self._read(ad)
            ad["clarity"], ad["off_price"], ad["unclear"] = spec_clarity(gain), price, verdict == "unclear"
            ad["probes"] = ad.get("probes", 0) + 1
        ad["open"], ad["probe_bank"] = False, ad.get("bank", 0.0)

    def _verdict(self, ad: dict, got: int, drafted: int, dt: float, N: int):
        """add a priced round to the probe's sum -> True (drafts pay) / False / None (not clear yet)"""
        if self.price(ad) is None:                                     # no plain price yet: nothing to compare with
            return None
        sums = ad.get("sums") if ad.get("g") is not None else None     # each draft length its own sum, kept while the server moves between lengths
        sums = ad["sums"] = {} if sums is None else sums
        g = ad["g"] = sums.get(drafted) or sums.setdefault(drafted, SpecGain(lam=1.0))
        ad["g_k"] = drafted
        g.add(got / N, dt)
        total = ad["probe_net"] = ad.get("probe_net", 0.0) + dt / self.price(ad) - got / N
        ad["probe_rounds"] = ad["g"].n
        if total >= self.SLACK:                                        # the budget of a probe, whatever its lengths
            return False
        if ad["g"].n < self.STEADY:
            return None
        v = self._read(ad)[0]
        if v != "unclear":
            return v == "win"
        return False if ad["tried"] >= self.TRIES else None            # the rounds are spent and nothing is clear: the width stays as it is, plain

    def _expire(self, N: int, ad: dict) -> None:
        """a probe that cannot reach a verdict ends: the width waits for its next one like after a lost probe"""
        ad["probed"], ad["expired"] = True, ad.get("expired", 0) + 1
        self._charge_unpriced(ad)
        self._probe_over(ad, False)
        self._say(N, ad, "off", "probe expired: no drafted round ran")
        if self.trial == N:
            self.trial = None

    def _charge_unpriced(self, ad: dict) -> None:
        """a probe that ends without one priced round pays its estimated cost (never a measured capture): free, it would be due again at once, for good"""
        if not ad.get("n"):
            ad["spent"] = ad.get("spent", 0.0) + 2 * self.STEADY * ad.get("rows", 4) * (ad["t_plain"] or 0.0)

    def open(self, N: int) -> bool:
        """may a round of N lanes draft soon? No: the lanes need no drafter, so a plain step can be launched ahead. Another width says nothing here: one seen
        only while a burst ends would keep the drafters, and the slower rounds, of a wide batch that decodes plain"""
        if not self.enabled():
            return True
        if self.calibrating:
            return False
        ad = self.ad.get(N)
        return ad is not None and bool(ad.get("win") or self.trial == N or self._due(ad))

    def keeps(self, N: int) -> bool:
        """may the drafters of N lanes that decode plain still be of use: a probe is due, or a batch at least as wide drafts (lanes that join take these
        back there, lanes that leave may find a narrower width that pays). Dropped, a drafter never comes back.
        A width no probe has judged keeps them too while its plain price is still to come (HOLD seconds of plain rounds at most): dropped on
        its first plain round, a new width could never be probed"""
        ad = self.ad.get(N)
        if ad is None or not self.enabled():
            return True
        if self.calibrating:
            return len(ad.get("fol", ())) < self.GAP_ROUNDS
        if any((n >= N or (n >= 1 and N - n == 1)) and a.get("win") for n, a in self.ad.items()):
            return True
        if not ad.get("probed") and ad["t_plain"] is None:
            return ad.get("unsteady", 0) < self.UNSTEADY_MAX and ad.get("unpriced", 0) < self.UNPRICED_STEADY
        if not ad.get("probed") and ad.get("bank", 0.0) <= self.HOLD:
            return True
        return self.open(N)

    def lanes(self, N: int, requests) -> None:
        """the requests in the N lanes: a width off on a losing run probes again once all of those that ran it are gone (shared _owners_reopen).
        First reopen is free; further reopens respect the gate's loss/gross budgets so short-request churn cannot burn unbounded probe time."""
        if not self.enabled():
            return
        ad = self.ad.get(N)
        if ad is None:
            return
        if _owners_reopen(ad, bool(ad.get("win")), ad.get("win") is False and bool(ad.get("run_off")), requests):
            bank = ad.get("bank", 0.0)
            if ad.get("run_reopens", 0) > 0 and not (self.LOSS_SHARE * bank >= ad.get("lost_s", 0.0) and self.GROSS * bank >= ad.get("spent", 0.0)):
                return
            ad["win"], ad["probed"], ad["run_off"] = None, False, False
            ad["n"], ad["g"], ad["run"], ad["loss"], ad["open"] = 0, None, None, 0.0, False
            ad["run_reopens"] = ad.get("run_reopens", 0) + 1
            self._say(N, ad, "probe", "the losing run's requests are gone")

    def won(self, N: int) -> bool:
        """do drafts beat plain rounds at N lanes now (a probe that is not judged yet does not count)"""
        if not self.enabled():
            return True
        return bool((self.ad.get(N) or {}).get("win"))

    def pays(self, N: int) -> bool:
        """do drafts beat plain rounds at N lanes, and has no wider batch lost (more lanes may be on their way)? Then a drafter is worth a prompt read again"""
        if not self.enabled():
            return True
        return bool((self.ad.get(N) or {}).get("win")) and not any(n > N and a.get("win") is False for n, a in self.ad.items())

    def refused(self, N: int) -> bool:
        """has a probe judged drafts a loss at N lanes or at a wider batch (not judged yet is not a refusal)"""
        return self.enabled() and any(n >= N and a.get("win") is False for n, a in self.ad.items())

    def _near(self, N: int):
        """the plain price of the nearest width that has one: a plain round costs about the same a few lanes up or down -> that width's record"""
        known = [(abs(n - N), n) for n, a in self.ad.items() if n >= 1 and a["t_plain"] is not None]
        return self.ad[min(known)[1]] if known else None

    def skip(self, N: int) -> bool:
        if not self.enabled():
            return False
        ad, self.t0 = self._rec(N), self.clock()                       # what a probe costs counts from here: its graphs are readied next
        if self.calibrating:
            return True
        if self.trial == N or ad.get("win"):
            return False
        if ad["t_plain"] is None and self.drafting and not ad.get("own"):   # a lane left or came while drafts pay: no plain rounds only to price this width
            near = self._near(N)
            if near is not None:
                ad["t_plain"], ad["lent"] = near["t_plain"], True      # good for a win, not for a loss (_unlend)
                if near.get("t_ahead"):
                    ad["t_ahead"] = near["t_ahead"]
        if self._due(ad) or (self.drafting and ad.get("win") is None and ad["t_plain"] is not None and self.price(ad) is not None):  # or: drafts pay, and a lane left or came
            self.trial, ad["n"] = N, 0
            if not ad.get("open"):                                     # a probe cut off before its verdict goes on with its sum
                if not ad.pop("unclear", False):                       # nothing clear last time: the next probe adds to that evidence
                    ad["g"] = None
                ad["tried"], ad["probe_rounds"], ad["probe_net"], ad["open"] = 0, 0, 0.0, True
            ad["probe_bank"] = ad.get("bank", 0.0)
            ad["idle"], ad["warming"], ad["settled"] = 0, False, False
            ad["probe_price"], ad["cap_tried"] = None, 0
            self._say(N, ad, "probe", "due")
            return False
        return True

    def depth(self, N: int, depth: int) -> int:
        return int(depth)

    def decide(self, N: int, M: int, plain_ema=None) -> bool:
        ad = self._rec(N, M)
        ad["rows"] = M
        return True

    def observe(self, N: int, use_spec: bool, got: int, drafted: int, dt: float, steady: bool, retry: int = 0, shorten=None) -> bool:
        """-> True when the width was just marked lost. shorten() -> True: a losing round's draft length is dropped, another is left to try
        (BatchLength.shorten)"""
        if not use_spec:
            return False
        ad = self._rec(N)
        if self.enabled():
            return self._judge(N, ad, got, drafted, dt, steady, shorten)
        self._time(N, ad, got, drafted, dt, steady)
        return False

    def _one_time(self, ad: dict, steady: bool) -> bool:
        """is this drafted round one-time work: a capture, or the probe's first round after one"""
        if steady and (not ad.get("warming") or ad.get("settled")):
            return False
        if steady:
            ad["settled"] = True                                       # once a probe: captures that go on must not hide every price
        ad["warming"] = not steady
        return True

    def _count(self, ad: dict, one_time: bool, dt: float) -> None:
        """telemetry of the drafted rounds: capture time never shows as a round's price"""
        k = "capture_rounds" if one_time else "steady_rounds"
        ad[k] = ad.get(k, 0) + 1
        if not one_time:
            ad["spec_s"] = dt

    def _price_spec(self, ad: dict, got: int, drafted: int, dt: float, N: int) -> None:
        if ad.get("drafted") != drafted or not ad.get("n"):            # another draft length: its own price
            ad["drafted"], ad["n"], ad["t_spec"], ad["rate"] = drafted, 0, dt, got / N
        ad["n"] += 1
        w = max(0.2, 1.0 / ad["n"])                                    # the plain mean of the first rounds, then an EMA: no round outweighs the rest
        ad["t_spec"], ad["rate"] = _ema_update(ad["t_spec"], dt, w), _ema_update(ad["rate"], got / N, w)

    def _time(self, N: int, ad: dict, got: int, drafted: int, dt: float, steady: bool) -> None:
        """a drafted round with the gate off: its time and tokens, no verdict"""
        one_time = self._one_time(ad, steady)
        self._count(ad, one_time, dt)
        if one_time:
            return
        if ad.get("n") and ad.get("drafted") == drafted:
            dt, ad["spike_spec"] = unspiked(dt, ad["t_spec"], ad.get("spike_spec", False))
        if dt is not None:
            self._price_spec(ad, got, drafted, dt, N)

    def _end_on_last_price(self, N: int, ad: dict) -> None:
        """the probe's rounds are spent: drafts stay only if the last price it read pays clearly"""
        self.trial, ad["probed"] = None, True
        self._charge_unpriced(ad)
        priced = ad.get("n") and self.price(ad) is not None
        if priced and not ad.get("win"):
            ad["probe_price"] = self.price(ad)                         # the price this verdict reads
        if priced and ad["rate"] * self.price(ad) > (1.0 + self.CLOSE) * ad["t_spec"]:
            ad["win"], ad["loss"], ad["probes"], self.drafting = True, 0.0, 0, True
        if priced and not ad.get("win") and self._unlend(ad):
            return
        self._probe_over(ad, bool(ad.get("win")))
        self._say(N, ad, "on" if ad.get("win") else "off", "the probe's rounds are spent")

    def _unlend(self, ad: dict) -> bool:
        """a loss read against a lent price is no verdict: a narrower width's plain round is cheaper. The width forgets it, measures its own plain rounds
        and probes again. -> True when the price was lent"""
        if not ad.pop("lent", False):
            return False
        ad["t_plain"], ad["own"], ad["probed"], ad["win"], ad["n"] = None, True, False, None, 0
        ad["g"], ad["open"] = None, False
        ad.pop("t_ahead", None)
        self.trial, self.drafting = None, False
        return True

    def _judge(self, N: int, ad: dict, got: int, drafted: int, dt: float, steady: bool, shorten) -> bool:
        self.held, ad["idle"] = 0.0, 0
        one_time = self._one_time(ad, steady)
        self._count(ad, one_time, dt)
        if one_time:
            if not ad.get("win"):                                      # its time is no cost of the probe, and it takes none of its TRIES
                ad["cap_tried"] = ad.get("cap_tried", 0) + 1
                if ad["cap_tried"] >= self.CAP_TRIES:
                    self._end_on_last_price(N, ad)
            return False
        stall = False
        if steady and ad.get("n") and ad.get("drafted") == drafted:
            kept, ad["spike_spec"] = unspiked(dt, ad["t_spec"], ad.get("spike_spec", False))
            stall = kept is None
            paid, dt = dt, dt if stall else kept
        if not ad.get("win"):
            ad["spent"] = ad.get("spent", 0.0) + max(paid if stall else dt, self.clock() - (self.t0 or self.clock()))
            ad["tried"] = ad.get("tried", 0) + 1
        if stall:                                                      # its time was paid, but it says nothing about drafting
            return False
        self._price_spec(ad, got, drafted, dt, N)
        winning = bool(ad.get("win"))
        if winning:
            if self.price(ad) is None:                                 # the price can be dropped again (old batch's): no price, no verdict
                return False
            if ad.get("g") is None:
                ad["g"] = SpecGain(lam=1.0)                            # it pays on average; an abrupt loss is the losing run's
            ad["g_k"] = drafted                                        # whatever the draft length: the width is judged, on all its rounds
            ad["g"].add(got / N, dt)
            ad["loss"] = losing_run(ad.get("loss", 0.0), dt, got / N * self.price(ad), ad["t_spec"], 1.0 - SPEC_BAND)
            if ad["loss"] == 0.0 or ad.get("run") is None:             # the rounds of the losing run, apart
                ad["run"] = SpecGain(lam=1.0)
            if ad["loss"] > 0.0:
                ad["run"].add(got / N, dt)
            if ad["loss"] > self.SLACK * self.price(ad):
                ad["g"], win = ad["run"], False                        # judged on the run: what the next probe waits for, and reads again
            elif ad["g"].n < self.STEADY:
                return False
            else:
                win = self._read(ad)[0] != "loss"
        else:
            if self.price(ad) is not None:
                ad["probe_price"] = self.price(ad)
            win = self._verdict(ad, got, drafted, dt, N)
            if win is None:
                if ad["tried"] >= self.TRIES:                          # the probe's rounds are spent, on a length that changed under it
                    self._end_on_last_price(N, ad)
                return False
        if not win and self._unlend(ad):
            return False
        # another length is left: the probe goes on there, however deep the loss at this one
        if not win and shorten is not None and shorten():
            self._say(N, ad, "probe", "loss: another draft length")
            ad["win"], ad["n"], ad["tried"], self.trial = None, 0, 0, N
            ad["g"], ad["probe_net"], ad["open"] = None, 0.0, True
            return False
        self.trial, ad["probed"], self.drafting = None, True, win
        run = ad.get("run")
        if not win:
            ad["loss"], ad["run"] = 0.0, None
        if winning:
            if not win:                                                # a slow loss of a width that paid is a narrow one
                ad["clarity"], ad["off_price"] = spec_clarity(self._read(ad)[1]), self.price(ad)
                ad["probe_bank"] = ad.get("bank", 0.0)
                ad["run_off"] = ad["g"] is run
                if ad["run_off"] and run is not None and ad["off_price"] is not None:
                    ad["lost_s"] = ad.get("lost_s", 0.0) + max(0.0, run.cost - run.tok * ad["off_price"])
                self._say(N, ad, "off", "losing run" if ad["run_off"] else "clear loss")
        else:
            ad["run_off"] = False
            self._probe_over(ad, win)
            self._say(N, ad, "on" if win else "off", "probe: " + self._read(ad)[0])
        ad["win"] = win
        if win:
            ad["probes"] = 0
        else:
            ad["n"] = 0
        return not win


class BreakEvenGate:
    """SpecPolicy of the batched round, rule "be": one BreakEven per lane count N (its rates are aggregate: a spec round reports the tokens of
    all lanes over its wall, a plain round 1 token over wall / N). `be(N)` is None when the break-even gate is off (KYOJIN_SPEC_GATE=0).
    A plain round is a round of the engine's own plain decode (what it runs with speculation off), never a depth-0 round of the speculative path:
    plain_left(N) says how many come next, the engine runs them (launched ahead when it can) and prices each with plain().
    The draft length of a width is BatchLength's: the measured price of each length and the measured acceptance, not a ladder."""
    name = "be"
    BLIND = 3.0                                                        # replay_pays with no measured rate: best-case gain over replay cost
    REPLAY_FLOOR = 32                                                  # rows under which a replay's wall is mostly its fixed cost
    REPLAY_FIXED = 256                                                 # past the rows measured, one more row costs at most 1 / this of a short replay

    def __init__(self, store: dict | None = None):
        self.store = {} if store is None else store
        self.lengths: dict = {}                                        # width -> BatchLength
        self.replay_ms = None                                          # EMA wall of a replay of the rows a plain stretch left without taps
        self.replay_row_ms = None                                      # the same per row (REPLAY_FLOOR rows at least): what the NEXT replay costs
        self.replay_rows = None                                        # EMA of the rows those replays read: replay_row_ms holds up to them
        self.counts: dict = {}                                         # width -> {event: rounds}: telemetry only, nothing reads it to decide

    def note(self, N: int, event: str, greedy: bool = True, n: int = 1) -> None:
        """count `event` at a width (host integers only: no device read, safe in the decode loop). "plain.<why>": a plain round and its cause"""
        c = self.counts.setdefault(self._key(N, greedy), {})
        c[event] = c.get(event, 0) + n

    def snapshot(self) -> dict:
        """per width ("N", sampled "N sampled"), for /v1/stats and tools/serve_timeline.py; readable from another thread.
        state: on | off (cooldown, `left` rounds to go) | probe; want_plain > 0: measuring the plain price. pms / sms: wall ms per TOKEN of a
        plain round / of speculation (all lanes), gain = pms / sms (> 1: drafting pays). acceptance = accepted / drafted tokens"""
        out = {}
        store, counts = dict(self.store), dict(self.counts)
        for k in sorted({*store, *counts}, key=self._entry_info):
            N, greedy = self._entry_info(k)
            b, c = store.get(k), dict(counts.get(k, {}))
            d = out[str(N) if greedy else f"{N} sampled"] = {
                "reasons": {e[6:]: v for e, v in c.items() if e.startswith("plain.")},
                **{e: v for e, v in c.items() if not e.startswith("plain.")}}
            d["acceptance"] = round(d.get("accepted", 0) / d["drafted"], 4) if d.get("drafted") else None
            if b is None:
                continue
            sr = b.spec_rate()
            d.update(state=b.state, want_plain=b.want_plain, left=int(b.left) if b.state == "off" else 0, cool=b.cool,
                     pms=round(b.pms, 3) if b.pms else None, sms=round(1.0 / sr, 3) if sr else None,
                     gain=round(sr * b.pms, 4) if sr and b.pms else None, se=round(b.g.read(b.pms)[1], 4) if b.pms and b.g.n > 1 else None,
                     spec_round_ms=round(b.rm, 3) if b.rm else None,
                     probe_cost_ms=round(b.pcost, 3) if b.pcost is not None else None, **b.n)
        return out

    @staticmethod
    def _key(N: int, greedy: bool = True):
        return int(N) if greedy else (int(N), False)

    @staticmethod
    def _entry_info(k) -> tuple[int, bool]:
        return (int(k[0]), bool(k[1])) if isinstance(k, tuple) else (int(k), True)

    def be(self, N: int, greedy: bool = True):
        if not breakeven_enabled():
            return None
        k = self._key(N, greedy)
        b = self.store.get(k)
        if b is None:
            b = self.store[k] = self._seed(BreakEven(plain_n=4, width=N, budget=0.005), N, greedy=greedy)
        return b

    def _seed(self, b, N: int, greedy: bool = True):
        """a width never judged starts from the nearest narrower one. Verify cost per lane only grows with the lane count (more rows, a wider
        expert / KV union), so a width that lost to plain rounds makes every wider one lose: the wider width starts in cooldown instead of paying
        min_rounds + plain_n cold rounds per width (a burst whose lanes join / leave walks through every width and never finishes judging one: MoE
        8 lanes depth 3 ran -56 % vs plain). The plain price is never lent: a token of a plain round costs less the more lanes share it (25.9 ms at 1
        lane, 2.0 at 7: 65 losing rounds of 7 lanes passed for wins against the price of 1).
        With no narrower one: a wider width in cooldown means the lanes decode plain now, and drafting again costs a replay of their taps. The width
        goes on plain for one first cooldown (its rounds measure its own plain price), then probes."""
        b.pcost = self.replay_ms if N > 1 else None
        same = sorted((m, v) for k, v in self.store.items() for m, g in (self._entry_info(k),) if g == bool(greedy))
        src = next((v for m, v in reversed(same) if m < N and v.pms), None)
        if src is None:
            wider = [v for m, v in same if m > N and v.state == "off"]
            if wider:
                b._off()
                b.n["be_off"], b.n["be_inherit"] = 0, 1
                self._defer(b, wider[0])
            return b
        if src.state == "off" and src.n["be_off"] > 0 and not getattr(src, "_cold_only", False):
            b.cool = src.cool
            b.n["be_off"] = src.n["be_off"]
            b._off()
            b.n["be_inherit"] = 1
            self._defer(b, src)
        return b

    def _defer(self, b, loser) -> None:
        """a width seeded from a clearly losing one (under CLEAR x its plain rate) waits as long as that one's own probe has to before it tries: the first
        cooldown (32 tokens) had it replay taps and draft a few rounds after the wider width lost (Mac Nano: 166 ms inside a second wave).
        A close loss says little about another width: it keeps the first cooldown"""
        if loser.clearly_lost():
            b.pcost = max(b.pcost or 0.0, loser.pcost or 0.0) or None
            b.left = max(b.left, loser.cost_cool())

    def depth(self, N: int, depth: int, greedy: bool = True) -> int:
        """draft length of a width's next round, at most `depth`"""
        b = self.be(N, greedy=greedy)
        if b is None or depth <= 0:
            return int(depth)
        k = self._key(N, greedy)
        ln = self.lengths.get(k)
        if ln is None or ln.kmax != int(depth):
            ln = self.lengths[k] = BatchLength(depth)
        return ln.pick(b.pms * N if b.pms else None)

    def took(self, N: int, k: int, accepted: int, greedy: bool = True) -> None:
        """a lane of a round of N kept `accepted` of its k drafts"""
        lk = self._key(N, greedy)
        if k > 0:
            self.note(N, "drafted", greedy, k)
            self.note(N, "accepted", greedy, accepted)
        if k > 0 and lk in self.lengths:
            self.lengths[lk].took(k, accepted)

    def lanes(self, N: int, requests, greedy: bool = True) -> None:
        """the requests in the N lanes, before plain_left: a width off on a losing run drafts again once all of those that ran it are gone"""
        b = self.be(N, greedy=greedy)
        if b is not None and _owners_reopen(b, b.state != "off", bool(b.run_off), requests):
            b.reopen()

    def plain_left(self, N: int, greedy: bool = True) -> int:
        """plain rounds that come next (the cooldown, or the measure of the plain price); 0 = this round drafts"""
        b = self.be(N, greedy=greedy)
        return b.plain_run() if b is not None else 0

    def replay_pays(self, N: int, left: int, depth: int, rows: int = 0, greedy: bool = True) -> bool:
        """drafting again after a plain stretch replays its rows first: worth it only when half of the `left` tokens of the lanes wins the replay's
        wall back (the rate is a few rounds old: a bet at break-even is not worth its replay) at the measured rate of speculation. While that is not
        measured (a probe) only its best case is known (every draft kept in the time of a plain round), which no round reaches: it has to pay BLIND
        replays (served 8 users, bursts of 96 tokens: probes of 3..5 lanes near their end replayed 110 ms each, ~8 % of the burst).
        A width without a plain price measures it first: the lanes are plain already.
        rows: what this replay would read again. A replay is priced by its rows (a plain stretch leaves 1 to hundreds a lane: on the wall of
        the last one, a few one-row replays made a 660-row one look 20 x cheaper than it was, and one long one kept a lone lane plain)"""
        b = self.be(N, greedy=greedy)
        if b is None:
            return True
        if not b.pms:
            b.want_plain = max(b.want_plain, b.plain_n)
            return False
        sr = b.spec_rate() if b.state == "on" else None                # a probe asks what is not known any more: its cooldown paid for the replay
        if sr and sr * b.pms <= 1.0:                                   # still "on" under the plain rate: not judged yet. Refused here, no round would ever
            sr = None                                                  # judge it (plain rounds move no spec rate) and the width would stay plain for good
        cost = self.replay_cost(rows) if rows and self.replay_row_ms else self.replay_ms or N * b.pms
        return left / 2 * (b.pms - (1.0 / sr if sr else b.pms / (1 + depth))) > (cost if sr else self.BLIND * cost)

    def replay_cost(self, rows: int) -> float:
        """ms of a replay of `rows` rows: the measured price per row up to the rows measured. Past them a row costs less than that: a short replay's
        wall is mostly its fixed part, so its price per row, carried on to a long one, was 6x the wall (10-20 rows at ~100 ms priced 1600 rows at
        5 s for under 1 s), and a gate that had once backed off never drafted again. A measure of REPLAY_FIXED rows or more is carried on linearly"""
        rows, seen = max(rows, self.REPLAY_FLOOR), self.replay_rows
        return self.replay_row_ms * (min(rows, seen) + max(rows - seen, 0) * seen / max(seen, self.REPLAY_FIXED))

    def replayed(self, ms: float, rows: int = 0) -> None:
        """a probe after a plain stretch pays at least this: it sets the cooldown of every width"""
        self.replay_ms = ms if self.replay_ms is None else 0.5 * (self.replay_ms + ms)
        if rows:
            per = ms / max(rows, self.REPLAY_FLOOR)
            self.replay_row_ms = per if self.replay_row_ms is None else 0.5 * (self.replay_row_ms + per)
            seen = max(rows, self.REPLAY_FLOOR)
            self.replay_rows = seen if self.replay_rows is None else 0.5 * (self.replay_rows + seen)
        for k, b in self.store.items():
            if self._entry_info(k)[0] > 1:
                b.pcost = max(b.pcost or 0.0, self.replay_ms)

    def plain(self, N: int, ms: float, ref, greedy: bool = True) -> None:
        """one plain round of N lanes took `ms`. ref: True = the steady plain round of this engine, the price speculation has to beat; False = not a
        price (the last round of a stretch); None = the plain decode is still getting there (its program is not traced yet, the first step launched
        ahead): not a price, and a measure waits for the steady rounds instead of ending on these"""
        b = self.be(N, greedy=greedy)
        self.note(N, "plain_warming" if ref is None else "plain_priced" if ref else "plain_unpriced", greedy)
        if ref and b is not None and b.pms and ms / N > 1.5 * b.pms:     # a slow round that enters pms (the plain price is not clipped)
            self.note(N, "plain_priced_slow", greedy)
        if b is not None and not (ref is None and b.state == "on"):
            b.observe(0, 1, float(ms) / N, ref=bool(ref), spec=False)
            lk = self._key(N, greedy)
            if b.state == "on" and b.want_plain <= 0 and b.pms:        # the measure is over: a loss already seen is not drafted again to be seen twice
                b.judge(N * (1 + self.lengths[lk].kmax) if lk in self.lengths else 0)

    def skip(self, N: int) -> bool:
        return False

    def decide(self, N: int, M: int = 0, plain_ema=None, greedy: bool = True) -> bool:
        b = self.be(N, greedy=greedy)
        return b is None or b.go()

    def observe(self, N: int, use_spec: bool, got: int, drafted: int, dt: float, steady: bool, retry: int = 0, ref: bool = True, caught: int = 0, longest: int = 0, greedy: bool = True) -> bool:
        """caught: rows a plain stretch left to replay for the drafters, paid in this round (a probe's price, not a drafting round's). longest:
        the most drafts a lane had"""
        b = self.be(N, greedy=greedy)
        lk = self._key(N, greedy)
        built = False                                                  # a width that timed one draft length tries another: new programs, the wall is no price
        if use_spec and longest > 0 and steady and not caught and lk in self.lengths:
            seen = self.lengths[lk].cost.v                             # rows -> ms; 1 row = the plain price
            built = longest + 1 not in seen and any(r > 1 for r in seen)   # (a width's very first round is the cold-start rules' to judge)
            self.lengths[lk].timed(longest, dt * 1e3)
        if use_spec:
            self.note(N, "spec_rounds" if steady else "spec_unsteady", greedy)
        if b is not None and steady:
            b.observe(drafted, got, dt * 1e3, spec=True, caught=caught, built=built) if use_spec else b.observe(0, 1, dt * 1e3 / N, ref=ref, spec=False)
        return False


def draft_budget(ps, rows: int, cap: int) -> list:
    """Drafts to verify per lane when a shared pass takes `rows` draft rows in all. ps[i] = the probabilities of lane i's drafts, in order. A
    draft is worth a row by the chance that it is accepted: the product of its probability and those before it in its lane. The rows go to the
    best of those over every lane (a product only falls along a lane, so each lane gets a prefix), `cap` a lane at most."""
    ks = [0] * len(ps)
    heap = [(-float(p[0]), 0, i) for i, p in enumerate(ps) if len(p) and cap > 0]
    heapq.heapify(heap)
    for _ in range(int(rows)):
        if not heap:
            break
        q, j, i = heapq.heappop(heap)
        ks[i] = j + 1
        if ks[i] < min(cap, len(ps[i])):
            heapq.heappush(heap, (q * float(ps[i][ks[i]]), ks[i], i))
    return ks


class BatchLength:
    """Measured draft count of a batched round whose head always drafts its full depth: a verify pass of k + 1 rows per slot is one captured graph per k,
    so k is kmax, its half or its quarter. Whole-round ms per k (CostModel: a k not run yet is priced between the plain round and kmax, its first rounds
    measure it) and the acceptance per position over every slot; the k of most expected tokens per ms, a shorter one only from MARGIN better.
    warm: rounds at the first length before another one is tried. That first length is kmax, but the shortest of ks for a wide head (kmax >= WIDE: its
    full pass is the dearest round to warm up on): it reaches the next longer one only when the measured acceptance would give CLIMB x the tokens at an
    unchanged price (the real price is then measured; the margin keeps a noisy low acceptance short). A length that lost to plain rounds (AdaptGate)
    stays out, and the longer ones, for RETRY rounds. While a shorter length than the reached one is picked, the reached one is probed again now and
    then, and a wide head's probe first forgets the rates no shorter round reads.
    A length is also the pass's row budget: with draft probabilities (share()) the k x lanes draft rows of a round go where they are likeliest to be
    accepted (draft_budget), up to cap(k) a lane, and one row a lane (k = 1) is a length too: the narrowest pass that still drafts."""
    MARGIN, WARM, RETRY, WIDE, CLIMB, SEEN = 1.03, 8, 128, 8, 1.1, 16

    def __init__(self, kmax: int, warm: int = WARM):
        self.kmax, self.warm = int(kmax), int(warm)
        self.ks = sorted({max(1, self.kmax >> s) for s in range(3)}, reverse=True)
        self.cost, self.pos, self.rounds = CostModel(common=0.0), [Rate(0.5, 0.25, 0.98) for _ in range(self.kmax)], 0
        self.top, self.until = self.kmax, 0                           # the longest length still in, until which round
        self.start = min(self.ks) if self.kmax >= self.WIDE else self.kmax
        self.reach = self.start                                       # the longest length the acceptance has asked for so far
        self.last_probe = 0                                           # round index of the last upper-length probe
        self.asked, self.probing = 0, 0                               # requests for the reached length (just climbed to / by a probe) not timed yet
        # rounds from one upper-length probe to the next; a wide head's first ones come close together (its early rates are a few draws)
        self.gap = 2 * (self.RETRY if self.start == self.kmax else self.warm)
        self.shared = False                                           # the drafters give probabilities: rows are shared out
        self.chooses = False                                          # choose() takes the length of each round from its drafts

    def _rates(self) -> list[float]:
        """Per-position acceptance rates; unvisited tail positions inherit the last observed rate instead of compounding 0.5."""
        out, last = [], None
        for r in self.pos:
            if r.n > 0.0:
                v = r.get()
                last = v
            else:
                v = r.prior if last is None else last
            out.append(v)
        return out

    def _probed(self) -> None:
        """a probe of the reached length is over, timed or given up: the next one waits longer"""
        if self.probing:
            self.gap, self.probing = min(2 * self.gap, 2 * self.RETRY), 0
        self.last_probe = self.rounds

    def _asks(self, k: int) -> bool:
        """would drafts up to k give CLIMB x the tokens of the reached length at the same price? The positions past it, which no verify may have
        read, take one acceptance pooled over the reached ones (from SEEN drafts on), not _rates()'s last position: one lucky draft there would
        stand for the whole tail"""
        seen = self.pos[:self.reach]
        n = sum(r.n for r in seen)
        if n < self.SEEN:
            return False
        p = sum(r.s for r in seen) / n
        run = expected([r.get(p) for r in seen] + [p] * (k - self.reach))
        return run[k] > self.CLIMB * run[self.reach]

    def _up(self, top: int) -> int | None:
        """the next length past the reached one, at most `top`, when the acceptance asks for it"""
        up = min((k for k in self.ks if self.reach < k <= top), default=None)
        return up if up is not None and self._asks(up) else None

    def cap(self, k: int, lanes: int) -> int:
        """most drafts one lane of a round of length k may verify (the stateful blocks run cap + 1 rows a lane)"""
        return min(self.kmax, 2 * int(k) + 1) if lanes > 1 else int(k)

    def share(self, ps, k: int) -> list:
        """the drafts to verify per lane in a round of length k, from the lanes' draft probabilities ([] = a lane without drafts)"""
        lanes = sum(1 for p in ps if len(p))
        if lanes > 1 and not self.shared:
            self.shared = True                                      # shared rows: every short length is one (a wide batch pays at 1 or 2 drafts a lane)
            self.ks = sorted({*self.ks, *range(1, min(2, self.kmax) + 1)}, reverse=True)
        return draft_budget(ps, int(k) * lanes, self.cap(k, lanes))

    def plan(self, ps, k: int, drafting) -> list:
        """drafts per lane of a round of length k. ps None: before the draft, how many to make (up to cap, for share() to choose from);
        ps empty: the draft gave no probabilities, every drafting lane verifies exactly k (never the wider number made); else share(ps)"""
        if ps is None:
            return [self.cap(k, len(drafting)) if ok else 0 for ok in drafting]
        if not ps:
            return [k if ok else 0 for ok in drafting]
        return [n if ok else 0 for n, ok in zip(self.share(ps, k), drafting)]

    def pick(self, plain_ms=None, fits=lambda k: True) -> int:
        """fits(k): its graph is there or there is room to capture it. Where choose() takes each round's length from its drafts, this is the length
        they are made for"""
        if self.chooses:
            if self.until and self.rounds >= self.until:
                self.top, self.until = self.kmax, 0
            lim = min(self.top, self.reach)
            return lim if fits(lim) else next((j for j in self.ks if j < lim and fits(j)), lim)
        lim = min(self.top, self.reach)
        if self.rounds < self.warm or self.cost.verify(self.start + 1) is None:
            return lim
        if plain_ms:
            self.cost.v[1] = float(plain_ms)
        if self.until and self.rounds >= self.until:
            self.top, self.until = self.kmax, 0
            lim = self.reach
            if fits(lim):
                return lim
        if lim > self.start and lim + 1 not in self.cost.v and fits(lim) and self.asked < self.WARM:
            self.asked += 1                                           # just reached: run it until one round is timed (a capture is not),
            return lim                                                # WARM requests at most: a row or memory cap may keep it from running
        ms = {k: self.cost.verify(k + 1) for k in self.ks if k <= self.reach}
        if None in ms.values():                                       # every timed row still provisional (a cold first pass): no price to compare yet
            return lim
        run = expected(self._rates())
        best, top = lim, self.MARGIN * run[lim] / ms[lim]
        measured = lambda k: (k + 1) in self.cost.v and (k + 1) not in self.cost.prov
        unmeasured_next = next((k for k in self.ks if k < lim and not measured(k) and fits(k)), None)
        for k in self.ks:
            if k >= lim or not fits(k):
                continue
            if not measured(k) and k != unmeasured_next:
                continue
            v = run[k] / ms[k]
            if v > top:
                best, top = k, v
        timed = best + 1 in self.cost.v and best + 1 not in self.cost.prov          # a climbed length is left for a longer one once its price is read
        if best == self.reach < self.top and (best == self.start or timed):
            up = self._up(self.top)
            if up is not None and fits(up):
                self.reach, self.asked = up, 0
                return up
        if best < lim and self.top == self.kmax and self.rounds - self.last_probe >= self.gap and fits(lim):
            if self.start == self.kmax:
                return lim
            if self.probing < self.WARM:
                self.probing += 1
                # no round of `best` reads the positions past it: their rates, maybe one unlucky draw, would rule the longer lengths out
                # for good. The probe forgets them (they inherit the last one read) and its rounds measure them again
                for r in self.pos[best:]:
                    r.n = r.s = 0.0
                return lim
            self._probed()
        return best

    def choose(self, ps, k: int, fits=lambda j: True) -> int:
        """The length of THIS round from its own drafts, made for a length k (ps[i] = the probabilities of lane i's drafts, [] = a lane without): the most
        expected tokens per ms, the rows of each length shared out as share() does and priced at its measured round (a length no round ran yet at the
        model's optimistic price: it runs, and is measured). Where a longer length than k would pay, the positions nobody drafted taken at their lane's
        last probability, the next rounds draft for it."""
        self.chooses = True
        cap = self.cap(self.kmax, sum(1 for p in ps if len(p)))
        ps = [list(p) + [p[-1]] * (cap - len(p)) if len(p) else [] for p in ps]
        best, now = None, None
        for j in sorted({*self.ks, 1}):
            ms = self.cost.verify(j + 1)
            if j > self.top or not ms or (j != k and not fits(j)):
                continue
            v = sum(expected(p[:n])[-1] for p, n in zip(ps, self.share(ps, j))) / ms
            if best is None or v > self.MARGIN * best[0]:
                best = v, j
            if j <= k and (now is None or v > self.MARGIN * now[0]):
                now = v, j
        if best is not None:
            self.reach = max(best[1], self.start)
        return k if now is None else now[1]

    def shorten(self, k: int) -> bool:
        """k drafts lost: only shorter lengths from here. None left: a wide head goes on to the next length past the reached one when the
        acceptance asks for it (a pass's fixed cost can sink every short length and pay at a long one; `reach` only grows, so each is tried this way
        once). Else False. A head with no such ramp (start == kmax) starts over at kmax with no rates: held on a short length, `until` counts drafted
        rounds only, every later probe would run that length, lose and hold it again, and the longer ones would never be tried. A head with a ramp has
        its next probe start at the most expected tokens per ms measured: left on the shortest one (one draft a lane: 2 tokens a round at most) it
        could never win where a round costs over 2 plain ones"""
        left = [j for j in self.ks if j < k]
        if left:
            self.top, self.until = left[0], self.rounds + self.RETRY
            return True
        up = self._up(self.kmax)
        if up is not None:
            self.reach, self.asked, self.top, self.until = up, 0, self.kmax, 0
            return True
        if self.start == self.kmax:
            self.top, self.until = self.kmax, 0
            for r in self.pos:
                r.n = r.s = 0.0
            return False
        ms = {j: self.cost.verify(j + 1) for j in self.ks if j <= self.reach}
        if None not in ms.values():
            run = expected(self._rates())
            self.top, self.until = max(ms, key=lambda j: run[j] / ms[j]), self.rounds + self.RETRY
        return False

    def timed(self, k: int, ms: float) -> None:
        """a round of k drafts without a capture took ms"""
        self.rounds += 1
        if int(k) >= self.reach:                                      # a narrow head's reach is kmax
            self.asked = 0
            self._probed()
        self.cost.obs_verify(int(k) + 1, ms)

    def took(self, k: int, accepted: int) -> None:
        for j in range(min(int(k), int(accepted) + 1)):
            self.pos[j].decay()
            self.pos[j].add(j < accepted)


def batch_gates(*, adapt_args: tuple = (), be_store: dict | None = None) -> dict:
    """the engine's batched-round gates, one per rule (the one place both engines build them): {"adapt": AdaptGate, "be": BreakEvenGate}"""
    return {"adapt": AdaptGate(*adapt_args), "be": BreakEvenGate(be_store) if be_store is not None else BreakEvenGate()}


def batch_gate_new(M: int) -> dict:
    return {"t_spec": None, "t_plain": None, "rate": float(M) / 2 + 0.5, "cool": 0, "back": 4}
