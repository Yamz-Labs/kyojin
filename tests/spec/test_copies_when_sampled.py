# SPDX-License-Identifier: MIT
"""Copy drafts of a sampled request (spec/arm.controlled), CPU: the joint law of the generated tokens is the analytic law of plain sampling with the
copies on, on a target whose text repeats; a biased accept rule is seen by the same test; the copies are really accepted; a verify that costs too much
stops them; a sampled request does not move the greedy prices; penalties and grammar picks keep their path."""
import itertools

import pytest

torch = pytest.importorskip("torch")

from kyojin_core.server.api import Sampling  # noqa: E402
from kyojin_core.spec import arm, sampler as S  # noqa: E402
from kyojin_core.spec import graph_spec as gsm  # noqa: E402
from kyojin_core.spec.drafters import CopyDrafter  # noqa: E402
from kyojin_core.spec.policy import CostModel  # noqa: E402
from tests.spec.test_rejection_sampling import chi2_crit  # noqa: E402

V, L = 4, 6
CYCLE = [0, 1, 2, 2, 3, 1, 0, 3]
PROMPT = CYCLE * 5
# the next token hangs on the last TWO tokens: the cycle's continuation is likely, never sure
TABLE = torch.randn(V, V, V, generator=torch.Generator().manual_seed(5)) * 0.7
for _i in range(len(CYCLE)):
    TABLE[CYCLE[_i - 2], CYCLE[_i - 1], CYCLE[_i]] += 2.6


class PairEx:
    """logits of a row = TABLE[token before, token], over a token buffer that rewinds in place; `ms`: the virtual cost of a pass per row count"""

    def __init__(self, ms=None):
        self.be = type("Be", (), {"dev": "cpu"})()
        self.state = {"s": {"spec": {"kind": "kv"}}}
        self.now, self.ms = 0.0, ms or (lambda rows: 1.0 + 0.05 * rows)

    def run(self, tokens, pos, head_rows="last"):
        st = self.state["s"]
        if "k" not in st:
            st["k"], st["n"] = torch.zeros(512, dtype=torch.long), 0
        assert int(pos[0]) == st["n"], "rows must follow the live length"
        st["k"][pos] = tokens
        st["n"] = int(pos[-1]) + 1
        self.now += self.ms(len(tokens)) / 1e3
        return {"logits": TABLE[st["k"][(pos - 1).clamp(min=0)], tokens]}


class Head:
    """a chain head with confidences: always the token + 1"""
    depth, ext, needs_taps, head, name = 2, 0, False, None, "toy"

    def __init__(self):
        self.state = type("St", (), {"n_ctx": 0})()

    def reset(self, ids):
        self.last = ids[-1]

    def push(self, toks):
        self.last = toks[-1]

    def feed(self, taps):
        pass

    def propose(self, k):
        return [(self.last + 1 + i) % V for i in range(k)]

    def propose_conf(self, k):
        d = self.propose(min(k, self.depth))
        return d, [0.5] * len(d)

    def extend_conf(self, k):
        return [], []


def decoder(kind, ms=None):
    ex = PairEx(ms)
    d = (gsm.PlainDecode(ex, graph=False, copy=CopyDrafter(copy_only=True)) if kind == "copy_only"
         else gsm.GraphSpec(ex, Head(), [], depth=2, graph=False))
    d.clock = lambda: ex.now
    return d


def exact(sp, n=L):
    """the joint law of n plain sampled tokens after PROMPT, [V ** n]"""
    P = S.target_probs(TABLE.reshape(-1, V), sp).reshape(V, V, V).double()
    out = torch.zeros((V,) * n, dtype=torch.float64)
    for seq in itertools.product(range(V), repeat=n):
        a, b, p = PROMPT[-2], PROMPT[-1], 1.0
        for t in seq:
            p, a, b = p * float(P[a, b, t]), b, t
        out[seq] = p
    return out.reshape(-1)


def chi2(counts, p):
    """(chi-square of counts against the law p, its limit at p = 1e-5): cells expected under 5 times are one cell, an impossible one must be empty"""
    counts, e = counts.double(), p * float(counts.sum())
    assert float(counts[p <= 0].sum()) == 0
    big = e >= 5
    c, e = [torch.cat([x[big], x[~big].sum()[None]]) for x in (counts, e)]
    c, e = c[e > 0], e[e > 0]
    return float(((c - e) ** 2 / e).sum()), chi2_crit(len(e) - 1)


def draw(dec, pick, runs, n=L + 4):
    """runs requests of n tokens (room for a copy after a head round) -> (joint histogram of their first L, the controllers' counters summed)"""
    hist, count = torch.zeros(V ** L), {}
    for _ in range(runs):
        i = 0
        for t in dec.generate(PROMPT, n, pick=pick)[:L]:
            i = i * V + int(t)
        hist[i] += 1
        for k, x in (dec.pol_last.n if dec.pol_last is not None else {}).items():
            count[k] = count.get(k, 0) + x
    return hist, count


@pytest.fixture
def pick_of(monkeypatch):
    """an unseeded request's picker whose entropy is fixed: the request is unseeded for the engine, the test is reproducible"""
    for k in ("KYOJIN_SPEC", "KYOJIN_SPEC_POLICY", "KYOJIN_SPEC_MAXD", "KYOJIN_SPEC_LOOKUP"):
        monkeypatch.delenv(k, raising=False)
    monkeypatch.setattr(S, "_entropy", lambda sp=None: 20261225)
    return lambda sp: S.make_pick(sp)


SPS = {"t1.0": Sampling(temperature=1.0), "t0.7_top_p0.9": Sampling(temperature=0.7, top_p=0.9)}


@pytest.mark.parametrize("name", list(SPS))
@pytest.mark.parametrize("kind", ["copy_only", "head"])
def test_joint_law_is_plain_sampling(kind, name, pick_of):
    hist, n = draw(decoder(kind), pick_of(SPS[name]), 4000)
    assert n["ng_rounds"] > 400 and 0 < n["ng_acc"] < n["ng_drafted"], n      # copies ran, some kept, some refused
    assert kind == "copy_only" or n["head_rounds"] > 0
    stat, limit = chi2(hist, exact(SPS[name]))
    assert stat < limit


def test_a_biased_accept_rule_is_seen(pick_of, monkeypatch):
    """the same test, 40 % of the copies kept whatever was drawn: it must fail"""
    true, rnd = S.target_row, torch.Generator().manual_seed(4)

    def biased(logits, d, *a, **kw):
        r = true(logits, d, *a, **kw).clone()
        for j, t in enumerate(d):
            if float(torch.rand((), generator=rnd)) < .4:
                r[j] = int(t)
        return r
    monkeypatch.setattr(S, "target_row", biased)
    hist, n = draw(decoder("copy_only"), pick_of(SPS["t1.0"]), 4000)
    assert n["ng_acc"] > 0
    stat, limit = chi2(hist, exact(SPS["t1.0"]))
    assert stat > limit


@pytest.mark.parametrize("kind", ["copy_only", "head"])
def test_greedy_text_is_plain_after_a_sampled_request(kind, pick_of):
    ref = gsm.PlainDecode(PairEx(), graph=False).generate(PROMPT, 60)
    dec = decoder(kind)
    assert dec.generate(PROMPT, 60) == ref
    table = dict(dec.cost.v), dec.cost.fill, dec.cost.step, dec.cost.passes, dec.cost.gate_hint
    dec.generate(PROMPT, 60, pick=pick_of(SPS["t1.0"]))
    assert (dict(dec.cost.v), dec.cost.fill, dec.cost.step, dec.cost.passes, dec.cost.gate_hint) == table      # sampled rounds have their own prices
    assert dec.pol_last.cost is dec.cost.sampled() and dec.pol_last.cost.passes > 0
    assert dec.generate(PROMPT, 60) == ref and dec.pol_last.cost is dec.cost


def test_copies_stop_when_the_wide_pass_does_not_pay(pick_of):
    pick = pick_of(SPS["t1.0"])
    dear, cheap = decoder("copy_only", ms=lambda rows: 1.0 if rows == 1 else 30.0), decoder("copy_only")
    for d in (dear, cheap):
        d.vr = 0
        for _ in range(40):
            v = d.vrounds
            d.generate(PROMPT, 40, pick=pick)
            d.vr += d.vrounds > v
    assert cheap.vr >= 20                                                # they go on where they pay
    assert dear.vrounds <= 3, dear.vrounds                               # and end after the pass that measured the loss, for the next requests too


def test_drafting_ends_on_a_head_that_loses(pick_of):
    """the controller's off state on a sampled request: at three plain steps per extra verify row the requests stay within 25 % of plain decode, probes included (16 % here)"""
    ms = lambda rows: 1.0 + 3.0 * (rows - 1) if rows < len(PROMPT) else 0.0
    dec, plain = decoder("head", ms), gsm.PlainDecode(PairEx(ms), graph=False)
    off = 0
    for _ in range(20):
        for d in (dec, plain):
            assert len(d.generate(PROMPT, 120, pick=pick_of(SPS["t1.0"]))) == 120
        off += dec.pol_last.n["off_rounds"]
    assert off > 0 and dec.drafted > 0
    assert dec.ex.now < 1.25 * plain.ex.now, (dec.ex.now, plain.ex.now)


def test_who_gets_the_controller():
    dr, cost = CopyDrafter(copy_only=True), CostModel()

    def ctl(pick):
        return arm.spec_controller(dr, 7, cost, "k", pick)
    assert ctl(None) is not None and ctl(None).cost is cost
    assert ctl(S.make_pick(Sampling(temperature=1.0))) is not None
    assert ctl(S.make_pick(Sampling(temperature=1.0, seed=3))) is not None           # a seed's text does not hang on what is drafted
    assert ctl(S.make_pick(Sampling(temperature=1.0, presence_penalty=0.5))) is None # the law of a row hangs on the tokens before it
    assert ctl(lambda row: 0) is None                                                # a grammar's masked rows carry no Sampling


def test_a_seeded_request_is_the_plain_text_of_its_seed(pick_of):
    def run(copy):
        d = gsm.PlainDecode(PairEx(), graph=False, copy=CopyDrafter(copy_only=True) if copy else None)
        return d.generate(PROMPT, 60, pick=S.make_pick(Sampling(temperature=1.0, seed=11)))
    assert run(True) == run(False)


def test_frozen_prices_serve_both():
    c = CostModel()
    c.v = {1: 1.0, 4: 2.0}
    c.freeze()
    assert c.sampled() is c


def test_a_block_drafter_keeps_its_fixed_depth_for_sampled_requests():
    class Block:
        block = 16
    pick, cost = S.make_pick(Sampling(temperature=1.0)), CostModel()
    assert arm.spec_controller(Block(), 15, cost, "k", pick) is None
    assert arm.spec_controller(Block(), 15, cost, "k", None) is not None
    Block.head = type("TopOne", (), {"ranks": False})                # its drafts cannot be ranked with the request's noise: the depth is measured
    assert arm.spec_controller(Block(), 15, cost, "k", pick) is not None
