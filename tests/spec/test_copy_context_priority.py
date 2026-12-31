# SPDX-License-Identifier: MIT
"""Copy-context priority drafting in SpecController (all backends), replacing b0b7690e1's MLX lookup kill.

CPU replay from the Qwen4 Mac srv.log traces:
  * cached 32K / 8K decode with lookup enabled (a96d35a0): 27-29 rounds, 104-115 drafted, 96-106 accepted,
    tau 4.4-6.0, 224-236 tok/s at 32K; the same trace with b0b7690e1 (lookup disabled): 50-57 rounds,
    84-85 drafted, 71-77 accepted, tau 2.2-2.5, 116-135 tok/s;
  * prose text (>4K blind window, under-confident head p0=0.4) keeps head acceptance when a 16-gram suffix
    matches a prompt phrase with a different continuation.
The target tokens are the greedy output; the fake head proposes the true next token with low confidence, the
lookup proposes copied tokens. A draft is accepted while it equals the target. Timings are synthetic ms per round
(copy faster than head for the cached trace; slower for prose), so the replay is deterministic on CPU."""
import random

import pytest

from kyojin_core.spec import policy as P


class _Head:
    """head drafter returning the true target continuation with a low confidence (under-confident prose head)"""
    depth = 1

    def __init__(self, target, pos, p=0.42):
        self.target, self.pos, self.p = target, pos, float(p)
        self.proposed = 0

    def propose_conf(self, k):
        self.proposed += 1
        i, n = self.pos(), min(int(k), self.depth)
        toks = list(self.target[i:i + n])
        return toks, [self.p] * len(toks)

    def extend_conf(self, n):
        return [], []


def _cfg(ng_match):
    c = P.policy_config()
    c.update(maxd=7, ng_match=ng_match, ng_k=7, ng_cmin=3)
    return c


def _run(ids, target, ng_match=16, p=0.42, ms_copy=1.0, ms_head=4.0, max_rounds=300):
    ctl = P.SpecController(_cfg(ng_match), head_depth=1, cost=P.CostModel(), conf=True)
    ctl.reset(ids)
    out = []
    head = _Head(target, lambda: len(out), p=p)
    modes = []
    while len(out) < len(target) and max_rounds > 0:
        max_rounds -= 1
        left = len(target) - len(out)
        mode = ctl.decide(left)
        modes.append(mode)
        if mode == "plain" or left <= 0:
            em = [target[len(out)]]
            ctl.observe(0, 1, ms_head, 0)
            ctl.push(em)
            out += em
            continue
        d = ctl.draft(head, left)
        acc = 0
        while acc < len(d) and len(out) + acc < len(target) and d[acc] == target[len(out) + acc]:
            acc += 1
        n_em = min(acc + 1, len(target) - len(out))
        acc = min(acc, max(0, n_em - 1))
        em = list(target[len(out):len(out) + n_em])
        out += em
        ctl.observe(acc, len(em), ms_copy if mode == "ng" else ms_head, len(d))
        ctl.push(em)
    return ctl, out, modes


def test_copy_first_is_armed_by_default(monkeypatch):
    for k in ("KYOJIN_SPEC", "KYOJIN_SPEC_POLICY"):
        monkeypatch.delenv(k, raising=False)
    c = P.policy_config()
    c.update(ng_match=16, ng_k=7, ng_cmin=3)
    assert P.SpecController(c, head_depth=1, cost=P.CostModel(), conf=True).ng is not None


def test_qwen4_cached_decode_trace_copy_priority_restores_draft_depth_and_tau():
    """a96d35a0 cached decode (8K: 27 rounds, 114 drafted/106 accepted, tau 5.82; 32K: 109-115 drafted,
    99-105 accepted, tau 4.41-6.05). With the lookup enabled and copy priority, a repeated prompt block is
    drafted up to maxd (7) per round; with ng_match=0 (b0b7690e1) the low-confidence head drafts 1/round."""
    rnd = random.Random(1216)
    block = list(range(10000, 10100))
    ids = [rnd.randint(1, 900) for _ in range(40)] + block + [rnd.randint(1, 900) for _ in range(25)] + block[:64]
    target = (block[64:] + block)[:256]
    res = {}
    for ng in (16, 0):
        ctl, out, modes = _run(ids, target, ng_match=ng)
        res[ng] = ctl
        assert out == target
    ctl = res[16]
    assert ctl.n["ng_rounds"] > 0
    drafted = ctl.n["ng_drafted"] + ctl.n["head_drafted"]
    rounds = ctl.n["ng_rounds"] + ctl.n["head_rounds"]
    assert drafted / rounds >= 4.5                                     # trace a96: ~4.6-5.2 drafted/round
    assert ctl.n["ng_acc"] / max(1, ctl.n["ng_drafted"]) >= 0.85       # trace a96: accept 0.90-0.95
    c0 = res[0]
    assert c0.n["ng_rounds"] == 0                                      # b0b7690e1: lookup disabled -> head only
    r0 = c0.n["head_rounds"]
    assert r0 > 0 and (c0.n["ng_drafted"] + c0.n["head_drafted"]) / r0 <= 2.5   # trace 8dff: ~1.5 drafted/round
    assert drafted > 1.5 * (c0.n["ng_drafted"] + c0.n["head_drafted"])


def test_greedy_parity_copy_first_equals_plain_decode_on_replay_traces():
    """greedy parity (the target's greedy tokens must be identical with copy-first and with plain decode):
    * the Qwen4 cached replay trace: copy-first drafts the repeated prompt block, rejects a divergent copied suffix and still
      emits exactly the plain greedy trace;
    * a partial-accept trace: the copy matches the source for its first 2 tokens and diverges at the 3rd (accept 2, emit the
      plain token 9999, never the stale copied token 7005)."""
    rnd = random.Random(1216)
    block = list(range(10000, 10100))
    ids = [rnd.randint(1, 900) for _ in range(40)] + block + [rnd.randint(1, 900) for _ in range(25)] + block[:64]
    target = (block[64:] + block)[:256]
    plain = list(target)                                             # plain decode replay of the greedy trace
    for ng in (16, 0):
        ctl, out, modes = _run(ids, target, ng_match=ng)
        assert out == plain, f"copy-first diverged from plain (ng_match={ng})"
        assert ctl.n["ng_rounds"] > 0 if ng else ctl.n["ng_rounds"] == 0
    # partial-accept divergence: copy proposes 7003..7007 after the head round but the greedy target continues 7003,7004,9999...
    src = list(range(1000, 1020)) + [7001 + i for i in range(7)] + [rnd.randint(1, 900) for _ in range(20)] + list(range(1000, 1020))
    target2 = [7001, 7002, 7003, 7004, 9999] + [rnd.randint(20000, 20900) for _ in range(59)]
    plain2 = list(target2)
    ctl2, out2, modes2 = _run(src, target2, ng_match=16)
    assert out2 == plain2
    assert ctl2.n["ng_rounds"] > 0 and ctl2.n["ng_acc"] >= 2       # the copied prefix was accepted under the greedy verifier


def test_prose_underconfident_head_keeps_acceptance_over_a_spurious_lookup_match():
    """the b0b7690e1 regression: at >4K (blind window) an under-confident head (p0=0.42) must keep drafting prose
    when the 16-gram suffix has an earlier occurrence with a different continuation. Copy priority may probe the
    copy, but the measured acceptance guard stops it after two first-position misses and the head drafts on."""
    rnd = random.Random(4096)
    pat = list(range(5000, 5016))
    wrong = [7777 + i for i in range(40)]
    filler = [rnd.randint(1, 900) for _ in range(4300)]
    ids = [rnd.randint(1, 900) for _ in range(80)] + pat + wrong + filler + pat
    target = [rnd.randint(20000, 20900) for _ in range(128)]
    ctl, out, modes = _run(ids, target, ng_match=16, ms_copy=5.0, ms_head=4.0)
    assert out == target
    assert ctl.n["ng_rounds"] <= 2                          # copy priority probes, then the acceptance guard falls back
    head_acc = ctl.n["head_acc"] / max(1, ctl.n["head_drafted"])
    assert head_acc >= 0.85                                 # head prose acceptance kept (not 0.5)
    # without the lookup (b0b7690e1) the same head acceptance is not downgraded
    ctl0, out0, _ = _run(ids, target, ng_match=0, ms_copy=5.0, ms_head=4.0)
    assert out0 == target
    head0 = ctl0.n["head_acc"] / max(1, ctl0.n["head_drafted"])
    assert head_acc >= head0 - 0.05


def test_blind_assist_does_not_replace_underconfident_head_with_stale_prior():
    """the direct reason of b0b7690e1: _blind_assist accepted copy.get() >= 0.5 (the initial prior) and replaced
    a disagreeing under-confident head with a copied span at >4K; the copy must be measured better than the head."""
    rnd = random.Random(7)
    pre = list(range(1000, 1016))
    copy = [7001 + i for i in range(10)]
    ids = [rnd.randint(1, 900) for _ in range(120)] + pre + copy + [rnd.randint(1, 900) for _ in range(4300)] + pre
    ctl = P.SpecController(_cfg(16), head_depth=3, cost=P.CostModel(), conf=True)
    ctl.reset(ids)
    ctl.mode = "head"
    ctl.copy = P.Rate(0.5, 2.0, 0.97)                        # unmeasured prior
    head = _Head([999999], lambda: 0, p=0.42)
    d = ctl.draft(head, 7)
    assert d == [999999]                                    # head kept, no blind replacement on a 0.5 prior


def test_copy_span_shorter_than_ng_cmin_falls_back_to_head():
    """the witness cut leaves a 2-token continuation: below ng_cmin=3 the head drafts; with ng_cmin=2 the copy
    span takes priority."""
    rnd = random.Random(11)
    pre = list(range(300, 316))
    sep = [rnd.randint(20, 40) for _ in range(20)]
    ids = pre + [1, 2, 91] + sep + pre + [1, 2, 81] + sep + pre
    for cmin, want in ((3, "head"), (2, "ng")):
        c = _cfg(16); c["ng_cmin"] = cmin
        ctl = P.SpecController(c, head_depth=2, cost=P.CostModel(), conf=True)
        ctl.reset(ids); ctl._started = True
        head = _Head([5, 6], lambda: 0, p=0.9)
        assert ctl.decide(7) == want
        if want == "ng":
            assert ctl.cand == [1, 2]
        else:
            assert ctl.draft(head, 7)[:1] == [5]


def test_first_speculative_step_copies_nothing_then_copies():
    """the lookup's request-first step copies nothing (a shared chat wrapper must not be taken as the answer), the
    next step copies the matched span."""
    pre = list(range(1000, 1016))
    ids = pre + [9001 + i for i in range(20)] + pre
    ctl = P.SpecController(_cfg(16), head_depth=1, cost=P.CostModel(), conf=True)
    ctl.reset(ids)
    assert ctl.decide(7) == "head"
    ctl.mode = None
    assert ctl.decide(7) == "ng" and ctl.cand == [9001 + i for i in range(7)]


def test_observe_sets_the_divergence_checkpoint_and_a_rejected_copy_clears_it():
    """checkpoint at divergence (gufo PromptLookup::Observe): a copy that kept >= half its proposals records the
    source continuation point start + accepted on the controller's CopyIndex; a rejected copy clears it."""
    rnd = random.Random(1216)
    block = list(range(10000, 10100))
    ids = [rnd.randint(1, 900) for _ in range(40)] + block + [rnd.randint(1, 900) for _ in range(25)] + block[:64]
    ctl = P.SpecController(_cfg(16), head_depth=1, cost=P.CostModel(), conf=True)
    ctl.reset(ids); ctl._started = True
    assert ctl.decide(7) == "ng"
    src = ctl._copy_src
    d = ctl.draft(None, 7)
    assert src >= 0 and len(d) == 7
    assert ctl.observe(4, 5, 1.0, len(d), captured=True) == "ng"
    assert ctl.ng is not None and ctl.ng.resume == src + 4                     # kept 4/7 >= half -> source continues at start + accepted
    assert ctl.decide(7) == "ng"
    d2 = ctl.draft(None, 7)
    ctl.observe(0, 1, 1.0, len(d2), captured=True)      # rejected copy (0/len) clears the checkpoint
    assert ctl.ng is not None and ctl.ng.resume == -1


def test_copy_gate_faster_copies_keep_going_and_slower_copies_back_off():
    """the Loom CopyGate port (gs-rco 5b58d311): copies that make epochs slower back off with doubling penalty;
    faster copies keep copying."""
    g = P.CopyGate()
    copied = 0
    for _ in range(640):
        c = g.allow(); copied += c
        g.observe(c, 1.0, 1.0 / (12.0 if c else 10.0))
    assert copied >= 640 * 56 // 64 - 24
    g = P.CopyGate()
    copied = 0
    for _ in range(640):
        c = g.allow(); copied += c
        g.observe(c, 1.0, 1.0 / (7.0 if c else 10.0))
    assert copied < 640 // 4
    more = 0
    for _ in range(640):
        c = g.allow(); more += c
        g.observe(c, 1.0, 1.0 / (7.0 if c else 10.0))
    assert more < 640 // 16
