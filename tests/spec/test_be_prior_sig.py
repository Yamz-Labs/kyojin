# SPDX-License-Identifier: MIT
"""BreakEvenPrior carries the context bucket's plain reference across requests, but an off/probe verdict only for the same prompt
signature: a losing cached-prefix or passkey request must not keep the next, unrelated prompt plain whole. CPU only."""
from kyojin_core.spec.policy import BreakEven, BreakEvenPrior


def test_prior_off_cooldown_is_only_inherited_by_the_same_prompt_sig():
    p = BreakEvenPrior()
    p.put("k", dict(state="off", left=100, cool=64, pms=20.0, pcost=None, sig=11))
    assert p.plain_left("k", 11) == 100
    assert p.plain_left("k", 12) == 0                    # a different prompt starts on
    assert p.plain_left("k") == 100                      # callers that do not track a signature keep the old carry
    p.put("legacy", dict(state="off", left=50, cool=64, pms=20.0))
    assert p.plain_left("legacy", 12) == 50


def test_resume_with_a_new_prompt_keeps_pms_but_drops_the_off_verdict():
    p = BreakEvenPrior()
    p.put("k", dict(state="off", left=100, cool=64, pms=20.0, pcost=5.0, sig=11))
    be = BreakEven(plain_n=4, prior=p, key="k", sig=12)
    assert be.state == "on" and be.left == 0 and be.go() and be.plain_run() == 0
    assert be.pms == 20.0 and be.n["be_prior"] == 1
    same = BreakEven(plain_n=4, prior=p, key="k", sig=11)
    assert same.state == "off" and same.left == 100 and not same.go() and same.plain_run() == 100


def test_resume_with_a_new_prompt_does_not_start_in_probe():
    p = BreakEvenPrior()
    p.put("k", dict(state="probe", left=0, cool=64, pms=20.0, sig=11))
    be = BreakEven(plain_n=4, prior=p, key="k", sig=12)
    assert be.state == "on" and be.go() and be.n["be_probes"] == 0


def test_close_stores_the_signature():
    p = BreakEvenPrior()
    be = BreakEven(plain_n=4, prior=p, key="k", sig=77)
    be.pms = 20.0
    be.close()
    rec = p.get("k")
    assert rec is not None and rec["sig"] == 77


def test_workload_sig_is_the_shared_document_prefix_for_a_long_prompt():
    """follow-up requests on one cached document (a new question / a bench rep line after it) are one workload; another document or
    another short prompt is not"""
    from kyojin_core.spec.policy import workload_sig, SIG_KEEP, SIG_LONG
    doc = list(range(100, 100 + SIG_LONG))                    # one 1024-token document
    assert workload_sig(doc + [1, 2, 3, 4]) == workload_sig(doc + [9, 8, 7])
    assert workload_sig(doc[:SIG_KEEP] + [55] * SIG_LONG) == workload_sig(doc)   # only the first SIG_KEEP tokens matter
    other = [x + 1 for x in doc]
    assert workload_sig(other) != workload_sig(doc)
    short_a, short_b = list(range(40)), list(range(34)) + [777, 778, 1, 2, 3, 4]
    assert workload_sig(short_a) != workload_sig(short_b)      # short prompts: all but the last 4 tokens
    assert workload_sig(short_a + [1, 2, 3, 4]) == workload_sig(short_a + [5, 6, 7, 8])   # only the last 4 tokens differ
    assert workload_sig(doc[:SIG_LONG - 1]) != workload_sig(doc)            # the boundary: 1023 tokens is a short prompt


def test_draft_policy_pipe_engine_probes_on_a_tighter_budget():
    """a pipelined engine's sync spec rounds cost ~25 % over its plain stretches, so its BreakEven spaces probes at 0.5 % of the plain
    time (budget 0.005); a one-row plain engine keeps 3 %; a non-pipe engine is unchanged"""
    from kyojin_core.spec.policy import draft_policy
    p = draft_policy(None, 4, pipe=True, prior=None, key=None)
    assert p.be is not None and p.be.budget == 0.005 and p.be.plain_n == 4
    q = draft_policy(None, 4, pipe=False, prior=None, key=None)
    assert q.be is not None and q.be.budget == 0.03 and q.be.plain_n == 2


def test_workload_sig_keeps_follow_ups_of_a_cached_document_at_plain_speed():
    """the Qwen4 / Nano Mac 8K cell (truth 12-18): spec1 0.962 / 0.989 x plain because every rep was a fresh prompt signature, so each
    rep paid min_rounds spec rounds + a probe; with workload_sig the reps after the first run the prior's plain cooldown whole at
    exactly plain speed (the same path as spec off)"""
    import random
    import pytest
    from kyojin_core.spec.policy import BreakEven, BreakEvenPrior, workload_sig
    PLAIN, SPEC = 20.0, 46.0                                    # a pipe engine: spec round 46 ms for 1+a tokens, plain token 20 ms

    def reqs(sig_of):
        prior, out = BreakEvenPrior(), []
        for k in range(4):
            ids = list(range(1200)) + [900 + k] * 3             # one cached document, a different tail per request
            be = BreakEven(plain_n=4, prior=prior, key=0, sig=sig_of(ids), budget=0.005)   # the pipe budget draft_policy sets
            rng, t, got = random.Random(k), 0.0, 0
            while got < 128:
                if be.go():
                    e, dt, d = 1 + (rng.random() < 0.2), SPEC, 3
                else:
                    e, dt, d = 1, PLAIN, 0
                be.observe(d, e, dt)
                got += e; t += dt
            be.close()
            out.append(128 / t * PLAIN)                        # x plain speed
        return out

    fixed, whole = reqs(workload_sig), reqs(lambda ids: hash(tuple(ids)))
    assert min(fixed[2:]) == pytest.approx(1.0)                 # follow-ups run the plain path whole: 1.000 x plain
    assert min(whole[2:]) < 0.99                                # the old whole-prompt signature re-learns (and loses) on every rep
