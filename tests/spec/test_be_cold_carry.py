# SPDX-License-Identifier: MIT
"""BreakEvenPrior carries a request's end state to the next one. A COLD request's loss (the cold gate fired, then its probes lost on its own
text) is a verdict on that text, not on the engine: it is not carried as a cooldown, the next request drafts from its first round with the
plain reference known. A loss measured by any other request still is. CPU only."""
import random

import pytest

from kyojin_core.spec.policy import BreakEven, BreakEvenPrior

PLAIN, SPEC = 20.0, 46.0


@pytest.fixture(autouse=True)
def _env(monkeypatch):
    for k in ("KYOJIN_SPEC_GATE",):
        monkeypatch.delenv(k, raising=False)


def run(be, acc, n=128, seed=0, ps0=0.9):
    """an engine-like request: pipelined plain stretches (inner tokens = the reference), 3-draft spec rounds; the cold gate asked on the first
    drafted round with the opening's confidence ps0"""
    rng, k, first = random.Random(seed), 0, True
    while k < n:
        run_n = be.plain_run() if not be.go() else 0
        if run_n:
            run_n = min(run_n, n - k)
            for j in range(1, run_n + 1):
                be.observe(0, 1, PLAIN, ref=1 < j < run_n)
            k += run_n
            first = False
            continue
        if first and be.cold_gate([ps0]):
            be.observe(0, 1, 30.0)
            k, first = k + 1, False
            continue
        first = False
        e = 1
        while e < 4 and rng.random() < acc:
            e += 1
        e = min(e, n - k)
        be.observe(3, e, SPEC, spec=True)
        k += e
    be.close()
    return be


def test_cold_request_loss_is_not_carried_as_a_cooldown():
    prior = BreakEvenPrior()
    cold = run(BreakEven(plain_n=4, prior=prior, key="k"), acc=0.1, ps0=0.1)
    assert cold.n.get("be_cold") == 1 and cold.n["be_probes"] >= 1 and cold.state in ("off", "probe")
    rec = prior.get("k")
    assert rec["state"] != "off" and rec["left"] == 0 and rec["pms"] == pytest.approx(PLAIN) and rec["cool"] == cold.cool
    assert prior.plain_left("k") == 0                                   # the engine does not skip the next request's speculative path
    nxt = BreakEven(plain_n=4, prior=prior, key="k")
    assert nxt.go() and nxt.plain_run() == 0 and nxt.pms == pytest.approx(PLAIN)   # drafts from its first round, judged on its own rounds
    run(nxt, acc=0.95)
    assert nxt.state == "on" and nxt.n["be_off"] == 0


def test_cold_off_verdict_mid_request_is_dropped_but_a_measured_loss_is_kept():
    # the cold request ends inside its cooldown (left > 0): before the fix the next request ran `left` tokens plain
    prior = BreakEvenPrior()
    cold = BreakEven(plain_n=4, prior=prior, key="k")
    assert cold.cold_gate([0.1]) and cold.state == "off"
    cold.n_spec = 1                                                    # it measured spec rounds too (not the cold-gate-only case)
    cold.pms, cold.left = PLAIN, 16
    cold.close()
    assert prior.get("k")["state"] == "on" and prior.plain_left("k") == 0
    warm = BreakEven(plain_n=4, prior=prior, key="k")                  # a request that drafted and lost on its own rounds: carried
    run(warm, acc=0.05, n=200)
    assert warm.n.get("be_cold", 0) == 0 and warm.n["be_off"] >= 1
    rec = prior.get("k")
    assert rec["state"] == warm.state and rec["left"] == (warm.left if warm.state == "off" else 0)


def test_losing_engine_still_stays_plain():
    """a cold losing request, then losing requests: from the second one the verdict is measured on the engine's requests, carried as
    before (cooldowns keep doubling, the requests stay near plain speed)"""
    prior, bes = BreakEvenPrior(), []
    for i in range(8):
        bes.append(run(BreakEven(plain_n=4, prior=prior, key="k"), acc=0.1, n=128, seed=i, ps0=0.1))
    assert bes[0].n.get("be_cold") == 1 and all(b.n.get("be_cold", 0) == 0 for b in bes[1:])
    assert bes[-1].cool > bes[0].cool0
    assert sum(b.n["be_off_rounds"] for b in bes[4:]) >= 0.8 * sum(128 for _ in bes[4:])


def test_cold_loss_is_carried_for_the_same_workload_signature():
    """with a workload signature (policy.workload_sig: the shared prompt prefix) a cold request's measured loss belongs to that document:
    the follow-up inherits the plain cooldown (it does not pay min_rounds + probes again); another document starts on"""
    prior = BreakEvenPrior()
    cold = run(BreakEven(plain_n=4, prior=prior, key="k", sig=77, budget=0.005), acc=0.1, ps0=0.1)
    assert cold.n.get("be_cold") == 1 and cold.n["be_probes"] >= 1
    rec = prior.get("k")
    assert rec["state"] == "off" and rec["left"] > 128 and rec["sig"] == 77 and prior.plain_left("k", 77) >= 128
    assert prior.plain_left("k", 78) == 0                        # another document keeps its own verdict
