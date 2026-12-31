# SPDX-License-Identifier: MIT
"""BatchGraphEngine (slots=1, the single-session path): a prefix hit the session's drafter cannot continue from (no drafter mark at the hit: the conversation came back through a
plain request or a rewind) used to decode plain, and so did every later turn (the plain path never marks the drafter): RTX Q27 32K after
the 4-users phase ~42 tok/s for ~60 speculative. Now it is read again from 0 on the speculative path when the engine's measured rates say
the draft gains more than the re-read costs (on by default)."""
import pytest

torch = pytest.importorskip("torch")
from kyojin_core.server.batch_engine import BatchGraphEngine  # noqa: E402
from kyojin_core.spec import graph_spec as gsm  # noqa: E402
from tests.server.test_graph_engine import ToyEx, ToyPool  # noqa: E402

P0 = [(i * 7) % 50 + 2 for i in range(200)]


def ask(eng, ids, n=20):
    h = eng.submit(list(ids), max_new=n, cuts=(len(ids),), stop_ids=())
    toks = []
    while True:
        e = h.events.get(timeout=20)
        if e[0] == "tok":
            toks.append(e[1])
        elif e[0] == "done":
            return toks, e[2]["cached_tokens"]


def ref(ids, n):
    return gsm.PlainDecode(ToyEx(), graph=False).generate(list(ids), n, set())[:n]


@pytest.fixture
def eng(monkeypatch):
    monkeypatch.setenv("KYOJIN_SPEC", "1")                            # n-gram GraphSpec: the session's decoder drafts
    monkeypatch.setenv("KYOJIN_PC_MIN", "16")
    e = BatchGraphEngine(ToyPool(), slots=1, ctx=512, log=lambda *a: None)
    e.pool.can_spec_prefix = lambda sid, ids, n: False                # the drafter holds no mark at any hit (a plain request / a rewind left it)
    e.start()
    yield e
    e.stop()


def _turns(eng):
    """turn 1, then turn 2 extending it (a prefix hit at turn 1's end)"""
    t1, c1 = ask(eng, P0)
    assert c1 == 0 and t1 == ref(P0, 20)
    ids2 = P0 + t1 + [5, 6, 7, 8] * 10
    return ids2


@pytest.mark.parametrize("rates, reread", [
    ({"prefill": 4000.0, "spec": 60.0, "plain": 42.0, "gen": 512.0}, True),      # 200 / 4000 = 0.05 s < 20 * (1/42 - 1/60) = 0.14 s
    ({"prefill": 400.0, "spec": 60.0, "plain": 42.0, "gen": 512.0}, False),      # 0.5 s re-read > 0.14 s gained
    ({"prefill": 730.0, "spec": 60.0, "plain": 42.0, "gen": 512.0}, False),      # 0.3 s: under the plain decode time, over the gain
    ({"prefill": 4000.0, "spec": 40.0, "plain": 42.0, "gen": 512.0}, False),     # the draft does not pay on this engine
    ({"prefill": 4000.0, "spec": 60.0, "gen": 512.0}, False),                    # no plain rate measured yet: the old behavior
    ({"prefill": 4000.0, "spec": 60.0, "plain": 42.0, "gen": 2.0}, False),       # its requests generate 2 tokens: nothing to gain
])
def test_reread_rule(eng, rates, reread):
    ids2 = _turns(eng)
    eng.rates = dict(rates)
    toks, c = ask(eng, ids2)
    assert toks == ref(ids2, 20)
    assert (c == 0) == reread and eng.stats["spec_reread"] == int(reread), (c, dict(eng.stats))


def test_hit_the_drafter_continues_is_not_reread(eng):
    ids2 = _turns(eng)
    eng.pool.can_spec_prefix = lambda sid, ids, n: True
    eng.rates = {"prefill": 4000.0, "spec": 60.0, "plain": 42.0, "gen": 512.0}
    toks, c = ask(eng, ids2)
    assert c > 0 and toks == ref(ids2, 20) and eng.stats["spec_reread"] == 0
    assert eng.status()["spec_reread"] == 0                            # /v1/stats shows it before it ever fires


def test_rates_are_measured_per_path(eng):
    """a cold request times its prefill and its speculative decode; a plain prefix-hit request its plain decode"""
    ids2 = _turns(eng)
    assert eng.rates.get("prefill", 0) > 0 and eng.rates.get("gen") == 20
    assert "plain" not in eng.rates
    ask(eng, ids2)                                                    # no plain rate yet: plain from the hit, which measures it
    assert eng.rates.get("plain", 0) > 0
