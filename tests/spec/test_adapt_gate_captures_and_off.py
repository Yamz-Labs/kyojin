# SPDX-License-Identifier: MIT
"""AdaptGate: captures never take a probe's priced rounds, and KYOJIN_SPEC_GATE=0 never turns drafting off."""
import pytest

from kyojin_core.spec.policy import AdaptGate

N, PLAIN = 4, 0.030
WIN, LOSS, CLOSE_WIN = 0.040, 0.200, 0.140             # spec round seconds: 20 tokens of 4 lanes against 30 ms plain rounds (break-even 0.150)


@pytest.fixture(autouse=True)
def _gate_default(monkeypatch):
    monkeypatch.delenv("KYOJIN_SPEC_GATE", raising=False)


def _gate(n=N):
    g = AdaptGate(clock=lambda: 0.0)
    for _ in range(3):
        g.ran(n, PLAIN)
    assert not g.skip(n) and g.decide(n, 8)
    return g


def _round(g, dt, steady=True, n=N, **kw):
    return g.observe(n, True, 5 * n, 7 * n, dt, steady, **kw)


def _captures(g, k):
    for _ in range(k):
        assert not _round(g, 2.0, steady=False)


@pytest.mark.parametrize("captures", [1, AdaptGate.CAP_TRIES // 2, AdaptGate.CAP_TRIES - 2])
@pytest.mark.parametrize("dt,win", [(WIN, True), (LOSS, False)])
def test_captures_leave_the_probe_its_steady_rounds(captures, dt, win):
    g = _gate()
    _captures(g, captures)
    assert not _round(g, 1.0)                              # the first round after a capture is warming
    assert g.trial == N and g.ad[N].get("win") is None
    assert not _round(g, dt)
    assert g.trial == N                                    # one priced round is no verdict
    rounds, lost = 1, False
    while g.trial == N:
        lost, rounds = _round(g, dt), rounds + 1
    assert lost is not win and rounds <= 6
    assert g.ad[N]["win"] is win and g.refused(N) is not win
    assert g.ad[N]["probe_rounds"] == rounds
    assert (g.ad[N]["capture_rounds"], g.ad[N]["steady_rounds"]) == (captures + 1, rounds)
    assert g.ad[N]["spec_s"] == dt and g.ad[N]["t_spec"] == pytest.approx(dt)


def test_captures_do_not_cut_a_close_probe_short():
    g = _gate()
    _captures(g, AdaptGate.CAP_TRIES - 2)
    _round(g, CLOSE_WIN)
    rounds = 0
    while g.trial == N:
        _round(g, CLOSE_WIN)
        rounds += 1
    assert 8 < rounds <= AdaptGate.TRIES and g.ad[N]["probe_rounds"] == rounds and g.ad[N]["win"] is True


@pytest.mark.parametrize("settled_first", [False, True])
def test_endless_captures_end_the_probe_without_a_verdict(settled_first):
    g = _gate()
    if settled_first:
        _captures(g, 1)
        _round(g, 1.0)
    for _ in range(AdaptGate.CAP_TRIES - (2 if settled_first else 0) - 1):
        _captures(g, 1)
        assert g.trial == N
    _captures(g, 1)
    assert g.trial is None and g.ad[N]["probed"] and g.ad[N].get("win") is None
    assert g.ad[N]["spent"] > 0 and g.skip(N)              # charged as a probe: not due again at once


def test_a_new_probe_gets_the_whole_capture_allowance():
    g = _gate()
    _captures(g, AdaptGate.CAP_TRIES)
    for _ in range(10000):                                 # plain rounds until the next probe is due
        if not g.skip(N):
            break
        g.ran(N, PLAIN)
    assert g.trial == N and g.ad[N]["cap_tried"] == 0


@pytest.mark.parametrize("n", [1, N])
def test_gate_off_never_refuses(monkeypatch, n):
    monkeypatch.setenv("KYOJIN_SPEC_GATE", "0")
    g = AdaptGate(clock=lambda: 0.0)
    for _ in range(3):
        g.ran(n, PLAIN)
    asked = []
    for i in range(4 * AdaptGate.CAP_TRIES):
        assert not g.skip(n) and g.decide(n, 8, PLAIN)
        assert not _round(g, LOSS * 10, steady=i % 5 != 0, n=n, shorten=lambda: asked.append(1))
        g.ran(n, PLAIN)
    ad = g.ad[n]
    assert ad.get("win") is None and not ad.get("probed") and ad["cool"] == 0 and not asked
    assert g.pays(n) and not g.refused(n) and g.keeps(n)
    assert g.won(n) and g.open(n)
    assert ad["steady_rounds"] and ad["capture_rounds"] and ad["spec_s"] == LOSS * 10 
    assert ad["plain_s"] == PLAIN
    assert ad["t_spec"] == pytest.approx(LOSS * 10)


def test_gate_off_overrides_an_earlier_refusal(monkeypatch):
    g = _gate()
    while not _round(g, LOSS):
        pass
    assert g.skip(N) and g.refused(N) and not g.pays(N)
    lone = AdaptGate(clock=lambda: 0.0)
    lone._rec(1).update(win=False, probed=True, t_plain=PLAIN)
    monkeypatch.setenv("KYOJIN_SPEC_GATE", "0")
    assert not g.skip(N) and g.pays(N) and not g.refused(N)
    assert not lone.skip(1) and lone.decide(1, 8)


def test_stats_separate_captures_from_steady_rounds():
    pytest.importorskip("torch")
    from kyojin_core.server.batch_engine import batch_spec_cost
    g = _gate()
    _captures(g, 3)
    for dt in (1.0, WIN, WIN):
        _round(g, dt)
    s = batch_spec_cost(g.ad)[str(N)]
    assert (s["capture_rounds"], s["steady_rounds"], s["last_spec_ms"], s["last_plain_ms"]) == (4, 2, 40.0, 30.0)


def test_cap_tried_persists_across_shorten():
    g = _gate()
    _captures(g, AdaptGate.CAP_TRIES - 2)
    _round(g, 1.0)
    _round(g, LOSS)
    assert not _round(g, LOSS, shorten=lambda: True)
    assert g.trial == N and g.ad[N]["cap_tried"] == AdaptGate.CAP_TRIES - 1
    _captures(g, 1)
    assert g.trial is None and g.ad[N]["probed"]


def test_gate_off_forces_reread_on_long_uncovered_hit(monkeypatch):
    pytest.importorskip("torch")
    from types import SimpleNamespace
    from kyojin_core.server.batch_engine import BatchGraphEngine

    def _eng(gate_on):
        eng = BatchGraphEngine.__new__(BatchGraphEngine)
        eng.nslots, eng.act, eng.q, eng.sid = 4, {}, [], 0
        eng.rates = {"prefill": 1000.0, "spec": 10.0, "plain": 10.0, "gen": 200.0}
        eng._bs_gates = {"adapt": AdaptGate(clock=lambda: 0.0)}
        eng._batch_spec_ready = lambda: True
        eng._company = lambda: False
        eng._cold_room = lambda: False
        eng._feed = lambda s: list(s.ids)
        eng._rf_said = True
        gs = SimpleNamespace(drafts=True, dr=SimpleNamespace(reuse_refusal=None))
        eng.pool = SimpleNamespace(sess={0: {}}, decoder=lambda sid: gs, can_spec_prefix=lambda sid, ids, c: False)
        return eng

    s = SimpleNamespace(ids=list(range(65536)), max_new=200)
    monkeypatch.setenv("KYOJIN_SPEC_GATE", "1")
    e_on = _eng(True)
    assert e_on._hit_drafter_ok((0, 65536), s, None) is True
    assert e_on._reread(s, 65536) is False
    monkeypatch.setenv("KYOJIN_SPEC_GATE", "0")
    e_off = _eng(False)
    assert e_off._hit_drafter_ok((0, 65536), s, None) is False
    assert e_off._reread(s, 65536) is True
