# SPDX-License-Identifier: MIT
"""Two users below batch_min(): a lone lane that does not draft batches at once; a drafting one only when two batched lanes are measured
at least as fast as its own run, or once the queued one has waited handover.WAIT_MAX_S. KYOJIN_BATCH_MIN set: the count alone."""
import threading
import time
from types import SimpleNamespace

import pytest

torch = pytest.importorskip("torch")
from kyojin_core.engine import handover as H  # noqa: E402
from kyojin_core.server.engine import Engine  # noqa: E402
from tests.server.test_batch_engine import BPool, _keep_two, body, serve, text  # noqa: E402,F401
from tests.server.test_graph_engine import call, ref_text  # noqa: E402


class Clock:
    t = 0.0

    def __call__(self):
        return self.t


class Eng(Engine):
    def __init__(self, drafting, queued=1, slots=4):
        self._init_admission()
        self.nslots, self.drafting = slots, drafting
        self.clock = Clock()
        self.rate2u = H.Handover(self.clock)
        self.q.extend(SimpleNamespace(t_submit=0.0) for _ in range(queued))

    def _lone_drafts(self):
        return self.drafting


def lone(e, tok_s, tokens=64):
    e.rate2u.lone_reset()
    e.rate2u.lone_round(4)                                           # starts the clock, not counted
    for _ in range(tokens // 4):
        e.clock.t += 4 / tok_s
        e.rate2u.lone_round(4)


def pair(e, tok_s, rounds=H.PAIR_SKIP + H.PAIR_MIN):
    for _ in range(rounds):
        e.rate2u.pair_round(2, 2 / tok_s)


@pytest.fixture(autouse=True)
def _unset(monkeypatch):
    monkeypatch.delenv("KYOJIN_BATCH_MIN", raising=False)


def test_plain_lone_lane_hands_over_at_two_users():
    assert Eng(False)._company()
    assert not Eng(False, queued=0)._company()
    assert not Eng(False, slots=1)._company()


@pytest.mark.parametrize("pair_tok_s, company", [(55.1, True), (43.1, True), (30.0, False)])
def test_drafting_lone_lane_follows_the_measured_rates(pair_tok_s, company):
    e = Eng(True)
    lone(e, 43.0)
    pair(e, pair_tok_s)
    assert e._company() is company


def test_unmeasured_pair_is_probed_once_the_lone_rate_is_known():
    e = Eng(True)
    assert not e._company()                                            # nothing measured: the run goes on
    lone(e, 100.0, tokens=H.LONE_MIN_TOK - 4)
    assert not e._company()                                            # too few tokens
    lone(e, 100.0)
    assert e._company()
    pair(e, 80.0, rounds=H.PAIR_SKIP + H.PAIR_MIN - 1)
    assert e._company()                                                # still probing
    pair(e, 80.0, rounds=1)
    assert not e._company()
    e.rate2u.clear()
    assert e.rate2u.pair_tok_s is None and e.rate2u.lone_tok_s is None


@pytest.mark.parametrize("measured", [True, False])
def test_a_queued_request_does_not_wait_for_the_whole_reply(measured):
    """the rates say keep drafting (or say nothing yet): past the bound the lone run hands over all the same"""
    e = Eng(True)
    if measured:
        lone(e, 40.0)
        pair(e, 30.0)
    e.q[0].t_submit = e.clock.t
    assert not e._company()
    e.clock.t += H.WAIT_MAX_S - 0.1
    assert not e._company()
    e.clock.t += 0.2
    assert e._company()
    e.q.clear()                                                        # cancelled while it waited: nobody to hand over to
    assert not e._company()


def test_the_env_count_is_not_overridden_by_the_wait(monkeypatch):
    monkeypatch.setenv("KYOJIN_BATCH_MIN", "3")
    e = Eng(True)
    e.clock.t += 100 * H.WAIT_MAX_S
    assert not e._company()


def test_graph_capture_rounds_are_not_measured():
    e = Eng(True)
    pair(e, 1.0, rounds=H.PAIR_SKIP)
    pair(e, 80.0, rounds=H.PAIR_MIN)
    assert e.rate2u.pair_tok_s == pytest.approx(80.0)


def test_three_users_batch_whatever_the_rates():
    e = Eng(True, queued=2)
    lone(e, 500.0)
    pair(e, 10.0)
    assert e._company()


@pytest.mark.parametrize("value, queued, company", [("2", 1, True), ("3", 1, False), ("3", 2, True), ("4", 2, False), ("1", 0, True)])
def test_env_override_is_the_count_alone(monkeypatch, value, queued, company):
    monkeypatch.setenv("KYOJIN_BATCH_MIN", value)
    for drafting in (False, True):
        e = Eng(drafting, queued=queued)
        lone(e, 43.0)
        pair(e, 500.0 if not company else 1.0)                          # rates that would say the opposite
        assert e._company() is company


def test_wave_engine_count_is_untouched():
    e = Eng(True)
    e.company_min = 2
    assert e._company()


@pytest.mark.parametrize("pair_tok_s, wait_max_s, batched", [(1e9, 600.0, True), (1e-9, 600.0, False), (1e-9, 0.0, True)])
def test_served_drafting_lane_and_a_second_request(serve, monkeypatch, pair_tok_s, wait_max_s, batched):
    """through HTTP: b arrives while a drafts alone; the pair rate decides whether a hands over or b waits, and past the wait bound a hands
    over whatever the rate. Same text either way."""
    from kyojin_core.spec.graph_spec import GraphSpec
    monkeypatch.setenv("KYOJIN_SPEC", "1")
    monkeypatch.setattr(H, "LONE_MIN_TOK", 4)
    monkeypatch.setattr(H, "WAIT_MAX_S", wait_max_s)
    eng, url = serve(4, delay=0.004)
    monkeypatch.setattr(H.Handover, "pair_tok_s", property(lambda self: pair_tok_s))
    started, queued, seen, got, running = threading.Event(), threading.Event(), [0], {}, []
    inner = GraphSpec.resume

    def gated(self, hist, n_new, *a, emit=None, **k):
        def em(toks):
            seen[0] += len(toks)
            if not queued.is_set() and seen[0] >= 12:
                started.set()
                queued.wait(10)
            return emit(toks)
        return inner(self, hist, n_new, *a, emit=em, **k)
    monkeypatch.setattr(GraphSpec, "resume", gated)

    def one(k, c, n):
        got[k] = text(call(url + "/v1/chat/completions", body(c, n))[1])
        running.append(k)
    a = threading.Thread(target=one, args=("a", "go", 60))
    a.start()
    assert started.wait(20), dict(eng.stats)
    b = threading.Thread(target=one, args=("b", "xyz", 8))
    b.start()
    for _ in range(4000):
        if eng.q:
            break
        time.sleep(0.001)
    queued.set()
    a.join(30)
    b.join(30)
    assert got["a"] == ref_text("go\nA:", 60) and got["b"] == ref_text("xyz\nA:", 8)
    assert bool(eng.pool.batches and max(eng.pool.batches) > 1) is batched
    assert running[0] == ("b" if batched else "a")
