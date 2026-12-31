"""Lone cold resume (GraphSpec.resume, fed=False): lanes that decoded plain leave one survivor whose draft head missed rows. A head with
`cold_resume` restarts on the row read next (head row 0 = that row) and drafts again; one without keeps the lane's own rounds. CPU."""
import threading
from types import SimpleNamespace

import pytest

torch = pytest.importorskip("torch")
from kyojin_core.engine import lone  # noqa: E402
from kyojin_core.spec.breakeven import BreakEvenPrior  # noqa: E402
from tests.spec.test_graph_mtp_resume import Toy  # noqa: E402
from tests.spec.test_spec_cold_resume import world  # noqa: E402,F401
from tests.spec.test_spec_controller import plain  # noqa: E402

PROMPT = [(5 * i + 1) % 61 for i in range(30)]


def _hist():
    return PROMPT + plain(PROMPT, 1)


def test_unfed_head_is_cold_resumed_at_the_next_row_and_drafts(world):
    ex, mk = world
    gs = mk(Toy())
    gs.dr.reset([9, 9, 9])                                             # rows of an earlier request: none may survive
    hist = _hist()
    out = gs.resume(hist, 96, fed=False)
    assert out == plain(PROMPT, 96)                                    # token-identical to plain decode
    assert gs._hb == gs.dr.hb == len(hist) - 1 and gs.cold_n == 1
    assert min(ex.p0) == len(hist) - 1                                 # the trunk reads nothing again
    assert gs.drafted > 0
    hb, seen, kv = gs._hb, hist[:-1] + out, gs.dr.ex.state["kv"]
    assert gs.dr.ids == seen[hb:hb + len(gs.dr.ids)]                   # head row j is text row hb + j
    n = gs.dr.mv
    assert n > 8
    assert kv["kk"][0, :n, 0].tolist() == [float(t) for t in seen[hb:hb + n]]          # pair j: token of row hb + j ..
    assert kv["vv"][0, :n, 0].tolist() == [0.0] + [float((seen[p] * 3 + p) % 13) for p in range(hb, hb + n - 1)]   # .. with the tap of row hb + j - 1


def test_cold_resume_drops_the_gate_verdict_kept_by_the_decoder(world):
    ex, mk = world
    gs = mk(Toy())
    gs._be_prior = stale = BreakEvenPrior()
    gs.resume(_hist(), 8, fed=False)
    assert gs._be_prior is not stale


def test_fed_head_keeps_its_frame_and_gate_history(world):
    ex, mk = world
    gs = mk(Toy())
    hist = _hist()
    gs.dr.reset(hist)
    gs._be_prior = kept = BreakEvenPrior()
    gs.resume(hist, 4, fed=True)
    assert gs.cold_n == 0 and gs._hb == 0 and gs._be_prior is kept


def test_head_without_cold_resume_stays_on_the_lane(world):
    ex, mk = world

    class NoCold(Toy):
        cold_resume = None

    gs = mk(NoCold())
    assert gs.resume(_hist(), 8, fed=False) is None
    assert gs.cold_n == 0 and ex.p0 == []


def test_head_that_resumes_cold_by_itself_is_not_shifted(world):
    ex, mk = world

    class Keys(Toy):
        resumes_cold = True

    gs = mk(Keys())
    hist = _hist()
    assert gs.resume(hist, 8, fed=False) == plain(PROMPT, 8)
    assert gs.cold_n == 0 and gs._hb == 0


@pytest.mark.parametrize("company", [False, True])
def test_lane_takes_the_heads_frame_when_company_returns(monkeypatch, company):
    dr = SimpleNamespace(slot_head=True, hb=0)

    class Spec:
        drafts, acc, drafted, vrounds, pstats, _hb = True, 0, 0, 0, {}, 0

        def resume(self, hist, n_new, **kw):
            assert kw["fed"] is False
            self.dr.hb = len(hist) - 1
            return []

    gs = Spec()
    gs.dr = dr
    s = SimpleNamespace(vl=False, rope=None, out=[1], n_gen=1, reason=None, stop_ids=(), sid=7, handle=SimpleNamespace(cancelled=threading.Event()))
    sl = SimpleNamespace(s=s, sid=1, dr=None, hb=0, pick=None, nxt=None)
    eng = SimpleNamespace(act={1: sl}, stats={}, rate2u=SimpleNamespace(lone_reset=lambda: None, lone_round=lambda n: None),
                          pool=SimpleNamespace(sess={1: {"gspec": gs, "pos": 3}}, max_ctx=100, _batch_spec_ok=lambda: True),
                          _company=lambda: False, _feed=lambda s: [2, 3, 4], _drop_batch_graphs=lambda sid: None, _note_spec=lambda st: None,
                          _disarm=lambda sid: None, _leave=lambda *a, **kw: None, reserve_ahead=None,
                          _plan_ctx=0)
    monkeypatch.setattr(lone, "tokens_left", lambda s: 4)
    assert lone.resume_session(eng, [sl])
    assert sl.dr is dr and sl.hb == 3 and sl.nxt == 1
