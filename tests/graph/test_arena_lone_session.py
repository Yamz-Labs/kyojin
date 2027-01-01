"""a session alone that holds no arena slot keeps its own state and captured graphs: no adoption at the end of its prompt, no arena verify round"""
import collections
import types

import pytest

pytest.importorskip("torch")

from kyojin_core.graph.sessions import SessionPool  # noqa: E402
from kyojin_core.server.batch_engine import BatchGraphEngine  # noqa: E402


def _pool(views=()):
    pool = SessionPool.__new__(SessionPool)
    pool.asked = []
    pool.__dict__.update(max_sessions=9, sess={s: {"ex": object()} for s in (1, 2)}, _arena=types.SimpleNamespace(views={s: {} for s in views}))
    pool.arena_get = lambda sids: pool.asked.append(list(sids))
    return pool


def _engine(monkeypatch, pool, act=(1,), q=()):
    monkeypatch.setenv("KYOJIN_SLOT_ARENA", "1")
    eng = BatchGraphEngine.__new__(BatchGraphEngine)
    eng.pool, eng.nslots = pool, 8
    eng.act, eng.q = {s: None for s in act}, collections.deque(q)
    eng._feed = lambda s: [0] * 4
    return eng


def _prompt_end():
    return types.SimpleNamespace(sid=1, s=None, off=0), [0] * 4


def test_outside_is_one_row_without_a_slot():
    assert _pool().arena_outside([1]) is True
    assert _pool(views=[1]).arena_outside([1]) is False
    assert _pool().arena_outside([1, 2]) is False


def test_lone_prompt_does_not_join_the_arena(monkeypatch):
    pool = _pool()
    _engine(monkeypatch, pool)._arena_early(*_prompt_end())
    assert pool.asked == []


def test_prompt_with_company_joins_the_arena(monkeypatch):
    for kw in ({"act": (1, 2)}, {"q": ["waiting"]}):
        pool = _pool()
        _engine(monkeypatch, pool, **kw)._arena_early(*_prompt_end())
        assert pool.asked == [[1]]


def test_lone_verify_round_stays_on_the_session_graphs(monkeypatch):
    pool = _pool()
    assert _engine(monkeypatch, pool)._arena_bs([object()], [1], 4, 3) is None
    assert pool.asked == []


def test_warm_wave_hands_the_solo_session_back(monkeypatch):
    from kyojin_core.graph.arena import SlotArena

    class T:
        def clone(self):
            return T()

    view, own = T(), T()
    ar = SlotArena.__new__(SlotArena)
    ar.views, ar.slot, ar.free, ar.stores = {1: {"n": {"k": view, "other": T()}}}, {1: 0}, [], {}
    state = {"n": {"k": view, "other": own}}
    warmed = []
    pool = _pool()
    gs = types.SimpleNamespace(drafts=True, warmup=lambda ids, extra=None: warmed.append("graphs"))
    pool.__dict__.update(_arena=ar, sess={1: {"ex": types.SimpleNamespace(state=state), "gspec": gs}})
    pool.stream = lambda sid, ids, n: warmed.append("stream")
    eng = _engine(monkeypatch, pool)
    eng.sid, eng.warm_ids, eng.reserve_ahead, eng._forget_costs = 1, [1, 2], 0, lambda: None
    eng._arena_hand_back()
    assert state["n"]["k"] is not view and state["n"]["other"] is own          # a view is copied out, a replaced tensor is left alone
    assert ar.views == {} and ar.free == [0] and warmed == ["graphs", "stream"]


def test_a_warm_up_reply_teaches_the_pass_prices_nothing(monkeypatch):
    from kyojin_core.spec.policy import CostModel

    pool = _pool()
    cost = pool.__dict__["_pass_cost"] = CostModel()
    cost.seed({1: 0.021, 4: 0.022, 16: 0.024})                                  # what the warm-up timed
    was = cost.to_dict()
    pool.stream = lambda sid, ids, n: cost.obs_verify(16, 36.0)                 # the first drafted pass of a server: cold
    eng = _engine(monkeypatch, pool)
    eng.sid, eng.warm_ids = 1, [1, 2]
    eng._warm_reply()
    assert cost.to_dict() == was and cost.seeded == {1, 4, 16}
    assert pool.__dict__["_pass_cost"] is cost                                  # the decoders hold this object


def test_a_drafting_pool_keeps_plain_arena_when_spec_rounds_are_off(monkeypatch):
    from kyojin_core.graph import arena

    class Ar:
        max_pos = None
        S = 3

        def __init__(self, *a):
            self.off_why = None
            self.rows = None

        def why_not(self, be, ex):
            return None

        def rows_refusal(self, rows):
            return None

        def plan(self, ex, rows):
            self.rows = rows
            return True

    monkeypatch.setattr(arena, "enabled", lambda: True)
    monkeypatch.setattr(arena, "spec_enabled", lambda: False)
    monkeypatch.setattr(arena, "SlotArena", Ar)
    pool = SessionPool.__new__(SessionPool)
    pool.__dict__.update(g=None, be=None, dev="cpu", max_sessions=3, max_ctx=64, sess={1: {"ex": object()}}, arena_rows=None,
                         spec_head=(lambda: types.SimpleNamespace(depth=3), []))
    ar = pool.arena_get([1])
    assert ar is not None and ar.off_why is None and ar.rows == 1 and pool.arena_rows is None
