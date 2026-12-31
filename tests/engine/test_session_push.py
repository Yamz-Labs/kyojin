# SPDX-License-Identifier: MIT
"""Session.push: the one stop rule of every engine (engine.Engine, GraphEngine, BatchGraphEngine, MlxEngine, the MLX batch lanes)."""
from kyojin_core.engine.request import Handle, Session
from kyojin_core.server.api import Sampling


class _Eng:
    def wake(self):
        pass


def _s(max_new=3, stop=(9,), ids=(1, 2, 3)):
    s = Session(0, list(ids), max_new, Sampling(), frozenset(stop), Handle(_Eng()))
    s.handle.session = s
    return s


def _events(s):
    out = []
    while not s.handle.events.empty():
        out.append(s.handle.events.get_nowait())
    return out


def test_emits_until_length():
    s = _s(max_new=3)
    assert [s.push(t) for t in (5, 6, 7)] == [None, None, "length"]
    assert s.out == [5, 6, 7] and s.n_gen == 3 and _events(s) == [("tok", 5), ("tok", 6), ("tok", 7)]
    assert s.push(8) == "length" and s.n_gen == 3                      # nothing past max_new


def test_stop_and_bad_ids_are_not_emitted():
    s = _s()
    assert s.push(9) == "stop" and s.n_gen == 0 and _events(s) == []
    assert s.push(4, bad_ids=frozenset({4})) == "stop" and s.out == []


def test_cancel_wins_and_max_new_zero():
    s = _s()
    s.handle.cancel()
    assert s.push(5) == "cancelled" and s.out == []
    assert _s(max_new=0).push(5) == "length"


def test_context_end_is_length():
    s = _s(max_new=10, ids=(1, 2, 3))
    assert s.push(5, ctx=5) is None and s.push(6, ctx=5) == "length" and s.n_gen == 2


def test_gap_and_first_token_time():
    s = _s(max_new=5)
    s.push(5)
    assert s.t_first > 0 and s.gap == 0.0
    s.t_last -= 1.0                                                    # an engine moves t_last to leave a pause out
    s.push(6)
    assert s.gap >= 1.0
