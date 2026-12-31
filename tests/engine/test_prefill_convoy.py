"""Prefill admission: bounded cold prefills, warm turns first, cancelled lanes dropped."""
import threading

from kyojin_core.engine.scheduler import PF_WARM_ROWS, PrefillShareGate, bound_cold_prefills
from kyojin_core.engine.tick import Tick


def _pick(g, pres, dec):
    t = Tick()
    t._pf_gate = g
    return t._prefill_lanes(pres, dec)


class _Ln:
    def __init__(self, n, off=0, cancelled=False):
        self.s = type("S", (), {"ids": list(range(n)), "handle": type("H", (), {"cancelled": threading.Event()})()})()
        self.off = off
        if cancelled:
            self.s.handle.cancelled.set()


def test_cold_prefills_bounded_and_shortest_first():
    cold = [_Ln(90_000 - i) for i in range(11)]
    out = bound_cold_prefills(cold)
    assert len(out) == 2 and out[0] is cold[-1]


def test_warm_turn_not_starved_behind_cold():
    cold = [_Ln(90_000) for _ in range(5)]
    warm = [_Ln(200_000, off=200_000 - 500), _Ln(PF_WARM_ROWS)]
    out = bound_cold_prefills(cold + warm)
    assert out[:2] == [warm[0], warm[1]] and len(out) == 4


def test_cancelled_lane_dropped_from_gate():
    dead, live = _Ln(1000, cancelled=True), _Ln(90_000)
    g = PrefillShareGate(pf_share=0.8)
    assert _pick(g, [dead, live], []) == [live]
    assert g.gate([dead], []) == []


def test_the_one_tick_applies_the_bound_on_every_engine():
    cold = [_Ln(90_000 - i) for i in range(4)]
    warm = _Ln(100)
    t = Tick()
    assert t._prefill_lanes(cold + [warm], []) == [warm]                 # lone path: the short turn, not the oldest paste
    t._next_cut, t._feed = lambda ln: 0, lambda s: s.ids
    packed = t._pack_prefills(cold + [warm], 500_000)                    # mixed path: the warm turn + PF_COLD (2) cold prompts
    assert [ln for ln, _, _ in packed] == [warm, cold[3], cold[2]]
