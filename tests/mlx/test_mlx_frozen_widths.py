"""KYOJIN_SPEC_POLICY_FROZEN: the MLX calibration prices every verify width 1..depth+1 from a warm timed pass of its own (MlxEngine.
_time_spec_widths), not only the widths its rounds happened to pick, once and sometimes cold (Mac glm: rows 1 / 2 / 8 measured, verify(2) 0.58 <
verify(1) 1.0, rows 3..7 the line to a cold row 8 -> the controller kept depth 1 and glm edit fell from x1.74 to x1.35)."""
import types

import pytest

from kyojin_core.spec.policy import CostModel


class _Clock:
    now = 0.0

    def perf_counter(self):
        return self.now


class _Ver:
    def __init__(self, log, clock):
        self.log, self.clock, self.first, self.rows = log, clock, set(), []

    def spec_verify_bc(self, _x, rows):
        T = len(rows[0])
        self.log.append(T)
        self.rows.append(list(rows[0]))
        cold = T not in self.first
        self.first.add(T)
        spike = 5.0 if len(self.log) % 7 == 0 else 1.0                          # an occasional slow pass (a pause): the median ignores it
        self.clock.now += (0.010 + 0.002 * (T - 1)) * (8.0 if cold else spike)  # plain + 20 % per extra row; the first pass traces

    def commit(self, keep):
        pass


class _Dr:
    needs_taps = False

    def __init__(self, clock=None):
        self.clock = clock

    def propose(self, k):
        if self.clock is not None:
            self.clock.now += 0.001 + 0.0005 * (k - 1)                # draft: fill 1 ms + 0.5 ms per further token

    def push(self, toks):
        pass


def _engine(monkeypatch, depth=3, fed=200, ctx=4096):
    mx = pytest.importorskip("mlx.core")
    monkeypatch.setattr(mx, "synchronize", lambda *a, **k: None)        # CPU test: no device queue to drain
    from kyojin_core.server import mlx_engine
    from kyojin_core.spec import stepper_spec
    from kyojin_core.server.mlx_engine import MlxEngine
    clock, log = _Clock(), []
    monkeypatch.setattr(mlx_engine, "time", clock)
    monkeypatch.setattr(stepper_spec, "time", clock)
    eng = types.SimpleNamespace(runtime_key="mlx", drafter=_Dr(clock), spec_depth=depth, st=types.SimpleNamespace(ex=object()), fed=[7] * fed, ctx=ctx,
                                spec_cost=CostModel())
    ver = _Ver(log, clock)
    eng._verifier = lambda on_taps=None, count=None: ver
    eng.warm_ids = list(range(100, 160))
    eng.ver = ver
    return MlxEngine._time_spec_widths, eng, log


def test_every_width_timed_warm(monkeypatch):
    tw, eng, log = _engine(monkeypatch)
    sec = tw(eng)
    assert [round(1e3 * sec[T][0], 6) for T in (1, 2, 3, 4)] == [10.0, 12.0, 14.0, 16.0]   # verify; the trace pass is not counted
    assert [round(1e3 * sec[T][1], 6) for T in (1, 2, 3, 4)] == [0.0, 1.0, 1.5, 2.0]       # the draft of T - 1 tokens, timed apart
    assert log == [T for T in (1, 2, 3, 4) for _ in range(6)]           # 1 trace pass + 5 timed, per width


def test_rows_are_distinct_warm_text_tokens(monkeypatch):
    """a row repeated T times routes every row of an MoE to the same experts (Mac ds41: 4-13 % under a real round)"""
    tw, eng, _ = _engine(monkeypatch)
    tw(eng)
    wide = [r for r in eng.ver.rows if len(r) == 4]
    assert all(len(set(r)) == 4 and set(r) <= set(eng.warm_ids) for r in wide)
    assert len({tuple(r) for r in wide}) > 1                            # a different window each pass


def test_frozen_table_from_widths_is_monotone(monkeypatch):
    """glm-like calibration rounds (rows 1, 2 and a cold 8 measured) then the widths pass: the frozen table follows the warm passes"""
    tw, eng, _ = _engine(monkeypatch, depth=7)
    c = eng.spec_cost
    for _ in range(3):
        c.obs_verify(1, 17.0)                                           # rounds of the warm text: row 1 slower than row 2 (glm 1.0 vs 0.58)
        c.obs_verify(2, 10.0)
    c.obs_verify(8, 60.0)                                               # a cold first pass of width 8
    for T, (s, _) in tw(eng).items():
        c.v[T] = 1e3 * s
    t = c.freeze()["verify"]
    assert [t[str(r)] for r in range(1, 9)] == [1.0, 1.2, 1.4, 1.6, 1.8, 2.0, 2.2, 2.4]


def test_nothing_to_verify_or_no_room(monkeypatch):
    tw, eng, log = _engine(monkeypatch, fed=0)
    assert tw(eng) == {} and log == []
    tw, eng, log = _engine(monkeypatch, depth=7, fed=4000, ctx=4096)
    assert tw(eng) == {} and log == []                                  # the passes would run past the context
