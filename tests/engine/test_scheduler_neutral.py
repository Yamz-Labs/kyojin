# SPDX-License-Identifier: MIT
"""Contract & unit tests for the framework-neutral `kyojin_core.engine.scheduler`."""
from __future__ import annotations

import ast
import inspect
import collections
import pathlib
import subprocess
import sys
import threading
from types import SimpleNamespace

import pytest

from kyojin_core.engine import lane_ops, scheduler as S
from kyojin_core.engine.tick import Tick
from kyojin_core.engine.stepper import Stepper


def _make_req(ids, *, max_new=8, cuts=(), cached=0, rope=None, cancelled=False):
    ev = threading.Event()
    if cancelled:
        ev.set()
    return SimpleNamespace(
        ids=list(ids),
        max_new=max_new,
        cuts=tuple(cuts),
        cached=cached,
        rope=rope,
        handle=SimpleNamespace(cancelled=ev),
    )


def test_scheduler_zero_framework_imports_runtime_and_ast():
    # 1. Runtime check in clean subprocess
    root = str(pathlib.Path(__file__).resolve().parents[2])
    code = (
        f"import sys; sys.path.insert(0, {root!r})\n"
        "import kyojin_core.engine.scheduler\n"
        "bad = [m for m in sys.modules if m.split('.')[0] in ('torch', 'mlx', 'mlx_lm')]\n"
        "assert not bad, bad\n"
    )
    r = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True)
    assert r.returncode == 0, r.stderr[-400:]

    # 2. AST check: zero torch/mlx imports anywhere in the file (even inside functions)
    src = pathlib.Path(S.__file__).read_text(encoding="utf-8")
    tree = ast.parse(src)
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                root = alias.name.split(".")[0]
                assert root not in ("torch", "mlx", "mlx_lm", "numpy"), f"Forbidden import: {alias.name}"
        elif isinstance(node, ast.ImportFrom) and node.module:
            root = node.module.split(".")[0]
            assert root not in ("torch", "mlx", "mlx_lm", "numpy"), f"Forbidden import from: {node.module}"
    assert 'framework == "mlx"' not in src and "framework == 'mlx'" not in src
    assert 'framework == "torch"' not in src and "framework == 'torch'" not in src


def _pick(g, pres, dec):
    """the lane choice every engine runs: engine.tick over its PrefillShareGate"""
    t = Tick()
    t._pf_gate = g
    return t._prefill_lanes(pres, dec)


@pytest.mark.parametrize("engine", ["kyojin_core.server.batch_engine:BatchGraphEngine", "kyojin_core.server.mlx_batch:Wave"])
def test_same_events_same_prefill_decisions_on_every_engine(engine):
    """one scripted event list (lone slice beside a decoder, the debt, its pay-back, no decoder) through each engine class's methods"""
    mod, name = engine.split(":")
    cls = getattr(pytest.importorskip(mod), name)
    host = SimpleNamespace(_pf_gate=S.PrefillShareGate(pf_share=0.8), _gate_facts=dict)
    host._gate_prefills = cls._gate_prefills.__get__(host)
    assert cls._prefill_lanes is Tick._prefill_lanes or "super()._prefill_lanes" in inspect.getsource(cls._prefill_lanes)
    lane = SimpleNamespace(pos=0, off=0, s=_make_req(list(range(100))))
    dec = [SimpleNamespace(pos=10, off=10, s=_make_req([1, 2, 3]))]
    got = []
    for decoders, dt in ((dec, 1.0), (dec, 0.1), (dec, 1.0), (dec, 1.0), ([], 1.0)):
        host._pf_gate.begin_tick()
        got.append(bool(Tick._prefill_lanes(host, [lane], decoders)))
        host._pf_gate.end_tick(dt)
    assert got == [True, False, False, True, True]


def test_prefill_share_gate_debt():
    g = S.PrefillShareGate(pf_share=0.8)
    l1 = SimpleNamespace(pos=0, s=_make_req(list(range(100))))
    l2 = SimpleNamespace(pos=0, s=_make_req(list(range(200, 300))))
    dec = [SimpleNamespace(pos=10, s=_make_req([1, 2, 3]))]

    # With decoders active, one lane reads and pf_ran is marked
    g.begin_tick()
    assert _pick(g, [l1, l2], dec) == [l1]
    assert g.pf_ran is True
    g.end_tick(1.0)
    assert g.pf_debt == pytest.approx(0.2)

    # While debt > 0 and decoders active, prefill is gated off
    g.begin_tick()
    assert _pick(g, [l1, l2], dec) == []
    assert g.pf_ran is False
    g.end_tick(0.5)
    assert g.pf_debt == pytest.approx(0.0)

    # With no decoders the debt resets; still one lane, pf_ran stays False
    g.pf_debt = 5.0
    assert _pick(g, [l1, l2], []) == [l1]
    assert g.pf_debt == 0.0 and g.pf_ran is False


def test_srpt_orders_by_rows_left_with_aging():
    """srpt: a cached continuation (few rows left, ln.pf_hit) goes before a cold long prompt admitted earlier; aging lets a
    long prompt that waited long enough go first; the gate and the pool packer use the same order"""
    cold = SimpleNamespace(pos=0, s=SimpleNamespace(ids=list(range(80000)), t_submit=100.0))
    warm = SimpleNamespace(pos=0, pf_hit=75000, s=SimpleNamespace(ids=list(range(80000)), t_submit=105.0))
    pool = SimpleNamespace(off=1000, s=SimpleNamespace(ids=list(range(4000)), t_submit=105.0))
    assert S.prompt_rows_left(warm) == 5000 and S.prompt_rows_left(pool) == 3000
    assert S.order_prefills([cold, warm, pool], now=110.0) == [pool, warm, cold]
    late = SimpleNamespace(pos=0, s=SimpleNamespace(ids=list(range(5000)), t_submit=149.0))
    assert S.order_prefills([cold, late], now=150.0)[0] is late              # relative aging: 5K agent stays ahead of 80K after 50 s
    fresh_short = SimpleNamespace(pos=0, s=SimpleNamespace(ids=list(range(5000)), t_submit=699.0))
    assert S.order_prefills([cold, fresh_short], now=700.0)[0] is cold       # anti-starvation: after 600 s, 80K / 21 < 5000 fresh
    fresh_long = SimpleNamespace(pos=0, s=SimpleNamespace(ids=list(range(60000)), t_submit=150.0))
    assert S.order_prefills([cold, fresh_long], now=160.0)[0] is cold        # aged 60 s: 80K / 3 = 26.7K < 60K fresh
    g = S.PrefillShareGate(pf_share=0.8)
    g.begin_tick()
    assert _pick(g, [cold, warm], []) == [warm]


def test_coalesce_hold_marks_leader_and_holds_follower():
    shared = list(range(1, 200))
    leader_req = _make_req(shared + [999])
    follower_req = _make_req(shared + [888])
    leader = SimpleNamespace(s=leader_req, nxt=None, off=0, coal=0, coal_marked=False)
    stats: dict[str, int] = {}

    assert S.PrefillCuts._coalesce_hold(SimpleNamespace(act={1: leader}, stats=stats), follower_req) is True
    assert leader.coal == len(shared)
    assert stats["pc_coalesce_wait"] == 1

    # Once leader passes shared point, follower is no longer held
    leader.off = len(shared)
    assert S.PrefillCuts._coalesce_hold(SimpleNamespace(act={1: leader}, stats=stats), follower_req) is False


def _cuts_host(free=False, grain=1, **kw):
    h = S.PrefillCuts()
    h._marks_free, h._tap_grain = lambda: free, lambda: grain
    h.__dict__.update(kw)
    return h


def test_prefill_cuts_serve_the_wave_points_and_the_engine_marks_alike(monkeypatch):
    """the same snapshot points in -> the same slice end, whether they come from a lane's marks (engine) or its wanted points (MLX Wave)"""
    from kyojin_core.server.mlx_batch import Wave
    monkeypatch.setattr(S.sched, "pc_keep", lambda: 4)
    w = Wave.__new__(Wave)
    w.engine = SimpleNamespace(disk=None)
    for off, want in ((0, 64), (64, 128), (128, 250), (250, 0)):
        eng_lane = SimpleNamespace(s=_make_req(list(range(300)), cuts=(250,)), off=off, coal=128, coal_marked=False, marked=False, leads=[64])
        wave_lane = SimpleNamespace(s=eng_lane.s, off=off, pos=off, coal=0, coal_marked=True, marked=True, leads=[p for p in (64, 128, 250) if p > off])
        assert _cuts_host()._next_cut(eng_lane) == w._next_cut(wave_lane) == want
    assert w._next_cut(SimpleNamespace(s=eng_lane.s, off=250, pos=250, coal=0, coal_marked=True, marked=True, leads=[299])) == 299   # a disk row


def test_cut_and_mark_scheduling_helpers(monkeypatch):
    monkeypatch.setattr(S.sched, "pc_keep", lambda: 4)
    ln = SimpleNamespace(
        s=_make_req(list(range(300)), cuts=(250,)),
        off=0,
        coal=128,
        coal_marked=False,
        marked=False,
        leads=[64],
    )
    assert _cuts_host()._slot_cuts(ln, 0, None) == [64, 128, 250]
    assert _cuts_host()._next_cut(ln) == 64
    assert _cuts_host(free=True)._next_cut(ln) == 0
    assert _cuts_host(free=True, grain=64)._sub_cuts(ln, 0, 200) == [64, 128]

    marks, moved = [], []
    store = SimpleNamespace(mark=lambda ln, p, hn, lead: marks.append((p, lead)), shared_base=lambda ln: moved.append(True), arm=lambda ln, hn: marks.append("arm"))
    host = SimpleNamespace(lane_store_for=lambda ln: store)
    ln.off = 64
    lane_ops.mark_slice(host, ln, None, False)
    assert marks == [(64, True)] and not moved

    ln.off = 128
    lane_ops.mark_slice(host, ln, None, False)
    assert marks == [(64, True), (128, False)] and moved == [True] and ln.coal_marked

    ln.off = 250
    lane_ops.mark_slice(host, ln, None, True)
    assert marks[2:] == [(250, False), "arm"] and ln.marked


def test_a_slow_card_stops_at_a_mark_others_may_share(monkeypatch):
    """marks that need no split: one pass reads over them, but when PASS_ALONE_S of reading and more comes after one and nobody decodes, it ends there"""
    monkeypatch.setattr(S.sched, "pc_keep", lambda: 4)
    ln = SimpleNamespace(s=_make_req(list(range(300)), cuts=(290,)), off=0, nxt=None, coal=0, coal_marked=False, marked=False, leads=[64])
    gate, busy = S.LongReadGate(), []
    h = _cuts_host(free=True, _long_gate=gate, _feed=lambda s: s.ids, _lanes=lambda: [ln, *busy], _tap_reach=lambda: None)
    assert h._next_cut(ln) == 0                                        # no pass timed yet
    gate.learn_alone(100, S.PASS_ALONE_S)
    assert h._next_cut(ln) == 64
    busy.append(SimpleNamespace(nxt=5))
    assert h._next_cut(ln) == 0                                        # beside decoders a pass is that short by itself
    busy.clear()
    ln.off, ln.leads = 64, []
    assert h._next_cut(ln) == 0                                        # 10 rows after the prompt-end mark: in the same pass
    gate.learn_alone(1000, S.PASS_ALONE_S)
    ln.off, ln.leads = 0, [64]
    assert h._next_cut(ln) == 0                                        # a fast card reads on


def test_a_lane_that_plans_every_point_marks_them_and_skips_the_passed_ones():
    marks = []
    store = SimpleNamespace(mark=lambda ln, p, hn, lead: marks.append(p), arm=lambda ln, hn: None)
    host = SimpleNamespace(lane_store_for=lambda ln: store)
    ln = SimpleNamespace(s=_make_req(list(range(300)), cuts=(250,)), off=128, coal=0, coal_marked=True, marked=True, leads=[64, 128, 250])
    lane_ops.mark_slice(host, ln, None, False)
    assert marks == [128] and ln.leads == [250]
    ln.off = 250
    lane_ops.mark_slice(host, ln, None, True)
    assert marks == [128, 250]                                       # the turn cut once, as a planned point


def test_plan_ahead_slice_restores_offset():
    ln = SimpleNamespace(off=4, s=None)
    ids = list(range(20))
    h = _cuts_host(_feed=lambda s: ids, _mix_budget=lambda: 0, _prefill_end=lambda x, b: min(len(ids), x.off + 6))
    assert h._ahead(ln, 4) == [8, 9, 10, 11, 12, 13]
    assert ln.off == 4
    assert h._ahead(ln, 16) == []



def test_mlx_stepper_satisfies_neutral_stepper_protocol():
    from kyojin_core.backends.mlx_stepper import Stepper as MlxStepper

    st = MlxStepper.__new__(MlxStepper)
    st.n = 0
    st.chunk = 64
    st.ex = SimpleNamespace(state={})
    assert isinstance(st, Stepper)
    assert st.pos == 0 and st.cap == 0 and st.chunk == 64
