# SPDX-License-Identifier: MIT
"""Unit and neutrality tests for `LaneSet`, `EngineLifecycleMixin`, and `flag_refusals`."""
from __future__ import annotations

import ast
import collections
import pathlib
import subprocess
import sys
from types import SimpleNamespace

import pytest

from kyojin_core.engine import lanes as L
from kyojin_core.engine import scheduler as S


def test_lanes_zero_framework_imports_runtime_and_ast():
    root = str(pathlib.Path(__file__).resolve().parents[2])
    code = (
        f"import sys; sys.path.insert(0, {root!r})\n"
        "import kyojin_core.engine.lanes\n"
        "bad = [m for m in sys.modules if m.split('.')[0] in ('torch', 'mlx', 'mlx_lm', 'numpy')]\n"
        "assert not bad, bad\n"
    )
    r = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True)
    assert r.returncode == 0, r.stderr[-400:]

    for mod in (L, S):
        src = pathlib.Path(mod.__file__).read_text(encoding="utf-8")
        tree = ast.parse(src)
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                for alias in node.names:
                    assert alias.name.split(".")[0] not in ("torch", "mlx", "mlx_lm", "numpy")
            elif isinstance(node, ast.ImportFrom) and node.module:
                assert node.module.split(".")[0] not in ("torch", "mlx", "mlx_lm", "numpy")


def test_laneset_take_admit_room_remove_detach():
    created = []
    reused = []
    parked = []
    syncs = []

    def factory():
        ln = SimpleNamespace(s=None, nxt=None, spec=True, id=len(created))
        created.append(ln)
        return ln

    ls = L.LaneSet(
        cap=2,
        factory=factory,
        reuse_ok=lambda ln: ln.spec is True,
        on_reuse=reused.append,
        on_park=lambda ln, pool: (parked.append(ln), pool.append(ln)),
        on_sync=lambda s: syncs.append(len(s)),
    )

    # Idle pool has one incompatible lane and one compatible lane
    bad_ln = SimpleNamespace(s=None, nxt=None, spec=False)
    good_ln = SimpleNamespace(s=None, nxt=None, spec=True)
    ls.idle.extend([good_ln, bad_ln])

    got = ls.take()
    assert got is good_ln and reused == [good_ln] and ls.idle == []
    assert ls.take() is created[0]

    q = collections.deque(["ok", "skip"])
    assert ls.room(q, allow=lambda x: x == "ok") is True
    assert ls.room(q, allow=lambda x: x == "nope") is False

    good_ln.s = "req1"
    ls.admit(good_ln)
    assert len(ls) == 1 and bool(ls) and good_ln in ls
    assert ls.first() is good_ln
    assert ls.snapshot() == (good_ln,)
    assert ls.as_list() == [good_ln]

    ls.admit(created[0], key=42)
    created[0].s = "req2"
    assert len(ls) == 2 and 42 in ls and ls[42] is created[0]
    assert ls.room(q) is False

    assert ls.remove(good_ln, park=True) is True
    assert ls.remove(good_ln) is False
    assert parked == [good_ln] and good_ln in ls.idle

    reqs = ls.detach()
    assert reqs == ["req2"] and not ls and created[0] in ls.idle
    assert syncs == [1, 2, 1, 0]


def test_laneset_handover_and_fail_isolation():
    ls = L.LaneSet(cap=2, on_park=lambda ln, pool: pool.append(ln))
    l1 = SimpleNamespace(s="r1", nxt=7, handover="pk")
    ls.admit(l1)
    assert ls.handover(detach=False) == ("r1", 7, "pk")
    assert len(ls) == 1
    assert ls.handover() == ("r1", 7, "pk")
    assert len(ls) == 0 and ls.idle == [l1]
    assert ls.handover() is None

    a = SimpleNamespace(s="ra")
    b = SimpleNamespace(s="rb")
    ls.admit(a, key=1)
    ls.admit(b, key=2)
    errs = []
    finished = []

    def on_lane(ln, r):
        if ln is a:
            raise RuntimeError("cleanup boom")
        return "custom"

    done = ls.fail(
        "error",
        on_lane=on_lane,
        on_error=lambda ln, e: errs.append((ln.s, type(e).__name__)),
        finish=lambda ln, r: finished.append((ln.s, r)),
    )
    assert len(done) == 2
    assert errs == [("ra", "RuntimeError")]
    assert finished == [("ra", "error"), ("rb", "custom")]


def test_laneset_dict_compat_and_replace():
    ls = L.LaneSet(cap=4)
    ls.replace({10: SimpleNamespace(s="x"), 20: SimpleNamespace(s="y")})
    assert list(ls.keys()) == [10, 20]
    assert [v.s for v in ls.values()] == ["x", "y"]
    assert ls.pop(10).s == "x"
    assert ls.pop(999) is None
    assert ls.get(20).s == "y"
    ls.clear()
    assert not ls and ls.detach(park=False) == []


def test_flag_refusals_policy():
    # Torch: head bound refuses KYOJIN_SPEC_DEPTH
    assert "KYOJIN_SPEC_DEPTH" in S.flag_refusals({"KYOJIN_SPEC_DEPTH": "2"}, spec_at_load=True, head_bound=True)
    assert S.flag_refusals({"KYOJIN_SPEC_DEPTH": "2"}, spec_at_load=True, head_bound=False) == {}

    # Torch: spec off at load refuses enabling KYOJIN_SPEC, allows off values
    assert "KYOJIN_SPEC" in S.flag_refusals({"KYOJIN_SPEC": "1"}, spec_at_load=False, head_bound=False)
    assert S.flag_refusals({"KYOJIN_SPEC": "0"}, spec_at_load=False, head_bound=False) == {}
    assert S.flag_refusals({"KYOJIN_SPEC": "off"}, spec_at_load=False, head_bound=False) == {}
    assert S.flag_refusals({"KYOJIN_SPEC": "1"}, spec_at_load=True, head_bound=False) == {}

    # MLX: depth_load bounds KYOJIN_SPEC_DEPTH in [1, depth_load]
    assert S.flag_refusals({"KYOJIN_SPEC_DEPTH": "2"}, depth_load=4) == {}
    assert S.flag_refusals({"KYOJIN_SPEC_DEPTH": None}, depth_load=4) == {}
    assert "KYOJIN_SPEC_DEPTH" in S.flag_refusals({"KYOJIN_SPEC_DEPTH": "5"}, depth_load=4)
    assert "KYOJIN_SPEC_DEPTH" in S.flag_refusals({"KYOJIN_SPEC_DEPTH": "0"}, depth_load=4)
    assert "KYOJIN_SPEC_DEPTH" in S.flag_refusals({"KYOJIN_SPEC_DEPTH": "bad"}, depth_load=4)
    assert S.flag_refusals({"KYOJIN_SPEC_DEPTH": "5"}, depth_load=0) == {}


def test_engine_lifecycle_mixin_slots_and_wave():
    class Base:
        def _admit_failed(self, s, exc):
            self.finished.append(("base", s, type(exc).__name__))

    class SlotEng(S.EngineLifecycleMixin, Base):
        def __init__(self):
            self.act = L.LaneSet(cap=2)
            self.nslots = 2
            self.q = collections.deque(["r1", "r2"])
            self.cur = None
            self.finished = []
            self.resets = 0

        def _admit_allow(self, s):
            return s == "r1"

        def _reset_session(self):
            self.resets += 1

    se = SlotEng()
    assert not se._busy()
    assert se._next_request() == "r1"
    assert se._next_request() is None  # r2 blocked by _admit_allow
    se.act.admit(SimpleNamespace(s="live"), key=1)
    assert se._busy()
    assert se._drop_live() == ["live"]
    assert not se._busy()
    se._recover()
    assert se.resets == 1
    se._admit_failed("r1", ValueError("boom"))
    assert se.resets == 2 and se.finished == [("base", "r1", "ValueError")]


def test_engine_lifecycle_wave_hooks():
    """the wave engine (MlxEngine) overrides the lane-holder hooks of EngineLifecycleMixin: no hasattr dispatch in the mixin"""
    pytest.importorskip("mlx.core")
    from kyojin_core.server.mlx_engine import MlxEngine

    class Base:
        def _admit_failed(self, s, exc):
            self.finished.append(("base", s, type(exc).__name__))

    class WaveEng(S.EngineLifecycleMixin, Base):
        _wave = None
        _busy, _drop_live, _next_request, _admit_gate = MlxEngine._busy, MlxEngine._drop_live, MlxEngine._next_request, MlxEngine._admit_gate

        def __init__(self):
            self.nslots = 2
            self.q = collections.deque(["w1", "w2"])
            self.cur = None
            self._stop = False
            self.ctl = collections.deque()
            self.finished = []
            self.resets = 0
            self.spec_depth_load = (3, 3)

        def _reset(self):
            self.resets += 1

    we = WaveEng()
    assert not we._busy()
    assert we._next_request() == "w1" and we.cur == "w1"
    we._wave = SimpleNamespace(room=lambda q: False, detach=lambda: ["detached"])
    assert we._busy()
    assert we._next_request() is None
    assert we._drop_live() == ["detached"] and we._wave is None
    we._admit_failed("w1", RuntimeError("x"))
    assert we.resets == 1 and we.finished == [("base", "w1", "RuntimeError")]
    assert "KYOJIN_SPEC_DEPTH" in we.flag_refusals({"KYOJIN_SPEC_DEPTH": "4"})
    assert we.flag_refusals({"KYOJIN_SPEC_DEPTH": "2"}) == {}
