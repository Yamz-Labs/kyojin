"""Long MLX conversations: the lanes draft at any length (the planning context sizes the start-up plan, not who drafts). Fake stepper / drafter /
verify on the real MlxEngine; no model, no GPU."""
from types import SimpleNamespace

import pytest

pytest.importorskip("mlx.core")

from kyojin_core.backends.lane_store_mlx_solo import MlxSoloStore  # noqa: E402
from kyojin_core.server import mlx_batch as MB  # noqa: E402
from kyojin_core.server import mlx_engine as ME  # noqa: E402
from tests.server.fakes import Gate  # noqa: E402
from tests.server.test_mlx_batch_4u import drain, ref  # noqa: E402
from tests.server.test_mlx_batch_spec import SpecLane, pick, specs  # noqa: E402,F401

PLAN, CEILING, PIECE = 65536, 524288, 4096
LONG = [5 + (i * 41 + i // 80) % 80 for i in range(PLAN + 700)]
SHORT = [5 + (i * 43) % 80 for i in range(40)]


class LongLane(SpecLane):
    def __init__(self, gate=None):
        super().__init__(gate)
        self.chunk = PIECE

    def rebuild(self):
        return LongLane()


def test_a_batch_lane_past_the_planning_context_keeps_drafting(specs, monkeypatch):  # noqa: F811
    monkeypatch.setattr(MB, "PF_CHUNK", PIECE)
    st = LongLane()
    eng = ME.MlxEngine(lambda: st, ctx=CEILING, log=lambda *a: None, pick=pick, chunk=PIECE, slots=2)
    eng.start()
    try:
        assert eng.ready.wait(5) and eng.load_error is None
        eng.batch_slots, eng.n_snaps, eng._snap_budget_bytes, eng.batch_pf_full = 2, 4, None, True
        eng._plan_ctx = PLAN                                  # the ceiling was raised past what was planned (Engine._raise_ctx)
        gate = Gate()
        st.gate = gate
        a = eng.submit(LONG, max_new=12)
        gate.reached()
        b = eng.submit(SHORT, max_new=12)
        gate.set()
        for h, ids in ((a, LONG), (b, SHORT)):
            toks, reason, stats = drain(h)
            assert reason == "length" and toks == ref(ids, 12)
            assert stats.get("spec") == "batch" and stats["spec_drafted"] > 0 and stats["spec_accepted"] > 0, stats
        assert not eng.stats.get("spec_past_plan")
    finally:
        eng.stop()


def test_a_solo_lane_past_the_planning_context_arms_its_drafter(monkeypatch):
    """the K=1 lane asks nothing about the length of the conversation"""
    from kyojin_core.server import mlx_meta
    monkeypatch.setattr(mlx_meta, "_spec_on", lambda: True)
    engine = SimpleNamespace(pick=pick, drafter="drafter", spec_depth=3, _promote_now=lambda s: False, _prior_plain=lambda s, p: None)
    host = SimpleNamespace(engine=engine, ME=SimpleNamespace(mx_argmax=pick), lone_arm=lambda ln, p: "run")
    ln = SimpleNamespace(s=SimpleNamespace(ids=LONG, out=[]), pk=None, spec=None, dr=None)
    MlxSoloStore(host).arm(ln, None)
    assert (ln.spec, ln.dr) == ("run", "drafter")
