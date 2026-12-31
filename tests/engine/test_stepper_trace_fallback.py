"""a stepper program whose trace fails: states restored, reason counted (/health), the step (and every later one of that key) runs eager"""
from types import SimpleNamespace as NS

from kyojin_core.engine import graph_decode_ops as G
from kyojin_core.engine import stepper_ops as ops


def test_failed_trace_runs_eager_and_stays_eager():
    compiles = []

    def compile_(fn, inputs, outputs):
        compiles.append(1)

        def prog(*a):
            inputs["s"]["x"] = "half written"
            raise ValueError("boom")
        return prog

    st = ops.Stepper.__new__(ops.Stepper)
    st.o = NS(compile=compile_, eval=lambda *a: None, int32=list, span=lambda a, b: list(range(a, b)), flush_lane=lambda s: None)
    st.ex = NS(state={"s": {"x": 0}}, be=None, vision=None)
    st.n, st.progs, st.stats, st._eager_progs = 0, {}, {"traced": 0, "trace_s": []}, set()
    st.compile, st.max_rows, st._ple_nodes, st._rope, st._rt, st.aux = True, 8, [], False, [], ()
    st._set_live = lambda n: 16
    st.drop_caps = st._eval_state = lambda *a: None
    st._run = lambda toks, pos, rows, **kw: ("eager", toks, pos)
    before = G.capture_fallbacks()["by_owner"].get("Step", 0)
    assert st.step([5]) == ("eager", [5], [0])
    assert st.step([6]) == ("eager", [6], [1])
    assert len(compiles) == 1 and st.ex.state == {"s": {"x": 0}} and not st.progs and st.n == 2
    assert G.capture_fallbacks()["by_owner"]["Step"] == before + 1
