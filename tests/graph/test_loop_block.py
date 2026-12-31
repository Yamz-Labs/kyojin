"""Generic loop block (graph/loop.py) + looped_hybrid builder options: LoopSchedule maths, LoopCD-Hidden default OFF, pass override."""
import json
import os

import pytest

from kyojin_core.graph import Executor, build, from_gguf_meta
from kyojin_core.graph.loop import LoopSchedule, loop_options

HERE = os.path.dirname(__file__)
META = json.load(open(os.path.join(HERE, "inkling2_mini_meta.json")))
TENSORS = set(open(os.path.join(HERE, "inkling2_mini_tensors.txt")).read().split("\n"))


def cfg(**kw):
    c = from_gguf_meta(META)
    c.update(kw)
    return c


def test_schedule_layout():
    s = LoopSchedule.from_applied(48, 6, 18, 3)
    assert (s.n_phys, s.n_core, s.n_extra, s.n_app, s.core_exit) == (24, 12, 24, 48, 42)
    assert [s.phys(i) for i in (0, 5, 6, 17, 18, 30, 41, 42, 47)] == [0, 5, 6, 17, 6, 6, 17, 18, 23]
    assert [s.pass_of(i) for i in (5, 6, 18, 41, 42)] == [None, 0, 1, 2, None]
    two = s.with_passes(2)
    assert (two.n_app, two.core_exit) == (36, 30) and two.phys(35) == 23
    vals = [s.phys(i) for i in range(s.n_app)]
    assert s.relayout(vals, two) == [two.phys(i) for i in range(two.n_app)]
    flat = LoopSchedule(10)
    assert flat.n_core == 0 and flat.with_passes(3) == flat and [flat.phys(i) for i in range(10)] == list(range(10))


def test_options_default_off_and_config(monkeypatch):
    assert loop_options({}) == (0, 0.0)
    assert loop_options({"loop.passes": 2, "loop.cd_hidden": 0.5}) == (2, 0.5)
    assert loop_options({"loop.passes": 3, "loop.cd_hidden": 0.0}) == (3, 0.0)


def test_default_graph_has_no_loopcd_node_and_trained_passes():
    g = build(cfg(), TENSORS)
    assert "loop_extrapolate" not in g.required_blocks()
    assert sum(n.block == "attn_gqa_bias_sink" for n in g.nodes) == 48
    assert build(cfg(**{"loop.passes": 3, "loop.cd_hidden": 0.0}), TENSORS).nodes == g.nodes


def test_loopcd_hidden_node_sits_before_the_coda():
    g = build(cfg(**{"loop.cd_hidden": 0.5}), TENSORS)
    lcd = [n for n in g.nodes if n.block == "loop_extrapolate"]
    assert len(lcd) == 1
    n = lcd[0]
    assert n.id == "a41.loopcd" and n.ins == ("a41.out", "a17.out") and n.params == {"omega": 0.5}
    consumers = [m.id for m in g.nodes if n.outs[0] in m.ins]
    assert consumers and all(c == "out_mix" or int(c.split(".")[0][1:]) >= 42 for c in consumers)    # coda only (+ its depth bank)
    assert not any("a41.out" in m.ins for m in g.nodes if m.id.startswith("a42."))


def test_two_passes_plus_loopcd(monkeypatch):
    g = build(cfg(**{"loop.passes": 2, "loop.cd_hidden": 1.0}), TENSORS)
    att = [n for n in g.nodes if n.block == "attn_gqa_bias_sink"]
    assert len(att) == 36 and len(g.states) == 72
    assert sum(n.block == "loop_control" for n in g.nodes) == 4 * 12
    pat = META["inkling2.attention.sliding_window_pattern"]
    s3, s2 = LoopSchedule.from_applied(48, 6, 18, 3), LoopSchedule.from_applied(48, 6, 18, 3).with_passes(2)
    want = s3.relayout([bool(x) for x in pat], s2)
    assert [not n.params["glob"] for n in att] == want
    lcd = [n for n in g.nodes if n.block == "loop_extrapolate"]
    assert [n.ins for n in lcd] == [("a29.out", "a17.out")]
    assert {w for w in g.weight_names()} <= TENSORS


def test_loopcd_graph_runs_through_the_executor():
    g = build(cfg(**{"loop.cd_hidden": 0.25}), TENSORS)
    calls = []

    class Fake:
        name = "fake"
    for b in g.required_blocks():
        def mk(b):
            def f(*ins, **kw):
                calls.append(b)
                n_out = {"moe_route": 2}.get(b, 1)
                if b == "depth_mix":
                    n_out = kw["n_query"]
                v = ("x",) * n_out
                return v if n_out > 1 else v[0]
            return f
        setattr(Fake, b, staticmethod(mk(b)))
    out = Executor(g, Fake(), lambda name: object(), new_state=lambda s, spec: {}).run(tokens=[1, 2], pos=[0, 1])
    assert set(out) == {"logits"} and calls.count("loop_extrapolate") == 1


def test_torch_ref_loop_extrapolate():
    torch = pytest.importorskip("torch")
    from kyojin_core.backends.torch_ref import TorchRef
    h = torch.randn(3, 8).to(torch.bfloat16)
    h1 = torch.randn(3, 8).to(torch.bfloat16)
    out = TorchRef().loop_extrapolate(h, h1, omega=0.5)
    assert out.dtype == torch.bfloat16
    want = (h.float() + 0.5 * (h.float() - h1.float())).to(torch.bfloat16)
    assert torch.equal(out, want)
    assert torch.equal(TorchRef().loop_extrapolate(h, h1, omega=0.0), h)
