"""TorchRocmBackend.plan_weights: one backend plans every Executor's graph (the trunk at load, then a draft head's own graph at its first
run). The trunk's verdict sets the weights-graph flags; a head graph that is not capture-safe (Hy4 nextn: bf16 experts) must not turn the
trunk's captured decode / verify / batch graphs off.
The head keeps its own verdict for its own capture: capture_safe_for(graph), asked by MtpDrafter under the MTP graph."""
import types

import pytest

pytest.importorskip("torch")

W = {
    "q4.g": types.SimpleNamespace(fmt="q4_k", shape=(512, 1536, 1536)), "q4.u": types.SimpleNamespace(fmt="q4_k", shape=(512, 1536, 1536)),
    "q3.d": types.SimpleNamespace(fmt="q3_k", shape=(512, 1536, 1536)),
    "bf.g": types.SimpleNamespace(fmt="bf16", shape=(512, 1536, 1536)), "bf.u": types.SimpleNamespace(fmt="bf16", shape=(512, 1536, 1536)),
    "bf.d": types.SimpleNamespace(fmt="bf16", shape=(512, 1536, 1536)),
    "emb_rows": types.SimpleNamespace(rows=lambda ids: None), "emb": types.SimpleNamespace(fmt="bf16", shape=(100, 16)),
}


def moe(g, u, d):
    return types.SimpleNamespace(block="moe_experts", state=None, params={"act": "swiglu"}, weights={"gate": g, "up": u, "down": d})


def graph(*nodes):
    return types.SimpleNamespace(nodes=list(nodes))


def trunk():
    return graph(types.SimpleNamespace(block="embed", state=None, params={}, weights={"table": "emb"}), moe("q4.g", "q4.u", "q3.d"),
                 moe("q4.g", "q4.u", "q4.g"))


def head(rowtable=False):
    return graph(types.SimpleNamespace(block="embed", state=None, params={}, weights={"table": "emb_rows" if rowtable else "emb"}),
                 moe("bf.g", "bf.u", "bf.d"))


@pytest.fixture
def be(monkeypatch):
    from kyojin_core.backends.torch_rocm import TorchRocmBackend
    b = TorchRocmBackend("cpu")
    b._graph_multi_ok = True                                      # as plan_graph leaves it for a multi-row capture-safe trunk
    return b


def test_head_graph_does_not_overwrite_the_trunk_verdict(be):
    t, h = trunk(), head(rowtable=True)
    be.plan_weights(t, W.get)
    assert be._weights_graph_ok is True and be._graph_multi_ok is True
    be.plan_weights(h, W.get)                                         # Hy4 nextn head: bf16 experts + a row-table embed, planned at its first run
    assert be._weights_graph_ok is True and be._graph_multi_ok is True
    be.plan_weights(t, W.get)                                         # the trunk graph planned again keeps setting its own flags
    assert be._weights_graph_ok is True
    as_bf16 = {"q4.g": "bf.g", "q4.u": "bf.u", "q3.d": "bf.d"}
    be.plan_weights(t, lambda n: W[as_bf16.get(n, n)])               # same trunk graph, weights no longer capture-safe: its verdict applies
    assert be._weights_graph_ok is False


def test_head_true_never_turns_a_refused_trunk_on(be):
    """ERNIE's DSpark BlockHead has no moe_experts (its plan says True): planned after a trunk the planner refused, it must not turn the
    trunk's capture on (wrong-output risk), nor its multi-row flag"""
    bad = graph(moe("bf.g", "bf.u", "bf.d"))
    be._graph_multi_ok = False
    be.plan_weights(bad, W.get)
    assert be._weights_graph_ok is False
    be.plan_weights(trunk(), W.get)
    assert be._weights_graph_ok is False and be._graph_multi_ok is False
    be.plan_weights(bad, W.get)
    assert be._weights_graph_ok is False


def test_plan_verdict_helper(monkeypatch):
    from kyojin_core.backends import plan_verdict as pv
    be, t, h, x = types.SimpleNamespace(), graph(), graph(), graph()
    assert pv.note(be, t, False) is True and pv.is_trunk(be, t)          # first planned = the trunk: it writes
    assert pv.note(be, h, True) is False and not pv.is_trunk(be, h)      # a head never writes, True ...
    assert pv.note(be, h, False) is False                               # ... or False
    assert pv.note(be, t, True) is True                                 # the trunk re-planned writes again
    assert pv.verdict(be, t) is True and pv.verdict(be, h) is False and pv.verdict(be, x) is None


def as_cuda(be):
    be.dev = types.SimpleNamespace(type="cuda")                       # capture_safe's device test only: no tensor is made here
    be._graph_ok = True
    return be


def test_trunk_capture_flags_stay_and_head_graph_is_refused(be, monkeypatch):
    for k in ("KYOJIN_ATTN_IMPL",):
        monkeypatch.delenv(k, raising=False)
    as_cuda(be)
    t, h = trunk(), head(rowtable=True)
    be.plan_weights(t, W.get)
    be.plan_weights(h, W.get)
    assert be.capture_safe() and be.capture_safe_multi()                 # decode / verify / batch graphs of the trunk stay on
    assert be.capture_safe_for(t) and not be.capture_safe_for(h)        # the head is judged on its own bf16 experts
    assert not be.capture_safe_for(graph())                              # never planned: refused
    h2 = head(rowtable=False)
    be.plan_weights(h2, W.get)
    assert not be.capture_safe_for(h2)                                   # bf16 experts alone refuse it too
    good = graph(moe("q4.g", "q4.u", "q4.g"))
    be.plan_weights(good, W.get)
    assert be.capture_safe_for(good)
    rt = graph(types.SimpleNamespace(block="embed", state=None, params={}, weights={"table": "emb_rows"}), moe("q4.g", "q4.u", "q4.g"))
    be.plan_weights(rt, W.get)
    assert not be.capture_safe_for(rt)                                   # a row-table embed: no multi-row capture of that graph
    be._graph_multi_ok = False                                       # trunk node kinds unsafe for multi-row capture: no head capture either
    assert not be.capture_safe_for(good)


def test_mtp_graph_asks_the_head_executor(be, monkeypatch):
    from kyojin_core.spec.heads import paired_mtp as gm
    as_cuda(be)
    be.plan_weights(trunk(), W.get)
    planned = []

    class Mex:
        def __init__(self, g):
            self.g, self.be, self.w = g, be, W.get
            self._wplan = be.plan_weights

        def _plan_weights(self):
            planned.append(1)
            f, self._wplan = self._wplan, None
            f(self.g, self.w)
    bad, good = Mex(head(rowtable=True)), Mex(graph(moe("q4.g", "q4.u", "q4.g")))
    assert gm.head_capture_ok(bad) is False and planned == [1]           # planned on the spot, then refused
    assert gm.head_capture_ok(good) is True and planned == [1, 1]
    assert be.capture_safe()                                             # the trunk is still capture-safe after both head plans
    only = types.SimpleNamespace(g=None, be=types.SimpleNamespace(capture_safe=lambda: False), _wplan=None)
    assert gm.head_capture_ok(only) is False
    assert gm.head_capture_ok(types.SimpleNamespace(g=None, be=object(), _wplan=None)) is True
    dr = gm.MtpDrafter.__new__(gm.MtpDrafter)
    dr.OPS, dr.dev, dr.ex = "torch", "cuda:0", bad
    monkeypatch.setattr(gm.caps, "current", lambda *a, **k: types.SimpleNamespace(accel=True))      # the accelerator gates of _graph_ok (no GPU on this host)
    monkeypatch.setattr(gm.caps, "on_accel", lambda dev: True)
    monkeypatch.setattr(gm.caps, "expandable_active", lambda *a, **k: True)
    assert dr._graph_ok() is False and dr._head_cap is False             # eager propose for a head that is not capture-safe
    dr2 = gm.MtpDrafter.__new__(gm.MtpDrafter)
    dr2.OPS, dr2.dev, dr2.ex = "torch", "cuda:0", good
    assert dr2._graph_ok() is True


def test_a_freed_graph_id_never_carries_its_verdict_or_the_trunk_role(monkeypatch):
    """verdicts are keyed by id(graph): once a graph is freed, the next graph at the same address must not inherit its verdict or trunk role"""
    import gc
    from kyojin_core.backends import plan_verdict as pv
    be = types.SimpleNamespace()
    t = graph()
    assert pv.note(be, t, True) is True
    tid = id(t)
    del t
    gc.collect()
    keep = []
    for _ in range(2000):                                                # CPython reuses the freed address almost at once
        g = graph()
        if id(g) == tid:
            break
        keep.append(g)
    else:
        return                                                           # the store keeps a non-weakref graph alive: never reused
    assert pv.verdict(be, g) is None and not pv.is_trunk(be, g)
    assert pv.note(be, g, False) is False                                # a head: never writes the trunk's flags


def _dense_head(g, u, d, act="swiglu_clamp@7.0"):
    n = types.SimpleNamespace(block="moe_experts", state=None, params={"act": act}, weights={"gate": "g", "up": "u", "down": "d"})
    return graph(n), {"g": g, "u": u, "d": d}.get


def test_dense_expert_stacks_of_a_draft_head_are_capture_safe(be):
    """a draft layer's experts as dense half tensors or the int8 + row-scale Q8DenseStack run through graph/moe_block.indexed_experts (fixed launches, no host
    sync): the head's own verdict is True (so the MTP graph can capture it); anything else (gguf Tensor wrappers, fp32) stays False"""
    import torch
    from kyojin_core.backends.torch_ref import _DenseStack
    from kyojin_core.backends import plan_verdict
    from kyojin_core.backends.torch_weights_backend import Q8DenseStack
    bf = torch.zeros(4, 8, 16, dtype=torch.bfloat16)
    q8 = Q8DenseStack(torch.zeros(4, 8, 16, dtype=torch.int8), torch.ones(4, 8))
    for w in ((bf, bf, bf), (q8, q8, q8)):
        g, wf = _dense_head(*w)
        be.plan_weights(g, wf)
        assert plan_verdict.verdict(be, g) is True
    g, wf = _dense_head(bf.float(), bf.float(), bf.float())
    be.plan_weights(g, wf)
    assert plan_verdict.verdict(be, g) is False
    g, wf = _dense_head(bf, bf, bf, act="gelu")
    be.plan_weights(g, wf)
    assert plan_verdict.verdict(be, g) is False


def test_clamped_relu2_stacks_are_capture_safe(be):
    """up / down stacks without a gate under the clamped ReLU2 (one GEMV launch per product): captured; a gate, another act or plain tensors: not"""
    from kyojin_core.backends import plan_verdict
    class Stack:                                                          # what the MXFP4 stack gives a planner: with a gate, the EXL3 rule
        fmt, _name, shape, n_experts = "stack", "e", (4, 8, 16), 4         # reads its experts too (where that launch exists) and refuses them

        def __getitem__(self, e):
            return types.SimpleNamespace()

    st = Stack()
    for act, roles, fmt, ok in (("relu2_clamp@16.0", "ud", st, True), ("gelu", "ud", st, False), ("relu2_clamp@16.0", "gud", st, False),
                                ("relu2_clamp@16.0", "ud", types.SimpleNamespace(fmt="bf16", shape=(4, 8, 16)), False)):
        n = types.SimpleNamespace(block="moe_experts", state=None, params={"act": act}, weights={{"g": "gate", "u": "up", "d": "down"}[r]: r for r in roles})
        g = graph(n)
        be.plan_weights(g, lambda name: fmt)
        assert plan_verdict.verdict(be, g) is ok, (act, roles)


def test_the_graph_an_executor_derives_from_the_planned_one_is_the_trunk():
    """the loader plans the built graph, each Executor the new graph its IR passes make of it: the weights verdict of that one writes the flags"""
    from kyojin_core.backends import plan_verdict as pv
    from kyojin_core.graph.exec import Executor
    from kyojin_core.graph.spec import Graph, Node, rewrite
    from kyojin_core.graph import fuse_mhc as FM
    seen = []

    class Be:
        name = "be"

        def add(self, a, b): return a + b

        def plan_graph(self, g):
            pv.note(self, g, True)

        def plan_weights(self, g, w):
            seen.append(pv.note(self, g, True))
        plan_weights_early = True
    g = Graph("m", {}, ("x",), ("y",), [Node("a", "add", ("x", "x"), ("y",))])
    head = Graph("h", {}, ("x",), ("y",), [Node("a", "add", ("x", "x"), ("y",))])
    be, inner = Be(), FM.fuse_mhc
    be.plan_graph(g)
    FM.fuse_mhc = lambda x: rewrite(x, (), {})                           # a pass that returns a new graph
    try:
        for x in (g, g, head):                                            # two sessions, a draft head
            Executor(x, be, lambda n: None)
    finally:
        FM.fuse_mhc = inner
    assert seen == [True, True, False]
