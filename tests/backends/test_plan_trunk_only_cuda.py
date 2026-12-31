"""CudaBackend.plan_weights on backends/plan_verdict: only the trunk's plan writes _weights_graph_ok (read by capture_safe for the trunk's
decode / verify / batch graphs), in either direction. A head graph planned later on the same backend (MtpDrafter: a GGUF nextn head; ERNIE's
DSpark BlockHead: no moe_experts) keeps its own verdict, read by capture_safe_for(graph). KYOJIN_PLAN_TRUNK_ONLY=0: the last plan wins (former rule)."""
import types

import pytest

pytest.importorskip("torch")

W = {
    "q4.gu": types.SimpleNamespace(fmt="q4_k"), "q4.d": types.SimpleNamespace(fmt="q4_k"),
    "bf.gu": types.SimpleNamespace(fmt="bf16"), "bf.d": types.SimpleNamespace(fmt="bf16"),
}


def moe(gu, d):
    return types.SimpleNamespace(block="moe_experts", state=None, params={"act": "swiglu"}, weights={"gate_up": gu, "down": d})


def graph(*nodes):
    return types.SimpleNamespace(nodes=list(nodes))


@pytest.fixture
def be(monkeypatch):
    from kyojin_core.backends.cuda.backend import CudaBackend
    b = CudaBackend.__new__(CudaBackend)                              # no device needed: plan_weights reads graph metadata only
    b._weights_graph_ok = True
    monkeypatch.setattr(CudaBackend, "_capture_env_ok", lambda self: True, raising=True)
    return b


def test_head_false_does_not_turn_the_trunk_off(be):
    t, h = graph(moe("q4.gu", "q4.d")), graph(moe("bf.gu", "bf.d"))
    be.plan_weights(t, W.get)
    assert be._weights_graph_ok is True and be.capture_safe()
    be.plan_weights(h, W.get)                                         # a bf16-expert nextn head planned at its first propose
    assert be._weights_graph_ok is True and be.capture_safe()
    assert be.capture_safe_for(t) is True and be.capture_safe_for(h) is False


def test_head_true_never_turns_a_refused_trunk_on(be):
    bad, h = graph(moe("bf.gu", "bf.d")), graph()                     # trunk refused by the planner; a head without moe_experts says True
    be.plan_weights(bad, W.get)
    assert be._weights_graph_ok is False and not be.capture_safe()
    be.plan_weights(h, W.get)
    assert be._weights_graph_ok is False and not be.capture_safe()   # wrong-output risk if it flipped on
    assert be.capture_safe_for(h) is True and be.capture_safe_for(bad) is False


def test_trunk_replanned_still_writes_and_unplanned_graph_is_not_safe(be):
    t = graph(moe("q4.gu", "q4.d"))
    be.plan_weights(t, W.get)
    be.plan_weights(t, lambda n: W[{"q4.gu": "bf.gu", "q4.d": "bf.d"}.get(n, n)])   # same trunk graph, weights no longer allowed
    assert be._weights_graph_ok is False
    assert be.capture_safe_for(graph()) is False                      # never planned on this backend



def _seam(add, norm, *more):
    n = types.SimpleNamespace
    return n(nodes=[n(id=add, block="add", ins=["h", "o"], outs=["r"], weights={}, params={}, state=None),
                    n(id=add + ".norm", block="rmsnorm", ins=["r"], outs=["y"], weights={"weight": norm}, params={}, state=None), *more])


def test_exl3_row_head_graph_keeps_the_trunk_plan():
    """the EXL3 GDN / GQA row (CudaGlmQwen): the MTP head's graph, planned later on the same backend, neither drops the trunk's add + norm pairs nor
    rewrites the flags capture_safe reads"""
    from kyojin_core.backends.cuda import blocks_exl3_gdn_kda as G
    Glm = G.register()
    b = Glm.__new__(Glm)
    experts = types.SimpleNamespace(id="moe", block="moe_experts", ins=["y"], outs=["z"], weights={}, params={}, state=None)
    windowed = types.SimpleNamespace(id="att", block="attn_gqa", ins=["y"], outs=["z"], weights={}, params={"window": 64}, state="s")
    trunk = _seam("t.add", "t.ln", experts)
    assert b.plan_graph(trunk) is True and not b.capture_safe()       # host-synced experts: no whole-step graph
    b.plan_graph(_seam("mtp.add", "mtp.ln"))                          # a head without experts
    assert b._addn_plan == {"t.add": "t.ln", "mtp.add": "mtp.ln"}
    assert not b.capture_safe()
    c = Glm.__new__(Glm)
    plain = _seam("t.add", "t.ln")
    c.plan_graph(plain)
    c.plan_graph(_seam("mtp.add", "mtp.ln", windowed))
    assert c.capture_safe()                                           # the head's window is not the trunk's


def test_the_fused_copy_of_the_trunk_is_the_trunk(be):
    """the load plans the graph as built, each Executor a rewritten copy of it: the copy's weights verdict is the trunk's, in both directions"""
    from kyojin_core.graph.spec import Graph, rewrite
    built = Graph("m", {}, (), (), [moe("q4.gu", "q4.d")])
    from kyojin_core.backends import plan_verdict
    assert plan_verdict.note(be, built, True)
    fused = rewrite(rewrite(built, (), {}), (), {})                   # two passes
    assert fused is not built and fused.source is built and fused == built
    be.plan_weights(fused, lambda n: W[n.replace("q4", "bf")])
    assert be._weights_graph_ok is False and be._moe_exl3_dec is False
    be.plan_weights(rewrite(built, (), {}), W.get)                    # the next session's copy
    assert be._weights_graph_ok is True
    be.plan_weights(rewrite(Graph("head", {}, (), (), [moe("bf.gu", "bf.d")]), (), {}), W.get)
    assert be._weights_graph_ok is True                               # a fused head is still a head
