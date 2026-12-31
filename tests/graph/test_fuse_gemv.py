"""graph/fuse_gemv: rmsnorm -> linear -> add / sigmoid_gate folded into linear_pe (structure, skips, bitwise vs the unfused graph, CPU)."""
import pytest
pytest.importorskip("torch")
import torch

from kyojin_core.backends.torch_ref import TorchRef
from kyojin_core.graph.exec import Executor
from kyojin_core.graph.fuse_gemv import compose, fuse_gemv
from kyojin_core.graph.spec import Graph, Node

H, N = 32, 24


def _layer() -> Graph:
    """attention-like: x -> norm -> q, k (two readers) ; o_proj epilogue add residual ; gate = sigmoid_gate(o, linear(xn))."""
    nodes = [
        Node("n1", "rmsnorm", ("x",), ("xn",), {"eps": 1e-6}, {"weight": "nw"}),
        Node("q", "linear", ("xn",), ("q",), {}, {"weight": "wq"}),
        Node("k", "linear", ("xn",), ("k",), {}, {"weight": "wk"}),
        Node("qk", "add", ("q", "k"), ("a",)),                                        # stands for attention: mixes two GEMV outputs
        Node("o", "linear", ("a",), ("o",), {}, {"weight": "wo"}),
        Node("gl", "linear", ("xn2",), ("gp",), {}, {"weight": "wg"}),
        Node("n2", "rmsnorm", ("x",), ("xn2",), {"eps": 1e-5}, {"weight": "nw2"}),
        Node("gate", "sigmoid_gate", ("o", "gp"), ("og",)),
        Node("res", "add", ("x", "og"), ("out",)),
    ]
    nodes = nodes[:5] + [nodes[6], nodes[5]] + nodes[7:]                             # n2 before its reader
    return Graph("t", {}, ("x",), ("out",), nodes, {})


def _weights():
    g = torch.Generator().manual_seed(0)
    r = lambda *s: torch.randn(*s, generator=g) * 0.2
    return {"nw": 1 + r(H), "nw2": 1 + r(H), "wq": r(N, H), "wk": r(N, H), "wo": r(H, N), "wg": r(H, H)}


class _Fused(TorchRef):
    def linear_pe(self, x, aux=None, **k):
        return compose(self, x, aux, **k)


def test_structure():
    fg = fuse_gemv(_layer())
    fg.validate()
    got = [(n.block, n.params.get("pro"), n.params.get("epi")) for n in fg.nodes]
    # q: prologue + epilogue add (q read only by qk, aux = k) ; k: prologue ; o: no epilogue (o read by gate as x -> epi sigmoid_gate)
    assert ("linear_pe", "rmsnorm", "") in got and ("linear_pe", "rmsnorm", "add") in got
    assert ("linear_pe", "", "sigmoid_gate") in got and ("linear_pe", "rmsnorm", "") in got
    assert "rmsnorm" not in [n.block for n in fg.nodes]
    assert [n.block for n in fg.nodes].count("add") == 1                              # the residual add (x read elsewhere) stays
    assert len(fg.nodes) == 5


def test_norm_with_a_non_linear_reader_stays():
    g = _layer()
    nodes = list(g.nodes) + [Node("peek", "add", ("xn", "x"), ("p2",))]
    g2 = Graph("t", {}, ("x",), ("out", "p2"), nodes, {})
    fg = fuse_gemv(g2)
    fg.validate()
    assert [n.id for n in fg.nodes if n.block == "rmsnorm"] == ["n1"]


def test_skip_and_flags():
    g = _layer()
    assert [n.block for n in fuse_gemv(g, prologue=False).nodes].count("rmsnorm") == 2
    assert [n.block for n in fuse_gemv(g, epilogue=False).nodes].count("sigmoid_gate") == 1
    fg = fuse_gemv(g, skip={"o", "gl", "n2"})
    assert "sigmoid_gate" in [n.block for n in fg.nodes]


def test_executor_applies_only_with_backend_and_is_bitwise():
    W = _weights()
    x = torch.randn(3, H, generator=torch.Generator().manual_seed(1))
    for dt in (torch.float32, torch.bfloat16):
        Wd = {k: v.to(dt) for k, v in W.items()}
        a = Executor(_layer(), TorchRef(), Wd.get)
        b = Executor(_layer(), _Fused(), Wd.get)
        assert "linear_pe" not in [n.block for n in a.g.nodes]
        assert [n.block for n in b.g.nodes].count("linear_pe") == 4
        assert torch.equal(a.run(x=x.to(dt))["out"], b.run(x=x.to(dt))["out"])
