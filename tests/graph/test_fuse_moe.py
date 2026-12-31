"""graph/fuse_moe: MoE decode sites -> one moe_decode node (structure, round trip, bitwise vs the unfused graph on torch_ref, CPU)."""
import pytest
pytest.importorskip("torch")
import torch

from kyojin_core.backends.torch_ref import TorchRef
from kyojin_core.graph.exec import Executor
from kyojin_core.graph.fuse_moe import compose, fuse_moe, unfuse
from kyojin_core.graph.spec import Graph, Node

H, F, E, K = 32, 16, 8, 3


def _graph(shared: bool, gated_shared: bool = False, latent: bool = False) -> Graph:
    nodes = [
        Node("n", "rmsnorm", ("x",), ("xn",), {"eps": 1e-6}, {"weight": "nw"}),
        Node("route", "moe_route", ("xn",), ("sel", "w"), {"top_k": K, "score": "sigmoid", "norm": True, "scale": 2.0}, {"router": "router", "bias": "rbias"}),
    ]
    xe = "xn"
    if latent:                                   # explicit experts in-projection between router and experts (Hy4 shape)
        nodes.append(Node("zin", "linear", ("xn",), ("z",), {}, {"weight": "zw"}))
        xe = "z"
    nodes.append(Node("exp", "moe_experts", (xe, "sel", "w"), ("re",), {"act": "swiglu", "n_expert": E}, {"gate": "eg", "up": "eu", "down": "ed"}))
    y = "re"
    if shared:
        nodes.append(Node("sh", "dense_mlp", ("xn",), ("so",), {"act": "swiglu"}, {"gate": "sg", "up": "su", "down": "sd"}))
        if gated_shared:
            nodes += [Node("shg", "linear", ("xn",), ("g",), {}, {"weight": "gw"}),
                      Node("sgate", "sigmoid_gate", ("so", "g"), ("sog",))]
        nodes.append(Node("comb", "add", ("re", "sog" if gated_shared else "so"), ("f",)))
        y = "f"
    nodes.append(Node("res", "add", ("x", y), ("out",)))
    return Graph("t", {}, ("x",), ("out",), nodes, {})


def _weights():
    g = torch.Generator().manual_seed(0)
    r = lambda *s: torch.randn(*s, generator=g) * 0.2
    return {"nw": 1 + r(H), "router": r(E, H), "rbias": r(E), "eg": r(E, F, H), "eu": r(E, F, H), "ed": r(E, H, F),
            "sg": r(F, H), "su": r(F, H), "sd": r(H, F), "gw": r(1, H), "zw": r(H, H)}


class _Fused(TorchRef):
    def moe_decode(self, x, xe=None, **k):
        return compose(self, x, xe, **k)


def test_structure_route_experts_shared():
    g = _graph(shared=True)
    fg = fuse_moe(g)
    fg.validate()
    blocks = [n.block for n in fg.nodes]
    assert blocks == ["rmsnorm", "moe_decode", "add"]
    m = fg.nodes[1]
    assert m.outs == ("sel", "w", "f") and m.params["experts"] == "moe_experts" and m.weights["shared_down"] == "sd"
    assert m.tags["fused"] == ("route", "exp", "sh", "comb")
    un = unfuse(m)
    assert [n.block for n in un] == ["moe_route", "moe_experts", "dense_mlp", "add"] and un[0].params == g.nodes[1].params


def test_gated_shared_stays_outside():
    fg = fuse_moe(_graph(shared=True, gated_shared=True))
    fg.validate()
    assert [n.block for n in fg.nodes] == ["rmsnorm", "moe_decode", "dense_mlp", "linear", "sigmoid_gate", "add", "add"]
    assert fg.nodes[1].outs == ("sel", "w", "re")


def test_sel_read_elsewhere_is_not_fused():
    g = _graph(shared=False)
    g = Graph("t", {}, g.inputs, ("out", "sel"), list(g.nodes), {})
    assert [n.block for n in fuse_moe(g).nodes] == [n.block for n in g.nodes]


def test_executor_applies_only_with_backend_and_is_bitwise():
    W = _weights()
    x = torch.randn(4, H, generator=torch.Generator().manual_seed(1))
    for shared, latent in ((False, False), (True, False), (True, True)):
        g = _graph(shared, latent=latent)
        a = Executor(g, TorchRef(), W.get)
        b = Executor(g, _Fused(), W.get)
        assert "moe_decode" not in [n.block for n in a.g.nodes]
        assert "moe_decode" in [n.block for n in b.g.nodes]
        ya, yb = a.run(x=x)["out"], b.run(x=x)["out"]
        assert torch.equal(ya, yb)


def test_latent_in_projection_site():
    fg = fuse_moe(_graph(shared=True, latent=True))
    fg.validate()
    m = next(n for n in fg.nodes if n.block == "moe_decode")
    assert m.ins == ("xn", "z") and m.outs[2] == "f"
    assert [n.ins[0] for n in unfuse(m)[:2]] == ["xn", "z"]


def test_pattern_claimed_site_is_left_alone():
    class _Pat(_Fused):
        def fused_patterns(self):
            return [("moe_ffn", ("moe_route", "moe_experts"), lambda *a, **k: None)]
    W = _weights()
    ex = Executor(_graph(shared=True), _Pat(), W.get)
    assert "moe_decode" not in [n.block for n in ex.g.nodes]
    assert [n.block for n in fuse_moe(_graph(shared=True), skip={"exp"}).nodes].count("moe_decode") == 0
