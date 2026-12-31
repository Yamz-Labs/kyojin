"""graph.fuse_mhc: (1) on the real ERNIE-5.5 graph (repo config, no weights) every mHC site is fused and the graph stays valid (CPU, no GPU); (2) a tiny 2-layer mHC
graph runs through the Executor fused and gives the outputs of the unfused graph (MLX GPU kernels vs the pure-mx blocks; skipped without Metal)."""
import json
import os

import numpy as np
import pytest

from kyojin_core.graph.fuse_mhc import count, fuse_mhc
from kyojin_core.graph.spec import Graph, Node

HERE = os.path.dirname(__file__)


def _ernie_graph():
    from kyojin_core.graph.builders import build
    return build(json.load(open(os.path.join(HERE, "..", "ernie55", "data", "config.json"))))


def test_ernie_graph_every_site_fused():
    g = _ernie_graph()
    n = int(g.config["num_hidden_layers"]) if "num_hidden_layers" in g.config else 43
    a, f = count(g), count(fuse_mhc(g))
    sites = a["hc_gates"]
    assert sites == 2 * n
    assert f.get("hc_gates", 0) == 0 and f.get("hc_collapse", 0) == a["hc_collapse"] - sites
    assert f["hc_pre_norm"] + f["hc_residual_pre_norm"] == sites
    assert f["hc_residual_pre_norm"] == a["hc_residual"] - f.get("hc_residual", 0)
    assert f["rmsnorm"] == a["rmsnorm"] - sites
    fg = fuse_mhc(g)
    fg.validate()
    assert len(fg.nodes) == len(g.nodes) - 2 * f["hc_pre_norm"] - 3 * f["hc_residual_pre_norm"]
    assert set(fg.outputs) == set(g.outputs) and fg.weight_names() == g.weight_names()
    assert count(g) == a                                                     # input graph untouched


def test_unfusable_site_is_left_alone():
    """pre read by a second node -> no fusion"""
    nodes = [Node("g", "hc_gates", ("x",), ("pre", "post", "comb"), {"hc": 2, "eps": 1e-6, "hc_eps": 1e-6, "magnitude": 2.0, "iters": 3}, {"fn": "fn", "base": "b", "scale": "s"}),
             Node("c", "hc_collapse", ("x", "pre"), ("col",), {"hc": 2}),
             Node("n", "rmsnorm", ("col",), ("nin",), {"eps": 1e-6}),
             Node("c2", "hc_collapse", ("x", "pre"), ("col2",), {"hc": 2})]
    g = Graph("t", {}, ("x",), ("nin", "col2", "post", "comb"), nodes)
    assert count(fuse_mhc(g)) == count(g)


def _tiny(hc=4, H=256, L=2, eps_mode="outside_sqrt"):
    gp = {"hc": hc, "eps": 1e-6, "hc_eps": 1e-6, "magnitude": 2.0, "iters": 20, "eps_mode": eps_mode}
    nodes, x = [], "x0"
    for i in range(L):
        for site in ("a", "f"):
            t = f"l{i}{site}"
            nodes += [Node(f"{t}.g", "hc_gates", (x,), (f"{t}.pre", f"{t}.post", f"{t}.comb"), dict(gp), {"fn": f"{t}.fn", "base": f"{t}.base", "scale": f"{t}.scale"}),
                      Node(f"{t}.c", "hc_collapse", (x, f"{t}.pre"), (f"{t}.col",), {"hc": hc}),
                      Node(f"{t}.n", "rmsnorm", (f"{t}.col",), (f"{t}.nin",), {"eps": 1e-5}, {"weight": f"{t}.nw"}),
                      Node(f"{t}.lin", "linear", (f"{t}.nin",), (f"{t}.o",), {}, {"weight": f"{t}.w"}),
                      Node(f"{t}.r", "hc_residual", (x, f"{t}.post", f"{t}.o", f"{t}.comb"), (f"{t}.s",))]
            x = f"{t}.s"
    nodes.append(Node("head", "hc_collapse", (x,), ("out",), {"hc": hc}))
    return Graph("tiny_mhc", {}, ("x0",), ("out",), nodes)


def test_tiny_graph_fused_equals_unfused(monkeypatch):
    mx = pytest.importorskip("mlx.core")
    if not mx.metal.is_available():
        pytest.skip("no Metal GPU")
    from kyojin_core.backends.mlx import MLXBackend
    from kyojin_core.graph.exec import Executor
    hc, H = 4, 256
    g = _tiny(hc, H)
    r = np.random.default_rng(0)
    W = {}
    for n in g.nodes:
        t = n.id.rsplit(".", 1)[0]
        if n.block == "hc_gates":
            W[f"{t}.fn"] = mx.array((r.standard_normal((24, hc * H)) / np.sqrt(hc * H)).astype(np.float32))
            W[f"{t}.base"] = mx.array((0.1 * r.standard_normal(24)).astype(np.float32))
            W[f"{t}.scale"] = mx.array(np.array([0.9, 1.1, 1.3], np.float32))
            W[f"{t}.nw"] = mx.array((1 + 0.1 * r.standard_normal(H)).astype(np.float32))
            W[f"{t}.w"] = mx.array((r.standard_normal((H, H)) / np.sqrt(H)).astype(np.float32))
    x0 = mx.array(r.standard_normal((1, hc, H)).astype(np.float32))
    old = mx.default_device()
    mx.set_default_device(mx.gpu)
    try:
        mx.set_default_device(mx.cpu)                          # unfused reference: the pure-mx gates (the Metal kernels need the gpu default device)
        with mx.stream(mx.cpu):
            ref = mx.array(np.array(Executor(g, MLXBackend(), W.get).run(x0=x0)["out"]))
        mx.set_default_device(mx.gpu)
        ex = Executor(g, MLXBackend(), W.get)
        assert count(ex.g).get("hc_residual_pre_norm", 0) == 3 and count(ex.g).get("hc_pre_norm", 0) == 1
        out = ex.run(x0=x0)["out"]
        np.testing.assert_allclose(np.array(out), np.array(ref), rtol=1e-4, atol=1e-4)
    finally:
        mx.set_default_device(old)
