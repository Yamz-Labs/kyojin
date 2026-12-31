# SPDX-License-Identifier: MIT
"""graph/launch_order: an edge only between heavy nodes that do not depend on each other, only on prompt chunks, nothing kept after the pass."""
from types import SimpleNamespace as NS

import pytest

from kyojin_core.graph import launch_order as LO


def _n(nid, block, ins, outs):
    return NS(id=nid, block=block, ins=tuple(ins), outs=tuple(outs))


def _parallel(layers=2):
    ns, x = [], "x"
    for i in range(layers):
        ns += [_n(f"m{i}", "gdn", [x], [f"a{i}"]), _n(f"w{i}", "add", [x, f"a{i}"], [f"y{i}"]), _n(f"r{i}", "moe_route", [x], [f"s{i}", f"p{i}"]),
               _n(f"e{i}", "moe_latent", [x, f"s{i}", f"p{i}"], [f"b{i}"]), _n(f"u{i}", "add", [f"y{i}", f"b{i}"], [f"x{i}"])]
        x = f"x{i}"
    return NS(nodes=ns)


def test_edges_join_only_independent_heavy_nodes():
    assert LO.plan(_parallel()) == {"e0": "m0", "e1": "m1"}
    seq = NS(nodes=[_n("a", "attn_gqa", ["x"], ["y"]), _n("w", "add", ["x", "y"], ["z"]), _n("e", "moe_experts", ["z"], ["o"]), _n("k", "kda", ["o"], ["q"])])
    assert LO.plan(seq) == {}


def test_an_edge_counts_as_a_dependency():
    g = NS(nodes=[_n("a", "attn_gqa", ["x"], ["1"]), _n("b", "gdn", ["x"], ["2"]), _n("c", "moe_experts", ["2"], ["3"])])
    assert LO.plan(g) == {"b": "a"}


def test_begin_and_the_pass():
    calls = []
    be = NS(run_after=lambda ins, held: (calls.append(held), ins)[1])
    ex = NS(be=be, hook=None, g=_parallel())
    assert LO.begin(ex, NS(size=LO.MIN_ROWS - 1)) is None and LO.begin(ex, None) is None
    assert LO.begin(NS(be=NS(), hook=None, g=ex.g), NS(size=LO.MIN_ROWS)) is None
    assert LO.begin(NS(be=be, hook=print, g=ex.g), NS(size=LO.MIN_ROWS)) is None
    o = LO.begin(ex, NS(size=LO.MIN_ROWS))
    for n in ex.g.nodes:
        assert o.before(n.id, ("in",)) == ("in",)
        o.after(n.id, n.id + "_out")
    assert calls == ["m0_out", "m1_out"] and not o.held


def test_mlx_edge_keeps_the_values():
    mx = pytest.importorskip("mlx.core")
    from kyojin_core.backends.mlx import MLXBackend
    a, b = mx.arange(6.0), mx.arange(4.0) * 2
    got = MLXBackend.run_after(NS(xp=mx), (None, a, "s"), (b, 3))
    assert got[0] is None and got[2] == "s" and mx.array_equal(got[1], mx.arange(6.0))
    assert MLXBackend.run_after(NS(xp=mx), (1, 2), b) == (1, 2)
