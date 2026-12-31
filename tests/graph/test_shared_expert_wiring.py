# SPDX-License-Identifier: MIT
"""One wiring contract for folding a shared expert into the routed sum (CUDA and ROCm patterns)."""
from types import SimpleNamespace

import pytest

from kyojin_core.graph.spec import Node

W = {"gate": "g", "up": "u", "down": "d"}


def _span(gated, add_params=None, outs=("f",), sh_params=None):
    ex = Node("e", "moe_experts", ("x", "sel", "w"), ("re",), {}, W)
    sh = Node("s", "dense_mlp", ("x",), ("sh",), sh_params or {}, W)
    mid = [Node("g", "linear", ("x",), ("gl",), {}, {"weight": "gw"}), Node("sg", "sigmoid_gate", ("sh", "gl"), ("shs",), {}, {})] if gated else []
    ad = Node("a", "add", ("re", "shs" if gated else "sh"), ("f",), add_params or {}, {})
    return SimpleNamespace(nodes=[ex, sh, *mid, ad], outs=outs)


@pytest.mark.parametrize("gated", [True, False])
def test_wiring(gated):
    from kyojin_core.graph.fuse_moe import shared_expert_wiring as ok
    assert ok(_span(gated))
    assert not ok(_span(gated, add_params={"scale": 0.5}))
    assert not ok(_span(gated, outs=("f", "re")))
    assert not ok(_span(gated, sh_params={"beta": 1.0}))


def test_rocm_plain_span_with_scaled_add_runs_per_node(monkeypatch):
    pytest.importorskip("torch")
    from kyojin_core.graph import moe_shared as MS
    monkeypatch.setitem(MS.ROUTES, "fold", lambda layer: pytest.fail("the span is not wired as a shared expert"))
    be = SimpleNamespace(_exl3_kernels=object())
    assert MS.span_fn(("fold",))(be, _span(False, add_params={"scale": 0.5}), {}, None, {}) is None      # the executor runs its nodes
