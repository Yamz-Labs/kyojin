# SPDX-License-Identifier: MIT
"""Every router gate selects through the public moe_route entry on decode rows (a missing kernel crashed softmax / sigmoid), equal to the reference body."""
import pytest

mx = pytest.importorskip("mlx.core")


@pytest.mark.parametrize("score", ["softmax", "sigmoid", "sqrtsoftplus"])
@pytest.mark.parametrize("rows", [1, 4, 12])
def test_route_gate_equals_reference(score, rows):
    from kyojin_core.backends.mlx import MLXBackend
    from kyojin_core.backends.mlx_moe_dispatch import route_block
    from kyojin_core.graph.moe_block import route
    be = MLXBackend()
    x, router = mx.random.normal((rows, 64), key=mx.random.key(1)), mx.random.normal((16, 64), key=mx.random.key(2))
    bias = mx.zeros((16,)) if score == "sqrtsoftplus" else None
    kw = dict(top_k=4, score=score, norm=True, scale=1.0, bias=bias, eps=1e-20)
    sel, w = route_block(be, x, router=router, **kw)
    ref_sel, ref_w = route(be.OPS, x @ router.T, **kw)
    assert sel.tolist() == ref_sel.tolist()
    assert mx.abs(w - ref_w).max().item() < 1e-5
