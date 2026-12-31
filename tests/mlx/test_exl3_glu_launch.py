# SPDX-License-Identifier: MIT
"""A merged trellis gate and up compute the gated activation in their own launch at one row (fused_group.Exl3Group.glu): the bits of the two products
followed by silu(g) * u, on every counter set, and the dense_mlp route takes it only where it holds."""
from types import SimpleNamespace as NS

import numpy as np
import pytest

mx = pytest.importorskip("mlx.core")
pytestmark = pytest.mark.skipif(mx.default_device() != mx.gpu or not mx.metal.is_available(), reason="needs the Metal kernels")

import mlx.nn as nn  # noqa: E402

from kyojin_core.backends import mlx_dense_ops as D  # noqa: E402
from kyojin_core.ext.mlx import fused_group as G, kernels as KN  # noqa: E402
from kyojin_core.ext.mlx.exl3_linear import Exl3Linear  # noqa: E402
from kyojin_core.graph import block_math as BM  # noqa: E402
from kyojin_core.graph.ops import get_ops  # noqa: E402


@pytest.fixture(autouse=True)
def _on_the_gpu(_restore_kernel_switches):
    mx.set_default_device(mx.gpu)                                               # the reference activation is the one of the step: MLX's GPU kernel


def _linear(rng, cb, K, k, n):
    trellis = rng.integers(-2 ** 15, 2 ** 15, size=(k // 16, n // 16, 16 * K), dtype=np.int16)
    return Exl3Linear(mx.array(trellis), *(mx.array(0.3 * rng.choice([-1.0, 1.0], m).astype(np.float16)) for m in (k, n)), cb=cb)


def _x(rng, rows, k):
    return mx.array(rng.standard_normal((rows, k)).astype(np.float16))


@pytest.mark.parametrize("cb, K, k, n", [("mul1", 4, 1024, 4096), ("mcg", 3, 2048, 768), ("mcg", 5, 512, 1024), ("mul1", 2, 512, 256), ("mul1", 6, 1024, 1024)])
def test_same_bits_on_every_counter_set(cb, K, k, n):
    rng = np.random.default_rng(K)
    g = G.Exl3Group([_linear(rng, cb, K, k, n) for _ in range(2)])
    assert g.glu_ok(1) and not g.glu_ok(2)
    for i in range(KN.Mul1Gemv.FUSED_SETS + 3):
        x = _x(rng, 1, k)
        a, b = g.fused(x)
        for _ in range(1 + i % 2):                                              # every set serves both launches: their counters must not mix
            y = g.glu(x)
            mx.eval(a, b, y)
            w = nn.silu(a) * b
            assert mx.array_equal(y, w).item(), (i, int((y != w).sum().item()), mx.abs(y - w).max().item())


@pytest.mark.parametrize("limit", [0.25, 10.0])
def test_the_limit_of_the_activation_runs_in_the_same_launch(limit):
    rng = np.random.default_rng(7)
    g = G.Exl3Group([_linear(rng, "mul1", 5, 1024, 768) for _ in range(2)])
    o, cut = get_ops("mlx"), 0
    for scale in (1.0, 20.0, 1.0):
        x = _x(rng, 1, 1024) * scale
        a, b = g.fused(x)
        want = BM.glu_act(o, a, b, "swiglu", limit=limit)
        cut += int((mx.abs(b) > limit).sum().item())
        assert mx.array_equal(g.glu(x, limit), want).item()
        assert mx.array_equal(g.glu(x), nn.silu(a) * b).item()                 # the two kernels do not share a cache entry
    assert cut > 0


def test_the_limit_of_many_rows_is_one_launch_of_the_same_bits():
    from kyojin_core.backends.mlx import MLXBackend
    rng, be, o = np.random.default_rng(8), MLXBackend(), get_ops("mlx")
    g, u = (_x(rng, 256, 768) * 8.0 for _ in range(2))
    for limit in (2.0, 10.0):
        y = be._mlp_act(g, u, "swiglu", 0.0, 0.0, limit, (None, None, None), mx.float16)
        assert mx.array_equal(y, BM.glu_act(o, g, u, "swiglu", limit=limit)).item() and y.dtype == mx.float16


def test_the_route_needs_the_group_of_this_gate_and_up():
    rng = np.random.default_rng(0)
    ops = [NS(inner=_linear(rng, "mul1", 4, 512, 1024)) for _ in range(2)]
    kernel = G.Exl3Group([p.inner for p in ops])
    group = NS(ops=ops, kernel=kernel, broken=None)
    be = NS(xp=mx, _lin_merge={id(p): group for p in ops})
    x = _x(rng, 1, 512)
    a, b = kernel.fused(x)
    y = D.glu_launch(be, x[None], *ops)
    assert y.shape == (1, 1, 1024) and mx.array_equal(y[0], nn.silu(a) * b).item()
    assert D.glu_launch(be, x, *ops[::-1]) is None                              # up, gate: another product
    assert D.glu_launch(be, _x(rng, 2, 512), *ops) is None                      # two rows
    assert D.glu_launch(be, x.astype(mx.float32), *ops) is None                 # an fp32 stream keeps its fp32 activation
    assert D.glu_launch(NS(xp=mx), x, *ops) is None                             # nothing merged


def test_unequal_members_have_no_shared_tail():
    rng = np.random.default_rng(1)
    g = G.Exl3Group([_linear(rng, "mul1", 4, 512, n) for n in (1024, 512)])
    assert not g.glu_ok(1)
