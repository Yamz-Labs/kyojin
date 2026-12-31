# SPDX-License-Identifier: MIT
"""A compiled program that holds one-launch kernels with arrival counters, run again before its first run finished: every run takes counters of
its own (kernels.traced). With a counter set picked while tracing, the two runs counted in one buffer and summed wrong rows."""
import numpy as np
import pytest

mx = pytest.importorskip("mlx.core")
pytestmark = pytest.mark.skipif(mx.default_device() != mx.gpu or not mx.metal.is_available(), reason="needs the Metal kernels")

from kyojin_core.ext.mlx import kernels as KN  # noqa: E402
from kyojin_core.graph.ops import get_ops  # noqa: E402
from tests.core.test_mlx_moe_chain_concurrent import _stack  # noqa: E402

IN_FLIGHT, TRIES = 8, 25


@pytest.fixture(autouse=True)
def _on_the_gpu(_restore_kernel_switches):
    mx.set_default_device(mx.gpu)


def _wrong(fn, inputs, want) -> int:
    bad = 0
    for _ in range(TRIES):
        out = [fn(*x) for x in inputs]
        mx.eval(out)
        bad += sum(not np.array_equal(np.array(y), w) for y, w in zip(out, want))
    return bad


@pytest.mark.parametrize("rows, kt, nt", [(1, 256, 256), (1, 256, 16), (4, 64, 64)])
def test_a_compiled_dense_linear_in_flight_twice_keeps_its_bits(rows, kt, nt):
    rng = np.random.default_rng(kt + nt)
    tr = rng.integers(0, 2 ** 16, size=(kt, nt, 64), dtype=np.uint16).view(np.int16)
    suh, svh = (rng.choice([-1.0, 1.0], n * 16).astype(np.float16) for n in (kt, nt))
    g = KN.Mul1Gemv(tr, suh, svh, rows=rows, out_dtype=mx.float32, cb="mul1")
    assert g.can_fuse(rows)
    xs = [(mx.array(rng.standard_normal((rows, kt * 16)).astype(np.float16)),) for _ in range(IN_FLIGHT)]
    want = [np.array(g.fused(*x)) for x in xs]
    fn = get_ops("mlx").compile(lambda x: g.fused(x))
    assert _wrong(fn, xs, want) == 0
    assert not KN.tracing()


def test_a_compiled_expert_chain_in_flight_twice_keeps_its_bits():
    from kyojin_core.ext.mlx import moe as M
    E, topk, h, wide = 8, 4, 512, 768
    r = np.random.default_rng(3)
    ks = [3, 4] * (E // 2)
    m = M.MoeGather(_stack(h, wide, ks, 1, "mcg"), _stack(h, wide, ks, 2, "mcg"), _stack(wide, h, ks, 3, "mcg"), topk)
    assert m.chain_ok(1)
    calls = [(mx.array((r.standard_normal((1, h)) * 0.5).astype(np.float16)), mx.array(r.choice(E, topk, replace=False)[None].astype(np.int32)),
              mx.array(np.full((1, topk), 0.01, np.float32))) for _ in range(IN_FLIGHT)]
    want = [np.array(m(*c)) for c in calls]
    fn = get_ops("mlx").compile(lambda x, i, w: m(x, i, w))
    assert _wrong(fn, calls, want) == 0


@pytest.mark.parametrize("via", ["ops", "batch_table"])
def test_a_traced_launch_takes_counters_the_program_cannot_keep(monkeypatch, via):
    """the counters of a traced launch are a fill that hangs on the launch's input; an eager launch keeps the round robin"""
    from kyojin_core.backends.mlx_batch_decode import _Table
    fills, own = [], KN.fresh_counters
    monkeypatch.setattr(KN, "fresh_counters", lambda after, n: fills.append(n) or own(after, n))
    rng = np.random.default_rng(0)
    tr = rng.integers(0, 2 ** 16, size=(16, 16, 64), dtype=np.uint16).view(np.int16)
    g = KN.Mul1Gemv(tr, np.ones(256, np.float16), np.ones(256, np.float16), rows=1, out_dtype=mx.float32, cb="mul1")
    x = mx.array(rng.standard_normal((1, 256)).astype(np.float16))
    mx.eval(g.fused(x))
    assert not fills and g._fnext == 1
    comp = (lambda f: get_ops("mlx").compile(f)) if via == "ops" else (lambda f: _Table().compile(f, [], []))
    fn = comp(lambda v: g.fused(v))
    mx.eval(fn(x))
    mx.eval(fn(x * 2))
    assert len(fills) == 1 and g._fnext == 1                    # one trace, no set taken from the round robin


def test_a_batch_table_compiled_expert_chain_in_flight_keeps_its_bits():
    from kyojin_core.backends.mlx_batch_decode import _Table
    from kyojin_core.ext.mlx import moe as M
    E, topk, h, wide = 8, 4, 512, 768
    r = np.random.default_rng(3)
    ks = [3, 4] * (E // 2)
    m = M.MoeGather(_stack(h, wide, ks, 1, "mcg"), _stack(h, wide, ks, 2, "mcg"), _stack(wide, h, ks, 3, "mcg"), topk)
    assert m.chain_ok(1)
    calls = [(mx.array((r.standard_normal((1, h)) * 0.5).astype(np.float16)), mx.array(r.choice(E, topk, replace=False)[None].astype(np.int32)),
              mx.array(np.full((1, topk), 0.01, np.float32))) for _ in range(IN_FLIGHT)]
    want = [np.array(m(*c)) for c in calls]
    fn = _Table().compile(lambda x, i, w: m(x, i, w), [], [])
    assert _wrong(fn, calls, want) == 0
    assert not KN.tracing()
