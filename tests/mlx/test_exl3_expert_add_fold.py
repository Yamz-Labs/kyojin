# SPDX-License-Identifier: MIT
"""One row of routed trellis experts: the arrival counters of the chain are kept between calls (every set ends at zero), and the residual add after the
experts runs in the tail of their down launch with the bits of the add + norm launch."""
from types import SimpleNamespace as NS

import numpy as np
import pytest

mx = pytest.importorskip("mlx.core")
pytestmark = pytest.mark.skipif(mx.default_device() != mx.gpu or not mx.metal.is_available(), reason="needs the Metal kernels")

from kyojin_core.ext.mlx import decfuse as DF, gpu_port_glue as GP, moe as M  # noqa: E402
from kyojin_core.graph.lazy_fold import _lazy_get  # noqa: E402
from tests.core.test_mlx_moe_chain_concurrent import _stack  # noqa: E402

E, TOPK, H, WIDE = 8, 4, 512, 768


@pytest.fixture(autouse=True)
def _on_the_gpu(_restore_kernel_switches):
    mx.set_default_device(mx.gpu)


def _layer(cb, h=H):
    ks = [3, 4] * (E // 2)
    return M.MoeGather(_stack(h, WIDE, ks, 1, cb), _stack(h, WIDE, ks, 2, cb), _stack(WIDE, h, ks, 3, cb), TOPK)


def _call(r, rows=1, h=H):
    return (mx.array((r.standard_normal((rows, h)) * 0.5).astype(np.float16)), mx.array(np.stack([r.choice(E, TOPK, replace=False) for _ in range(rows)]).astype(np.int32)),
            mx.array(np.full((rows, TOPK), 0.01, np.float32)))


@pytest.mark.parametrize("cb, H", [("mul1", H), ("mcg", H), ("mcg", 5120)])                 # 5120: two 128-column blocks share a sum of the squares
def test_the_add_in_the_down_launch_has_the_bits_of_the_add_and_norm_launch(cb, H):
    r, m = np.random.default_rng(0), _layer(cb, H)
    assert m.chain_ok(1)
    norm = NS(weight=mx.array(r.uniform(0.2, 2.0, H).astype(np.float16)), eps=1e-6)
    for _ in range(8):
        c, res = _call(r, h=H), mx.array(r.standard_normal((1, H)).astype(np.float16))
        y = m(*c, out_dtype=mx.float16)
        assert _lazy_get(y, "plus") is not None
        h, v = DF.add_rms(y, res, norm)
        h0, v0 = GP.add_rmsnorm(m(*c, out_dtype=mx.float16), res, norm.weight, 1e-6)
        assert mx.array_equal(h, h0).item() and mx.array_equal(v, v0).item() and mx.abs(h - res).max().item() > 0
    assert _lazy_get(m(*_call(r, h=H)), "plus") is None                              # fp32 out: the caller casts it
    assert _lazy_get(m(*_call(r, 2, H), out_dtype=mx.float16), "plus") is None     # two rows


def test_kept_counters_end_at_zero_and_give_the_bits_of_fresh_ones(monkeypatch):
    r, m, fresh = np.random.default_rng(1), _layer("mcg"), _layer("mcg")
    monkeypatch.setattr(fresh, "_ctr_set", lambda rows, which: fresh._counters(mx.zeros((1,)), rows, which))
    kept, own = [], m._ctr_set
    monkeypatch.setattr(m, "_ctr_set", lambda *a: kept.append(own(*a)) or kept[-1])
    calls = [_call(r) for _ in range(70)]                                       # more calls than counter sets
    for c in calls:
        assert mx.array_equal(m(*c), fresh(*c)).item()
    assert len(kept) == 140 and not any(np.array(k).any() for k in kept)
