"""graph/weight_cache.widened on mlx: the cached widened weight gives the same bits as the per-call astype, is made once, and is safe under mx.compile (CPU)."""
import numpy as np
import pytest

mx = pytest.importorskip("mlx.core")

from kyojin_core.graph import weight_cache as WC
from kyojin_core.graph.ops import get_ops
from kyojin_core.backends.mlx import MLXBackend  # noqa: E402


@pytest.fixture
def cache_on():
    WC._WIDE.clear()
    yield
    WC._WIDE.clear()


def test_over_the_size_cap_is_plain_astype(cache_on, monkeypatch):
    monkeypatch.setattr(WC, "_WIDE_MAX_BYTES", 0)
    w = mx.array(np.arange(12, dtype=np.float32).reshape(3, 4)).astype(mx.bfloat16)
    a, b = WC.widened(get_ops("mlx"), w, mx.float32), WC.widened(get_ops("mlx"), w, mx.float32)
    assert a is not b and not WC._WIDE


def test_cached_once_and_exact(cache_on):
    w = mx.array(np.random.default_rng(0).standard_normal((64, 32)).astype(np.float32)).astype(mx.bfloat16)
    a, b = WC.widened(get_ops("mlx"), w, mx.float32), WC.widened(get_ops("mlx"), w, mx.float32)
    assert a is b and a.dtype == mx.float32
    assert np.array_equal(np.array(a), np.array(w.astype(mx.float32)))
    assert WC.widened(get_ops("mlx"), a, mx.float32) is a                                   # same dtype: no copy


def test_router_same_bits(monkeypatch):
    r = np.random.default_rng(2)
    E, H = 16, 32
    x = mx.array(r.standard_normal((1, H)).astype(np.float32))
    router = mx.array(r.standard_normal((2 * E, H)).astype(np.float32)).astype(mx.bfloat16)
    kw = dict(top_k=4, score="sigmoid", norm=True, scale=1.0, router=router, bias=None, n_routers=2)
    with monkeypatch.context() as m:
        m.setattr(WC, "_WIDE_MAX_BYTES", 0)                                     # uncached reference: the plain astype
        s0, w0 = MLXBackend().moe_route(x, **kw)
    WC._WIDE.clear()
    s1, w1 = MLXBackend().moe_route(x, **kw)
    assert np.array_equal(np.array(s0), np.array(s1)) and np.array_equal(np.array(w0), np.array(w1)) and len(WC._WIDE) == 1
    WC._WIDE.clear()


def test_trace_first_falls_back(cache_on):
    """first call INSIDE a trace: eval is refused, the uncached convert is used, nothing cached, result still right"""
    w = mx.array(np.ones((8, 8), np.float32)).astype(mx.bfloat16)
    f = mx.compile(lambda a: a @ WC.widened(get_ops("mlx"), w, mx.float32).T)
    out = f(mx.ones((1, 8)))
    assert np.allclose(np.array(out), 8.0)
