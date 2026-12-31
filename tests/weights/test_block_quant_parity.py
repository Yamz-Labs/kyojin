"""weights/fake_quant and graph/engram_block.qk_tail: one body, same values on both array libraries (CPU)."""
import numpy as np
import pytest

torch = pytest.importorskip("torch")
mx = pytest.importorskip("mlx.core")

from kyojin_core.graph.engram_block import qk_tail
from kyojin_core.graph.ops import get_ops
from kyojin_core.weights import fake_quant as FQ


def _np(x):
    return np.asarray(x.float()) if torch.is_tensor(x) else np.array(x.astype(mx.float32))


def _data(shape, seed=0):
    rng = np.random.default_rng(seed)
    a = (rng.standard_normal(shape) * np.exp(rng.uniform(-6, 6, shape[:-1] + (1,)))).astype(np.float32)
    a.reshape(-1, shape[-1])[0] = 0.0                      # an all-zero block
    return a


@pytest.fixture(autouse=True)
def _cpu():
    prev = mx.default_device()
    mx.set_default_device(mx.cpu)
    yield
    mx.set_default_device(prev)


@pytest.mark.parametrize("fn,block", [(FQ.fp8_ue8m0, 32), (FQ.fp4_ue8m0, 32), (FQ.fp4_e4m3, 16)])
def test_round_trips_are_bit_equal(fn, block):
    a = _data((3, 5, 4 * block))
    t = fn(get_ops("torch"), torch.from_numpy(a), block)
    m = fn(get_ops("mlx"), mx.array(a), block)
    np.testing.assert_array_equal(_np(t), _np(m))
    assert not np.array_equal(_np(t), a)


def test_qk_tail_matches():
    T, hc, D = 4, 2, 32
    x, rows = _data((T, hc, D), 1) / 100, _data((T, 4, 16), 2)
    q, k, kv = _data((hc, D), 3), _data((hc, D), 4), _data((hc * D + D, 4 * 16), 5) / 100
    out = []
    for name, arr in (("torch", torch.from_numpy), ("mlx", mx.array)):
        o = get_ops(name)
        out.append(_np(qk_tail(o, o.linear, lambda e: FQ.fp8_ue8m0(o, e), arr(x), arr(rows), 1e-6, arr(q), arr(k), arr(kv))))
    np.testing.assert_allclose(out[0], out[1], rtol=1e-5, atol=1e-6)
    assert not np.array_equal(out[0], x)
