"""engine/kv_window: the growing sink + ring + pool store against plain arrays, with each OpTable"""
import numpy as np
import pytest

from kyojin_core.engine.kv_window import TieredCache


@pytest.fixture(params=["torch", "mlx"])
def backend(request):
    pytest.importorskip("torch" if request.param == "torch" else "mlx.core")
    from kyojin_core.graph.ops import get_ops
    o = get_ops(request.param)
    return o, lambda a: o.asarray(a, "float32"), lambda x: np.asarray(o.to_numpy(x))


class _Cache(TieredCache):
    """unquantized pool: what is read back must be the rows that went in"""
    NPOOL, sink, window, margin = 2, 3, 8, 2

    def __init__(self, o):
        self.o = o
        self._reset()

    def _cap(self):
        return self.kq[0].shape[2]

    step = 16

    def _fresh_pool(self, keys, values, rows):
        return tuple((self.o.zeros((*x.shape[:2], rows, x.shape[3]), x.dtype, x),) for x in (keys, values))

    def _write_pool(self, prev, keys, values):
        for t, x in ((self.kq, keys), (self.vq, values)):
            t[0][:, :, prev:self.offset] = x

    def _deq_rows(self, lo, hi):
        return self.kq[0][:, :, lo:hi], self.vq[0][:, :, lo:hi]

    def _pool_state(self):
        return [self.kq[0][:, :, :self.offset], self.vq[0][:, :, :self.offset]]

    def _load_pool(self, v):
        self.kq, self.vq = (v[0],), (v[1],)


def test_append_trim_fork_snapshot(backend):
    o, arr, host = backend
    K = np.random.default_rng(1).standard_normal((1, 2, 60, 4)).astype(np.float32)
    c, n = _Cache(o), 0

    def check(c, n):
        assert c.offset == n
        np.testing.assert_array_equal(host(c.state[0]), K[:, :, :n])
        np.testing.assert_array_equal(host(c.sk), K[:, :, :min(n, 3)])
        held = c.rk.shape[2]
        assert min(n, 8) <= held <= 10
        np.testing.assert_array_equal(host(c.rk), K[:, :, n - held:n])

    for T in (2, 7, 30, 1):
        c.append(arr(K[:, :, n:n + T]), arr(K[:, :, n:n + T]))
        n += T
        check(c, n)
    f = c.fork()
    assert c.trim(2) == 2                       # within the margin: the ring is cut
    check(c, n - 2)
    assert c.trim(20) == 20                     # deeper: the window is refilled from the pool
    check(c, n - 22)
    check(f, n)                                 # the fork kept every row
    r = c.fork()
    r.state = c.state
    check(r, n - 22)
    assert r.nbytes > 0 and not r.empty()
    r.state = []
    assert r.empty() and r.offset == 0
