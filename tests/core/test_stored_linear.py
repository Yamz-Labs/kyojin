"""graph/stored_linear + linear_merge_run.StackGroup: the one stored-linear body, its shared input and its sibling hand-off, on plain numpy ports."""
import numpy as np

from kyojin_core.graph.linear_merge_run import StackGroup
from kyojin_core.graph.stored_linear import SharedInput, StoredLinear, decoded_product


class _Port(StoredLinear):
    def __init__(self, w, group=None, tile=3):
        self.w, self.group, self.tile, self.out_features, self.decodes = w, group, tile, w.shape[0], []

    def in_view(self, x):
        return x.reshape(-1, x.shape[-1])

    def group_of(self, v):
        return self.group

    def stack(self, w, v):
        return v @ w.T

    def own(self, v):
        n = self.out_features
        return decoded_product(self, v, [(lo, min(n, lo + self.tile)) for lo in range(0, n, self.tile)])[0]

    def decoder(self, v):
        def product(lo, hi):
            self.decodes.append((lo, hi))
            return v @ self.w[lo:hi].T
        return product

    def collect(self, ys, v, ranges):
        out = np.empty((v.shape[0], self.out_features), v.dtype)
        for (lo, hi), y in zip(ranges, ys):
            assert self.decodes[-1] == (lo, hi)                      # one transient tile alive at a time
            out[:, lo:hi] = y
        return [out]

    def cast(self, y, dtype):
        return y.astype(dtype)

    def view_as(self, y, shape):
        return y.reshape(shape)


class _Group(StackGroup):
    @staticmethod
    def sig_of(x):
        return x.tobytes()


def test_tiles_bias_dtype_and_axes():
    r = np.random.default_rng(0)
    w, x, b = r.standard_normal((8, 4)), r.standard_normal((2, 5, 4)), r.standard_normal(8).astype(np.float32)
    ref = (x @ w.T).astype(np.float32) + b
    for tile in (3, 8):
        p = _Port(w, tile=tile)
        y = p.forward(x, np.float32, b)
        assert y.dtype == np.float32 and y.shape == (2, 5, 8)
        np.testing.assert_allclose(y, ref, rtol=1e-6)
        assert p.decodes == ([(0, 3), (3, 6), (6, 8)] if tile == 3 else [(0, 8)])
    np.testing.assert_array_equal(_Port(w).forward(x, np.float32, lambda y: b.astype(y.dtype)), _Port(w).forward(x, np.float32, b))


def test_group_runs_once_per_input_and_drop_forgets_one_member():
    r = np.random.default_rng(1)
    w, x = r.standard_normal((6, 4)), r.standard_normal((3, 4))
    g = _Group("ab", [2, 4], w)
    g.stats = {"launches": 0, "saved": 0, "miss": 0}
    a, b = _Port(w[:2], (g, "a")), _Port(w[2:], (g, "b"))
    np.testing.assert_allclose(a.forward(x, x.dtype), x @ w[:2].T)
    np.testing.assert_allclose(b.forward(x, x.dtype), x @ w[2:].T)
    assert g.stats["launches"] == 1 and not g._park and g._x is None     # nothing of a finished forward is kept
    a.forward(x, x.dtype)
    g.drop("b", x + 1)
    assert "b" in g._park                                                  # another input: not this round's output
    g.drop("b", x)
    assert not g._park


def test_shared_input_is_made_once_per_input():
    s, n = SharedInput(), []
    x, y = np.zeros(2), np.zeros(2)
    make = lambda: n.append(1) or len(n)
    assert s.open(x).get("k", make) == s.open(x).get("k", make) == 1
    assert s.open(y).get("k", make) == 2 and s.open(x).get("k", make) == 3
    assert s.open(x, "sig").get("k", make) == 4 and s.open(y, "sig").get("k", make) == 4      # by content signature
