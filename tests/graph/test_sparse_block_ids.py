"""graph/qsa_allow.block_row_ids lists exactly the keys of a block selection, over a numpy table (no framework)."""
import numpy as np
import pytest

from kyojin_core.graph import qsa_allow as QA


class NpOps:
    def arange_like(self, n, ref): return np.arange(n)
    def concat(self, xs, axis=0): return np.concatenate(xs, axis)
    def where(self, c, a, b): return np.where(c, a, b)
    def sort(self, x, axis): return np.sort(x, axis)
    def falses(self, shape, like): return np.zeros(shape, bool)
    def broadcast(self, x, shape): return np.broadcast_to(x, shape)
    def clip(self, x, lo, hi): return np.clip(x, lo, hi)
    def gather(self, x, idx, axis=0): return np.take(x, idx, axis)

    def put_along(self, x, idx, src, axis):
        y = x.copy()
        np.put_along_axis(y, idx, src, axis)
        return y


def _oracle(order, take, pos, n_tot, k, tail):
    """the allow mask, key by key: the taken blocks' visible keys + the row's own tail"""
    m, order, take = np.zeros((len(pos), n_tot), bool), order.tolist(), take.tolist()
    for t, p in enumerate(int(v) for v in pos):
        for b, on in zip(order[t], take[t]):
            if on:
                m[t, b * k:min(b * k + k, p + 1)] = True
        if tail is not None:
            m[t, (p - p % k if tail else p + 1 - (p + 1) % k):p + 1] = True
    return m


@pytest.mark.parametrize("ending", [True, False, None])
def test_selected_keys_equal_the_key_by_key_mask(ending):
    rng, o, k, width = np.random.default_rng(0), NpOps(), 4, 64
    pos = np.arange(30, 46)
    order = np.stack([rng.permutation(width // k)[:5] for _ in pos])               # the row's own block and later ones included
    take = rng.random(order.shape) < 0.7
    ids, ok = QA.block_row_ids(o, order, take, pos, k, ending)
    for row, on, m in zip(ids, ok, _oracle(order, take, pos, width, k, ending)):
        assert sorted(row[on].tolist()) == np.nonzero(m)[0].tolist()               # each key once
    np.testing.assert_array_equal(QA.key_mask(o, ids, ok, width), _oracle(order, take, pos, width, k, ending))
