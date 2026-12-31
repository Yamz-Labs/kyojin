# SPDX-License-Identifier: MIT
"""GLM k-pool indexer prompt rows: the per-row key lists (allow_rows) are the dense allow mask, row for row (tail holding the ending block / not / no tail, several query chunks)."""
import numpy as np
import pytest

mx = pytest.importorskip("mlx.core")

from kyojin_core.backends.mlx import MLXBackend  # noqa: E402
from kyojin_core.graph.qsa_allow import PoolRows  # noqa: E402

T, kp = 200, 4
P = T // kp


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


@pytest.mark.parametrize("tail", [True, False, None])
@pytest.mark.parametrize("seed", [0, 3])
def test_ids_equal_dense_mask(seed, tail):
    r = np.random.default_rng(seed)
    order = mx.array(np.stack([r.permutation(P)[:8] for _ in range(T)]).astype(np.int32))
    pos, be = mx.arange(0, T, dtype=mx.int32), MLXBackend()
    take = order * kp + (kp - 1) <= pos[:, None]
    dense = _oracle(order, take, np.arange(T), T, kp, tail)
    sel = be.allow_rows(order, take, pos, T, kp, tail)
    assert isinstance(sel, PoolRows)
    ids = np.array(sel.key_lists()[0])
    assert ids.shape[0] == T and ids.shape[1] % 32 == 0
    for row, m in zip(ids, dense):
        assert row[row >= 0].tolist() == np.nonzero(m)[0].tolist()
    np.testing.assert_array_equal(np.array(sel.to_dense_mask(T)), dense)
    np.testing.assert_array_equal(np.array(be.allow_rows(order[-5:], take[-5:], pos[-5:], T, kp, tail)), dense[-5:])     # decode rows: the mask itself
