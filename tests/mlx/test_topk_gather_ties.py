"""DSA gathered top-k (idx_topk.topk_exact, one radix select threadgroup per row): with EXACT boundary ties the kept set is the
stable top-k (ties -> the EARLIEST keys, = TorchRef / _top_mask), the indices come back ascending, and two runs agree. Kernel only: no model, tiny."""
import numpy as np
import pytest

mx = pytest.importorskip("mlx.core")
from kyojin_core.ext.mlx import idx_topk as _IDX  # noqa: E402


pytestmark = pytest.mark.skipif(not mx.metal.is_available(), reason="Metal radix top-k kernel")


def _ref(row, k):
    return np.sort(np.argsort(-row, kind="stable")[:k])


@pytest.mark.parametrize("levels", [2, 7, 50])
def test_gathered_topk_breaks_exact_ties_to_the_earliest_keys(levels):
    rng = np.random.default_rng(levels)
    R, S, K = 6, 20000, 2048
    sc = rng.integers(0, levels, (R, S)).astype(np.float32)            # few distinct values: huge tie groups straddling the boundary
    mx.set_default_device(mx.gpu)
    a = np.array(_IDX.topk_exact(mx.array(sc), K))
    b = np.array(_IDX.topk_exact(mx.array(sc), K))
    assert (a == b).all(), "two runs differ"
    for r in range(R):
        assert (np.diff(a[r]) > 0).all(), "indices not strictly ascending"
        assert (a[r] == _ref(sc[r], K)).all(), f"row {r}: kept set != stable top-k"


def test_gathered_topk_with_masked_rows_keeps_every_visible_key():
    rng = np.random.default_rng(1)
    S, K = 12000, 2048
    sc = rng.integers(0, 3, (3, S)).astype(np.float32)
    sc[0, 1500:] = -np.inf                                              # 1500 visible < K: all of them must be kept
    sc[1, 2100:] = -np.inf                                              # 2100 visible > K: stable top-k among them
    mx.set_default_device(mx.gpu)
    a = np.array(_IDX.topk_exact(mx.array(sc), K))
    assert set(range(1500)) <= set(a[0].tolist())
    assert (a[1] == _ref(sc[1], K)).all() and (a[2] == _ref(sc[2], K)).all()
