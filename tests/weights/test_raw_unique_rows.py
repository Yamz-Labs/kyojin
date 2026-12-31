import numpy as np
import pytest

from kyojin_core.weights.rowtable import raw_unique_rows


class _T:
    def __init__(self, a):
        self.a = a

    def view(self):
        return self.a.reshape(-1)


def test_fallback_distinct_rows_and_range():
    a = np.arange(5 * 6, dtype=np.uint8).reshape(5, 6)
    inv, raw = raw_unique_rows(None, _T(a), np.array([3, 1, 3, 0], dtype=np.int64), 5, 6)
    assert raw.shape == (3, 6) and np.array_equal(raw[inv], a[[3, 1, 3, 0]])
    with pytest.raises(IndexError):
        raw_unique_rows(None, _T(a), np.array([5], dtype=np.int64), 5, 6)


def test_reader_path_uses_weight_part():
    class R:
        def read_unique(self, idx):
            return np.zeros(len(idx), dtype=np.int64), {"weight": np.ones((1, 4), np.uint8)}
    inv, raw = raw_unique_rows(R(), None, np.array([2, 2]), 9, 4)
    assert raw.shape == (1, 4) and inv.tolist() == [0, 0]
