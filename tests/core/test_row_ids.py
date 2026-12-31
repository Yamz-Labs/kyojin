"""graph/qsa_allow.row_ids: the first k set columns of each row, ascending, -1 padded, on every array library."""
import numpy as np
import pytest

from kyojin_core.graph.ops import get_ops
from kyojin_core.graph.qsa_allow import row_ids


@pytest.mark.parametrize("framework", ["torch", "mlx"])
@pytest.mark.parametrize("T,N,k", [(1, 1, 1), (5, 40, 7), (3, 9, 12), (4, 64, 1)])
def test_row_ids_brute(framework, T, N, k):
    lib = pytest.importorskip("torch" if framework == "torch" else "mlx.core")
    flag = np.random.default_rng(T * N + k).random((T, N)) < 0.3
    flag[0] = False
    out = row_ids(get_ops(framework), lib.from_numpy(flag) if framework == "torch" else lib.array(flag), k)
    want = np.full((T, k), -1, np.int32)
    for t in range(T):
        ids = np.flatnonzero(flag[t])[:k]
        want[t, :len(ids)] = ids
    got = np.array(out)
    assert got.dtype == np.int32 and np.array_equal(got, want)
