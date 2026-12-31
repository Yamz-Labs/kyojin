"""Two-stage / compiled block top-k of the QSA indexer == the plain argpartition over all blocks (same selected set per row)."""
import pytest

mx = pytest.importorskip("mlx.core")
from kyojin_core.graph import qsa_allow as QA
from kyojin_core.graph.ops import get_ops

OPS = get_ops("mlx")


def _ref(qn, blk, cc, P, k, hd):
    sc = QA.block_scores(OPS, qn, blk, cc, hd)
    return mx.argpartition(-sc, kth=k - 1, axis=-1)[:, :k]


@pytest.mark.parametrize("T,P,k", [(16, 9000, 64), (64, 8192, 128), (33, 12345, 100), (16, 3000, 64), (9, 20000, 512)])
def test_block_top_same_set(T, P, k):
    H, hd, r = 4, 32, 4
    mx.random.seed(T + P)
    qn = mx.random.normal((T, H, hd))
    blk = mx.random.normal((P, hd))
    pos = mx.arange(P * r - T, P * r, dtype=mx.int32)
    cc = (pos // r)[:, None]
    got = QA.top_ids(OPS, QA.block_scores(OPS, qn, blk, cc, hd), k)
    ref = _ref(qn, blk, cc, P, k, hd)
    mx.eval(got, ref)
    sc = QA.block_scores(OPS, qn, blk, cc, hd)
    mx.eval(sc)
    import numpy as np
    g, e, s = np.array(got), np.array(ref), np.array(sc)
    for i in range(T):
        assert set(g[i].tolist()) == set(e[i].tolist()) or np.allclose(np.sort(s[i][g[i]]), np.sort(s[i][e[i]]))
