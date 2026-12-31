"""engine/tq_rows: the three tiers of a stored TQ row, on every OpTable"""
import numpy as np
import pytest

from kyojin_core.engine import tq_rows as T
from kyojin_core.engine.tq_rows import block_rows, overlay_rows, past_rows
from kyojin_core.graph.ops import get_ops


@pytest.mark.parametrize("fw", ["mlx", "torch"])
def test_tier_rows(fw):
    pytest.importorskip("mlx.core" if fw == "mlx" else "torch")
    o = get_ops(fw)

    def rows(base):                                      # (lo, hi) -> [1, hi - lo, 2] tagged with the tier and the position
        return lambda lo, hi: o.asarray(np.repeat(np.arange(lo, hi, dtype=np.float32)[None, :, None] + base, 2, axis=2))

    for n, sink, window in ((20, 3, 5), (20, 0, 5), (20, 3, 0), (2, 4, 8), (6, 4, 8)):
        want = [p + (100 if p < min(sink, n) else 300 if p >= n - window else 200) for p in range(n)]
        for a, b in ((0, n), (1, n), (0, max(1, n // 2))):
            got = o.to_numpy(past_rows(o, a, b, n, sink, window, rows(200), rows(100), rows(300)))
            assert got[0, :, 0].tolist() == want[a:b], (n, sink, window, a, b)

    idx, mask = o.asarray(np.array([2, 0, 1], np.int32)), o.asarray(np.array([True, True, False]))
    last = o.asarray(np.array([False, True, False]))
    got = o.to_numpy(overlay_rows(o, rows(0)(0, 3), ((rows(100)(0, 3), idx, mask), (rows(200)(0, 3), idx, last))))
    assert got[0, :, 0].tolist() == [102, 200, 2]


@pytest.mark.parametrize("fw", ["mlx", "torch"])
def test_block_rows(fw):
    pytest.importorskip("mlx.core" if fw == "mlx" else "torch")
    o = get_ops(fw)
    got = o.to_numpy(block_rows(o, o.asarray(np.array([[2, 0], [1, 3]], np.int32)), o.asarray(np.array([12, 20], np.int32)), 4))
    assert got.tolist() == [[8, 9, 10, 11, 0, 1, 2, 3, 12, 13, 14, 15], [4, 5, 6, 7, 12, 13, 14, 15, 20, 21, 22, 23]]


@pytest.mark.parametrize("fw", ["mlx", "torch"])
def test_block_positions_and_decode_policy(fw):
    pytest.importorskip("mlx.core" if fw == "mlx" else "torch")
    o = get_ops(fw)
    i32 = lambda x: o.asarray(np.array(x, np.int32))
    idx, ok = T.block_positions(o, i32([[2, 0]]), o.asarray(np.array([[True, False]])), i32([12]), 4, i32([14]))
    assert o.to_numpy(idx)[0].astype(int).tolist() == [8, 9, 10, 11, 0, 1, 2, 3, 12, 13, 14, 15]
    assert o.to_numpy(ok)[0].astype(bool).tolist() == [True] * 4 + [False] * 4 + [True, True, False, False]
    assert T.decode_rows(8, 2, 8, 32) and not T.decode_rows(8, 2, 9, 32) and not T.decode_rows(64, 2, 3, 32)
    assert T.decode_rows(8, 2, 1, 0) and not T.decode_rows(8, 2, 2, 0)
    assert T.stale_span(100, 100, 16) == (100, 100) and T.stale_span(95, 100, 16) == (79, 84) and T.stale_span(130, 100, 16) == (114, 130)


@pytest.mark.parametrize("fw", ["mlx", "torch"])
def test_chunked_attend_equals_one_softmax(fw):
    pytest.importorskip("mlx.core" if fw == "mlx" else "torch")
    o = get_ops(fw)
    r = np.random.default_rng(0)
    s = r.standard_normal((3, 40)).astype(np.float32)
    s[2, :16] = -np.inf                                  # a row that sees nothing in the first chunk
    v = r.standard_normal((40, 5)).astype(np.float32)

    def attend(a, b):
        part = s[:, a:b]
        with np.errstate(invalid="ignore", divide="ignore"):
            lse = np.log(np.exp(part).sum(-1)).astype(np.float32)
            out = np.nan_to_num(np.exp(part - lse[:, None]) @ v[a:b]).astype(np.float32)
        return o.asarray(out), o.asarray(lse)

    out, lse = T.chunked_attend(o, 40, 16, attend)
    p = np.exp(s - np.log(np.exp(s).sum(-1))[:, None])
    np.testing.assert_allclose(o.to_numpy(out), p @ v, atol=1e-5)
    np.testing.assert_allclose(o.to_numpy(lse), np.log(np.exp(s).sum(-1)), atol=1e-5)
    assert T.chunk_rows(1 << 20, 2, 128, 0, 256) == 2048 and T.chunk_rows(1 << 20, 2, 128, 1 << 30, 256) == 256
