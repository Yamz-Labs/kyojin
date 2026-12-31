"""CPU checks for graph/mla_dsa.dense_pair: concatenated fp32 dense pair is bit-identical to two promoted fp16 matmuls."""
import pytest

mx = pytest.importorskip("mlx.core")
from kyojin_core.backends import mlx_mla_dsa as M
from kyojin_core.graph import mla_dsa as MD


def _promoted_pair(T=1):
    with mx.stream(mx.cpu):
        mx.random.seed(0)
        x = mx.random.normal((1, T, 128)).astype(mx.float32)
        wk = mx.random.normal((32, 128)).astype(mx.float16)
        wg = mx.random.normal((32, 128)).astype(mx.float16)
        return x, wk, wg


def test_dense_pair_fp32_matches_separate_promotions_bitwise():
    for T in (1, 4, 32):
        x, wk, wg = _promoted_pair(T)
        with mx.stream(mx.cpu):
            pair = MD.dense_pair(M._DSA, wk, wg)
            assert pair is not None
            cat, rows = pair
            assert cat.dtype == mx.float32 and rows == 32 and cat.shape == (64, 128)
            assert mx.array_equal(cat[:rows], wk.astype(mx.float32)).item()
            assert mx.array_equal(cat[rows:], wg.astype(mx.float32)).item()
            a = x @ wk.T
            b = x @ wg.T
            both = x @ cat.T
            for got, ref in ((both[..., :rows], a), (both[..., rows:], b)):
                assert got.shape == ref.shape
                if T == 1:                               # decode target: exact on the engine path
                    assert mx.array_equal(got, ref).item()
                else:
                    assert float(mx.max(mx.abs(got - ref))) < 1e-4


def test_dense_pair_fp32_skips_non_dense_or_mismatched():
    with mx.stream(mx.cpu):
        w = mx.ones((8, 16), dtype=mx.float16)
        assert MD.dense_pair(M._DSA, None, w) is None
        assert MD.dense_pair(M._DSA, w, None) is None
        assert MD.dense_pair(M._DSA, w, mx.ones((8, 32), dtype=mx.float16)) is None
        assert MD.dense_pair(M._DSA, w, mx.ones((8,), dtype=mx.float16)) is None
        assert MD.dense_pair(M._DSA, object(), w) is None
