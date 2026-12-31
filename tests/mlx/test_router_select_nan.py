"""fuse.router_select on non-finite rows: an all-NaN logits row (a NaN hidden state upstream) used to leave every selection round without a
winner (no compare holds on NaN keys): chosen = 0xffffffff -> expert id -1 (MoE prefill np.bincount crash / garbage expert reads) and an
out-of-bounds threadgroup write skey[0xffffffff]. Now every unpicked key ranks below the picked mark, NaN and -inf scores last (lowest id first):
ids always valid and distinct, deterministic, and finite rows bit-identical to the stock order."""
import numpy as np
import pytest

mx = pytest.importorskip("mlx.core")
if not mx.metal.is_available():
    pytest.skip("Metal GPU needed", allow_module_level=True)

from kyojin_core.ext.mlx import fuse as F  # noqa: E402

E, K = 384, 6


@pytest.fixture(autouse=True)
def _gpu():
    prev = mx.default_device()
    mx.set_default_device(mx.gpu)
    yield
    mx.set_default_device(prev)


def _ref_ids(lg: np.ndarray, bias: np.ndarray, k: int) -> np.ndarray:
    """stock order on finite rows: key -(sqrt(softplus(x)) + b) ascending, lower id first on ties"""
    s = np.sqrt(np.logaddexp(0.0, lg.astype(np.float64)))
    key = -(s + bias)
    return np.array([np.lexsort((np.arange(len(r)), r))[:k] for r in key])


def _run(lg, bias, k=K):
    ids, wts = F.router_select(mx.array(lg), mx.array(bias), k, True, 2.5)
    mx.eval(ids, wts)
    return np.array(ids), np.array(wts)


def _bias(seed=0):
    return (np.random.default_rng(seed).standard_normal(E) * 0.1).astype(np.float32)


def test_finite_rows_keep_stock_order():
    rng = np.random.default_rng(1)
    lg = (rng.standard_normal((16, E)) * 2).astype(np.float32)
    bias = _bias()
    ids, wts = _run(lg, bias)
    assert (ids == _ref_ids(lg, bias, K)).all()
    s = np.sqrt(np.logaddexp(0.0, lg.astype(np.float64)))
    w = np.take_along_axis(s, ids, axis=1)
    np.testing.assert_allclose(wts, w / (w.sum(1, keepdims=True) + 1e-20) * 2.5, rtol=1e-5)


def test_all_nan_row_gives_valid_distinct_ids_and_leaves_other_rows():
    rng = np.random.default_rng(2)
    lg = (rng.standard_normal((8, E)) * 2).astype(np.float32)
    bias = _bias()
    good, _ = _run(lg, bias)
    lg_bad = lg.copy()
    lg_bad[3] = np.nan
    runs = [_run(lg_bad, bias)[0] for _ in range(3)]
    for ids in runs:
        assert (ids >= 0).all() and (ids < E).all()
        assert all(len(set(r)) == K for r in ids)
        assert (ids[3] == np.arange(K)).all()                      # all ranked last alike: lowest ids, in order
        assert (np.delete(ids, 3, 0) == np.delete(good, 3, 0)).all()
        assert (ids == runs[0]).all()
    # the MoE prefill plan this fed: np.bincount needs non-negative ids
    assert np.bincount(runs[0].reshape(-1), minlength=E).sum() == 8 * K


def test_rows_with_fewer_finite_than_k():
    lg = np.full((2, E), np.nan, dtype=np.float32)
    bias = np.zeros(E, dtype=np.float32)
    lg[0, [7, 200]] = [1.0, 3.0]                                   # 2 finite scores, rest NaN
    lg[1] = 0.5
    bias_m = bias.copy()
    ids, _ = _run(lg, bias)
    assert list(ids[0][:2]) == [200, 7] and list(ids[0][2:]) == [0, 1, 2, 3]
    bias_m[:] = -np.inf                                            # masked experts: -(s + -inf) = +inf keys, all but 3
    bias_m[[10, 20, 30]] = 0.0
    ids_m, _ = _run(lg[1:2], bias_m)
    assert list(ids_m[0][:3]) == [10, 20, 30] and list(ids_m[0][3:]) == [0, 1, 2]


def test_top_k_bounds():
    lg = np.zeros((1, 8), dtype=np.float32)
    with pytest.raises(ValueError):
        F.router_select(mx.array(lg), mx.zeros((8,)), 9, True, 1.0)
