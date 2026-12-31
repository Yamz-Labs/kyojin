"""idx_topk.topk_finite (one radix threadgroup per row + finite-only tail) gives the same indices as the multi-threadgroup idxfast.topk_mt on every score shape the
indexers produce: random, heavy ties, zeros of both signs, causal -inf tails, -inf holes (candidate mask), rows with fewer than k finite scores."""
import numpy as np
import pytest

mx = pytest.importorskip("mlx.core")
pytestmark = pytest.mark.skipif(mx.default_device() != mx.gpu, reason="Metal kernels")
from kyojin_core.ext.mlx import idx_topk as IT  # noqa: E402


def _case(kind, R, S, rng):
    a = rng.standard_normal((R, S)).astype(np.float32)
    if kind == "ties":
        a = rng.integers(0, 30, (R, S)).astype(np.float32)
    elif kind == "zeros":
        a = rng.integers(-2, 3, (R, S)).astype(np.float32) * 0.0 + rng.integers(0, 2, (R, S)).astype(np.float32) * np.where(rng.random((R, S)) < .5, -0.0, 0.0)
    elif kind == "causal":
        for r in range(R):
            a[r, (r * 37) % S + 1:] = -np.inf
    elif kind == "holes":
        a[rng.random((R, S)) < 0.6] = -np.inf
    elif kind == "short":
        a[:, 5:] = -np.inf
    return a


def _mt(sc, R, S, k):
    return IT.topk_mt(sc, mx.full((R,), S, dtype=mx.int32), k).astype(mx.int32)


@pytest.mark.parametrize("kind", ["rand", "ties", "zeros", "causal", "holes", "short"])
@pytest.mark.parametrize("R,S,k", [(7, 3000, 64), (33, 9000, 512), (5, 20000, 2048)])
def test_topk_exact_matches_topk_mt(kind, R, S, k):
    a = _case(kind, R, S, np.random.default_rng(R * S + len(kind)))
    sc = mx.array(a)
    got, ref = IT.topk_exact(sc, k), _mt(sc, R, S, k)
    mx.eval(got, ref)
    assert np.array_equal(np.array(got), np.array(ref))


@pytest.mark.parametrize("kind", ["rand", "ties", "zeros", "causal", "holes", "short"])
@pytest.mark.parametrize("R,S,k", [(7, 3000, 64), (33, 9000, 512), (5, 20000, 2048)])
@pytest.mark.parametrize("dt", ["float32", "float16", "bfloat16"])
def test_topk_finite_is_mt_without_the_fillers(kind, R, S, k, dt):
    a = _case(kind, R, S, np.random.default_rng(R * S + len(kind)))
    sc = mx.array(a).astype(getattr(mx, dt))
    a = np.array(sc.astype(mx.float32))
    got, one = np.array(IT.topk_finite(sc, k)), np.array(IT.select_finite(sc, k))
    ref = np.array(_mt(sc, R, S, k))
    ref = np.sort(np.where(np.take_along_axis(a, ref, 1) > -np.inf, ref, S), axis=1)
    ref = np.where(ref >= S, -1, ref)
    assert np.array_equal(got, ref) and np.array_equal(one, ref)


def test_a_score_that_is_not_finite_is_never_selected():
    sc = np.random.default_rng(3).standard_normal((2, 3000)).astype(np.float32)
    sc[0, ::3], sc[0, 1::7], sc[1, 50:] = np.inf, np.nan, -np.inf
    for k in (64, 2048):
        want = [np.sort(f[np.argsort(-r[f], kind="stable")][:k]) for r in sc for f in [np.flatnonzero(np.isfinite(r))]]
        for row, w in zip(np.array(IT.select_finite(mx.array(sc), k)), want):
            assert np.array_equal(row[:len(w)], w) and (row[len(w):] == -1).all()


@pytest.mark.parametrize("R", [3, 12, 20])
def test_topk_of_more_ids_than_keys_is_mt(R):
    sc = mx.array(_case("holes", R, 40, np.random.default_rng(R)))
    got, ref = IT.topk(sc, 64), _mt(sc, R, 40, 64)
    assert got.shape == ref.shape and np.array_equal(np.array(got), np.array(ref))


@pytest.mark.parametrize("dt", ["float16", "bfloat16", "float32"])
@pytest.mark.parametrize("R,S", [(1, 1), (1, 3), (1, 7), (2, 3), (3, 2), (1, 8)])
def test_fewer_than_8_scores(R, S, dt):
    """MLX binds an input of fewer than 8 elements in the `constant` address space: every batched route compiles on it and picks the same keys"""
    a = np.random.default_rng(R * 10 + S).permutation(R * S).reshape(R, S).astype(np.float32) - 2
    sc, lens, k = mx.array(a).astype(getattr(mx, dt)), mx.full((R,), S, dtype=mx.int32), min(2, S)
    want = np.sort(np.argsort(-a, axis=1, kind="stable")[:, :k], axis=1)
    fused, mask = IT.select_fused(sc, lens, k, 2)
    for got in (IT.topk_mt(sc, lens, k), IT.topk_exact(sc, k), IT.topk_finite(sc, k), IT.select_sessions(sc, S, lens, R, k), IT.topk(sc, k), IT.topk(sc, k, lens), fused):
        assert np.array_equal(np.array(got), want)
    assert np.array(mask).all() and np.array(IT.candidate_mask_sessions(sc, S, lens, R, 2)).all()      # one block per row: the last block is always kept


@pytest.mark.parametrize("dt", ["float16", "bfloat16", "float32"])
@pytest.mark.parametrize("S", [5, 40, 1500, 20001])
@pytest.mark.parametrize("k", [2, 3, 7, 8])
def test_few_kept_blocks_and_keys(S, k, dt):
    """k under 8: the mask of the k best 8-key blocks (the last one always kept) and the k best keys, one row and three, on a whole key of every score type"""
    R, nb = 3, (S + 7) // 8
    a = np.random.default_rng(S + k).standard_normal((R, S)).astype(np.float32)
    sc = mx.array(a).astype(getattr(mx, dt))
    a, lens, n = np.array(sc.astype(mx.float32)), mx.full((R,), S, dtype=mx.int32), mx.array([S], dtype=mx.int32)
    best = np.stack([np.pad(r, (0, nb * 8 - S), constant_values=-np.inf).reshape(nb, 8).max(1) for r in a])
    best[:, -1] = np.inf
    keep = np.zeros((R, nb), bool)
    np.put_along_axis(keep, np.argsort(-best, axis=1, kind="stable")[:, :k], True, axis=1)
    want = np.repeat(keep, 8, axis=1)[:, :S]
    assert np.array_equal(np.array(IT.candidate_mask_sessions(sc, S, lens, R, k)), want)
    keys = np.sort(np.argsort(-a, axis=1, kind="stable")[:, :k], axis=1)
    for r in range(R):
        assert np.array_equal(np.array(IT.candidate_mask(sc[r], n, S, k)), want[r])
        assert np.array_equal(np.array(IT.select(sc[r], n, S, min(k, S))), keys[r])


@pytest.mark.parametrize("kind", ["rand", "ties", "zeros", "causal", "holes", "short", "comb"])
@pytest.mark.parametrize("R,S,k", [(5, 24576, 2048), (9, 40000, 512), (4, 131072, 2048), (3, 262144, 2048)])
def test_the_sampled_bound_selects_the_same_ids(kind, R, S, k):
    """a row the sample misleads (every sampled key high or low, piles of equal scores, too few finite keys) is ranked whole: same ids"""
    M, step, rank, room = IT.sample_plan(S, k)
    assert k < room <= IT.SAMPLE_ROOM and M * step <= S and rank < M
    a = _case(kind, R, S, np.random.default_rng(S + k))
    if kind == "comb":
        i = np.arange(M, dtype=np.uint64)
        at = (i * step + (((i * 2654435761) & 0xFFFFFFFF) >> 7) % step).astype(int)
        a[0, at] += 100.0                                          # the sample holds the best keys only
        a[1, at] -= 100.0                                          # and none of them
    sc = mx.array(a)
    whole = IT._select_rows("kyojin_tok_select", sc, S, mx.array([S] * R, dtype=mx.int32), R, k, 0, 4, k, mx.int32, True)
    assert np.array_equal(np.array(IT.select_sampled(sc, k)), np.array(whole))


def test_a_short_row_or_a_wide_k_is_ranked_whole():
    assert IT.sample_plan(8192, 64) is None and IT.sample_plan(16384, 2048) is None and IT.sample_plan(131072, 8192) is None
