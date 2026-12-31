"""idx_pick.best_rows (prompt rows: the ids straight from the scoring product) == idx_topk.topk of idx_score.score_rows, id for id"""
import pytest

mx = pytest.importorskip("mlx.core")
from kyojin_core.ext.mlx import idx_pick as IP, idx_score as IS, idx_topk as IT  # noqa: E402

pytestmark = pytest.mark.skipif(not mx.metal.is_available() or not IS._nax(), reason="needs the matrix units of a Metal card")


@pytest.fixture(autouse=True)
def _gpu():
    mx.set_default_device(mx.gpu)                    # the suite may run on the CPU device (tests/conftest.py puts it back)


def _ab(q, w, keys, lens, n, k):
    assert IP.takes(q, w, keys, n, k)
    want = IT.topk(IS.score_rows(q, w, keys, lens=lens, t_max=n), k)
    got = IP.best_rows(q, w, keys, lens, n, k)
    assert mx.array_equal(want, got)
    return got


@pytest.mark.parametrize("T,H,D,N,k", [(64, 4, 128, 16384, 512), (2085, 4, 128, 20011, 256), (130, 2, 64, 40000, 1024), (33, 8, 128, 140003, 2048), (64, 1, 128, 16500, 300)])
def test_the_same_ids(T, H, D, N, k):
    mx.random.seed(3)
    q, w, keys = mx.random.normal((T, H, D)), mx.random.normal((T, H)), mx.random.normal((N + 9, D)).astype(mx.float16)
    if IP.takes(q, w, keys, N, k):
        _ab(q, w, keys, mx.arange(N - T + 1, N + 1), N, k)
    else:
        assert T * H < IS.SLICE_QUERIES


def test_rows_a_bound_misleads_are_ranked_whole():
    """equal scores (a zero query, twin keys, coarse values), rows that see from no key to a few more than k, weights that are all negative"""
    mx.random.seed(4)
    T, H, D, N, k = 64, 4, 128, 140000, 512
    q, w = mx.random.normal((T, H, D)), mx.abs(mx.random.normal((T, H)))
    keys = mx.repeat(mx.random.normal((N // 2, D)), 2, 0).astype(mx.float16)
    row = mx.arange(T)
    q = mx.where((row % 5 == 0)[:, None, None], 0.0, mx.where((row % 5 == 1)[:, None, None], mx.sign(q) * (mx.abs(q) > 2.5), q))
    w = mx.where((row % 7 == 3)[:, None], -w, w)
    lens = mx.array([0, 1, k - 1, k, k + 1, 700, 5000, 6000] + [N - i for i in range(T - 8)])
    got = _ab(q, w, keys, lens, N, k)
    assert int((got[0] >= 0).sum()) == 0 and int((got[2] >= 0).sum()) == k - 1
    coarse = (mx.round(keys * 0.5)).astype(mx.float16)
    _ab(mx.round(q), mx.ones((T, H)), coarse, lens, N, k)


def test_scores_out_of_range_are_never_picked():
    mx.random.seed(5)
    T, H, D, N, k = 40, 4, 128, 20000, 256
    q, w, keys = mx.random.normal((T, H, D)), mx.ones((T, H)), mx.random.normal((N, D))
    keys = mx.where((mx.arange(N) % 97 == 0)[:, None], keys * 3e4, keys).astype(mx.float16)
    _ab(q, w, keys, mx.full((T,), N), N, k)


def test_the_key_store_streams_a_prompt_piece():
    """graph/tokidx.rank over the Metal key store: the streamed selection is the blockwise one"""
    from kyojin_core.backends.mlx_dsa_indexer import KEYS, IdxState
    mx.random.seed(6)
    T, H, D, N, k = 96, 4, 128, 20000, 512
    st = IdxState(cap=N + 500)
    st["ikT"] = mx.random.normal((D, N + 500)).astype(mx.float16)
    q, w, pos = mx.random.normal((T, H, D)), mx.random.normal((T, H)), mx.arange(N - T, N)
    ids = KEYS.stream(st, q, w, pos, k)
    want = KEYS.topk(KEYS.scores(q, w, KEYS.operand(None, st, N, True), pos), k)
    assert mx.array_equal(ids, want)
    assert KEYS.stream(st, q, w, mx.arange(T), k) is None           # too few keys for a sampled bound
