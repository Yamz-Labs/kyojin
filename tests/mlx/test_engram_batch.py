"""engram_batch (mlx_batch_decode hook of the n-gram engram block) == the per-lane loop of engram(): same rows, same validity, same history advance,
same output (bit for bit with a row-wise linear; f32 GEMM rounding only with a batched matmul)."""
import numpy as np
import pytest

mx = pytest.importorskip("mlx.core")


class _NgTable:
    dim = 8

    def __init__(self, n=4096):
        self._d = np.random.RandomState(3).standard_normal((n, self.dim)).astype(np.float32)

    def rows_np(self, ids, out=None):
        r = self._d[np.asarray(ids, np.int64)]
        if out is None:
            return r
        out[...] = r
        return out

    def rows(self, ids):
        return mx.array(self.rows_np(ids))


def _setup(rowwise: bool):
    from kyojin_core.backends import mlx as _mlx  # noqa: F401
    from kyojin_core.backends.mlx_ngram_engram import NgramEngramBlocks

    class Be(NgramEngramBlocks):
        def linear(self, x, *, weight):
            if rowwise:                                               # one row at a time: the batched pass cannot change a bit
                return mx.concatenate([x[i:i + 1] @ weight.T for i in range(x.shape[0])], axis=0)
            return x @ weight.T

    hc, D, heads, ngram = 2, 8, 2, 3
    n_cols = (ngram - 1) * heads
    rs = np.random.RandomState(5)
    kw = dict(ngram=ngram, heads=heads, hc=hc, head_dim=8, mult=[3, 7, 11], primes=[97, 89, 83, 79], offs=[0, 100, 200, 300],
              token_map=list(range(64)), pad_id=0, kv=mx.array(rs.standard_normal(((hc + 1) * D, n_cols * 8)).astype(np.float32) * 0.1),
              kv_b=mx.array(rs.standard_normal((hc + 1, D)).astype(np.float32)), lookup_norm=mx.ones((n_cols, 8)), gate=mx.ones((D,)),
              hc_scale=mx.zeros((1,)), pre_gamma=mx.ones((D,)), table=_NgTable())
    return Be(), kw, hc, D


@pytest.mark.parametrize("rows", [1, 3])
@pytest.mark.parametrize("rowwise", [True, False])
def test_engram_batch_equals_per_lane_loop(rows, rowwise):
    be, kw, hc, D = _setup(rowwise)
    K = 4
    hist = [[5, 9], [], [33, 2, 61], [70, 1]]                         # each lane its own n-gram history (70: out of the token map)
    loop_st, batch_st = [{} for _ in range(K)], [{} for _ in range(K)]
    for st_l, st_b, h in zip(loop_st, batch_st, hist):
        st_l["toks"], st_b["toks"] = np.asarray(h[-2:], np.int64), np.asarray(h[-2:], np.int64)
    rs = np.random.RandomState(7)
    toks = [int(t) for t in rs.randint(0, 72, K * rows)]
    x = mx.array(rs.standard_normal((K * rows, hc, D)).astype(np.float32))
    ref = []
    for r in range(K):
        be._host_tokens = toks[r * rows:(r + 1) * rows]
        ref.append(be.engram(x[r * rows:(r + 1) * rows], mx.array(be._host_tokens), state=loop_st[r], **kw))
    be._host_tokens = list(toks)
    y = be.engram_batch(x, mx.array(toks), states=batch_st, rows=rows, **kw)
    assert y is not None
    ref = mx.concatenate(ref, axis=0)
    if rowwise:
        assert mx.array_equal(y, ref).item()
    else:
        np.testing.assert_allclose(np.array(y), np.array(ref), rtol=1e-5, atol=1e-6)
    assert [s["toks"].tolist() for s in batch_st] == [s["toks"].tolist() for s in loop_st]


def test_engram_batch_declines_without_host_tokens():
    be, kw, hc, D = _setup(True)
    x = mx.zeros((2, hc, D))
    be._host_tokens = None                                             # a traced pass: the per-lane loop takes it
    assert be.engram_batch(x, mx.array([1, 2]), states=[{}, {}], rows=1, **kw) is None
