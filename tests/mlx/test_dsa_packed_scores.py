# SPDX-License-Identifier: MIT
"""FP4-packed decode indexer kernels read the same values as the dense unpacked keys (scores / scores_blocks / scores_rows over (codes, scales))."""
import numpy as np
import pytest

mx = pytest.importorskip("mlx.core")
if not mx.metal.is_available():
    pytest.skip("needs Metal", allow_module_level=True)


def _setup(N=777, seed=5):
    from kyojin_core.ext.mlx import fp4pack
    rng = np.random.default_rng(seed)
    q = mx.array(rng.standard_normal((32, 128)).astype(np.float16) * 0.5)
    w = mx.array(rng.standard_normal((32,)).astype(np.float16) * 0.5)
    keys = mx.array(rng.standard_normal((1, N, 128)).astype(np.float16) * 0.5)
    codes, scales = fp4pack.pack(keys.reshape(-1, 128), 32, False)
    dense = fp4pack.unpack(codes, scales, 32, False, mx.float16).reshape(1, N, 128)
    return q, w, keys, dense, codes, scales


def _np(x):
    mx.eval(x)
    return np.array(x)


def test_scores_packed_matches_masked_dense():
    from kyojin_core.ext.mlx import idx_score as D
    q, w, keys, dense, codes, scales = _setup()
    N = keys.shape[1]
    nn = mx.array([N], dtype=mx.int32)
    cand = mx.ones((N,), dtype=mx.bool_)
    ref = _np(D.scores(q, w, dense[0], nn, N, cand))
    got = _np(D.scores(q, w, (codes, scales), nn, N, cand))
    assert np.array_equal(ref[:N], got[:N])


def test_scores_blocks_packed_matches_dense():
    from kyojin_core.ext.mlx import idx_score as D
    q, w, keys, dense, codes, scales = _setup()
    N = keys.shape[1]
    nn = mx.array([N], dtype=mx.int32)
    cids = mx.array(np.random.default_rng(11).integers(0, N // 8, size=73).astype(np.int32))
    ref = _np(D.scores_blocks(q, w, dense[0], cids, nn, 73))
    got = _np(D.scores_blocks(q, w, (codes, scales), cids, nn, 73))
    assert np.array_equal(ref, got)


def test_scores_rows_codes_matches_dense_rows():
    from kyojin_core.ext.mlx import idx_score as D
    q, w, keys, dense, codes, scales = _setup(N=1024)
    N = keys.shape[1]
    rng = np.random.default_rng(13)
    qr = mx.array(rng.standard_normal((3, 32, 128)).astype(np.float16) * 0.5)
    wr = mx.array(rng.standard_normal((3, 32)).astype(np.float16) * 0.5)
    lens = mx.array([900, 1024, 777], dtype=mx.int32)
    sess = mx.zeros((3,), dtype=mx.int32)
    ref = _np(D.scores_rows(qr, wr, dense, lens, 1024, None, sess, nax=False))
    got = _np(D.scores_rows(qr, wr, (codes[None], scales[None]), lens, 1024, None, sess))
    assert np.array_equal(ref[:2, :900], got[:2, :900]) and np.array_equal(ref[2, :777], got[2, :777])


def test_scores_rows_codes_nax_matches_masked_dense():
    from kyojin_core.ext.mlx import idx_score as D
    q, w, keys, dense, codes, scales = _setup(N=1024)
    rng = np.random.default_rng(17)
    qr = mx.array(rng.standard_normal((4, 32, 128)).astype(np.float16) * 0.5)
    wr = mx.array(rng.standard_normal((4, 32)).astype(np.float16) * 0.5)
    lens = mx.array([1024, 900, 777, 512], dtype=mx.int32)
    sess = mx.zeros((4,), dtype=mx.int32)
    block = rng.random(1024 // 8) < 0.25
    mask = mx.array(np.tile(np.repeat(block, 8), (4, 1)), dtype=mx.bool_)
    ref = _np(D.scores_rows(qr, wr, dense, lens, 1024, mask, sess, nax=False))
    got = _np(D.scores_rows(qr, wr, (codes[None], scales[None]), lens, 1024, mask, sess))
    for r in range(4):                                       # output past lens[r] is uninitialised in both kernels
        L = int(lens[r])
        assert np.array_equal(ref[r, :L], got[r, :L])
