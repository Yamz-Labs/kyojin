# SPDX-License-Identifier: MIT
"""idx_score.score_rows: the one DSA indexer score entry. Shapes / key layouts / quant kinds are parameters:
  "dtype" head contract (DS4.1 / GLM rt kernels): single row (dense), rows, candidate blocks -> the layout branches' bit-exact values;
  "fp32" head contract (Nano H=4): matmul + score_post epilogue (fp32 head terms in head order) for dense and transposed keys == sequential reference."""
import numpy as np
import pytest

mx = pytest.importorskip("mlx.core")
from kyojin_core.ext.mlx import idx_score as IS  # noqa: E402


@pytest.mark.skipif(mx.metal.is_available() is False, reason="Metal kernels")
def test_score_rows_fp32_contract_matches_sequential_reference():
    dev = mx.default_device()
    mx.set_default_device(mx.gpu)
    try:
        mx.random.seed(5)
        for T, H, S in [(1, 4, 4096), (4, 4, 3000), (16, 4, 2048)]:
            q = (mx.random.normal((T, H, 128)) * 0.1).astype(mx.float32)
            w = (mx.random.normal((T, H)) * 0.1).astype(mx.float32)
            kd = (mx.random.normal((S, 128)) * 0.1).astype(mx.float16)       # dense [S, D]
            kT = kd.T                                                          # transposed [D, S]
            pos = mx.arange(50, 50 + T, dtype=mx.int32)
            a = IS.score_rows(q, w, kd, lens=pos + 1, t_max=S, layout="dense")
            b = IS.score_rows(q, w, kT, lens=pos + 1, t_max=S, layout="trans")
            mm = q.reshape(T * H, 128).astype(mx.float16) @ kT
            ref = []
            for r in range(T):
                acc = None
                for h in range(H):
                    p = mx.maximum(mm[r * H + h].astype(mx.float32), 0.0) * w[r, h]
                    acc = p if acc is None else acc + p
                ref.append(acc)
            ref = mx.stack(ref)
            vis = mx.arange(S, dtype=mx.int32)[None, :] < (pos + 1)[:, None]
            ref = mx.where(vis, ref, -mx.inf)
            mx.eval(a, b, ref)
            assert np.array_equal(np.array(a), np.array(ref))
            assert np.array_equal(np.array(b), np.array(ref))
            assert np.array_equal(np.array(a).view(np.uint32), np.array(b).view(np.uint32))
    finally:
        mx.set_default_device(dev)


@pytest.mark.skipif(mx.metal.is_available() is False, reason="Metal kernels")
def test_score_rows_dtype_contract_layouts_are_the_branches():
    dev = mx.default_device()
    mx.set_default_device(mx.gpu)
    try:
        rng = np.random.default_rng(7)
        n, topk, topk_blk = 4096, 64, 512
        f16 = lambda *s: mx.array((rng.standard_normal(s) * 0.3).astype(np.float16))
        q, w, keys = f16(32, 128), f16(32), f16(n, 128)
        nn = mx.array([n], dtype=mx.int32)
        a = IS.score_rows(q, w, keys, lens=n, t_max=n)
        b = IS.scores(q, w, keys, nn, n)
        mx.eval(a, b)
        assert np.array_equal(np.array(a[0]).view(np.uint16), np.array(b[:n]).view(np.uint16))
        # rows (dense) -> same values as the single row kernel on row 0
        qr, wr = f16(2, 32, 128), f16(2, 32)
        lens = mx.array([n, n // 2], dtype=mx.int32)
        r = IS.score_rows(qr, wr, keys[None], lens=lens, t_max=n, sess=mx.zeros((2,), dtype=mx.int32))
        s0 = IS.scores(qr[0], wr[0], keys, mx.array([n // 2], dtype=mx.int32), n // 2)
        mx.eval(r, s0)
        assert np.array_equal(np.array(r[0, :n // 2]), np.array(s0[:n // 2]))
        # candidate blocks entry
        cids = mx.array(np.arange(topk_blk // 8, dtype=np.int32))
        sc_b = IS.score_rows(q, w, keys, lens=n, t_max=n, blocks=cids)
        sc_r = IS.scores_blocks(q, w, keys, cids, nn, int(cids.shape[0]))
        mx.eval(sc_b, sc_r)
        assert np.array_equal(np.array(sc_b).view(np.uint16), np.array(sc_r).view(np.uint16))
    finally:
        mx.set_default_device(dev)
