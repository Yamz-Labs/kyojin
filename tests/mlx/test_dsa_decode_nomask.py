"""Regression test: dsa_decode.score_rows_packed with cand=None (_nomask 8-byte buffer) must compile cleanly in Metal
(MLX passes small buffers in the `constant` address space, so `const device bool* cm = ...` failed shader compilation)."""
import pytest

mx = pytest.importorskip("mlx.core")


def test_score_rows_packed_nomask_compiles_and_runs():
    from kyojin_core.ext.mlx import idx_score as D
    N, S, Ck, t_max = 2, 2, 64, 32
    q = mx.zeros((N, 32, 128), dtype=mx.float16)
    w = mx.ones((N, 32), dtype=mx.float16)
    codes = mx.zeros((S, Ck, 64), dtype=mx.uint8)
    scales = mx.full((S, Ck, 4), 127, dtype=mx.uint8)
    lens = mx.array([16, 24], dtype=mx.int32)
    sess = mx.array([0, 1], dtype=mx.int32)
    out = D.scores_rows(q, w, (codes, scales), lens, t_max, cand=None, sess=sess)
    mx.eval(out)
    assert out.shape == (N, t_max)
    keys = mx.zeros((S, Ck, 128), dtype=mx.float16)
    out2 = D.scores_rows(q, w, keys, lens, t_max, cand=None, sess=sess, nax=False)
    mx.eval(out2)
    assert out2.shape == (N, t_max)
