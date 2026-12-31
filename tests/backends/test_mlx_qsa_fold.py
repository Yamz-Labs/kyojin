# SPDX-License-Identifier: MIT
"""QSA fixed-state decode block fold: the one-launch Metal kernel matches the stock fp32 op chain and keeps
the indexer allow descriptors bit-identical over a decode run."""
import numpy as np
import pytest

mx = pytest.importorskip("mlx.core")
pytest.importorskip("kyojin_core.backends.mlx_hc_qsa_ple")

from kyojin_core.backends.mlx_hc_qsa_ple import (FixedQsaState, HcQsaPleBlocks, KEEP_ROWS, _OPS)
from kyojin_core.ext.mlx import qsa_fold


@pytest.mark.skipif(not mx.metal.is_available() or mx.default_device() != mx.gpu, reason="Metal GPU only")
def test_qsa_fold_kn_matches_stock_row():
    rng = np.random.default_rng(0)
    hd, r, rope_dim, eps = 128, 64, 64, 1e-6
    R2 = r + KEEP_ROWS
    tail = mx.array(rng.standard_normal((R2, hd)).astype(np.float32))
    kf = mx.array(rng.standard_normal((1, hd)).astype(np.float32))
    kw = mx.array((1.0 + 0.1 * rng.standard_normal(hd)).astype(np.float32))
    for p in (0, 1, 63, 64, 127, 500, 7013):
        pos = mx.array([p], dtype=mx.int32)
        tnew = mx.slice_update(tail, kf, mx.array([p % R2], dtype=mx.int32), (0,))
        rows = mx.take(tnew, (mx.array(p - (r - 1), dtype=mx.int32) + mx.arange(r, dtype=mx.int32)) % R2, axis=0)
        old = _OPS.rope_at(_OPS.rms(mx.mean(rows, axis=0, keepdims=True), eps) * kw,
                           mx.array([p - (r - 1)], dtype=mx.int32), rope_dim, 1000000.0)
        new = qsa_fold.fold_kn(tail, kf, pos, kw, _OPS.rope_inv(rope_dim, 1000000.0), eps, r, R2, hd, rope_dim)
        mx.eval(old, new)
        assert float(mx.abs(old - new).max()) < 5e-5


@pytest.mark.skipif(not mx.metal.is_available() or mx.default_device() != mx.gpu, reason="Metal GPU only")
def test_qsa_allow_bit_identical_stock_vs_fold():
    rng = np.random.default_rng(1)
    n_head, hd, r, rope_dim, base, eps, D, N = 4, 64, 16, 32, 10000.0, 1e-6, 32, 120
    qk = mx.array((rng.standard_normal((D, (n_head + 1) * hd)) * 0.1).astype(np.float32))
    q_norm = mx.array((rng.standard_normal((n_head, hd)) * 0.1).astype(np.float32))
    k_norm = mx.array((rng.standard_normal(hd) * 0.1).astype(np.float32))
    xs = [mx.array((rng.standard_normal((1, D)) * 0.5).astype(np.float32)) for _ in range(N)]
    orig = qsa_fold.fold_kn
    st3, st4 = FixedQsaState(N + 8), FixedQsaState(N + 8)
    be3, be4 = HcQsaPleBlocks(), HcQsaPleBlocks()
    be3.linear = be4.linear = lambda x, weight: x @ weight
    try:
        for p in range(N):
            qsa_fold.fold_kn = orig
            a3 = be3.qsa_indexer(xs[p], mx.array([p], dtype=mx.int32), n_head=n_head, head_dim=hd, budget=100,
                                 compress_ratio=r, rope_dim=rope_dim, rope_base=base, eps=eps,
                                 qk=qk, q_norm=q_norm, k_norm=k_norm, state=st3)
            qsa_fold.fold_kn = lambda *a, **k: None
            a4 = be4.qsa_indexer(xs[p], mx.array([p], dtype=mx.int32), n_head=n_head, head_dim=hd, budget=100,
                                 compress_ratio=r, rope_dim=rope_dim, rope_base=base, eps=eps,
                                 qk=qk, q_norm=q_norm, k_norm=k_norm, state=st4)
            assert (a3 is None) == (a4 is None)
            if a3 is None:
                continue
            if type(a3).__name__ == "BlockRows":
                mx.eval(a3.top_b, a4.top_b)
                assert bool(mx.all(a3.top_b == a4.top_b).item())
            mx.eval(a3.mask, a4.mask)
            assert bool(mx.all(a3.mask == a4.mask).item())
    finally:
        qsa_fold.fold_kn = orig
    mx.eval(st3["blk_k"], st4["blk_k"])
    assert float(mx.abs(st3["blk_k"] - st4["blk_k"]).max()) < 5e-5



@pytest.mark.skipif(not mx.metal.is_available() or mx.default_device() != mx.gpu, reason="Metal GPU only")
@pytest.mark.parametrize("T", [2, 3, 5, 8])
def test_qsa_fold_batch_matches_stock(T):
    rng = np.random.default_rng(5)
    n_head, hd, r, rope_dim, base, eps, D, N = 4, 64, 16, 32, 10000.0, 1e-6, 32, 80
    qk = mx.array((rng.standard_normal((D, (n_head + 1) * hd)) * 0.1).astype(np.float32))
    q_norm = mx.array((rng.standard_normal((n_head, hd)) * 0.1).astype(np.float32))
    k_norm = mx.array((rng.standard_normal(hd) * 0.1).astype(np.float32))
    xs = [mx.array((rng.standard_normal((1, D)) * 0.5).astype(np.float32)) for _ in range(N)]
    orig = qsa_fold.fold_kn_batch
    st1, st2 = FixedQsaState(N + 8), FixedQsaState(N + 8)
    b1, b2 = HcQsaPleBlocks(), HcQsaPleBlocks()
    b1.linear = b2.linear = lambda x, weight: x @ weight
    p = 0
    try:
        while p + T <= N:
            xb = mx.concatenate(xs[p:p + T], axis=0)
            pos = mx.arange(p, p + T, dtype=mx.int32)
            qsa_fold.fold_kn_batch = orig
            a1 = b1.qsa_indexer(xb, pos, n_head=n_head, head_dim=hd, budget=100, compress_ratio=r,
                                rope_dim=rope_dim, rope_base=base, eps=eps, qk=qk, q_norm=q_norm,
                                k_norm=k_norm, state=st1)
            qsa_fold.fold_kn_batch = lambda *a, **k: None
            a2 = b2.qsa_indexer(xb, pos, n_head=n_head, head_dim=hd, budget=100, compress_ratio=r,
                                rope_dim=rope_dim, rope_base=base, eps=eps, qk=qk, q_norm=q_norm,
                                k_norm=k_norm, state=st2)
            assert (a1 is None) == (a2 is None)
            if a1 is not None:
                if type(a1).__name__ == "BlockRows":
                    mx.eval(a1.top_b, a2.top_b)
                    assert bool(mx.all(a1.top_b == a2.top_b).item())
                mx.eval(a1.mask, a2.mask)
                assert bool(mx.all(a1.mask == a2.mask).item())
            p += T
    finally:
        qsa_fold.fold_kn_batch = orig
    mx.eval(st1["blk_k"], st2["blk_k"], st1["tail_k"], st2["tail_k"])
    assert float(mx.abs(st1["blk_k"] - st2["blk_k"]).max()) < 5e-5
    assert float(mx.abs(st1["tail_k"] - st2["tail_k"]).max()) == 0.0


@pytest.mark.parametrize("r", [2, 4, 16])
@pytest.mark.parametrize("T", [2, 3, 5, 8])
def test_the_rows_of_a_pass_land_as_one_after_the_other(T, r):
    """put_verify_rows: the ring and every block the rows touch hold what T single writes leave; no other row changes"""
    o, R, hd = _OPS, r + 8, 8
    rng = np.random.default_rng(T)
    n = lambda *s: mx.array(rng.standard_normal(s).astype(np.float32))
    for p0 in range(0, 3 * R):
        tail, blk, kf, kn, pos = n(R, hd), n(40, hd), n(T, hd), n(T, hd), mx.arange(p0, p0 + T, dtype=mx.int32)
        want_t, want_b = np.array(tail), np.array(blk)
        for t in range(T):
            want_t[(p0 + t) % R], want_b[(p0 + t) // r] = np.array(kf[t]), np.array(kn[t])
        got_t, got_b = o.put_verify_rows(tail, blk, kf, kn, pos, r)
        assert np.array_equal(np.array(got_t), want_t) and np.array_equal(np.array(got_b), want_b)
