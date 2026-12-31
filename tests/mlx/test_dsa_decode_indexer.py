# SPDX-License-Identifier: MIT
"""DS4.1 decode indexer (mlx_mla_dsa._MlaDsaAttn._run_indexer, one row): the dsa_decode score + radix-select kernels select the same top-k
keys and the same candidate-block mask as the stock einsum / argsort chain (KYOJIN_DSA_INDEX=0), and the decode row really takes them."""
from types import SimpleNamespace

import numpy as np
import pytest

mx = pytest.importorskip("mlx.core")


def _layer(cand_src, uses_cand, topk=64):
    rng = np.random.default_rng(3)
    w = {"indexer_q_b": mx.array(rng.standard_normal((32 * 128, 96)).astype(np.float16) * 0.1),
         "indexer_proj": mx.array(rng.standard_normal((32, 192)).astype(np.float16) * 0.1)}
    from kyojin_core.backends.mlx_mla_dsa import _MlaDsaAttn
    layer = object.__new__(_MlaDsaAttn)
    layer.__dict__.update(compress_ratio=4, is_kv_source=False, rope_dim=64, compress_theta=160000.0, yarn=(1.0, 32.0, 1.0, 0),
                           idx_n_heads=32, idx_head_dim=128, w=w, idx_scale=(128 ** -0.5) * (32 ** -0.5), is_cand_src=cand_src,
                           uses_cand=uses_cand, cand_topk_blocks=16, cand_block_size=8, idx_topk=topk)
    return layer


def _run(mod, on, layer, start_pos, cache):
    mod.DSA_DECODE_INDEX = on
    rng = np.random.default_rng(start_pos)
    x = mx.array(rng.standard_normal((1, 1, 192)).astype(np.float16))
    qr = mx.array(rng.standard_normal((1, 1, 96)).astype(np.float16))
    out = mod._MlaDsaAttn._run_indexer(layer, x, qr, None, start_pos, cache)
    mx.eval(out)
    return np.array(out).reshape(-1)


@pytest.mark.parametrize("start_pos", [511, 2047, 4093])
def test_decode_indexer_kernels_match_stock_chain(monkeypatch, start_pos):
    from kyojin_core.backends import mlx_mla_dsa as mod
    from kyojin_core.ext.mlx import idx_topk as D
    keys = mx.array(np.random.default_rng(9).standard_normal((1, 1100, 128)).astype(np.float16))
    n = (start_pos + 1) // 4
    calls = []
    sel = D.select
    monkeypatch.setattr(D, "select", lambda *a, **k: calls.append(1) or sel(*a, **k))
    prev, dev = mod.DSA_DECODE_INDEX, mx.default_device()
    if not mx.metal.is_available():
        pytest.skip("dsa_decode kernels are Metal")
    mx.set_default_device(mx.gpu)                                           # tests/mlx/conftest.py pins mx.cpu; the kernels run on the GPU only
    try:
        src = _layer(True, False)
        c0, c1 = SimpleNamespace(index_k=keys, candidates=None), SimpleNamespace(index_k=keys, candidates=None)
        ref, got = _run(mod, False, src, start_pos, c0), _run(mod, True, src, start_pos, c1)
        assert calls, "the decode row did not take the dsa_decode kernels"
        assert got.shape == ref.shape == (min(64, n),) and np.all(np.diff(got) > 0)
        assert len(set(ref) & set(got)) >= len(ref) - 1                      # head sum in 4 partial sums: at most one near tie may flip
        m0, m1 = np.array(c0.candidates).reshape(-1), np.array(c1.candidates).reshape(-1)
        assert m0.shape == m1.shape == (n,) and (m0 != m1).sum() <= 8         # same kept blocks (one near-tie block at most)
        user = _layer(False, True)                                          # a later layer reads the candidate mask of the source
        ref, got = _run(mod, False, user, start_pos, c0), _run(mod, True, user, start_pos, c1)
        assert len(set(ref) & set(got)) >= len(ref) - 1 and set(got) <= set(np.nonzero(m1)[0])
    finally:
        mod.DSA_DECODE_INDEX = prev
        mx.set_default_device(dev)


def test_compact_cand_ids_and_select_multi_exact():
    from kyojin_core.ext.mlx import idx_topk as D, idx_score as IS
    if not mx.metal.is_available():
        pytest.skip("dsa_decode kernels are Metal")
    dev = mx.default_device()
    mx.set_default_device(mx.gpu)
    try:
        n, topk, topk_blk = 73728, 256, 512
        rng = np.random.default_rng(17)
        q = mx.array(rng.standard_normal((32, 128)).astype(np.float16))
        w = mx.array(rng.standard_normal((32,)).astype(np.float16))
        keys = mx.array(rng.standard_normal((n, 128)).astype(np.float16))
        nn = mx.array([n], dtype=mx.int32)
        sc = IS.scores(q, w, keys, nn, n)
        # select_multi (_SEL_PICK_CNT + _SEL_OUT early-return) vs 1-TG select
        got_m = D.select_multi(sc, nn, n, topk)
        ref_1 = D.select(sc, nn, n, topk)
        # compact candidate_blocks + scores_blocks vs bool candidate_mask + scores + select_multi
        cmask = D.candidate_mask(sc, nn, n, topk_blk, 8)
        sc_masked = IS.scores(q, w, keys, nn, n, cmask)
        ref_c = D.select_multi(sc_masked, nn, n, topk)
        cids = D.candidate_blocks(sc, nn, n, topk_blk, 8)
        sc_blk = IS.scores_blocks(q, w, keys, cids, nn, topk_blk)
        m = int(sc_blk.shape[0])
        loc = D.select(sc_blk, mx.array([m], dtype=mx.int32), m, topk)
        blk = cids[loc >> 3]
        got_c = mx.where(blk >= 0, blk * 8 + (loc & 7), -1).astype(mx.int32)
        mx.eval(got_m, ref_1, ref_c, got_c)
        assert np.array_equal(np.array(got_m), np.array(ref_1))
        assert np.array_equal(np.array(got_c), np.array(ref_c))
    finally:
        mx.set_default_device(dev)
