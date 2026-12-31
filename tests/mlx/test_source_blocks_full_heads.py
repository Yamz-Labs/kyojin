# SPDX-License-Identifier: MIT
"""pf_flat.block_topk of a candidate source: a call of few rows ranks its blocks with every query head, so it keeps the exact candidate blocks; a head subset
does not. CPU: the Metal kernels are replaced by their definition, the choice of the pass and the ranking are the real code."""
import numpy as np
import pytest

mx = pytest.importorskip("mlx.core")

T, N, H, D, BS, TOPK, BLOCKS = 16, 4096, 32, 128, 8, 32, 64


@pytest.fixture
def layer(monkeypatch):
    from kyojin_core.ext.mlx import pf_flat as PF
    from kyojin_core.graph import block_select as SB
    r = np.random.default_rng(5)
    grid = lambda *s: (np.round(r.standard_normal(s) * 2) / 4).astype(np.float32)
    keys, q, w = grid(N, D), grid(T, H, D), grid(T, H)
    start = N - T
    seen = np.arange(N)[None] < (start + np.arange(T) + 1)[:, None]

    def score(qh, wh):
        """[T, N] signed sum of the rectified heads, -inf for the keys a row does not see"""
        return np.where(seen, (np.maximum(np.einsum("thd,nd->thn", qh, keys), 0) * wh[..., None]).sum(1), -np.inf).astype(np.float32)

    full = score(q, w)
    maxima = lambda sc: sc.reshape(T, -1, BS).max(-1)

    def subset(qs, ki, ws, ke, start, ratio, t0, n, nh):
        return mx.array(maxima(score(np.array(qs).reshape(-1, nh, D)[:T], np.array(ws).reshape(-1, nh)[:T]))[t0:t0 + n])

    def gathered(q, keys, kb, w, ids, start, ratio, t0):
        i = np.array(ids)
        got = np.take_along_axis(full[t0:t0 + len(i)].reshape(len(i), -1, BS), np.maximum(i, 0)[..., None], 1)
        return mx.array(np.where(i[..., None] < 0, -np.inf, got).reshape(len(i), -1).astype(np.float32))

    for name, value in dict(i8_on_grid=lambda keys: True, i8pack=lambda a: (a.astype(mx.float32), mx.ones((a.shape[0],))), bmax_i8_rows=subset,
                            bmax_scores=lambda q, keys, w, start, ratio, t0, n: mx.array(maxima(full)[t0:t0 + n]), gathered_scores=gathered,
                            _best=SB.best_columns, HEADS=8, HEADS_M=1, I8_SRC_MARGIN=4, HITS={"bmax": 0, "i8": 0}).items():
        monkeypatch.setattr(PF, name, value)
    bm = maxima(full)
    bm[np.arange(T), (start + np.arange(T)) // BS] = np.inf                   # the last visible block of a row is always kept
    blocks = np.sort(np.argsort(-bm, axis=1, kind="stable")[:, :BLOCKS], axis=1)
    top = np.sort(np.argsort(-full, axis=1, kind="stable")[:, :TOPK], axis=1)

    def run(cand_blocks=BLOCKS):
        got = PF.block_topk(mx.array(q)[None], mx.array(keys)[None], mx.array(w)[None], start, 1, TOPK, cand_blocks)
        return [None if x is None else np.array(x) for x in got]
    return PF, run, top, blocks


def test_a_source_of_few_rows_keeps_the_exact_blocks(layer):
    PF, run, top, blocks = layer
    got_top, got_blocks = run()
    assert PF.HITS == {"bmax": 1, "i8": 0}
    assert np.array_equal(got_blocks, blocks)
    assert np.array_equal(got_top, top)


def test_a_source_of_many_rows_and_a_plain_layer_stay_on_the_head_subset(layer, monkeypatch):
    PF, run, top, blocks = layer
    monkeypatch.setattr(PF, "SRC_FULL_ROWS", T - 1)
    _, got = run()
    assert PF.HITS["i8"] == 1
    kept = np.mean([np.isin(b, g).mean() for b, g in zip(blocks, got)])
    assert kept < 0.9, kept                                                   # what the full pass is for: the subset loses blocks on these keys
    monkeypatch.setattr(PF, "SRC_FULL_ROWS", 1024)
    assert run(0)[1] is None and PF.HITS["i8"] == 2                           # a plain layer of as few rows
