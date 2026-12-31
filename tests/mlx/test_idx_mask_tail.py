"""Candidate-source indexer mask (idxfast.select_fused, the prefill path of mlx_mla_dsa._PromptRows): every column of the [N, Tm] mask is written.
Columns at or past a row's width (lens[u] <= t < Tm) used to keep the bytes of the recycled output buffer, so the mask a prefill hands its
consumers (cache.candidates, mla_dsa.candidate_ids) changed from request to request with the same prompt. Metal only."""
import numpy as np
import pytest

mx = pytest.importorskip("mlx.core")
pytestmark = pytest.mark.skipif(not (mx.metal.is_available() and mx.default_device() == mx.gpu), reason="needs Metal")


@pytest.fixture(autouse=True)
def _gpu():
    old = mx.default_device()
    mx.set_default_device(mx.gpu)           # tests/mlx/conftest.py pins cpu; the Metal kernels need the gpu
    yield
    mx.set_default_device(old)


def _causal_scores(N, Tm, seed):
    """scores of N prefill rows over Tm keys at ratio 1: row u sees lens[u] = Tm - N + u + 1 keys, -inf past them (as DI.scores_range)"""
    rng = np.random.default_rng(seed)
    s = rng.standard_normal((N, Tm)).astype(np.float16)
    lens = np.arange(Tm - N + 1, Tm + 1, dtype=np.int32)
    s[np.arange(Tm)[None, :] >= lens[:, None]] = -np.inf
    return mx.array(s), mx.array(lens), lens


def _dirty(nbytes):
    """leave a freed all-ones buffer of that size in the MLX buffer cache: the next output of that size reuses it"""
    a = mx.ones((nbytes,), dtype=mx.uint8)
    mx.eval(a)
    del a


@pytest.mark.parametrize("N,Tm,kb", [(64, 1024, 16), (128, 2048, 64), (16, 5000, 32)])
def test_select_fused_mask_tail_is_written(N, Tm, kb):
    from kyojin_core.ext.mlx import idx_topk as IX
    from kyojin_core.backends.mlx_mla_dsa import _DSA
    from kyojin_core.graph.mla_dsa import select_candidate_blocks
    sc, lens_a, lens = _causal_scores(N, Tm, N + Tm)
    ref = np.array(select_candidate_blocks(_DSA, sc[None], mx.array(lens)[:, None], kb, 8))[0]
    past = np.arange(Tm)[None, :] >= lens[:, None]
    masks = []
    for _ in range(10):                       # the same call ten times on dirty recycled buffers: ten identical masks
        _dirty(N * Tm)
        _, m = IX.select_fused(sc, lens_a, 32, kb, 8)
        mx.eval(m)
        masks.append(np.array(m))
    for m in masks:
        assert m.shape == (N, Tm)
        assert not m[past].any(), f"{int(m[past].sum())} columns past the row width read as candidates"
        assert (m[~past] == ref[~past]).all()  # inside the width: the stock select_candidate_blocks
        assert (m == masks[0]).all()
