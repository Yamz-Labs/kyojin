# SPDX-License-Identifier: MIT
"""graph/block_select.py: the candidate rules of a two-level indexer agree with the full-width form on every array library, and an exact row kit whose source
hands block ids selects the keys the candidate mask selects."""
from types import SimpleNamespace

import numpy as np
import pytest

torch = pytest.importorskip("torch")

from kyojin_core.backends.torch_ref import TorchRef  # noqa: E402
from kyojin_core.graph import block_select as BS  # noqa: E402
from kyojin_core.graph import mla_dsa as MD  # noqa: E402

DEV = "cuda" if torch.cuda.is_available() else "cpu"


def _tables():
    yield TorchRef(DEV).dsa_ops, lambda a: torch.from_numpy(a).to(DEV), lambda t: t.cpu().numpy()
    try:
        import mlx.core as mx
        from kyojin_core.backends.mlx_mla_dsa import _DSA
    except ImportError:
        return
    yield _DSA, mx.array, np.array


def test_picked_blocks_are_the_blocks_of_the_mask():
    r = np.random.default_rng(0)
    T, n, bs, nb = 24, 203, 8, 6
    sc = r.integers(0, 9, size=(T, n)).astype(np.float32)                     # many ties
    lens = np.linspace(3, n, T).astype(np.int32)
    sc[np.arange(n)[None] >= lens[:, None]] = -np.inf
    for o, arr, host in _tables():
        mask = host(MD.select_candidate_blocks(o, arr(sc)[None], arr(lens)[:, None], nb, bs))[0]
        bm = BS.block_maxima(o, arr(sc), bs)
        ids = host(BS.pick_blocks(o, bm, arr(lens), nb, bs, True))
        assert [[i for i in row if i >= 0] for row in ids.tolist()] == [np.flatnonzero(m[::bs]).tolist() for m in mask]
        wide = BS.pick_blocks(o, bm, arr(lens), nb + 9, bs, True)
        some = np.pad(sc, ((0, 0), (0, -n % bs)), constant_values=-np.inf).reshape(T, -1, bs)
        got = np.take_along_axis(some, np.maximum(host(wide), 0)[..., None], 1)
        got[host(wide) < 0] = -np.inf
        assert np.array_equal(host(BS.rerank_blocks(o, arr(got.reshape(T, -1)), wide, arr(lens), nb, bs)), ids)


@pytest.mark.parametrize("T", [1, 9, 40])
@pytest.mark.parametrize("half", [False, True])
def test_a_consumer_of_block_ids_selects_the_keys_of_the_mask(T, half):
    r = np.random.default_rng(T)
    n, H, D, bs, nb, k = 1003, 32, 128, 8, 16, 48
    f = lambda *s: torch.from_numpy((np.round(r.standard_normal(s) * 4) / 8).astype(np.float16 if half else np.float32)).to(DEV)      # the FP4 grid
    o = TorchRef(DEV).dsa_ops
    q, keys, w = f(1, T, H, D), f(1, n, D), f(1, T, H)
    lens = torch.arange(n - T + 1, n + 1, device=DEV)[:, None]
    a = SimpleNamespace(o=o, idx_topk=k, is_cand_src=True, cand_topk_blocks=nb, cand_block_size=bs)
    kit = MD.ExactRows(a, q, keys, w, lens, n)
    sc = kit.scores(None)
    top, mask, ids = kit.select(sc)
    if T == 1:                                                                # a decode row keeps the mask
        assert ids is None and torch.equal(mask, MD.select_candidate_blocks(o, sc, lens, nb, bs))
        return
    assert mask is None and tuple(ids.shape) == (T, nb) and torch.equal(top, MD.topk_ids(o, sc, lens, k))
    a.is_cand_src = False
    masked = kit.select(kit.scores(MD.select_candidate_blocks(o, sc, lens, nb, bs)))[0]
    assert torch.equal(kit.in_blocks(ids), masked)
