# SPDX-License-Identifier: MIT
"""The decode row kit on the shared select rule: past the multi-threadgroup key count the source hands block ids, and its consumer picks the keys the
candidate mask selects."""
import numpy as np
import pytest

mx = pytest.importorskip("mlx.core")
pytestmark = pytest.mark.skipif(not mx.metal.is_available(), reason="needs Metal")

from types import SimpleNamespace  # noqa: E402

from kyojin_core.backends import mlx_mla_dsa as M  # noqa: E402
from kyojin_core.ext.mlx import idx_topk as D  # noqa: E402
from kyojin_core.graph import mla_dsa as MD  # noqa: E402


@pytest.fixture(autouse=True)
def _gpu():
    old = mx.default_device()
    mx.set_default_device(mx.gpu)
    yield
    mx.set_default_device(old)


@pytest.mark.parametrize("n", [4099, 70003])
def test_decode_ids_and_mask_select_the_same_keys(n):
    r = np.random.default_rng(n)
    f = lambda *s: mx.array((np.round(r.standard_normal(s) * 4) / 8).astype(np.float16))      # the FP4 grid: ties
    q, w, keys = f(32, 128), f(32), f(n, 128)
    a = SimpleNamespace(o=M._DSA, idx_topk=48, is_cand_src=True, uses_cand=False, cand_topk_blocks=16, cand_block_size=8)
    kit = M._DecodeRow(a, q, keys, w, n, n)
    sc = kit.scores(None)
    top, mask, ids = kit.select(sc)
    assert (ids is None) == (n < D.SEL_MULTI_MIN) and (mask is None) == (ids is not None)
    if ids is None:
        ids = D.candidate_blocks(sc, kit.nn, n, 16, 8)[None]
    mask = D.candidate_mask(sc, kit.nn, n, 16, 8)
    assert np.array_equal(np.array(MD.candidate_ids(M._DSA, mask[None], 16, 8)), np.array(ids))
    a.is_cand_src, a.uses_cand = False, True
    want = kit.select(kit.scores(mask))[0]
    got = kit.in_blocks(ids)
    assert got.shape == want.shape == top.shape and got.dtype == mx.int32 and mx.array_equal(got, want).item()
