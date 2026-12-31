# SPDX-License-Identifier: MIT
"""The draft tree built on the device (portable_draft_tree_core) == spec/tree on the host: the same rows, parents, depths, scores and ancestors."""
import os

import numpy as np
import pytest

from kyojin_core.graph import glue_ops as GO
from kyojin_core.spec import tree as TR


def _launch():
    try:
        import torch
        if torch.cuda.is_available():
            from kyojin_core.ext.portable_glue import LAUNCH
            return LAUNCH, lambda a: torch.as_tensor(a, device="cuda"), lambda t: t.cpu().numpy()
    except ImportError:
        pass
    if os.environ.get("KOPS_RUN_METAL") != "1":
        pytest.skip("no accelerator")
    import mlx.core as mx
    from kyojin_core.ext.mlx.gpu_port_glue import LAUNCH
    return LAUNCH, mx.array, np.array


@pytest.mark.parametrize("S,K,A", [(15, 16, 16), (7, 4, 1), (1, 4, 4), (2, 2, 1)])
@pytest.mark.parametrize("rows", [8, 12, 16, 32])
def test_same_tree_as_the_host(S, K, A, rows):
    g, put, host = _launch()
    r = np.random.default_rng(S * 100 + rows)
    for sharp in (1.0, 6.0):
        ids = np.stack([r.permutation(200000)[:K] for _ in range(S)])
        p = np.exp(sharp * r.standard_normal((S, A, K)))
        p = (p / p.sum(-1, keepdims=True)).astype(np.float32)
        out, score, anc = map(host, GO.draft_tree(g, put(np.concatenate([ids.astype(np.float32), p.reshape(S, -1)], 1)), put(np.array([77], np.int64)), K, TR.KIDS, rows))
        t = TR.DraftTree(77)
        t.grow(TR.Lattice(ids, p), rows - 1)
        t = t.cut(rows).pad(rows)
        assert out[:3].tolist() == TR.shape(t).tolist() and out[3].tolist() == list(t)
        real = np.isfinite(t.score)
        np.testing.assert_allclose(score[real], np.exp(np.array(t.score)[real]), rtol=1e-4)
        assert np.array_equal(anc.astype(bool), t.ancestors())
