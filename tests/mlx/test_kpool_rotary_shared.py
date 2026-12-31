# SPDX-License-Identifier: MIT
"""Rotary k-pool indexer: graph/kpool_block.buffered selects the same keys on the MLX table and on the torch table (prompt, decode and verify rows,
tail on / off, equal scores: the lower block id), fewer visible blocks than top_k included."""
import numpy as np
import pytest

mx = pytest.importorskip("mlx.core")
torch = pytest.importorskip("torch")

from kyojin_core.backends.mlx import MLXBackend  # noqa: E402
from kyojin_core.backends.mlx_sparse_mla import KpoolState  # noqa: E402
from kyojin_core.backends.torch_ref import TorchRef  # noqa: E402

H, d, D, Q = 4, 32, 48, 24


def _keys(be, st, conv, cur, qa, w, off, **kw):
    a = be.kpool_indexer(conv(cur), conv(qa), n_head=H, head_dim=d, rope_dim=16, rope_base=1e4, eps=1e-5, state=st, **kw, **{k: conv(v) for k, v in w.items()})
    T = cur.shape[0]
    if a is None:
        return np.arange(off + T)[None] <= (off + np.arange(T))[:, None]
    return np.array(a.to_dense_mask(off + T) if hasattr(a, "to_dense_mask") else a)


@pytest.mark.parametrize("tail", [True, False])
@pytest.mark.parametrize("top_k,tied", [(32, False), (32, True), (512, False)])
def test_mlx_selects_the_torch_keys(tail, top_k, tied):
    r = np.random.default_rng(top_k + tail)
    g = lambda *s: (r.standard_normal(s) / np.sqrt(s[-1])).astype(np.float32)
    w = dict(attn_k=g(d, D), attn_q_b=g(H * d, Q), k_norm=np.ones(d, np.float32), norm=np.ones(d, np.float32), proj=g(H, D), ape=g(4, d), gate=g(d, d), value=g(d, d))
    if tied:
        w["value"][:] = 0                                      # every pooled key is 0: all scores are equal
    dev = mx.default_device()
    mx.set_default_device(mx.cpu)
    try:
        a, b, sa, sb, off = MLXBackend(), TorchRef(), KpoolState({"kind": "kpool"}), {}, 0
        for T in (3, 1, 2, 60, 1, 5, 130, 1, 8):
            cur, qa = g(T, D), g(T, Q)
            kw = dict(top_k=top_k, kpool=4, select_tail=tail)
            np.testing.assert_array_equal(_keys(a, sa, mx.array, cur, qa, w, off, **kw), _keys(b, sb, torch.from_numpy, cur, qa, w, off, **kw), err_msg=f"{T} rows at {off}")
            off += T
    finally:
        mx.set_default_device(dev)


@pytest.mark.skipif(not mx.metal.is_available(), reason="needs Metal")
def test_topk_of_a_tiny_score_row():
    from kyojin_core.ext.mlx.idx_topk import topk
    got = topk(mx.array([[1.0, -float("inf"), 3.0], [2.0, 2.0, 2.0]]), 2)
    assert got.tolist() == [[0, 2], [0, 1]]
