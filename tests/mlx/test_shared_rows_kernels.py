"""Rows common to several sessions read once on the matrix units (ext/mlx/msattn.sdpa_shared_sessions) == every session over its own store."""
import numpy as np
import pytest

mx = pytest.importorskip("mlx.core")

from kyojin_core.backends import mlx_gqa_gdn as GG  # noqa: E402
from kyojin_core.backends.mlx_mla import FixedMlaKV  # noqa: E402
from kyojin_core.ext.mlx import msattn as MS  # noqa: E402
from kyojin_core.kv import shared_rows as SR  # noqa: E402

CAP, N0 = 8192, 4096


@pytest.fixture(autouse=True)
def _gpu():
    if not mx.metal.is_available():
        pytest.skip("Metal required")
    old = mx.default_device()
    mx.set_default_device(mx.gpu)
    if not MS.shared_ok():
        mx.set_default_device(old)
        pytest.skip("no matrix units")
    yield
    mx.set_default_device(old)


def _stores(B, H, KV, D, dtype):
    """q, then per session (whole store, store whose common rows are NaN except in session 0)"""
    rng = np.random.default_rng(B + H + D)
    row = lambda *s: (rng.normal(size=s) * 0.6).astype(np.float32)  # noqa: E731
    doc, out = [row(1, KV, N0, D) for _ in "kv"], []
    for b in range(B):
        own = [row(1, KV, CAP - N0, D) for _ in "kv"]
        full = [np.concatenate([a, x], 2) for a, x in zip(doc, own)]
        bad = [np.concatenate([a if b == 0 else np.full_like(a, np.nan), x], 2) for a, x in zip(doc, own)]
        out.append([[mx.array(x).astype(dtype) for x in xs] for xs in (full, bad)])
    return mx.array(row(B, H, 1, D)).astype(dtype), out


def _err(a, b):
    return float(mx.max(mx.abs(a.astype(mx.float32) - b.astype(mx.float32))))


@pytest.mark.parametrize("B,H,KV,D", [(8, 32, 2, 128), (12, 32, 2, 128), (2, 16, 2, 256), (12, 32, 8, 128), (5, 8, 8, 64), (3, 40, 2, 128)])
@pytest.mark.parametrize("dtype", [mx.float16, mx.bfloat16])
def test_the_joined_row_is_the_private_row(B, H, KV, D, dtype):
    q, st = _stores(B, H, KV, D, dtype)
    lens = [N0 + (1, 17, 4096, 300, 33, 2, 1000, 257)[i % 8] for i in range(B)]        # one own key, a partial tile, a full store
    y = MS.sdpa_shared_sessions(q, [bad[0] for _, bad in st], [bad[1] for _, bad in st], D ** -0.5, mx.array(lens), N0, CAP)
    assert y is not None and y.shape == q.shape and y.dtype == q.dtype
    for i, m in enumerate(lens):
        k, v = (x[:, :, :m].astype(mx.float32) for x in st[i][0])
        ref = mx.fast.scaled_dot_product_attention(q[i:i + 1].astype(mx.float32), k, v, scale=D ** -0.5)
        assert _err(y[i:i + 1], ref) < (2e-2 if dtype == mx.bfloat16 else 2e-3), (i, m)


def test_what_the_kernels_do_not_take_stays_private():
    q, st = _stores(2, 8, 8, 64, mx.float16)
    ks, vs = [f[0] for f, _ in st], [f[1] for f, _ in st]
    assert MS.sdpa_shared_sessions(q.astype(mx.float32), ks, vs, 0.125, mx.array([N0 + 1] * 2), N0, CAP) is None
    q, st = _stores(2, 256, 2, 64, mx.float16)                                         # 128 query heads per kv head: one session fills the launch
    assert MS.sdpa_shared_sessions(q, [f[0] for f, _ in st], [f[1] for f, _ in st], 0.125, mx.array([N0 + 1] * 2), N0, CAP) is None


def test_the_batched_attention_block_takes_the_groups_of_its_pass():
    """attn_gqa_batch: lanes 0 and 2 share, lane 1 is alone; the same step with no plan is the reference"""
    B, H, KV, D, be = 3, 32, 2, 128, GG.GqaGdnBlocks()
    q, st = _stores(B, H, KV, D, mx.float16)
    rng = np.random.default_rng(9)
    k, v = (mx.array(rng.normal(size=(B, KV * D)).astype(np.float32)).astype(mx.float16) for _ in "kv")
    pos, kw = mx.array([N0 + 5, N0 + 900, N0], dtype=mx.int32), dict(n_head=H, n_kv=KV, head_dim=D, window=0)

    def step(groups, spoilt):
        states = [FixedMlaKV(CAP) for _ in range(B)]
        for i, s in enumerate(states):
            s["k"], s["v"] = (x + 0 for x in st[i][spoilt and i == 2])
        with SR.reading(SR.Groups(groups), B) as record:
            y = be.attn_gqa_batch(q.reshape(B, H * D), k, v, pos, None, states=states, rows=1, **kw)
            mx.eval(y)
        return y, record.used
    want, alone = step((), False)
    got, used = step((((0, 2), N0),), True)
    assert used and not alone and _err(got, want) < 2e-3
