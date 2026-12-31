"""QSA prompt-chunk block-top-k descriptor: its dense fallback mask equals the stock formula, and sdpa_blocks_rows
routing accepts the fixed-shape Qwen4/full-attention shapes (CPU-only; the Metal kernel is exercised on the Mac GPU)."""
import pytest

mx = pytest.importorskip("mlx.core")

from kyojin_core.backends.mlx_hc_qsa_ple import _OPS, DenseAllow  # noqa: E402
from kyojin_core.graph.qsa_allow import BlockRows  # noqa: E402
from kyojin_core.ext.mlx import sdpa_len as SL  # noqa: E402


def test_block_rows_allow_mask_matches_stock_formula():
    T, P, r, S, k_sel = 12, 40, 4, 160, 6
    mx.random.seed(3)
    scores = mx.random.normal((T, P))
    cc = mx.array([p // r for p in range(0, T * r, r)], dtype=mx.int32)
    qe = mx.array([p + 1 for p in range(0, T * r, r)], dtype=mx.int32)
    sc = mx.where(mx.arange(P, dtype=mx.int32)[None, :] < cc[:, None], scores, -mx.inf)
    top = mx.argpartition(-sc, kth=k_sel - 1, axis=-1)[:, :k_sel].astype(mx.int32)
    allow = BlockRows(_OPS, top, qe, P, r, S=S, cc=cc)
    sel = mx.put_along_axis(mx.zeros((T, P), dtype=mx.bool_), top, top < cc[:, None], axis=1)
    j = mx.arange(S, dtype=mx.int32)[None, :]
    sparse = (mx.take_along_axis(sel, mx.minimum(j // r, P - 1), axis=1) & (j < cc[:, None] * r)) | (
        (j >= cc[:, None] * r) & (j < qe[:, None])
    )
    ref = DenseAllow(mx.where(cc[:, None] <= k_sel, j < qe[:, None], sparse)).mask
    got = allow.mask
    assert got.shape == (T, S)
    assert bool(mx.all(got == ref))


def test_block_rows_allow_dense_rows_and_tail():
    T, P, r, S = 3, 20, 4, 80
    top = mx.broadcast_to(mx.arange(2, dtype=mx.int32), (T, 2))
    cc = mx.array([1, 5, 7], dtype=mx.int32)                     # row0 dense (cc <= K), rows 1/2 sparse
    qe = cc * r + mx.array([1, 2, 3], dtype=mx.int32)
    allow = BlockRows(_OPS, top, qe, P, r, S=S, cc=cc)
    j = mx.arange(S, dtype=mx.int32)[None, :]
    mask = allow.mask
    assert bool(mx.all(mask[0] == (j[0] < qe[0])))               # every key before qe
    for t in (1, 2):
        allowed = mask[t]
        # selected blocks 0 and 1 before cc, masked otherwise, plus tail [cc*r, qe)
        for jj in range(int(qe[t])):
            exp = (jj // r < cc[t] and (jj // r in (0, 1))) or jj >= int(cc[t]) * r
            assert bool(allowed[jj]) == exp, (t, jj)
        assert not bool(mx.any(allowed[int(qe[t]):]))


def _ref_rows(q, k, v, allow):
    Hq, T, D = q.shape[1], q.shape[2], q.shape[3]
    Hk = k.shape[1]
    G = Hq // Hk
    K = mx.repeat(k[0].astype(mx.float32), G, axis=0)
    V = mx.repeat(v[0].astype(mx.float32), G, axis=0)
    sc = (q[0].astype(mx.float32) @ K.swapaxes(-1, -2)) * (D ** -0.5)
    sc = mx.where(allow.mask[None, :, :], sc, -mx.inf)
    p = mx.softmax(sc, axis=-1, precise=True)
    return (p @ V)[None]


def test_sdpa_blocks_rows_matches_dense_mask():
    Hq, Hk, D, S, r, T = 4, 2, 64, 1024, 4, 12
    P, k_sel = S // r, 4
    mx.random.seed(11)
    q = (mx.random.normal((1, Hq, T, D)) * 0.4).astype(mx.float16)
    k = (mx.random.normal((1, Hk, S, D)) * 0.4).astype(mx.float16)
    v = (mx.random.normal((1, Hk, S, D)) * 0.4).astype(mx.float16)
    pos = [0, 1, 2, 3, 20, 21, 22, 23, 400, 401, 402, 403]        # first 4 rows dense (cc <= k_sel), rest sparse
    cc = mx.array([p // r for p in pos], dtype=mx.int32)
    qe = mx.array([p + 1 for p in pos], dtype=mx.int32)
    rows = []
    for p in pos:
        c = p // r
        if c <= k_sel:
            rows.append([0, 1, 2, 3])
        else:
            rows.append([(c - 1 - i * 7) % c for i in range(k_sel)])
    top = mx.array(rows, dtype=mx.int32)
    allow = BlockRows(_OPS, top, qe, P, r, S=S, cc=cc)
    got = SL.sdpa_blocks_rows(q, k, v, D ** -0.5, top, cc, qe, r, row_chunk=5)
    ref = _ref_rows(q, k, v, allow)
    err = float(mx.max(mx.abs(got.astype(mx.float32) - ref)))
    assert got.shape == q.shape
    assert err < 5e-3, err


def test_attn_gqa_routes_block_rows_and_matches_dense_allow(monkeypatch):
    from kyojin_core.backends import mlx_gqa_gdn as GG
    from kyojin_core.backends.mlx_mla import FixedMlaKV
    from kyojin_core.ext.mlx import sdpa_len as SL_
    from kyojin_core.backends.mlx_hc_qsa_ple import DenseAllow  # noqa: F401

    Hq, Hk, D, S, r, T = 4, 2, 64, 1024, 4, 12
    P, k_sel = S // r, 4
    mx.random.seed(13)
    q = (mx.random.normal((T, Hq * D)) * 0.4).astype(mx.float16)
    kn = (mx.random.normal((T, Hk * D)) * 0.4).astype(mx.float16)
    vn = (mx.random.normal((T, Hk * D)) * 0.4).astype(mx.float16)
    off = S - T
    pos = mx.arange(off, off + T, dtype=mx.int32)
    cc = pos // r
    qe = pos + 1
    top = mx.array([[(int(c) - 1 - i * 5) % int(c) for i in range(k_sel)] for c in cc.tolist()], dtype=mx.int32)
    S_live = off + T
    rows_allow = BlockRows(_OPS, top, qe, S_live // r, r, S=S_live, cc=cc)
    dense_allow = DenseAllow(rows_allow.mask)
    st_rows, st_dense = FixedMlaKV(S), FixedMlaKV(S)
    calls = []
    orig = SL_.allow_rows

    def spy(*a):
        y = orig(*a)
        if y is not None:                       # None: not routed to the gathered kernel
            calls.append(1)
        return y
    monkeypatch.setattr(SL_, "allow_rows", spy)
    y_rows = GG.GqaGdnBlocks().attn_gqa(q, kn, vn, pos, allow=rows_allow, n_head=Hq, n_kv=Hk, head_dim=D, window=0, state=st_rows)
    y_dense = GG.GqaGdnBlocks().attn_gqa(q, kn, vn, pos, allow=dense_allow, n_head=Hq, n_kv=Hk, head_dim=D, window=0, state=st_dense)
    assert calls
    err = float(mx.max(mx.abs(y_rows.astype(mx.float32) - y_dense.astype(mx.float32))))
    assert err < 5e-3, err


def test_routes_rows_checks_qwen4_shape_and_rejects_small_context():
    T, Hq, Hk, D, S = 12, 16, 2, 256, 1024
    q = mx.zeros((1, Hq, T, D), dtype=mx.float16)
    k = mx.zeros((1, Hk, S, D), dtype=mx.float16)
    v = mx.zeros((1, Hk, S, D), dtype=mx.float16)
    cc = mx.arange(T, dtype=mx.int32)
    qe = cc + 1
    top = mx.zeros((T, 4), dtype=mx.int32)
    assert SL.routes_rows(q, k, v, BlockRows(_OPS, top, qe, 16, 4, S=S, cc=cc))
    assert not SL.routes_rows(q, k[:, :, :512, :], v[:, :, :512, :], BlockRows(_OPS, top, qe, 16, 4, S=512, cc=cc))
    assert not SL.routes_rows(mx.zeros((1, 3, T, 256), dtype=mx.float16), k, v, BlockRows(_OPS, top, qe, 16, 4, S=S, cc=cc))
