"""token_indexer_batch on Metal: N sessions share the projections, one score epilogue and one top-K launch; each session selects what token_indexer selects
alone: unequal lengths, one session below top_k, live buckets of different widths, 1 and 3 rows, one leaving and one joining."""
import io

import numpy as np
import pytest

mx = pytest.importorskip("mlx.core")
if not mx.metal.is_available():
    pytest.skip("Metal kernels", allow_module_level=True)

from kyojin_core.backends.mlx import MLXBackend  # noqa: E402
from kyojin_core.backends.mlx_dsa_indexer import IdxState  # noqa: E402

D, H, d, K = 256, 4, 32, 32


@pytest.fixture(autouse=True)
def _gpu():
    prev = mx.default_device()
    mx.set_default_device(mx.gpu)
    yield
    mx.set_default_device(prev)


def _kw(r):
    a = lambda *s: mx.array((np.round(r.standard_normal(s) * 8) / 64).astype(np.float32)).astype(mx.float16)          # coarse: ties in the scores  # noqa: E731
    one, zero = (lambda n: mx.ones((n,), dtype=mx.float32)), (lambda n: mx.zeros((n,), dtype=mx.float32))
    return dict(n_head=H, head_dim=d, top_k=K, eps=1e-6, q_norm=one(D), q_norm_bias=zero(D), k_norm=one(d), k_norm_bias=zero(d), wq=a(H * d, D), wk=a(d, D), wts=a(H, D))


def _rows(r, n):
    return mx.array(r.integers(-2, 3, (n, D)).astype(np.float32)).astype(mx.float16)


def _pair(be, r, n, kw, live):
    out, x = [], _rows(r, n)
    for _ in range(2):
        st = IdxState(1024)
        be.token_indexer(x, mx.arange(n, dtype=mx.int32), state=st, **kw)
        mx.eval(st["ikT"])
        st.live = live
        out.append(st)
    return n, *out


def _dense(a, n):
    return np.ones((1, n), bool) if a is None else np.array(a.to_dense_mask(n) if hasattr(a, "to_dense_mask") else a.mask)


@pytest.mark.parametrize("rows", [1, 3])
@pytest.mark.parametrize("lives", [(None,) * 5, (128, 512, 256, 32, 384)], ids=["cap", "buckets"])
def test_selection_is_the_one_of_a_session_alone(rows, lives):
    r, be = np.random.default_rng(4), MLXBackend()
    kw = _kw(r)
    S = [_pair(be, r, n, kw, lv) for n, lv in zip((90, 400, 200, 10, 300), lives)]
    for turn in range(3):
        if turn == 1:
            S.pop(1)
        if turn == 2:
            S.append(_pair(be, r, 60, kw, 256))
        x, N = _rows(r, len(S) * rows), len(S)
        pos = mx.array(np.concatenate([np.arange(n, n + rows) for n, _, _ in S]).astype(np.int32))
        got = be.token_indexer_batch(x, pos, states=[b for _, _, b in S], rows=rows, **kw)
        assert got is not None and len(got) == N
        for i, (n, a, b) in enumerate(S):
            at = slice(i * rows, (i + 1) * rows)
            want = be.token_indexer(x[at], pos[at], state=a, **kw)
            assert (want is None) == (got[i] is None) and type(want) is type(got[i])
            m = n + rows
            np.testing.assert_array_equal(_dense(got[i], m), _dense(want, m), err_msg=f"session {i} turn {turn}")
            np.testing.assert_array_equal(np.array(a["ikT"]), np.array(b["ikT"]))
        S = [(n + rows, a, b) for n, a, b in S]


def test_only_the_key_store_launches_grow_with_the_sessions():
    r, be = np.random.default_rng(1), MLXBackend()
    kw, count = _kw(r), {}
    for N in (2, 8):
        S = [_pair(be, r, 100 + 7 * i, kw, None) for i in range(N)]
        out = be.token_indexer_batch(_rows(r, N), mx.array([n for n, _, _ in S], dtype=mx.int32), states=[b for _, _, b in S], rows=1, **kw)
        f = io.StringIO()
        mx.export_to_dot(f, *[a.idx for a in out])
        dot = f.getvalue()
        count[N] = dot.count("CustomKernel"), dot.count("LayerNorm")
    assert count[2] == count[8], count
