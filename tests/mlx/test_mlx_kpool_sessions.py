"""kpool_indexer_batch over growing stores (graph/kpool_block.appended_batch): N sessions x M decode / verify rows at once == one kpool_indexer call per
session: the selections, the key rows and the pooled keys; a session leaving and one joining, lengths below and above top_k."""
import numpy as np
import pytest

mx = pytest.importorskip("mlx.core")
if not mx.metal.is_available():
    pytest.skip("Metal kernels", allow_module_level=True)

from kyojin_core.backends.mlx import MLXBackend  # noqa: E402
from kyojin_core.backends.mlx_sparse_mla import KpoolState  # noqa: E402
from kyojin_core.graph.batch import split_node  # noqa: E402

H, d, D, Q, K = 4, 64, 96, 48, 4


@pytest.fixture(autouse=True)
def _gpu():
    prev = mx.default_device()
    mx.set_default_device(mx.gpu)
    yield
    mx.set_default_device(prev)


def _mask(a, n):
    m = a.to_dense_mask(n) if hasattr(a, "to_dense_mask") else a
    return np.array(m)


@pytest.mark.parametrize("tail", [True, False])
@pytest.mark.parametrize("rows", [1, 4])
def test_sessions_at_once_match_one_by_one(rows, tail):
    r, be = np.random.default_rng(5 + rows), MLXBackend()
    g = lambda *s, sc=None, dt=mx.float16: mx.array((r.standard_normal(s) * (s[-1] ** -0.5 if sc is None else sc)).astype(np.float32)).astype(dt)
    w = dict(attn_k=g(d, D), attn_q_b=g(H * d, Q), k_norm=mx.ones((d,)), norm=mx.ones((d,)), proj=g(H, D), ape=g(K, d, dt=mx.float32), gate=g(d, d), value=g(d, d))
    kw = dict(n_head=H, head_dim=d, top_k=64, kpool=K, select_tail=tail, rope_dim=16, rope_base=1e4, eps=1e-5)

    def session(T):
        st = KpoolState({"kind": "kpool"})
        be.kpool_indexer(g(T, D, sc=1.0), g(T, Q, sc=1.0), **kw, **w, state=st)
        return st

    def copy_of(st):
        import copy
        return copy.deepcopy(st)

    A = [session(T) for T in (1, 7, 30, 203, 514)]
    B = [copy_of(s) for s in A]
    for turn in range(5):
        if turn == 2:
            A.pop(1), B.pop(1)
        if turn == 3:
            A.append(session(11)), B.append(copy_of(A[-1]))
        N = len(A)
        cur, qa = g(N * rows, D, sc=1.0), g(N * rows, Q, sc=1.0)
        lens = [s.n for s in A]
        got = be.kpool_indexer_batch(cur, qa, states=A, rows=rows, **kw, **w)
        assert got is not None
        want = split_node(be, "kpool_indexer", (cur, qa), {**kw, **w}, [(i * rows, (i + 1) * rows) for i in range(N)], N * rows, None, B)
        for i in range(N):
            a = got[i] if isinstance(got, list) else (got[i * rows:(i + 1) * rows])
            np.testing.assert_array_equal(_mask(a, lens[i] + rows), _mask(want[i], lens[i] + rows), err_msg=f"turn {turn} session {i}")
            assert A[i].n == B[i].n == lens[i] + rows
            for key in ("val", "gate", "pk"):
                x, y = getattr(A[i], key), getattr(B[i], key)
                if y is None:
                    assert x is None
                    continue
                x, y = np.array(x.astype(mx.float32)), np.array(y.astype(mx.float32))
                np.testing.assert_allclose(x, y, atol=4e-3 * max(1.0, np.abs(y).max()), err_msg=f"{key} turn {turn} session {i}")


def test_outside_its_scope_the_loop_runs():
    be = MLXBackend()
    w = dict(attn_k=None, attn_q_b=None, k_norm=None, norm=None, proj=None, ape=None, gate=None, value=None)
    kw = dict(n_head=H, head_dim=d, top_k=64, kpool=K, select_tail=True, rope_dim=16, rope_base=1e4, eps=1e-5)
    st = [KpoolState({"kind": "kpool"}), KpoolState({"kind": "kpool"})]
    cur = mx.zeros((2, D))
    assert be.kpool_indexer_batch(cur, mx.zeros((2, Q)), states=st, rows=1, **kw, **w) is None          # the layer-norm form


def test_zero_block_sessions_only():
    r, be = np.random.default_rng(19), MLXBackend()
    g = lambda *s, sc=None, dt=mx.float16: mx.array((r.standard_normal(s) * (s[-1] ** -0.5 if sc is None else sc)).astype(np.float32)).astype(dt)
    w = dict(attn_k=g(d, D), attn_q_b=g(H * d, Q), k_norm=mx.ones((d,)), norm=mx.ones((d,)), proj=g(H, D), ape=g(K, d, dt=mx.float32), gate=g(d, d), value=g(d, d))
    kw = dict(n_head=H, head_dim=d, top_k=64, kpool=K, select_tail=True, rope_dim=16, rope_base=1e4, eps=1e-5)
    import copy
    A = []
    for T in (1, 2):
        st = KpoolState({"kind": "kpool"})
        be.kpool_indexer(g(T, D, sc=1.0), g(T, Q, sc=1.0), **kw, **w, state=st)
        A.append(st)
    B = [copy.deepcopy(s) for s in A]
    cur, qa = g(2, D, sc=1.0), g(2, Q, sc=1.0)
    got = be.kpool_indexer_batch(cur, qa, states=A, rows=1, **kw, **w)
    want = split_node(be, "kpool_indexer", (cur, qa), {**kw, **w}, [(0, 1), (1, 2)], 2, None, B)
    for i, T in enumerate((1, 2)):
        np.testing.assert_array_equal(_mask(got[i], T + 1), _mask(want[i], T + 1))
