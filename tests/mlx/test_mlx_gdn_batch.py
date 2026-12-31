"""gdn_batch (mlx_gdn_v1): a batched decode round's gdn layer runs its projections once over all sessions' rows and the
recurrence per session == one gdn() call per session, BITWISE (exact toy weights: every matmul kernel gives the same bits), outputs and carried states,
for 1 row and 2 rows (spec verify) per session, sessions at different histories; and through mlx_batch_decode.run_batch_mx it is the hook that fires."""
import types

import numpy as np
import pytest

mx = pytest.importorskip("mlx.core")
if not mx.metal.is_available():
    pytest.skip("Metal kernels", allow_module_level=True)

from kyojin_core.backends import mlx_gdn_v1 as G  # noqa: E402
from kyojin_core.backends.mlx import MLXBackend  # noqa: E402
from kyojin_core.ext.mlx import fired as FD  # noqa: E402
from tests.mlx.test_gdn_v1_kernels import D, EPS, NK, NV, _weights, _x, v1_gdn, v1_rows  # noqa: E402

N = 3


@pytest.fixture(autouse=True)
def gpu():
    dev0 = mx.default_device()
    mx.set_default_device(mx.gpu)
    yield
    mx.set_default_device(dev0)


def _kw(w):
    f16 = lambda t: t.astype(mx.float16)                                          # noqa: E731
    return dict(n_k=NK, n_v=NV, dk=D, dv=D, conv_k=4, eps=EPS, qkv=f16(w["qkv"]), z=f16(w["z"]), a=w["a"], b=w["b"], conv=w["conv"], A_log=w["A_log"],
                dt_bias=w["dt_bias"], norm=w["norm"], o=f16(w["o"]))


def _sessions(be, kw, rs):
    """N sessions with different histories (3, 5, 0 decode rows read through gdn())"""
    sts = []
    for n in (3, 5, 0):
        st = types.SimpleNamespace(hist=None, S=None)
        if n:
            mx.eval(v1_gdn(be, _x(rs, n), state=st, **kw))
        sts.append(st)
    return sts


def _copy(sts):
    return [types.SimpleNamespace(hist=st.hist, S=st.S) for st in sts]


@pytest.mark.parametrize("fuse", [True, False])
@pytest.mark.parametrize("rows", [1, 2])
def test_gdn_batch_equals_one_gdn_per_session(monkeypatch, rows, fuse):
    monkeypatch.setattr(G, "BATCH_FUSE", fuse)                                    # True: one gdn_fuse launch over the gathered states; False: one per session
    be, w, rs = MLXBackend(), _weights(0), np.random.RandomState(7)
    kw = _kw(w)
    base = _sessions(be, kw, rs)
    ref_st, bat_st = _copy(base), _copy(base)
    for _ in range(3):                                                            # three rounds: the batch-updated states carry
        x = _x(rs, N * rows)
        ref = mx.concatenate([v1_gdn(be, x[r * rows:(r + 1) * rows], state=ref_st[r], **kw) for r in range(N)], axis=0)
        n0 = FD.STATS.get("gdn_batch.fire", 0)
        out = v1_rows(be, x, states=bat_st, rows=rows, **kw)
        assert out is not None and FD.STATS.get("gdn_batch.fire", 0) == n0 + 1
        mx.eval(ref, out)
        np.testing.assert_array_equal(np.array(out.astype(mx.float32)), np.array(ref.astype(mx.float32)))
    for a, b in zip(bat_st, ref_st):
        np.testing.assert_array_equal(np.array(a.hist.astype(mx.float32)), np.array(b.hist.astype(mx.float32)))
        np.testing.assert_array_equal(np.array(a.S), np.array(b.S))


def test_gdn_batch_one_launch_fixed_states(monkeypatch):
    """fixed-shape dict states (the compiled Stepper's): the batched launch writes each session's own hist / S back, bit-equal to per-session
    gdn(), and the next solo gdn() continues from them"""
    from kyojin_core.backends.mlx_mla import FixedRecState
    be, w, rs = MLXBackend(), _weights(0), np.random.RandomState(9)
    kw = _kw(w)
    ref, got = [FixedRecState() for _ in range(N)], [FixedRecState() for _ in range(N)]
    for r in range(N - 1):                                                        # the last session starts empty (zeros gathered)
        x0 = _x(rs, 2 + r)
        mx.eval(v1_gdn(be, x0, state=ref[r], **kw), v1_gdn(be, x0, state=got[r], **kw))
    for _ in range(2):
        x = _x(rs, N)
        a = mx.concatenate([v1_gdn(be, x[r:r + 1], state=ref[r], **kw) for r in range(N)], axis=0)
        b = v1_rows(be, x, states=got, rows=1, **kw)
        mx.eval(a, b)
        np.testing.assert_array_equal(np.array(b.astype(mx.float32)), np.array(a.astype(mx.float32)))
    x = _x(rs, 1)
    a, b = v1_gdn(be, x, state=ref[0], **kw), v1_gdn(be, x, state=got[0], **kw)
    mx.eval(a, b)
    np.testing.assert_array_equal(np.array(b.astype(mx.float32)), np.array(a.astype(mx.float32)))
    for s1, s2 in zip(got, ref):
        np.testing.assert_array_equal(np.array(s1["S"]), np.array(s2["S"]))
        assert s1["S"].shape == s2["S"].shape and s1["hist"].shape == s2["hist"].shape


def test_qsa_fold_kn_sessions_matches_per_session():
    """qsa_fold.fold_kn_sessions computes the same block key and ring tail as per-session fold_kn + slice_update."""
    from kyojin_core.ext.mlx import qsa_fold as QF
    if not mx.metal.is_available():
        pytest.skip("no Metal GPU")
    N, R, R2, HD, ROPE = 8, 4, 12, 128, 32
    mx.random.seed(11)
    tails = mx.random.normal((N, R2, HD)).astype(mx.float32)
    kf = mx.random.normal((N, HD)).astype(mx.float32)
    pos = mx.array(np.arange(10, 10 + N, dtype=np.int32))
    kw = mx.random.normal((HD,)).astype(mx.float32)
    inv = mx.power(1e7, -mx.arange(0, ROPE, 2, dtype=mx.float32) / ROPE)
    kn_s, nt_s = QF.fold_kn_sessions(tails, kf, pos, kw, inv, 1e-6, R, R2, HD, ROPE)
    kn_ref = mx.concatenate([QF.fold_kn(tails[i], kf[i:i + 1], pos[i:i + 1], kw, inv, 1e-6, R, R2, HD, ROPE) for i in range(N)], axis=0)
    nt_ref = mx.stack([mx.slice_update(tails[i], kf[i:i + 1], (pos[i] % R2).reshape(1), (0,)) for i in range(N)], axis=0)
    mx.eval(kn_s, nt_s, kn_ref, nt_ref)
    np.testing.assert_array_equal(np.array(kn_s), np.array(kn_ref))
    np.testing.assert_array_equal(np.array(nt_s), np.array(nt_ref))


def test_gdn_batch_declines(monkeypatch):
    be, w, rs = MLXBackend(), _weights(0), np.random.RandomState(8)
    kw = _kw(w)
    sts = _sessions(be, kw, rs)
    assert be.gdn_batch(_x(rs, N), states=sts, rows=1, **kw) is not None           # the backend hook takes it by default
    assert v1_rows(be, _x(rs, 9 * N), states=sts, rows=9, **kw) is None         # > 8 rows per session: not a decode / verify round
    assert be.gdn_batch(_x(rs, 1), states=sts[:1], rows=1, **kw) is None         # one session: plain gdn()
