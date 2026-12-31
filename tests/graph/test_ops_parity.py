"""graph/ops.py: MlxOps vs TorchOps parity on tiny fixed-seed tensors (no model)."""
import threading

import numpy as np
import pytest

torch = pytest.importorskip("torch")
mx = pytest.importorskip("mlx.core")

from kyojin_core.graph.ops import get_ops  # noqa: E402

M, T = get_ops("mlx"), get_ops("torch")
R = np.random.default_rng(0)


def _f(*s):
    return R.standard_normal(s).astype(np.float32)


def _both(a):
    return M.asarray(a), T.asarray(a)


def _close(a, b, tol=1e-4):
    _scaled(M.to_numpy(a), T.to_numpy(b), tol)


def _scaled(a, b, tol):
    """float32 summation order differs between frameworks: atol follows the magnitude of the values."""
    np.testing.assert_allclose(a, b, rtol=tol, atol=tol * max(1.0, float(np.abs(b).max())))


MM = 1e-2                                                                          # metal fp32 matmul is not bit-equal to cpu torch


def test_registry():
    assert get_ops("mlx") is M and get_ops("torch") is T and T.kind == "torch"
    with pytest.raises(ValueError):
        get_ops("tpu")


def test_rmsnorm_linear():
    x, w, wl, b = _f(3, 16), _f(16), _f(8, 16), _f(8)
    (xm, xt), (wm, wt), (lm, lt), (bm, bt) = map(_both, (x, w, wl, b))
    _close(M.rmsnorm(xm, wm, 1e-6), T.rmsnorm(xt, wt, 1e-6))
    _close(M.linear(xm, lm, bm), T.linear(xt, lt, bt), MM)
    _close(M.linear(xm, lm), T.linear(xt, lt), MM)


@pytest.mark.parametrize("pos", [0, 5, [3, 4, 9, 10]])
def test_rope(pos):
    qm, qt = _both(_f(1, 2, 4, 16))
    for dims, base in ((16, 10000.0), (8, 500.0)):                                      # full, partial rotary
        _close(M._rope1(qm, pos, dims, base), T._rope1(qt, pos, dims, base))


def test_the_kept_rope_periods_serve_every_thread():
    """the first use keeps them for the process: an engine's thread, a warm-up, a test. Kept lazy, only the thread that made them could read them"""
    M._inv.pop((12, 123.0), None)
    t = threading.Thread(target=M.rope_inv, args=(12, 123.0))
    t.start()
    t.join()
    qm, qt = _both(_f(1, 2, 4, 16))
    _close(M._rope1(qm, [3, 4, 9, 10], 12, 123.0), T._rope1(qt, [3, 4, 9, 10], 12, 123.0))


def test_sdpa_gqa_mask():
    q, k, v = _f(1, 4, 3, 8), _f(1, 2, 5, 8), _f(1, 2, 5, 8)
    mask = np.tril(np.ones((3, 5), dtype=bool), 2)
    (qm, qt), (km, kt), (vm, vt) = _both(q), _both(k), _both(v)
    a = M.sdpa(qm, mx.repeat(km, 2, 1), mx.repeat(vm, 2, 1), mx.array(mask), 8 ** -0.5)
    b = T.sdpa(qt, kt, vt, torch.as_tensor(mask), 8 ** -0.5)
    _close(a, b, MM)
    _close(M.sdpa(qm, km, vm, None, 0.3), T.sdpa(qt, kt, vt, None, 0.3), MM)       # mlx GQA native == torch repeat_interleave


def test_helpers():
    x = _f(3, 5)
    xm, xt = _both(x)
    _close(M.softmax(xm), T.softmax(xt))
    (vm, im), (vt, it) = M.top_sorted(xm, 2), T.top_sorted(xt, 2)
    _close(vm, vt)
    np.testing.assert_array_equal(M.to_numpy(im), T.to_numpy(it))
    _close(M.gather(xm, M.asarray(np.array([2, 0])), 0), T.gather(xt, torch.tensor([2, 0]), 0))
    _close(M.concat([xm, xm], 1), T.concat([xt, xt], 1))
    assert M.dtype_of(M.cast(xm, "float16")) == "float16" and T.dtype_of(T.cast(xt, "float16")) == "float16"


def test_shared_attention_defaults_match_the_fused_overrides():
    """graph/ops._Shared bodies (torch) against the MLX kernels that override them: sink_attend, pair_rope, draft_attend, from_rows"""
    q, kv, x = _f(1, 4, 3, 8), _f(1, 1, 5, 8), _f(2, 6, 16)
    (qm, qt), (km, kt), (xm, xt), (sm, st), (zm, zt) = map(_both, (q, kv, x, _f(4), np.zeros((1, 1, 3, 5), np.float32)))
    _close(M.sink_attend(qm, km, zm, sm, 0.3), T.sink_attend(qt, kt, zt, st, 0.3), MM)
    rm, rt = M.pair_rope(8, 10000.0, None), T.pair_rope(8, 10000.0, "cpu")
    for inverse in (False, True):
        _close(rm(xm, 7, inverse), rt(xt, 7, inverse), MM)
    ok = np.ones((3, 8), bool)
    ok[0, 5:] = False
    args = (_f(4, 3, 8), _f(2, 3, 8), _f(2, 3, 8), _f(2, 5, 8), _f(2, 5, 8))
    pairs = [_both(a) for a in args]
    _close(M.draft_attend(*[p[0] for p in pairs], M.asarray(ok)), T.draft_attend(*[p[1] for p in pairs], T.asarray(ok)), MM)
    a, b = _f(2, 3), _f(3, 3)
    _close(M.from_rows(5, [M.asarray(a), M.asarray(b)]), T.from_rows(5, [T.asarray(a), T.asarray(b)]))
