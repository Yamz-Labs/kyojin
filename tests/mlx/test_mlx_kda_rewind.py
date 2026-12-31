"""KDA capture rollback (backends/mlx_kda fused decode rows + spec/kda_rec): a multi-row verify step of the fused KDA kernel records its recurrence
inputs; rewinding to `keep` rows re-runs only the recurrence on the step's own kept rows (the rows the round verified): keep = T rebuilds the step's
state exactly, a smaller keep matches a separate keep-row step up to that step's own fp16 qkv rounding, so a speculative round on a KDA model (GLM-5.3) rewinds in place instead of restore + replay through the whole model."""
import numpy as np
import pytest

mx = pytest.importorskip("mlx.core")
from kyojin_core.backends.mlx import MLXBackend  # noqa: E402
from kyojin_core.spec import kda_rec as RC  # noqa: E402

pytestmark = pytest.mark.skipif(not mx.metal.is_available(), reason="no Metal GPU")

H, HEADS, DK, K = 256, 2, 128, 4
P = HEADS * DK
PARAMS = dict(heads=HEADS, dk=DK, dv=DK, conv_k=K, eps=1e-5, lower_bound=-5.0)


def _weights(seed=0):
    r = np.random.default_rng(seed)
    g = lambda *s, sc=1.0: (r.standard_normal(s) * sc).astype(np.float32)                  # noqa: E731
    w = dict(qkv=g(3 * P, H, sc=H ** -0.5), conv=g(3 * P, 1, K, sc=0.5), f_a=g(DK, H, sc=H ** -0.5), b=g(HEADS, H, sc=H ** -0.5), g_a=g(DK, H, sc=H ** -0.5),
             f_b=g(P, DK, sc=DK ** -0.5), g_b=g(P, DK, sc=DK ** -0.5), A_log=g(HEADS, sc=0.5), dt_bias=g(P, sc=0.5), o_norm=1 + g(DK, sc=0.1), o=g(H, P, sc=P ** -0.5))
    return {n: mx.array(v).astype(mx.float32 if n in ("A_log", "dt_bias") else mx.float16) for n, v in w.items()}, mx.array(g(16, H)).astype(mx.float16)


@pytest.fixture(autouse=True)
def _gpu():
    """the fused decode kernel runs on the GPU only (tests/mlx/conftest pins mx.cpu)"""
    prev = mx.default_device()
    mx.set_default_device(mx.gpu)
    yield
    mx.set_default_device(prev)


def _np(a):
    return np.array(a.astype(mx.float32))


@pytest.mark.parametrize("seed", [0, 1])
def test_kda_verify_rewind_equals_keep_row_step(seed):
    """exact: keep = T rebuilds the verify step's own state bit for bit, and the conv history is the last K-1 rows of [before, the step's kept rows];
    the state of a separate keep-row step differs only by the fp16 rounding of its own (narrower) qkv product: close, and the same next-row output"""
    w, x = _weights(seed)
    be = MLXBackend()
    st = {}
    be.kda(x[:3], state=st, **w, **PARAMS)                       # prefix: the state a verify round starts from
    mx.eval(st["hist"], st["S"])
    before = dict(st)
    T = 6
    be._rec_cap = []
    be.kda(x[3:3 + T], state=st, **w, **PARAMS)
    caps, be._rec_cap = be._rec_cap, None
    assert len(caps) == 1 and caps[0][0] is st, "a multi-row fused KDA step must record one capture for its state"
    _, fn, arrays = caps[0]
    full = fn(arrays, T, before)
    assert np.array_equal(_np(full["hist"]), _np(st["hist"])) and np.array_equal(_np(full["S"]), _np(st["S"])), "keep = T must rebuild the step's state"
    raw = _np(arrays[0])
    for keep in range(1, T):
        upd = fn(arrays, keep, before)
        want_hist = np.concatenate([_np(before["hist"]), raw[:keep]], 0)[-(K - 1):]
        assert np.array_equal(_np(upd["hist"]), want_hist), f"keep {keep}: conv history"
        ref = dict(before)
        be.kda(x[3:3 + keep], state=ref, **w, **PARAMS)
        np.testing.assert_allclose(_np(upd["S"]), _np(ref["S"]), rtol=2e-2, atol=2e-2, err_msg=f"keep {keep}: S")
        nxt_a, nxt_b = dict(upd), dict(ref)
        ya = _np(be.kda(x[3 + keep:4 + keep], state=nxt_a, **w, **PARAMS))
        yb = _np(be.kda(x[3 + keep:4 + keep], state=nxt_b, **w, **PARAMS))
        np.testing.assert_allclose(ya, yb, rtol=2e-2, atol=2e-2, err_msg=f"keep {keep}: next row output")


def test_kda_rewind_through_rec_capture_api():
    w, x = _weights(2)
    be = MLXBackend()
    st = {}
    be.kda(x[:2], state=st, **w, **PARAMS)
    before = dict(st)
    be._rec_cap = []
    be.kda(x[2:7], state=st, **w, **PARAMS)
    (s, fn, arrays), = be._rec_cap
    be._rec_cap = None
    RC.attach(s, fn, arrays)
    assert RC.rewind(st, 2, before)
    ref = dict(before)
    be.kda(x[2:4], state=ref, **w, **PARAMS)
    np.testing.assert_allclose(_np(st["S"]), _np(ref["S"]), rtol=2e-2, atol=2e-2)
    assert RC.get(st) is None


def test_single_row_step_records_no_capture():
    w, x = _weights(3)
    be = MLXBackend()
    st = {}
    be._rec_cap = []
    be.kda(x[:1], state=st, **w, **PARAMS)
    assert be._rec_cap == []


def test_reference_path_rewinds_too():
    """an fp32 stream runs the common reference rule: same capture, S in its [1, H, dv, dk] layout"""
    w, x = _weights(4)
    w, x = {n: v.astype(mx.float32) for n, v in w.items()}, x.astype(mx.float32)
    be = MLXBackend()
    st = {}
    be.kda(x[:2], state=st, **w, **PARAMS)
    before = dict(st)
    be._rec_cap = []
    be.kda(x[2:7], state=st, **w, **PARAMS)
    (s, fn, arrays), = be._rec_cap
    be._rec_cap = None
    full = fn(arrays, 5, before)
    assert np.array_equal(_np(full["S"]), _np(st["S"])) and np.array_equal(_np(full["hist"]), _np(st["hist"]))
    RC.attach(s, fn, arrays)
    assert RC.rewind(st, 2, before)
    ref = dict(before)
    be.kda(x[2:4], state=ref, **w, **PARAMS)
    np.testing.assert_allclose(_np(st["S"]), _np(ref["S"]), rtol=1e-4, atol=1e-5)
    np.testing.assert_allclose(_np(st["hist"]), _np(ref["hist"]), rtol=1e-4, atol=1e-5)
