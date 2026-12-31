"""1..5 rows by a matrix of bf16 values read as 8.25 bits a weight (ext/mlx/gemv_b8): every weight within half a step of its unit, the product of the codes in
fp32, a row's bits do not depend on the row count, the dense dispatch takes it by default."""
import numpy as np
import pytest

mx = pytest.importorskip("mlx.core")
from kyojin_core.ext.mlx import gemv_b8 as G  # noqa: E402

pytestmark = pytest.mark.skipif(not mx.metal.is_available(), reason="needs the Metal GPU")


@pytest.fixture(autouse=True)
def _gpu(monkeypatch):
    mx.set_default_device(mx.gpu)          # tests/mlx/conftest.py pins mx.cpu and restores it after the test
    monkeypatch.delenv("KYOJIN_DENSE_BITS", raising=False)
    yield


def _mk(rng, *shape, scale=1.0, dt=mx.bfloat16):
    return mx.array((rng.standard_normal(shape) * scale).astype(np.float32)).astype(mx.bfloat16).astype(dt)


def _np(a):
    return np.array(a.astype(mx.float32), dtype=np.float64)


@pytest.mark.parametrize("dt", [mx.bfloat16, mx.float16])
@pytest.mark.parametrize("N,K", [(131, 3072), (2049, 768), (6, 12288), (64, 1088), (9, 64)])
def test_codes_product_and_rows(N, K, dt):
    rng = np.random.default_rng(N + K)
    w, x = _mk(rng, N, K, scale=0.05, dt=dt), _mk(rng, 5, K, dt=dt)
    q, code, base = planes = G.pack(w)
    step = ((np.array(code).astype(np.int32) + base.item()) << 19).view(np.float32).astype(np.float64)
    top, back = np.abs(_np(w)).reshape(N, -1, 32).max(-1), np.array(q).astype(np.float64) * np.repeat(step, 32, -1)
    assert (step * 127 >= top * (1 - 1e-6)).all() and (step * 127 <= top * 1.07).all()
    assert (np.abs(back - _np(w)) <= np.repeat(step, 32, -1) * 0.50001).all()
    y, full = G.gemv(x, planes), _np(x) @ back.T
    assert y.dtype == dt and (np.abs(_np(y) - full) <= 2.0 ** -8 * np.abs(full) + 1e-6 * (np.abs(_np(x)) @ np.abs(back).T)).all()
    for act in ({}, dict(act="relu2_clamp", limit=16.0)):
        one = mx.concatenate([G.gemv(x[r:r + 1], planes, **act) for r in range(5)])
        for R in (2, 3, 4, 5):
            assert mx.array_equal(G.gemv(x[:R], planes, **act), one[:R]).item(), R


def test_refused(monkeypatch):
    rng = np.random.default_rng(1)
    assert G.pack(mx.array(rng.standard_normal((300, 1088)).astype(np.float16))) is None          # 10 mantissa bits in use
    assert G.pack(mx.zeros((4, 64), dtype=mx.bfloat16)) is None
    monkeypatch.setattr(mx, "get_active_memory", lambda: 1 << 50)
    assert G.pack(_mk(rng, 4, 64)) is None


def test_default_on_every_stream():
    from kyojin_core.graph import block_exp as BX
    b, h = mx.zeros((1, 64), dtype=mx.bfloat16), mx.zeros((1, 64), dtype=mx.float16)
    assert BX.bits(b, b.dtype) == 8 and BX.bits(h, h.dtype) == 8 and BX.bits(b, h.dtype) == 8 and BX.bits(b, mx.float32) == 8


@pytest.mark.parametrize("bits", ["8", "12", "16"])
def test_dense_dispatch(bits, monkeypatch):
    from kyojin_core.backend import get_backend
    from kyojin_core.ext.mlx import gemv16 as G16, gemv_bx as G11
    monkeypatch.setenv("KYOJIN_DENSE_BITS", bits)
    B, rng = get_backend("mlx"), np.random.default_rng(8)
    w, x = _mk(rng, 3072, 3072, scale=0.05), _mk(rng, 5, 3072)
    y = B._linear_single(x[:1], w)
    want = {"8": lambda: G.gemv(x[:1], G.pack(w)), "12": lambda: G11.gemv(x[:1], G11.pack(w)), "16": lambda: G16.gemv(x[:1], w) if G16.use(x[:1], w) else x[:1] @ w.T}[bits]()
    assert mx.array_equal(y, want).item()
    if bits == "8":
        assert mx.array_equal(B._linear_single(x, w), G.gemv(x, G.pack(w))).item()
