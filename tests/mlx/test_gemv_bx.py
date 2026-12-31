"""One row by a matrix of bf16 values read as 11.25 bits a weight (ext/mlx/gemv_bx): the planes hold every weight whose exponent is within 6 of its unit's largest, the
others to 2^-13 of it; the product is the rounded fp32 one; the dense dispatch takes it by dtype, rows and bytes."""
import numpy as np
import pytest

mx = pytest.importorskip("mlx.core")
from kyojin_core.ext.mlx import gemv_bx as G  # noqa: E402

pytestmark = pytest.mark.skipif(not mx.metal.is_available(), reason="needs the Metal GPU")


@pytest.fixture(autouse=True)
def _gpu(monkeypatch):
    monkeypatch.setenv("KYOJIN_DENSE_BITS", "12")          # the dispatch tests below read this copy; 8 bits: test_gemv_b8.py
    mx.set_default_device(mx.gpu)          # tests/mlx/conftest.py pins mx.cpu and restores it after the test
    yield


def _bf16(a):
    return mx.array(a.astype(np.float32)).astype(mx.bfloat16)


def _np(a):
    return np.array(a.astype(mx.float32), dtype=np.float64)


def _unpack(planes):
    low, high, top = (np.array(p) for p in planes)
    N, K = low.shape
    lo = low.reshape(N, -1, 16)[..., [0, 1, 4, 5, 8, 9, 12, 13, 2, 3, 6, 7, 10, 11, 14, 15]].reshape(N, K).astype(np.uint32)
    k = np.arange(32, dtype=np.uint32)
    h, i = k // 16, k % 8 + 16 * (k % 16 // 8)
    w = high.reshape(N, -1, 3)
    v = lo | ((w[:, :, h] >> (2 * (k % 8) + 16 * (k % 16 // 8))) & 3).reshape(N, K) << 8 | ((w[:, :, 2:] >> (i + 8 * h)) & 1).reshape(N, K) << 10
    half = ((v >> 10) << 15 | (v & 0x3FF) << 3).astype(np.uint16).view(np.float16)
    return half.astype(np.float64) * np.exp2(np.repeat(top.astype(np.float64), 32, -1) - 127)


@pytest.mark.parametrize("pieces", [1, 2, 3, 4])
@pytest.mark.parametrize("N,K", [(130, 3072), (2049, 768), (5, 12288), (64, 1088), (9, 64)])
def test_planes_and_product(N, K, pieces, monkeypatch):
    monkeypatch.setattr(G, "splits", lambda k: pieces)
    rng = np.random.default_rng(N + K)
    a = rng.standard_normal((N, K)) * 0.02 * np.exp2(rng.integers(-20, 4, (N, 1)))
    a[rng.random((N, K)) < 0.01] = 0.0
    a[rng.random((N, K)) < 0.01] *= 2.0 ** -18                                    # far under the unit's largest exponent
    w = _bf16(a)
    planes, ref = G.pack(w), _np(w)
    big = np.exp2(np.floor(np.log2(np.maximum(np.abs(ref).reshape(N, -1, 32).max(-1), 1e-30))))
    err, big = np.abs(_unpack(planes) - ref), np.repeat(big, 32, -1)
    assert (err[np.abs(ref) >= big * 2.0 ** -6] == 0).all() and (err <= big * 2.0 ** -13).all()
    x = _bf16(rng.standard_normal((1, K)))
    y, full = _np(G.gemv(x, planes)), _np(x) @ ref.T
    assert y.shape == (1, N) and (np.abs(y - full) <= 2.0 ** -8 * np.abs(full) + 1e-6 * (np.abs(_np(x)) @ np.abs(ref).T) + np.abs(_np(x)) @ err.T).all()


def test_fp16_matrix_of_bf16_values():
    rng = np.random.default_rng(7)
    w = _bf16(rng.standard_normal((300, 1088)) * 0.02).astype(mx.float16)                        # small values are fp16 subnormals: still bf16 numbers
    x = mx.array(rng.standard_normal((1, 1088)).astype(np.float16))
    y, full = _np(G.gemv(x, G.pack(w))), _np(x) @ _np(w).T
    assert G.gemv(x, G.pack(w)).dtype == mx.float16 and (np.abs(y - full) <= 2.0 ** -10 * np.abs(full) + 2e-4 * (np.abs(_np(x)) @ np.abs(_np(w)).T)).all()
    assert G.pack(mx.array(rng.standard_normal((300, 1088)).astype(np.float16))) is None          # 10 mantissa bits in use


def test_no_copy_on_a_full_machine(monkeypatch):
    monkeypatch.setattr(mx, "get_active_memory", lambda: 1 << 50)
    assert G.pack(_bf16(np.ones((4, 64)))) is None


def test_dense_dispatch():
    from kyojin_core.backend import get_backend
    B = get_backend("mlx")
    rng = np.random.default_rng(3)
    w, x = _bf16(rng.standard_normal((1024, 2304)) * 0.05), _bf16(rng.standard_normal((4, 2304)))
    assert G.use(x[:1], w) and not G.use(x, w) and not G.use(x[:1], w[:256]) and not G.use(x[:1].astype(mx.float16), w)
    assert mx.array_equal(B._linear_single(x[:1], w), G.gemv(x[:1], G.pack(w))).item()
    from kyojin_core.ext.mlx import dense_rows as DR
    assert mx.array_equal(B._linear_single(x, w), DR.product(x, w) if DR.use(x, w) else x @ w.T).item()      # 4 rows by 5 MB: not the 11-bit copy
    from kyojin_core.ext.mlx import gemv16 as G16
    f, xf = mx.array((rng.standard_normal((1024, 2304)) * 0.05).astype(np.float16)), x[:1].astype(mx.float16)
    assert mx.array_equal(B._linear_single(xf, f), G16.gemv(xf, f)).item()                       # not bf16 values: the 16-bit route


@pytest.mark.parametrize("dt", [mx.bfloat16, mx.float16])
def test_activation_in_the_launch_has_the_bits_of_the_two(dt):
    from kyojin_core.backends.mlx_moe_experts import relu2_clamp
    from kyojin_core.ext.mlx import gemv16 as G16
    rng = np.random.default_rng(3)
    w = _bf16(rng.standard_normal((2048, 3072)) * 0.1).astype(dt)
    x = mx.array(rng.standard_normal((1, 3072)).astype(np.float32)).astype(dt)
    for f in (lambda **a: G.gemv(x, G.pack(w), **a), lambda **a: G16.gemv(x, w, **a)):
        got, ref = f(act="relu2_clamp", limit=16.0), relu2_clamp(f(), 16.0)
        assert got.dtype == ref.dtype == dt and mx.array_equal(got, ref) and float(got.max()) > 1


def test_non_gated_mlp_runs_its_activation_in_the_product(monkeypatch):
    from kyojin_core.backends.mlx import MLXBackend
    from kyojin_core.backends import mlx_moe_experts as E
    rng = np.random.default_rng(4)
    up, down = _bf16(rng.standard_normal((4096, 3072)) * 0.05), _bf16(rng.standard_normal((3072, 4096)) * 0.05)
    be, x = MLXBackend(), _bf16(rng.standard_normal((1, 3072)))
    ref = be._linear(E.relu2_clamp(be._linear(x, up), 16.0), down)
    calls, real = [], E.relu2_clamp
    monkeypatch.setattr(E, "relu2_clamp", lambda *a: calls.append(1) or real(*a))
    assert mx.array_equal(be.dense_mlp(x, act="relu2_clamp@16", up=up, down=down), ref) and not calls


def test_weights_above_the_range_keep_their_16_bits():
    w = np.full((4, 64), 0.5, np.float32)
    w[1, 3] = 2.0 ** 121
    assert G.pack(_bf16(w)) is None


def test_latent_projections_take_the_route_of_a_dense_weight(monkeypatch):
    from kyojin_core.backends.mlx import MLXBackend
    rng = np.random.default_rng(5)
    w, x = _bf16(rng.standard_normal((768, 3072)) * 0.05), _bf16(rng.standard_normal((2, 3072)))
    lin, _ = MLXBackend()._latent_ops(x, w, None)
    calls, real = [], G.gemv
    monkeypatch.setattr(G, "gemv", lambda *a, **k: calls.append(1) or real(*a, **k))
    assert mx.array_equal(lin(x[:1], w), real(x[:1], G.pack(w))) and calls and lin(x, w).shape == (2, 768) and len(calls) == 1


@pytest.mark.parametrize("dt", [mx.bfloat16, mx.float16])
@pytest.mark.parametrize("N,K", [(131, 3072), (6, 12288), (64, 1088), (9, 64)])
def test_few_rows_have_the_bits_of_one(N, K, dt):
    from kyojin_core.ext.mlx import gemv_bx_rows as GR
    rng = np.random.default_rng(N)
    planes = G.pack(_bf16(rng.standard_normal((N, K)) * 0.05).astype(dt))
    x = mx.array(rng.standard_normal((5, K)).astype(np.float32)).astype(dt)
    for R in (2, 3, 4, 5):
        for act in ({}, dict(act="relu2_clamp", limit=16.0)):
            got = GR.gemv(x[:R], planes, **act)
            assert got.dtype == dt and mx.array_equal(got, mx.concatenate([G.gemv(x[r:r + 1], planes, **act) for r in range(R)])).item()


def test_few_rows_take_the_copy_by_size(monkeypatch):
    from kyojin_core.backend import get_backend
    from kyojin_core.ext.mlx import gemv_bx_rows as GR
    B, rng = get_backend("mlx"), np.random.default_rng(8)
    w, x = _bf16(rng.standard_normal((3072, 3072)) * 0.05), _bf16(rng.standard_normal((6, 3072)))      # 18 MB: 2 to 5 rows
    for R in (2, 3, 4, 5):
        assert mx.array_equal(B._linear_single(x[:R], w), mx.concatenate([B._linear_single(x[r:r + 1], w) for r in range(R)])).item()
    assert GR.use(x[:2], w) and GR.use(x[:5], w) and not GR.use(x, w) and not GR.use(x[:1], w) and not GR.use(x[:2], w[:2048]) and not GR.use(x[:2].astype(mx.float16), w)
