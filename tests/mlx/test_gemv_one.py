"""One row by a dense nvfp4 / mxfp4 matrix (ext/mlx/gemv_one): matches the float64 product of the stored bytes at every width and height (rows that do not
fill the last simdgroup set or lane set included), and a same-input group gives the bits of its members at one row, whatever their sizes."""
import numpy as np
import pytest

mx = pytest.importorskip("mlx.core")
from kyojin_core.ext.mlx import foreign_linear as FL, foreign_pack as FP  # noqa: E402
from kyojin_core.weights.pack_descriptor import route_branch  # noqa: E402
from tests import pack_ref  # noqa: E402

pytestmark = pytest.mark.skipif(not mx.metal.is_available(), reason="Metal kernel")


@pytest.fixture(autouse=True)
def _gpu():
    old = mx.default_device()
    mx.set_default_device(mx.gpu)
    yield
    mx.set_default_device(old)


def _pack(fmt, n, k, rng, g=1.0):
    q = rng.integers(0, 256, (n, k // 2), dtype=np.uint8)
    if fmt == "nvfp4":
        return FP.Pack(fmt, n, k, q, rng.integers(1, 0x7F, (n, k // 16), dtype=np.uint8).view(np.uint16), g)
    return FP.Pack(fmt, n, k, q, rng.integers(112, 130, (n, k // 32), dtype=np.uint8), g)


@pytest.mark.parametrize("fmt", ["nvfp4", "mxfp4"])
@pytest.mark.parametrize("n,k", [(256, 6656), (134, 2080), (65, 19968), (512, 4096), (3, 96)])
def test_matches_float64(fmt, n, k):
    rng = np.random.default_rng(n + k)
    p = _pack(fmt, n, k, rng, 1e-3 if fmt == "nvfp4" else 1.0)
    d, x = FL.DevPack(p), mx.array(rng.standard_normal((1, k)).astype(np.float16))
    assert d.route(1) == "_one"
    w = pack_ref.dequant(p).astype(np.float64)
    ref, got = np.array(x).astype(np.float64) @ w.T, np.array(d.apply(x)).astype(np.float64)
    assert (np.abs(got - ref) <= 6e-4 * np.abs(ref) + 1e-6 * (np.abs(np.array(x).astype(np.float64)) @ np.abs(w).T) + 6e-8).all()      # fp32 sums, fp16 store


def test_group_is_its_members_at_one_row():
    rng = np.random.default_rng(5)
    ps = [_pack("nvfp4", n, 6656, rng, g) for n, g in ((4096, 1e-3), (256, 2e-3), (256, 5e-4))]
    ds = [FL.DevPack(p) for p in ps]
    whole = FL.DevPack(FP.Pack("nvfp4", 4608, 6656, np.concatenate([p.qs for p in ps]), np.concatenate([p.meta for p in ps]), 1.0))
    whole.gs, whole.rowgs = mx.array(np.concatenate([np.full(p.n, p.gscale, np.float32) for p in ps])), True
    x = mx.array(rng.standard_normal((1, 6656)).astype(np.float16))
    ys = whole.apply_split(x, [0, 4096, 4352, 4608])
    for d, y in zip(ds, ys):
        assert route_branch(FL, whole, 1, split=True) == route_branch(FL, d, 1)          # so no member runs again alone (weights/pack_objects.ExactMember)
        assert np.array_equal(np.array(y).view(np.uint16), np.array(d.apply(x)).view(np.uint16))


@pytest.mark.parametrize("k,n", [(256, 768), (6656, 19968), (96, 70), (12288, 70)])
def test_glu_of_a_gate_up_group_is_the_product_then_the_activation(k, n):
    import mlx.nn as nn
    from kyojin_core.ext.mlx import gemv_one as G1
    rng = np.random.default_rng(k)
    d = FL.DevPack(_pack("nvfp4", 2 * n, k, rng, 1.0))
    d.gs, d.rowgs = mx.array(np.repeat(np.float32([1e-3, 3e-3]), n)), True
    x = mx.array(rng.standard_normal((1, k)).astype(np.float16))
    y = d.apply(x)
    ref = mx.compile(lambda g, u: nn.silu(g) * u)(y[:, :n], y[:, n:])
    got = G1.gemv(d, x, glu=True)
    assert got.shape == (1, n) and mx.array_equal(got, ref) and mx.abs(got).max() > 0


@pytest.mark.parametrize("fmt", ["nvfp4", "mxfp4"])
@pytest.mark.parametrize("glu", [False, True])
@pytest.mark.parametrize("n,k", [(140, 256), (1024, 4096), (70, 12288)])
def test_two_rows_are_each_the_row_alone(fmt, n, k, glu):
    from kyojin_core.ext.mlx import gemv_one as G1
    rng = np.random.default_rng(n + k)
    d = FL.DevPack(_pack(fmt, n, k, rng, 1e-3 if fmt == "nvfp4" else 1.0))
    x = mx.array(rng.standard_normal((2, k)).astype(np.float16))
    assert d.route(2) == "_one"
    y = G1.gemv(d, x, glu=glu)
    assert mx.array_equal(y, mx.concatenate([G1.gemv(d, x[i:i + 1], glu=glu) for i in range(2)])) and mx.abs(y).max() > 0


def test_dense_glu_folds_the_activation_of_one_and_two_rows(monkeypatch):
    from kyojin_core.ext.mlx import gemv_one as G1
    rng, K, H = np.random.default_rng(3), 1024, 512
    d = FL.DevPack(_pack("nvfp4", 2 * K, H, rng, 1.0))
    d.gs, d.rowgs = mx.full((2 * K,), 1e-3), True
    grp, src = FL._Group(d, [0, K, 2 * K]), FL.ForeignLinear(_pack("nvfp4", K, H, rng, 1e-3))
    g, u = (FL.GroupMember(grp, i, src) for i in range(2))
    dn = FL.ForeignLinear(_pack("nvfp4", H, K, rng, 1e-3))
    seen, real = [], G1.gemv
    monkeypatch.setattr(G1, "gemv", lambda a, x, glu=False: seen.append(glu) or real(a, x, glu))
    x = mx.array(rng.standard_normal((1, H)).astype(np.float16))
    got = FL.dense_glu(x, g, u, dn)
    y = d.apply(x)
    assert seen[:2] == [True, False] and mx.array_equal(got, dn(FL.silu_mul(y[:, :K], y[:, K:])))
    two = FL.dense_glu(mx.concatenate([x, x]), g, u, dn)
    assert seen.count(True) == 2 and mx.array_equal(two, mx.concatenate([got, got]))
    FL.dense_glu(mx.concatenate([x] * 3), g, u, dn)
    assert seen.count(True) == 2
