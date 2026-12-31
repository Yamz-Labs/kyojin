"""2..40 rows by a dense 16-bit matrix on the matrix units (ext/mlx/dense_rows): the rounded fp32 product, no closer or further from the exact one than MLX's own, for
every split, row count and edge shape; a row does not see the others; the dense dispatch takes it by dtype, rows and shape."""
import numpy as np
import pytest

mx = pytest.importorskip("mlx.core")
from kyojin_core.ext.mlx import dense_rows as D  # noqa: E402

pytestmark = pytest.mark.skipif(not mx.metal.is_available() or not D.nax_available(), reason="needs a Metal GPU with matrix units")


@pytest.fixture(autouse=True)
def _gpu():
    mx.set_default_device(mx.gpu)          # tests/mlx/conftest.py pins mx.cpu and restores it after the test
    yield


def _np(a):
    return np.array(a.astype(mx.float32), dtype=np.float64)


def _pair(R, N, K, dt, seed=0):
    rng = np.random.default_rng(seed)
    return (mx.array(rng.standard_normal((R, K)).astype(np.float32)).astype(dt), mx.array((rng.standard_normal((N, K)) * 0.05).astype(np.float32)).astype(dt))


@pytest.mark.parametrize("dt", [mx.bfloat16, mx.float16])
@pytest.mark.parametrize("R,N,K", [(2, 1024, 3072), (5, 772, 3072), (8, 4096, 768), (8, 36, 64), (9, 1000, 1536), (16, 100, 4160), (21, 1024, 1536), (40, 516, 768), (64, 96, 3072)])
@pytest.mark.parametrize("nsg", [1, 4, 8])
def test_product_is_the_rounded_one(R, N, K, dt, nsg):
    x, w = _pair(R, N, K, dt)
    y, exact, stock = D.product(x, w, nsg), _np(x) @ _np(w).T, _np(x @ w.T)
    assert y.shape == (R, N) and y.dtype == dt
    half_ulp = 2.0 ** (-8 if dt == mx.bfloat16 else -11)
    room = half_ulp * np.abs(exact) + 2e-6 * (np.abs(_np(x)) @ np.abs(_np(w)).T)
    assert (np.abs(_np(y) - exact) <= room).all()
    assert np.abs(_np(y) - exact).mean() <= 1.05 * np.abs(stock - exact).mean()


def test_a_row_does_not_see_the_others():
    x, w = _pair(40, 1024, 3072, mx.bfloat16, 1)
    full = D.product(x, w, 4)
    for rows in (2, 5, 8, 11, 16, 17, 33):
        assert mx.array_equal(D.product(x[:rows], w, 4), full[:rows]).item()


def test_prompt_lengths_share_a_program():
    assert [D.tier(r) for r in (2, 7, 8, 9, 16, 17, 33, 40)] == [2, 7, 8, 16, 16, 24, 40, 40]
    from kyojin_core.ext.mlx import kernels as KN
    x, w = _pair(40, 1024, 3072, mx.bfloat16, 5)
    built, real = set(), KN._kern

    def spy(*a, **k):
        kern = real(*a, **k)
        return lambda **kw: (built.add(str(kw["template"])), kern(**kw))[1]
    D.KN._kern = spy
    try:
        mx.eval([D.product(x[:r], w, 4) for r in range(9, 17)])
    finally:
        D.KN._kern = real
    assert len(built) == 1


def test_rule():
    assert D.takes(8, 18432, 3072) and D.takes(5, 768, 3072) and D.takes(16, 3072, 768) and D.takes(2, 4096, 3072) and D.takes(40, 4096, 3072) and D.takes(24, 768, 3072)
    assert not D.takes(1, 4096, 3072) and not D.takes(41, 4096, 3072) and not D.takes(40, 768, 3072)
    assert not D.takes(4, 768, 3072) and not D.takes(4, 18432, 3072) and not D.takes(8, 256, 3072)      # MLX ties or wins there
    assert not D.takes(8, 4096, 3080) and not D.takes(8, 4097, 3072)


def test_dense_dispatch():
    from kyojin_core.backend import get_backend
    B = get_backend("mlx")
    x, w = _pair(8, 1024, 3072, mx.bfloat16, 2)
    want = D.product(x, w)
    assert mx.array_equal(B.linear(x, weight=w), want).item()
    assert mx.array_equal(B.linear(x.reshape(2, 4, 3072), weight=w), want.reshape(2, 4, 1024)).item()
    assert mx.array_equal(mx.compile(lambda v: B.linear(v, weight=w))(x), want).item()


def test_plain_callers_take_the_same_rule():
    """the latent / situ product (mm_w16) and the dense MLP hold plain arrays: same kernel by the same rule, MLX's below it"""
    from kyojin_core.backend import get_backend
    from kyojin_core.backends.mlx_hc_moe_ops import mm_w16
    x, w = _pair(8, 768, 3072, mx.bfloat16, 3)
    assert mx.array_equal(mm_w16(x, w), D.product(x, w)).item()
    assert mx.array_equal(mm_w16(x.astype(mx.float32), w), D.product(x, w).astype(mx.float32)).item()
    for one in (x[:1], x[:4]):
        assert mx.array_equal(mm_w16(one, w), one @ w.T).item()
    lin = get_backend("mlx")._mlp_linear("swiglu", 0, (w,))
    assert mx.array_equal(lin(x, w), D.product(x, w)).item() and mx.array_equal(lin(x[:1], w), x[:1] @ w.T).item()


def _fp4(fmt, n, k, seed=0):
    """a random pack over the whole range of codes and block scales a stored weight has, and its exact fp64 matrix"""
    from kyojin_core.ext.mlx import foreign_pack as FP
    rng = np.random.default_rng(seed)
    q = rng.integers(0, 256, (n, k // 2), dtype=np.uint8)
    mag = np.array([0, .5, 1, 1.5, 2, 3, 4, 6])
    codes = np.stack([q & 15, q >> 4], -1).reshape(n, k)
    v = mag[codes & 7] * np.where(codes & 8, -1, 1)
    if fmt == "mxfp4":
        s, g = rng.integers(112, 128, (n, k // 32), dtype=np.uint8), 1.0
        sc = 2.0 ** (s.astype(np.float64) - 127)
        return FP.Pack(fmt, n, k, q, meta=s), v * np.repeat(sc, 32, 1) * g
    s, g = rng.integers(0, 0x50, (n, k // 16), dtype=np.uint8), 0.0078125          # subnormal scales included
    e, m = s >> 3, s & 7
    sc = np.where(e == 0, m * 2.0 ** -9, (1 + m / 8) * 2.0 ** (e.astype(np.float64) - 7))
    return FP.Pack(fmt, n, k, q, meta=s.view(np.uint16), gscale=g), v * np.repeat(sc, 16, 1) * g


@pytest.mark.parametrize("fmt", ["mxfp4", "nvfp4"])
@pytest.mark.parametrize("dt", [mx.bfloat16, mx.float16])
def test_fp4_product_is_the_rounded_one(fmt, dt):
    from kyojin_core.ext.mlx.foreign_linear import ForeignLinear
    pack, w = _fp4(fmt, 1028, 3072)
    d = ForeignLinear(pack).dev
    x = (mx.random.normal((16, 3072), key=mx.random.key(1)) * 0.01).astype(dt)
    exact = _np(x) @ w.T
    room = 2.0 ** (-8 if dt == mx.bfloat16 else -11) * np.abs(exact) + 3e-6 * (np.abs(_np(x)) @ np.abs(w).T) + 2.0 ** -25
    full = D.fp4_product(x, d.qs, d.meta, d.gs, fmt, d.n, d.k)
    assert full.dtype == dt and (np.abs(_np(full) - exact) <= room).all()
    for rows in (2, 5, 8, 11):
        assert mx.array_equal(D.fp4_product(x[:rows], d.qs, d.meta, d.gs, fmt, d.n, d.k), full[:rows]).item()
    per_col = mx.array(np.linspace(.5, 2, d.n).astype(np.float32)) * d.gs[0]          # a same-input group: one factor per column
    got = D.fp4_product(x, d.qs, d.meta, per_col, fmt, d.n, d.k, True)
    want = exact * np.linspace(.5, 2, d.n)
    assert (np.abs(_np(got) - want) <= 2 * room + 1e-6 * np.abs(want)).all()


@pytest.mark.parametrize("fmt", ["mxfp4", "nvfp4"])
def test_fp4_route(fmt):
    from kyojin_core.ext.mlx.foreign_linear import ForeignLinear
    pack, w = _fp4(fmt, 4096, 3072)
    lin = ForeignLinear(pack)
    assert [r for r in range(1, 40) if lin.dev.route(r) == "_fp4_rows"] == list(range(3, 9))      # 12 M weights: 9 rows up take the wide product; R=3 beats _zq on M5 Ultra (16/18 cells, up to 1.20x)
    x = (mx.random.normal((8, 3072), key=mx.random.key(2)) * 0.01).astype(mx.float16)
    assert mx.array_equal(lin(x), D.fp4_product(x, lin.dev.qs, lin.dev.meta, lin.dev.gs, fmt, 4096, 3072)).item()
    for n, k, most in ((1024, 1024, 16), (256, 6656, 8)):
        small = ForeignLinear(_fp4(fmt, n, k)[0])
        assert [r for r in range(1, 40) if small.dev.route(r) == "_fp4_rows"] == list(range(3, most + 1))


@pytest.mark.parametrize("fmt", ["mxfp4", "nvfp4"])
@pytest.mark.parametrize("rows", [1, 2, 4, 5, 8])
def test_a_small_member_stays_in_the_launch_of_its_group(fmt, rows):
    from kyojin_core.ext.mlx import foreign_linear as FL
    from kyojin_core.weights.pack_descriptor import route_branch
    whole = FL.DevPack(_fp4(fmt, 4096 + 256, 2560)[0])
    small = whole.rows(list(range(4096, 4352)))
    assert route_branch(FL, whole, rows, split=True) == route_branch(FL, small, rows)
    x = (mx.random.normal((rows, 2560), key=mx.random.key(rows)) * 0.01).astype(mx.float16)
    assert mx.array_equal(whole.apply_split(x, [0, 4096, 4352])[1], small.apply(x))


@pytest.mark.parametrize("fmt", ["mxfp4", "nvfp4"])
def test_a_mid_member_and_its_group_take_one_kernel_above_8_rows(fmt):
    """a 21 M member of a 37 M group: two kernels at 9..16 rows made the member compute itself again beside the group"""
    from kyojin_core.ext.mlx import foreign_linear as FL
    from kyojin_core.weights.pack_descriptor import route_branch
    whole = FL.DevPack(_fp4(fmt, 4096 + 3072, 5120)[0])
    member = whole.rows(list(range(4096)))
    for rows in (9, 12, 16):
        assert route_branch(FL, whole, rows, split=True) == route_branch(FL, member, rows), rows
        x = (mx.random.normal((rows, 5120), key=mx.random.key(rows)) * 0.01).astype(mx.float16)
        got, alone = (_np(y) for y in (whole.apply_split(x, [0, 4096, 7168])[0], member.apply(x)))      # fp32 sums, split over K by the width: a last fp16 bit
        assert np.linalg.norm(got - alone) < 1e-4 * np.linalg.norm(alone), rows


def _q4k(n, k, seed=0):
    """a random Q4_K pack (every code, every 6-bit sub-block scale and min) and its exact fp64 matrix"""
    from kyojin_core.ext.mlx import foreign_pack as FP
    rng = np.random.default_rng(seed)
    meta = rng.integers(0, 2 ** 32, (n, k // 256, 4), dtype=np.uint32)
    dd = np.stack([rng.uniform(1e-4, 3e-4, (n, k // 256)), rng.uniform(1e-3, 3e-3, (n, k // 256))], -1).astype(np.float16)
    meta[..., 3] = dd.view(np.uint32)[..., 0]
    pack = FP.Pack("q4_k", n, k, rng.integers(0, 256, (n, k // 2), dtype=np.uint8), meta=meta.reshape(n, -1))
    sc, mn, hd = FP._k4_scales(pack)
    w = FP._k4_codes(pack).reshape(n, k // 32, 32).astype(np.float64) * (hd[..., :1] * sc).reshape(n, k // 32, 1) - (hd[..., 1:] * mn).reshape(n, k // 32, 1)
    return pack, w.reshape(n, k)


def _q6k(n, k, seed=0):
    """a random Q6_K pack (every code, every 8-bit half-unit scale) and its exact fp64 matrix, the bits put in place here: code c of weight j of a unit = nibble c & 15
    in byte j % 16 (low for j < 16), c >> 4 in bits 2 (j % 16) of word j / 16"""
    from kyojin_core.ext.mlx import foreign_pack as FP
    rng = np.random.default_rng(seed)
    q = rng.integers(0, 64, (n, k // 32, 2, 16), dtype=np.uint32)
    sc, d = rng.integers(-128, 128, (n, k // 256, 16), dtype=np.int8), rng.uniform(1e-5, 3e-5, (n, k // 256, 1)).astype(np.float16)
    lo = ((q[:, :, 0] & 15) | ((q[:, :, 1] & 15) << 4)).astype(np.uint8)
    hi = ((q >> 4) << (2 * np.arange(16, dtype=np.uint32))).sum(-1).astype(np.uint32)
    meta = np.concatenate([np.ascontiguousarray(sc).view(np.uint32), d.view(np.uint16).astype(np.uint32)], -1)
    pack = FP.Pack("q6_k", n, k, lo.reshape(n, k // 2), meta=meta.reshape(n, -1), extra={"hi": hi.reshape(n, -1)})
    s = d.astype(np.float64) * sc
    return pack, ((q.astype(np.float64) - 32) * s.reshape(n, k // 32, 2, 1)).reshape(n, k)


_BLOCK = {"q4_k": _q4k, "q6_k": _q6k}


@pytest.mark.parametrize("fmt", _BLOCK)
def test_block_rows_are_the_exact_product(fmt):
    from kyojin_core.ext.mlx.foreign_linear import ForeignLinear
    pack, w = _BLOCK[fmt](1028, 3072)
    d = ForeignLinear(pack).dev
    x = (mx.random.normal((16, 3072), key=mx.random.key(1)) * 0.01).astype(mx.float16)
    exact = _np(x) @ w.T
    room = 2.0 ** -11 * (np.abs(exact) + np.abs(_np(x)) @ np.abs(w).T) + 2.0 ** -25          # the weights are rounded to fp16 in the operand registers
    full = d._fp4_rows(x)
    assert full.dtype == mx.float16 and (np.abs(_np(full) - exact) <= room).all()
    for rows in (3, 5, 8, 11):
        assert mx.array_equal(d._fp4_rows(x[:rows]), full[:rows]).item()


@pytest.mark.parametrize("fmt", _BLOCK)
def test_block_rows_route_and_group(fmt):
    from kyojin_core.ext.mlx import foreign_linear as FL
    from kyojin_core.weights.pack_descriptor import route_branch
    pack, _ = _BLOCK[fmt](4096 + 256, 2560)
    whole = FL.DevPack(pack)
    small = whole.rows(list(range(4096, 4352)))
    assert [r for r in range(1, 40) if small.route(r) == "_fp4_rows"] == list(range({"q4_k": 3, "q6_k": 4}[fmt], 17))      # 3 rows of Q6_K up to 4096 columns: one read (one_rows)
    for rows in (1, 4, 8):
        assert route_branch(FL, whole, rows, split=True) == route_branch(FL, small, rows)
        x = (mx.random.normal((rows, 2560), key=mx.random.key(rows)) * 0.01).astype(mx.float16)
        assert mx.array_equal(whole.apply_split(x, [0, 4096, 4352])[1], small.apply(x))


@pytest.mark.parametrize("fmt", ["mxfp4", "nvfp4", *_BLOCK])
def test_the_gated_product_is_silu_of_the_gate_by_the_up(fmt):
    from kyojin_core.ext.mlx.foreign_linear import ForeignLinear
    pack, _ = _BLOCK[fmt](2056, 2048) if fmt in _BLOCK else _fp4(fmt, 2056, 2048)               # 1028 columns a half: the last threadgroup is short
    d = ForeignLinear(pack).dev
    x = (mx.random.normal((8, 2048), key=mx.random.key(3)) * 0.01).astype(mx.float16)
    y = _np(d._fp4_rows(x))                                                             # the two halves as the product stores them
    g, u = y[:, :1028], y[:, 1028:]
    want = g / (1 + np.exp(-g)) * u
    got = d._fp4_rows(x, glu=True)
    assert got.shape == (8, 1028) and (np.abs(_np(got) - want) <= 2.0 ** -10 * np.abs(want) + 2.0 ** -24).all()
    for rows in (3, 4, 5):
        assert mx.array_equal(d._fp4_rows(x[:rows], glu=True), got[:rows]).item()


@pytest.mark.parametrize("fmt", ["nvfp4", *_BLOCK])
@pytest.mark.parametrize("R", [4, 8])
def test_a_gated_mlp_of_a_group_takes_the_one_launch(monkeypatch, fmt, R):
    from kyojin_core.ext.mlx import foreign_linear as FL
    make = lambda n: (_BLOCK[fmt](n, 2048) if fmt in _BLOCK else _fp4(fmt, n, 2048))[0]
    dev, down = FL.DevPack(make(4096)), FL.ForeignLinear(make(1024))
    grp = FL._Group(dev, [0, 2048, 4096])
    g, u = (FL.GroupMember(grp, i, FL.ForeignLinear.over(dev.rows(list(range(i * 2048, (i + 1) * 2048))), mx.float16)) for i in (0, 1))
    x = (mx.random.normal((R, 2048), key=mx.random.key(R)) * 0.01).astype(mx.float16)
    gated, real = [], D.fp4_product
    monkeypatch.setattr(D, "fp4_product", lambda *a, **k: (gated.append(k.get("gated", False)), real(*a, **k))[1])
    got = FL.dense_glu(x, g, u, down)
    assert got is not None and gated[0] is True
    y = _np(dev._fp4_rows(x))
    h = mx.array((y[:, :2048] / (1 + np.exp(-y[:, :2048])) * y[:, 2048:]).astype(np.float32)).astype(mx.float16)
    want = _np(down(h))
    assert np.abs(_np(got) - want).max() <= 4e-3 * np.abs(want).max()


@pytest.mark.parametrize("dt", [mx.bfloat16, mx.float16])
@pytest.mark.parametrize("R,limit", [(2, 7.0), (8, 7.0), (8, 0.0), (21, 1.5)])
def test_the_activation_in_the_launch_is_that_of_its_own(R, limit, dt):
    from kyojin_core.graph.block_math import relu2_clamp
    from kyojin_core.graph.ops import get_ops
    x, w = _pair(R, 4096, 3072, dt, 7)
    y = D.product(x, w)
    u = mx.maximum(y.astype(mx.float32), 0)
    ref = relu2_clamp(get_ops("mlx"), y, limit) if limit else (u * u).astype(dt)
    assert mx.array_equal(D.product(x, w, act="relu2_clamp", limit=limit), ref).item()
