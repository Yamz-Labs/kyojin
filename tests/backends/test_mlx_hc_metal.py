"""Unit tests for fused MLX Metal kernels: hc_gated_mix and hc_residual."""
from __future__ import annotations

import pytest

mx = pytest.importorskip("mlx.core")

pytestmark = pytest.mark.skipif(
    not mx.metal.is_available(),
    reason="MLX Metal GPU required",
)


@pytest.fixture(autouse=True)
def _use_mlx_gpu():
    prev = mx.default_device()
    mx.set_default_device(mx.gpu)
    try:
        yield
    finally:
        mx.set_default_device(prev)


def _max_abs_err(a, b) -> float:
    return float(mx.max(mx.abs(a.astype(mx.float32) - b.astype(mx.float32))).item())


def _hc_metal(monkeypatch, on):
    """force the pure-MLX fallback (on=False) or the real Metal gate (on=True) for the following calls"""
    from kyojin_core.backends import mlx_hc_metal as HM
    real = HM.__dict__.get("_real_enabled") or HM.enabled
    HM._real_enabled = real
    monkeypatch.setattr(HM, "enabled", real if on else (lambda: False))


def _tol(dtype) -> float:
    if dtype == mx.float32:
        return 5e-4  # M5 NAX fp32 matmul in pure-MLX ref uses reduced mantissa; Metal is ~1e-7 vs fp64
    if dtype == mx.float16:
        return 2e-3
    return 1.6e-2  # bfloat16: ~1-2 ULP for order-1 outputs


def _make_hc_inputs(T, hc, D, R, x_dt, w_dt=None, norm_1d=False, seed=0):
    mx.random.seed(seed)
    w_dt = x_dt if w_dt is None else w_dt
    x = mx.random.normal((T, hc, D)).astype(x_dt)
    norm_shape = (hc * D,) if norm_1d else (hc, D)
    norm = (mx.random.normal(norm_shape) * 0.05).astype(w_dt)
    down = (mx.random.normal((R, hc * D)) * (1.0 / (hc * D) ** 0.5)).astype(w_dt)
    up = (mx.random.normal((hc * D, R)) * (1.0 / R ** 0.5)).astype(w_dt)
    inject = (mx.random.normal((hc, hc * D)) * (1.0 / (hc * D) ** 0.5)).astype(w_dt)
    mx.eval(x, norm, down, up, inject)
    return x, norm, down, up, inject


@pytest.mark.parametrize("T", [1, 2, 4, 8, 16])
@pytest.mark.parametrize("dtype", [mx.float16, mx.bfloat16])
@pytest.mark.parametrize("R", [256, 512])
@pytest.mark.parametrize("use_combine", [True, False])
def test_hc_gated_mix_qwen4_shapes(monkeypatch, T, dtype, R, use_combine):
    from kyojin_core.backends.mlx import MLXBackend

    be = MLXBackend()
    hc, D = 4, 2048
    x, norm, down, up, inject = _make_hc_inputs(T, hc, D, R, dtype, seed=100 + T + R)

    _hc_metal(monkeypatch, False)
    ref = be.hc_gated_mix(x, hc=hc, eps=1e-6, use_combine=use_combine, norm=norm, down=down, up=up, inject=inject if use_combine else None)
    _hc_metal(monkeypatch, True)
    got = be.hc_gated_mix(x, hc=hc, eps=1e-6, use_combine=use_combine, norm=norm, down=down, up=up, inject=inject if use_combine else None)

    tol = _tol(dtype)
    if use_combine:
        rm, ri = ref
        gm, gi = got
        mx.eval(rm, ri, gm, gi)
        assert gm.shape == (T, D) and gm.dtype == dtype
        assert gi.shape == (T, hc) and gi.dtype == dtype
        assert _max_abs_err(gm, rm) <= tol
        assert _max_abs_err(gi, ri) <= tol
    else:
        mx.eval(ref, got)
        assert got.shape == (T, D) and got.dtype == dtype
        assert _max_abs_err(got, ref) <= tol


@pytest.mark.parametrize(
    "T,hc,D,R,dtype,norm_1d",
    [
        (1, 3, 37, 19, mx.float16, False),     # prime D, R, hc (scalar fallback)
        (4, 3, 37, 19, mx.bfloat16, True),     # 1D norm, non-divisible
        (1, 4, 12, 12, mx.float16, False),     # K%4==0, K%8!=0, R%4==0, R%8!=0
        (3, 2, 65, 13, mx.float32, False),     # fp32 + odd D, R
        (8, 5, 130, 36, mx.bfloat16, True),    # hc=5, D%4==2, R%8==4
        (16, 3, 37, 19, mx.float16, False),    # prefill hybrid path + prime D
        (2, 4, 64, 32, mx.float32, False),     # fp32 vectorized path
    ],
)
def test_hc_gated_mix_edge_shapes(monkeypatch, T, hc, D, R, dtype, norm_1d):
    from kyojin_core.backends.mlx import MLXBackend

    be = MLXBackend()
    x, norm, down, up, inject = _make_hc_inputs(T, hc, D, R, dtype, norm_1d=norm_1d, seed=200 + T + D)

    _hc_metal(monkeypatch, False)
    rm, ri = be.hc_gated_mix(x, hc=hc, eps=1e-6, use_combine=True, norm=norm, down=down, up=up, inject=inject)
    rm0 = be.hc_gated_mix(x, hc=hc, eps=1e-6, use_combine=False, norm=norm, down=down, up=up)
    _hc_metal(monkeypatch, True)
    gm, gi = be.hc_gated_mix(x, hc=hc, eps=1e-6, use_combine=True, norm=norm, down=down, up=up, inject=inject)
    gm0 = be.hc_gated_mix(x, hc=hc, eps=1e-6, use_combine=False, norm=norm, down=down, up=up)
    mx.eval(rm, ri, rm0, gm, gi, gm0)

    tol = _tol(dtype)
    assert gm.dtype == dtype and gi.dtype == dtype and gm0.dtype == dtype
    assert _max_abs_err(gm, rm) <= tol
    assert _max_abs_err(gi, ri) <= tol
    assert _max_abs_err(gm0, rm0) <= tol


def test_hc_gated_mix_mixed_dtypes_and_q8(monkeypatch):
    from kyojin_core.backends.mlx import MLXBackend

    be = MLXBackend()
    T, hc, D, R = 2, 4, 256, 64
    # Mixed stream fp16 + bf16 weights (common on Mac MLX with KYOJIN_MLX_STREAM=fp16)
    x, norm, down, up, inject = _make_hc_inputs(T, hc, D, R, mx.float16, w_dt=mx.bfloat16, seed=301)

    _hc_metal(monkeypatch, False)
    rm, ri = be.hc_gated_mix(x, hc=hc, eps=1e-6, use_combine=True, norm=norm, down=down, up=up, inject=inject)
    _hc_metal(monkeypatch, True)
    gm, gi = be.hc_gated_mix(x, hc=hc, eps=1e-6, use_combine=True, norm=norm, down=down, up=up, inject=inject)
    mx.eval(rm, ri, gm, gi)
    assert gm.dtype == mx.float16 and gi.dtype == mx.float16
    assert _max_abs_err(gm, rm) <= 2e-2
    assert _max_abs_err(gi, ri) <= 2e-2


@pytest.mark.parametrize("T", [1, 2, 4, 8, 16])
@pytest.mark.parametrize("dtype", [mx.float16, mx.bfloat16, mx.float32])
@pytest.mark.parametrize("post_3d", [False, True])
def test_hc_residual_accuracy(monkeypatch, T, dtype, post_3d):
    from kyojin_core.backends.mlx import MLXBackend

    be = MLXBackend()
    hc, D = 4, 2048
    mx.random.seed(400 + T)
    x = mx.random.normal((T, hc, D)).astype(dtype)
    post = mx.random.normal((T, hc, 1) if post_3d else (T, hc)).astype(dtype)
    y = mx.random.normal((T, D)).astype(dtype)
    mx.eval(x, post, y)

    _hc_metal(monkeypatch, False)
    ref = be.hc_residual(x, post, y, None)
    _hc_metal(monkeypatch, True)
    got = be.hc_residual(x, post, y, None)
    mx.eval(ref, got)

    assert got.shape == (T, hc, D) and got.dtype == dtype
    tol = 1e-6 if dtype == mx.float32 else 0.0
    assert _max_abs_err(got, ref) <= tol


@pytest.mark.parametrize("T,hc,D,xdt,pdt,odt", [
    (1, 3, 37, mx.float16, mx.float32, mx.float16),
    (4, 2, 65, mx.bfloat16, mx.float32, mx.float16),
    (7, 5, 130, mx.float16, mx.bfloat16, mx.float32),
])
def test_hc_residual_edge_and_mixed_dtypes(monkeypatch, T, hc, D, xdt, pdt, odt):
    from kyojin_core.backends.mlx import MLXBackend

    be = MLXBackend()
    mx.random.seed(500 + T + D)
    x = mx.random.normal((T, hc, D)).astype(xdt)
    post = mx.random.normal((T, hc)).astype(pdt)
    y = mx.random.normal((T, D)).astype(odt)
    mx.eval(x, post, y)

    _hc_metal(monkeypatch, False)
    ref = be.hc_residual(x, post, y, None)
    _hc_metal(monkeypatch, True)
    got = be.hc_residual(x, post, y, None)
    mx.eval(ref, got)

    assert got.shape == (T, hc, D) and got.dtype == xdt
    tol = 1e-3 if xdt == mx.float16 else (1.6e-2 if xdt == mx.bfloat16 else 1e-6)
    assert _max_abs_err(got, ref) <= tol


def test_broadcast_view_and_mx_compile(monkeypatch):
    from kyojin_core.backends.mlx import MLXBackend

    be = MLXBackend()
    T, hc, D, R = 2, 4, 256, 64
    _, norm, down, up, inject = _make_hc_inputs(T, hc, D, R, mx.bfloat16, seed=601)
    x0 = mx.random.normal((T, D)).astype(mx.bfloat16)
    # Strided broadcast view (exact pattern produced by expand_streams)
    x_view = be.expand_streams(x0, hc=hc)
    mx.eval(x0)

    def step(xv):
        m, inj = be.hc_gated_mix(xv, hc=hc, eps=1e-6, use_combine=True, norm=norm, down=down, up=up, inject=inject)
        return be.hc_residual(xv, inj, m, None)

    _hc_metal(monkeypatch, False)
    ref = step(x_view)
    _hc_metal(monkeypatch, True)
    got_eager = step(x_view)
    got_comp = mx.compile(step)(x_view)
    mx.eval(ref, got_eager, got_comp)

    assert _max_abs_err(got_eager, ref) <= 0.032  # <= 2 bf16 ULPs across chained mix + residual
    assert _max_abs_err(got_comp, got_eager) == 0.0


def test_hc_gated_mix_fp32_vs_fp64(monkeypatch):
    import numpy as np
    from kyojin_core.backends.mlx import MLXBackend

    be = MLXBackend()
    T, hc, D, R = 2, 4, 64, 32
    x, norm, down, up, inject = _make_hc_inputs(T, hc, D, R, mx.float32, seed=650)
    _hc_metal(monkeypatch, True)
    gm, gi = be.hc_gated_mix(x, hc=hc, eps=1e-6, use_combine=True, norm=norm, down=down, up=up, inject=inject)
    mx.eval(gm, gi)

    xn, nn, dn, un, in_ = [np.array(t, dtype=np.float64) for t in (x, norm, down, up, inject)]
    normed = xn / np.sqrt(np.mean(xn * xn, axis=-1, keepdims=True) + 1e-6) * (1.0 + nn)
    nf = normed.reshape(T, hc * D)
    z = (nf @ dn.T) / hc
    mix = z / (1.0 + np.exp(-z))
    upg = (1.0 / (1.0 + np.exp(-(mix @ un.T)))).reshape(T, hc, D)
    ref_m = np.mean(upg * normed, axis=1)
    ref_i = 2.0 / (1.0 + np.exp(-((nf @ in_.T) / hc)))
    assert float(np.max(np.abs(np.array(gm, dtype=np.float64) - ref_m))) <= 1e-5
    assert float(np.max(np.abs(np.array(gi, dtype=np.float64) - ref_i))) <= 1e-5


def test_toggle_fallback(monkeypatch):
    from kyojin_core.backends import mlx_hc_metal as HM
    from kyojin_core.backends.mlx import MLXBackend

    be = MLXBackend()
    T, hc, D, R = 1, 4, 128, 32
    x, norm, down, up, inject = _make_hc_inputs(T, hc, D, R, mx.float16, seed=701)
    y = mx.random.normal((T, D)).astype(mx.float16)
    post = mx.random.normal((T, hc)).astype(mx.float16)
    mx.eval(y, post)

    calls = []
    from kyojin_core.ext.mlx import gpu_port_glue as GP
    real, launched = GP.LAUNCH.run, {"hc_norm": "mix", "hc_residual": "res"}
    real_down = HM.MixKit.norm_down                                    # T = 1: the norm is folded into the down launch
    monkeypatch.setattr(GP.LAUNCH, "run", lambda op, *a, **k: (calls.append(launched[op]), real(op, *a, **k))[1])
    monkeypatch.setattr(HM.MixKit, "norm_down", lambda *a: (calls.append("mix"), real_down(*a))[1])

    # Default / enabled: Metal path is taken
    _hc_metal(monkeypatch, True)
    m1, i1 = be.hc_gated_mix(x, hc=hc, eps=1e-6, use_combine=True, norm=norm, down=down, up=up, inject=inject)
    r1 = be.hc_residual(x, post, y, None)
    mx.eval(m1, i1, r1)
    assert calls == ["mix", "res"]

    # Disabled: pure MLX fallback is taken, Metal kernels NOT called
    calls.clear()
    _hc_metal(monkeypatch, False)
    monkeypatch.setattr(GP.LAUNCH, "picks", lambda *a: False)
    m0, i0 = be.hc_gated_mix(x, hc=hc, eps=1e-6, use_combine=True, norm=norm, down=down, up=up, inject=inject)
    r0 = be.hc_residual(x, post, y, None)
    mx.eval(m0, i0, r0)
    assert calls == []
    assert _max_abs_err(m1, m0) <= _tol(mx.float16)
    assert _max_abs_err(i1, i0) <= _tol(mx.float16)
    assert _max_abs_err(r1, r0) == 0.0

    # comb is not None: must NOT take comb=None Metal kernel
    comb = mx.random.normal((T, hc, hc)).astype(mx.float32)
    mx.eval(comb)
    _hc_metal(monkeypatch, True)
    monkeypatch.setattr(GP.LAUNCH, "picks", type(GP.LAUNCH).picks.__get__(GP.LAUNCH))
    rc = be.hc_residual(x, post.astype(mx.float32), y, comb)
    mx.eval(rc)
    assert calls == []
    assert rc.shape == (T, hc, D) and rc.dtype == mx.float16


@pytest.mark.parametrize("dtype", [mx.bfloat16, mx.float16])
@pytest.mark.parametrize("T", [9, 130])
def test_hc_prefill_rowscale_chain_is_bit_identical(dtype, T):
    """prefill hybrid path: norm writes only nf + per-row rsqrt, the combine epilogue recomputes the normed stream from x (no f32 [T, hc, D] copy);
    same op order as the n32 chain, so the output is bit-identical to it"""
    from kyojin_core.backends import mlx_hc_metal as HM
    n, D, R = 4, 256, 32
    mx.random.seed(T)
    x = (mx.random.normal((T, n, D)) * 3).astype(dtype)
    norm = (mx.random.normal((n * D,)) * 0.1).astype(dtype)
    up_g = mx.random.normal((T, n * D)).astype(dtype)
    n32, nf_old = HM._GG.hc_norm(x, norm, 1e-6)
    inv, nf = HM._GG.hc_norm(x, norm, 1e-6, rs_only=True)
    assert bool(mx.array_equal(nf, nf_old).item())
    assert bool(mx.array_equal(HM._comb_rs(up_g, x, norm, inv, n, dtype), HM._comb_epilogue(up_g, n32, n, dtype)).item())


@pytest.mark.parametrize("dtype", [mx.bfloat16, mx.float16])
@pytest.mark.parametrize("T", [1, 2, 4, 8, 9, 130])
@pytest.mark.parametrize("hc", [2, 4])
@pytest.mark.parametrize("use_combine", [True, False])
def test_residual_folded_into_the_norm_is_the_two_blocks(dtype, T, hc, use_combine):
    """hc_residual then hc_gated_mix, or one launch for the residual and the norm: the same bits, stream and mix; several rows under 8 gates keep the two blocks"""
    from kyojin_core.backends.mlx import MLXBackend
    if not mx.metal.is_available():
        pytest.skip("Metal")
    mx.set_default_device(mx.gpu)
    be, D, R = MLXBackend(), 256, 32
    mx.random.seed(T)
    x, out, post = mx.random.normal((T, hc, D)).astype(dtype), mx.random.normal((T, D)).astype(dtype), mx.random.uniform(0, 2, (T, hc)).astype(dtype)
    w = dict(norm=(mx.random.normal((hc * D,)) * 0.1).astype(dtype), down=(mx.random.normal((R, hc * D)) * 0.1).astype(dtype), up=(mx.random.normal((hc * D, R)) * 0.1).astype(dtype),
             inject=(mx.random.normal((hc, hc * D)) * 0.1).astype(dtype) if use_combine else None)
    kw = dict(hc=hc, eps=1e-6, use_combine=use_combine, **w)
    got = be.hc_residual_gated_mix(x, post, out, **kw)
    if 1 < T and T * hc < 8:
        assert got is None
        return
    s = be.hc_residual(x, post, out)
    want = be.hc_gated_mix(s, **kw)
    assert got[0].dtype == s.dtype and mx.array_equal(got[0], s).item()
    for a, b in zip(got[1] if use_combine else (got[1],), want if use_combine else (want,)):
        assert a.dtype == b.dtype and mx.array_equal(a, b).item()


def test_prompt_kernels_take_any_row_count_with_one_pipeline(monkeypatch):
    """no row count among the templates: a new prompt length builds nothing"""
    from kyojin_core.backends import mlx_hc_metal as HM
    if not mx.metal.is_available():
        pytest.skip("Metal")
    mx.set_default_device(mx.gpu)
    seen, run = [], HM._hc_launch
    monkeypatch.setattr(HM, "_hc_launch", lambda name, names, outs, source, ins, tmpl, *a, **k: (seen.append((name, tuple((n, str(v)) for n, v in tmpl))), run(name, names, outs, source, ins, tmpl, *a, **k))[1])
    from kyojin_core.backends.mlx import MLXBackend
    be, hc, D, R = MLXBackend(), 4, 256, 32
    per = []
    for T in (17, 41, 130):
        seen.clear()
        x = mx.random.normal((T, hc, D)).astype(mx.float16)
        w = dict(norm=mx.random.normal((hc * D,)).astype(mx.float16), down=mx.random.normal((R, hc * D)).astype(mx.float16), up=mx.random.normal((hc * D, R)).astype(mx.float16),
                 inject=mx.random.normal((hc, hc * D)).astype(mx.float16))
        mx.eval(be.hc_gated_mix(x, hc=hc, eps=1e-6, use_combine=True, **w))
        per.append(set(seen))
    assert per[0] and per[0] == per[1] == per[2]


@pytest.mark.parametrize("dtype", [mx.float16, mx.bfloat16])
@pytest.mark.parametrize("T,hc", [(3, 8), (6, 4), (8, 4)])
@pytest.mark.parametrize("use_combine", [True, False])
def test_hc_gated_mix_up_product_route(monkeypatch, T, hc, dtype, use_combine):
    """from UP_GEMM_CELLS few rows take the matrix-unit product for `up`: as close to the fp64 reference as the fused launch"""
    import numpy as np
    from kyojin_core.backends import mlx_hc_metal as HM
    from kyojin_core.backends.mlx import MLXBackend
    if not HM.NX.nax_available():
        pytest.skip("no matrix accelerators: the fused launch is the only route")
    D, R, eps = 1024, 128, 1e-6
    assert T * hc >= HM.UP_GEMM_CELLS
    x, norm, down, up, inject = _make_hc_inputs(T, hc, D, R, dtype)
    be = MLXBackend()
    np64 = lambda a: np.array(a.astype(mx.float32), np.float64)
    xd, no = np64(x), np64(norm)
    v = xd / np.sqrt((xd ** 2).mean(-1, keepdims=True) + eps) * (1 + no)
    z = v.reshape(T, -1) @ np64(down).T / hc
    sig = lambda a: 1 / (1 + np.exp(-a))
    ref = (sig((z * sig(z)) @ np64(up).T).reshape(T, hc, D) * v).mean(1)

    def run(cells):
        monkeypatch.setattr(HM, "UP_GEMM_CELLS", cells)
        out = be.hc_gated_mix(x, hc=hc, eps=eps, use_combine=use_combine, norm=norm, down=down, up=up, inject=inject)
        return np64(out[0] if use_combine else out)

    err = lambda y: np.abs(y - ref).max() / np.abs(ref).max()
    gemm, fused = err(run(HM.UP_GEMM_CELLS)), err(run(10 ** 9))
    assert gemm <= max(2 * fused, _tol(dtype) / 2), (gemm, fused)
