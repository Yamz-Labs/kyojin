"""linattn_delta (chunked delta-rule scan, GDN scalar gate) vs an fp32 token-by-token reference, on the GPU (neural-accelerator Macs only)."""
import pytest

mx = pytest.importorskip("mlx.core")
if not mx.metal.is_available():
    pytest.skip("Metal kernels", allow_module_level=True)

from kyojin_core.ext.mlx import linattn_delta as L  # noqa: E402
from kyojin_core.ext.mlx import metal_nax  # noqa: E402

if not metal_nax.nax_available():
    pytest.skip("needs a neural-accelerator GPU (NAX)", allow_module_level=True)

TOL = 8e-3        # max |d| / max |ref|; the shipped kernels sit at ~3e-3 (bf16 q / k / v, relaxed fp32 MMAs); tools/mutants_linattn_delta.py: every mutant above


@pytest.fixture(autouse=True)
def _gpu():
    dev = mx.default_device()
    mx.set_default_device(mx.gpu)
    yield
    mx.set_default_device(dev)


def inputs(T, Hk, Hv, seed=0, s0=0.1, corr=0.0, dk=128, dv=128):
    """corr > 0: keys share one direction per head (k_i . k_j ~ corr^2 / (corr^2 + (1 - corr)^2)): the higher powers of the chunk system matter"""
    mx.random.seed(seed)
    nrm = lambda t: t / mx.sqrt((t * t).sum(-1, keepdims=True))
    q = nrm(mx.random.normal((1, T, Hk, dk))).astype(mx.bfloat16)
    k = nrm(corr * mx.random.normal((1, 1, Hk, dk)) + (1 - corr) * mx.random.normal((1, T, Hk, dk))).astype(mx.bfloat16)
    v = (mx.random.normal((1, T, Hv, dv)) * 0.5).astype(mx.bfloat16)
    g = mx.exp(-mx.random.uniform(0.0, 0.3, (1, T, Hv)))
    beta = mx.sigmoid(mx.random.normal((1, T, Hv)))
    S = mx.random.normal((1, Hv, dv, dk)) * s0
    return q, k, v, g, beta, S


def reference(q, k, v, g, beta, S):
    """fp32, token by token: S <- g S;  S <- S + beta (v - S k) k^T;  y = S q   (S [Dv, Dk] per value head)"""
    r = v.shape[2] // q.shape[2]
    qf, kf = mx.repeat(q.astype(mx.float32), r, axis=2), mx.repeat(k.astype(mx.float32), r, axis=2)
    vf = v.astype(mx.float32)
    ys = []
    for t in range(q.shape[1]):
        S = S * g[:, t, :, None, None]
        d = (vf[:, t] - (S * kf[:, t, :, None, :]).sum(-1)) * beta[:, t, :, None]
        S = S + d[..., None] * kf[:, t, :, None, :]
        ys.append((S * qf[:, t, :, None, :]).sum(-1))
    return mx.stack(ys, 1), S


def rel(a, b):
    a, b = a.astype(mx.float32), b.astype(mx.float32)
    return float(mx.abs(a - b).max() / mx.abs(b).max())


def errors(fn, T, Hk, Hv, seed=0, corr=0.0):
    args = inputs(T, Hk, Hv, seed, corr=corr)
    yr, Sr = reference(*args)
    y, S = fn(*args)
    assert y.shape == yr.shape and y.dtype == args[0].dtype and S.dtype == mx.float32
    return rel(y, yr), rel(S, Sr)


@pytest.mark.parametrize("T", [16, 64, 200, 333])
@pytest.mark.parametrize("Hk,Hv", [(2, 6), (2, 4)])
def test_matches_fp32_reference(T, Hk, Hv):
    ey, es = errors(L.gated_delta_chunked, T, Hk, Hv, seed=T)
    assert ey < TOL and es < TOL, (ey, es)


@pytest.mark.parametrize("p,dvt", [(1, 8), (2, 4), (4, 2), (2, 2), (1, 1), (4, 1), (2, 1)])
def test_every_split_matches_the_reference(p, dvt):
    ey, es = errors(lambda *a: L.gated_delta_chunked(*a, p=p, dvt=dvt), 77, 2, 4, seed=5)
    assert ey < TOL and es < TOL, (ey, es)


@pytest.mark.parametrize("T,dk,dv", [(77, 128, 64), (200, 256, 32), (16, 64, 96)])
def test_direct_operands_are_bit_equal_to_the_staged_ones(T, dk, dv):
    """one value slice per threadgroup reads the buffers itself; two share a staged copy: same arithmetic, last chunk partial"""
    args = inputs(T, 2, 4, seed=T, dk=dk, dv=dv)
    a, b = (L.gated_delta_chunked(*args, p=L.split(dk, 2), dvt=n) for n in (1, 2))
    assert mx.array_equal(a[0], b[0]) and mx.array_equal(a[1], b[1])


def test_slices_follow_the_core_count(monkeypatch):
    monkeypatch.setattr(L, "gpu_cores", lambda: 10)
    assert L.slices(10, 64, 128) == 1 and L.slices(11, 64, 128) == L.DVT
    assert L.slices(99, 64, 256) == 1 and L.split(256, 1) == 4                # staged panels of 256 columns leave room for two simdgroups


@pytest.mark.parametrize("corr", [0.7, 0.9])
def test_correlated_keys(corr):
    ey, es = errors(L.gated_delta_chunked, 96, 2, 6, seed=9, corr=corr)
    assert ey < TOL and es < TOL, (ey, es)


def test_threadgroup_memory_budget_is_checked():
    with pytest.raises(AssertionError):
        L.prep_scan(*inputs(32, 2, 4), p=4, dvt=8)


@pytest.mark.parametrize("dt", ["f16", "bf16"])
def test_fast_gates_correlated_keys_stay_accurate(dt):
    """the regime of real Qwen3.6 layers (gates down to ~0.01, key Gram ~0.8) where a WY form (Tinv folded into the panels) lost ~10x of accuracy"""
    q, k, v, g, beta, S = inputs(256, 2, 4, seed=21, corr=0.8)
    d = {"f16": mx.float16, "bf16": mx.bfloat16}[dt]
    q, k, v = q.astype(d), k.astype(d), v.astype(d)
    mx.random.seed(22)
    g = mx.exp(-mx.random.uniform(0.0, 4.0, g.shape))
    yr, _ = reference(q, k, v, g, beta, S)
    row = lambda y: mx.sqrt(((y.astype(mx.float32) - yr) ** 2).sum(-1)) / (mx.sqrt((yr ** 2).sum(-1)) + 1e-6)
    e1 = float(row(L.gated_delta_chunked(q, k, v, g, beta, S)[0]).max())
    assert e1 <= 6.5e-3, e1                                     # measured 1.7e-3 (fp16), 2.7e-3 (bf16)


@pytest.mark.parametrize("dk,dv", [(64, 64), (64, 256), (32, 128), (192, 96), (256, 64), (128, 48)])
def test_other_head_widths_match_the_reference(dk, dv):
    """key widths split over 4, 2 or 1 simdgroups, value widths run as they are or padded to whole threadgroups"""
    assert L.chunk_ok(dk, dv)
    args = inputs(200, 2, 4, seed=dk + dv, dk=dk, dv=dv)
    (yr, Sr), (y, S) = reference(*args), L.delta_scan(*args, 1, None)
    assert y.shape == yr.shape and S.shape == Sr.shape
    assert rel(y, yr) < TOL and rel(S, Sr) < TOL


def test_widths_without_whole_tiles_take_the_sequential_step():
    assert not L.chunk_ok(48, 64) and not L.chunk_ok(1024, 64)
