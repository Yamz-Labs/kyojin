"""fp32 router on the fp16 stream (ROCm prefill): the transient fp16 hi/lo pair reproduces the fp32 GEMM to ~2**-22 relative (CPU), the
range check is cached per weight, and moe_route takes the pair GEMM instead of the fp32 SGEMM with the same experts (GPU)."""
import pytest

torch = pytest.importorskip("torch")
from kyojin_core.graph import weight_cache as GL  # noqa: E402


def _w(n=64, k=256, seed=0, scale=0.05):
    g = torch.Generator().manual_seed(seed)
    return torch.randn(n, k, generator=g) * scale


def test_pair_reproduces_fp32_gemm():
    w = _w()
    w[0, :8] = torch.tensor([1e-7, -3e-6, 2e-5, 7e-5, 0.0, 1.5, -40.0, 1000.0])   # subnormal-range, normal and large magnitudes
    x = (torch.randn(32, w.shape[1], generator=torch.Generator().manual_seed(1))).half()
    p = GL.f16_pair(w)
    assert p.dtype == torch.float16 and p.shape == (2 * w.shape[0], w.shape[1])
    n = w.shape[0]
    recon = p[:n].double() + p[n:].double() / GL.F16_LO_SHIFT
    assert ((recon - w.double()).abs() <= w.double().abs() * 2.0 ** -21 + 1e-9).all()
    y = x.double() @ p.double().T
    got = y[:, :n] + y[:, n:] / GL.F16_LO_SHIFT
    ref = x.double() @ w.double().T
    assert (got - ref).abs().max() <= 1e-5 * ref.abs().max()


def test_pair_ok_range_and_cache():
    w = _w()
    assert GL.f16_pair_ok(w) and GL.f16_pair_ok(w)
    big = _w(seed=2)
    big[3, 3] = 1e6
    assert not GL.f16_pair_ok(big)
    nan = _w(seed=3)
    nan[0, 0] = float("nan")
    assert not GL.f16_pair_ok(nan)
    assert not GL.f16_pair_ok(w.half())                          # only fp32 weights take the pair


gpu = pytest.mark.skipif(not (torch.cuda.is_available() and getattr(torch.version, "hip", None)), reason="ROCm GPU")


@gpu
def test_mm_f16_f32w_matches_fp32():
    from kyojin_core.backends import fastops_triton as FT
    w = _w(512, 3072, 4).cuda()
    x = (torch.randn(700, 3072, device="cuda") * 0.5).half()
    got = FT.mm_f16_f32w(x, w)
    ref = (x.double() @ w.double().T)
    assert got.dtype == torch.float32 and (got.double() - ref).abs().max().item() <= 2e-5 * ref.abs().max().item()


@gpu
def test_moe_route_fp32_router_takes_pair(monkeypatch):
    from kyojin_core.backend import get_backend
    from kyojin_core.backends import fastops_triton as FT
    from kyojin_core.backends.torch_rocm import TorchRocmBackend
    be = get_backend("rocm")
    w = _w(128, 1024, 5, 0.1).cuda()
    x = (torch.randn(300, 1024, device="cuda")).half()
    calls = []
    real = FT.mm_f16_f32w
    monkeypatch.setattr(FT, "mm_f16_f32w", lambda a, b: calls.append(1) or real(a, b))
    sel, wt = be.moe_route(x, top_k=8, score="softmax", norm=True, scale=1.0, router=w)
    assert calls, "fp32 router on the fp16 stream did not take the fp16 pair GEMM"
    sel0, wt0 = super(TorchRocmBackend, be).moe_route(x.float(), top_k=8, score="softmax", norm=True, scale=1.0, router=w)   # fp32 route
    same = (torch.sort(sel, -1).values == torch.sort(sel0, -1).values).all(-1).float().mean().item()
    assert same >= 0.99
    torch.testing.assert_close(torch.sort(wt, -1).values.float(), torch.sort(wt0, -1).values.float(), rtol=1e-3, atol=1e-4)
