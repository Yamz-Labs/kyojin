import pytest

torch = pytest.importorskip("torch")
if not torch.cuda.is_available():
    pytest.skip("GPU kernel", allow_module_level=True)
pytest.importorskip("kyojin_core.backends.fastops_triton")
from kyojin_core.backends.torch_ref import TorchRef
from kyojin_core.backends.torch_rocm import TorchRocmBackend


@pytest.mark.parametrize("T", [1, 4, 8])
def test_few_row_hc_mix_gemv_matches_fp64(T):
    """few-row fp32 mHC gate mix through the GEMV: within fp32 rounding of the fp64 product, head gates and collapse as the reference's"""
    hc, D = 4, 3072
    g = torch.Generator(device="cuda").manual_seed(0)
    x = torch.randn(T, hc, D, device="cuda", generator=g)
    fn = torch.randn(hc, hc * D, device="cuda", generator=g) * 0.02
    base = torch.randn(hc, device="cuda", generator=g) * 0.1
    scale = torch.tensor([0.7], device="cuda")
    xr = x.reshape(T, -1) * torch.rsqrt(x.reshape(T, -1).square().mean(-1, keepdim=True) + 1e-6)
    mix = TorchRocmBackend._hc_mix(xr, fn)
    ref = xr.double() @ fn.double().T
    assert mix.dtype == torch.float32 and mix.shape == (T, hc)
    assert (mix.double() - ref).abs().max() <= 1e-6 * float(ref.abs().max()) + 1e-6
    kw = dict(hc=hc, eps=1e-6, hc_eps=1e-6, fn=fn, base=base, scale=scale, magnitude=0.0, head=True)
    pr, _ = TorchRocmBackend._hc_gates(x, **kw)
    p0, _ = TorchRef._hc_gates(x, **kw)
    torch.testing.assert_close(pr, p0, rtol=1e-6, atol=1e-6)


def test_hc_mix_many_rows_and_16bit_keep_the_matmul():
    g = torch.Generator(device="cuda").manual_seed(1)
    fn = torch.randn(8, 2048, device="cuda", generator=g)
    for xr, w in ((torch.randn(9, 2048, device="cuda", generator=g), fn), (torch.randn(1, 2048, device="cuda", generator=g), fn.half())):
        assert torch.equal(TorchRocmBackend._hc_mix(xr, w), TorchRef._hc_mix(xr, w))
