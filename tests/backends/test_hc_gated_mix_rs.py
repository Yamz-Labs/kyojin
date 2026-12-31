import pytest

torch = pytest.importorskip("torch")
if not torch.cuda.is_available():
    pytest.skip("GPU kernel", allow_module_level=True)
ft = pytest.importorskip("kyojin_core.backends.fastops_triton")


@pytest.mark.parametrize("xdt", [torch.float16, torch.float32, torch.bfloat16])
@pytest.mark.parametrize("T,hc,D,R", [(2048, 4, 2560, 320), (40, 4, 1000, 64)])
def test_rs_only_prefill_matches_reference_and_cache(monkeypatch, xdt, T, hc, D, R):
    g = torch.Generator(device="cuda").manual_seed(T)
    x = (torch.randn(T, hc, D, device="cuda", generator=g) * 3).to(xdt)
    norm = (0.1 * torch.randn(hc * D, device="cuda", generator=g)).to(torch.bfloat16)
    down = (torch.randn(R, hc * D, device="cuda", generator=g) * 0.02).to(torch.bfloat16)
    up = (torch.randn(hc * D, R, device="cuda", generator=g) * 0.05).to(torch.bfloat16)
    inj = (torch.randn(hc, hc * D, device="cuda", generator=g) * 0.02).to(torch.bfloat16)
    kw = dict(hc=hc, eps=1e-6, use_combine=True, norm=norm, down=down, up=up, inject=inj)
    monkeypatch.setattr(ft, "_hc_pf_on", lambda: False)          # the GEMM + combine pair (ROCm prefill; test_hc_mix_pf.py covers the CUDA kernel)
    m1, i1 = ft.hc_gated_mix(x, **kw)
    m2, i2 = ft.hc_gated_mix(x, **kw)                       # cached [down | inject]
    assert torch.equal(m1, m2) and torch.equal(i1, i2)
    from kyojin_core.backends.torch_ref import TorchRef
    rm, ri = TorchRef().hc_gated_mix(x.float(), **kw)
    torch.testing.assert_close(m1.float(), rm.float(), rtol=3e-2, atol=3e-2)
