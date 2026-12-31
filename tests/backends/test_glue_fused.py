"""The prefill glue bundle is ON on every build; on a GPU the fp32-stream hc_residual (no comb)
takes the portable core (one launch) by default on ROCm and stays within fp32 rounding of the torch reference."""
import pytest

torch = pytest.importorskip("torch")


@pytest.mark.skipif(not (torch.cuda.is_available() and getattr(torch.version, "hip", None)), reason="ROCm GPU")
def test_hc_residual_nocomb_fused_by_default_on_rocm(monkeypatch):
    from kyojin_core.backends import torch_fastops
    from kyojin_core.ext import portable_glue
    from kyojin_core.backends.torch_ref import TorchRef

    class B(torch_fastops.TorchFastOps, TorchRef):
        pass
    g = torch.Generator(device="cuda").manual_seed(0)
    x = torch.randn(300, 4, 1000, device="cuda", generator=g)
    post = torch.rand(300, 4, device="cuda", generator=g)
    out = torch.randn(300, 1000, device="cuda", generator=g).half()
    calls = []
    real = portable_glue.LAUNCH.run
    monkeypatch.setattr(portable_glue.LAUNCH, "run", lambda *a, **k: calls.append(1) or real(*a, **k))
    y = B().hc_residual(x, post, out)
    ref = TorchRef().hc_residual(x, post, out)
    assert calls and y.dtype == torch.float32
    torch.testing.assert_close(y, ref, rtol=1e-6, atol=1e-6)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="GPU")
@pytest.mark.parametrize("act, kernel, kw", [("situ", "situ", dict(beta=4.0, linear_beta=25.0)), ("relu2_clamp@3.0", "relu2_clamp", {})])
def test_dense_mlp_activation_takes_the_kernel(monkeypatch, act, kernel, kw):
    """dense_mlp is one body (torch reference); the fast ops only swap the activation between the projections"""
    from kyojin_core.backends import torch_fastops
    from kyojin_core.backends.torch_ref import TorchRef
    if torch_fastops.fastops_kernels is None:
        pytest.skip("fastops kernels")

    class B(torch_fastops.TorchFastOps, TorchRef):
        pass
    g = torch.Generator(device="cuda").manual_seed(1)
    r = lambda *s: (torch.randn(*s, device="cuda", generator=g) * 0.2).to(torch.bfloat16)
    x, up, down = r(5, 256), r(512, 256), r(256, 512)
    gate = None if act.startswith("relu2") else r(512, 256)
    calls = []
    real = getattr(torch_fastops.fastops_kernels, kernel)
    monkeypatch.setattr(torch_fastops.fastops_kernels, kernel, lambda *a, **k: calls.append(1) or real(*a, **k))
    y = B().dense_mlp(x, act=act, gate=gate, up=up, down=down, **kw)
    ref = TorchRef().dense_mlp(x, act=act, gate=gate, up=up, down=down, **kw)
    assert calls == [1] and y.dtype == ref.dtype
    torch.testing.assert_close(y.float(), ref.float(), rtol=2e-2, atol=2e-2)
