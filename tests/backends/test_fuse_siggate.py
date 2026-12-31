import pytest

torch = pytest.importorskip("torch")
if not torch.cuda.is_available():
    pytest.skip("GPU kernel", allow_module_level=True)
from kyojin_core.backends import torch_fuse
from kyojin_core.backends.torch_ref import TorchRef


class B(torch_fuse.TorchFuse, TorchRef):
    pass


@pytest.mark.parametrize("dt", [torch.float32, torch.float16, torch.bfloat16])
def test_siggate_default_on_and_close_to_reference(monkeypatch, dt):
    g0 = torch.Generator(device="cuda").manual_seed(0)
    x = (torch.randn(300, 1000, device="cuda", generator=g0) * 4).to(dt)
    g = torch.randn(300, 1000, device="cuda", generator=g0) * 6
    calls = []
    real = torch_fuse.fuse_kernels.sigmoid_gate
    monkeypatch.setattr(torch_fuse.fuse_kernels, "sigmoid_gate", lambda a, b: calls.append(1) or real(a, b))
    y = B().sigmoid_gate(x, g)
    ref = TorchRef().sigmoid_gate(x, g)
    assert calls and y.dtype == dt
    tol = {torch.float32: 1e-5, torch.float16: 2e-3, torch.bfloat16: 1.6e-2}[dt]
    torch.testing.assert_close(y.float(), ref.float(), rtol=tol, atol=tol)
