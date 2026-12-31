"""norm.rms over prefill rows on CUDA (CudaBackend.rmsnorm: fused rmsw2 for hidden rows, the single-source portable kernel when x and w share a dtype,
16-bit rows under fp32 weights widened first): hidden rows, per-head rows of [T, heads * hd] with a [hd] weight or a head_dim
(no weight), fp16 / bf16 input, weight_offset, scale vs the reference chain; <= 8 rows keep their decode route. The route is not asserted (it is chosen by
dtype and shape). GPU + Triton only."""
import pytest
pytest.importorskip("torch")
import torch
from tests.backends.cuda_gate import cuda_ready


pytestmark = pytest.mark.skipif(not cuda_ready(), reason="needs CUDA + served kernels")


def _ref(x, w, eps, C, scale=1.0):
    xf = x.float().reshape(-1, C)
    y = xf * torch.rsqrt(xf.pow(2).mean(-1, keepdim=True) + eps)
    if w is not None:
        y = y * w.float()
    return (y * scale).reshape(x.shape)


@pytest.mark.parametrize("T,D,C,wt,dt,head_dim,off,scale", [
    (9, 2304, 2304, True, torch.float32, None, 0.0, 1.0),          # hidden
    (300, 3072, 128, True, torch.float32, None, 0.0, 1.0),         # q heads, [hd] weight
    (300, 1024, 128, False, torch.float32, 128, 0.0, 1.0),        # k heads, no weight
    (77, 2304, 2304, True, torch.float16, None, 1.0, 0.5),         # fp16 in, (1 + w), scale
    (4096, 5120, 5120, True, torch.bfloat16, None, 0.0, 1.0),
])
def test_rmsnorm_prefill_rows(T, D, C, wt, dt, head_dim, off, scale):
    from kyojin_core.backends.cuda.backend import CudaBackend
    be = CudaBackend("cuda")
    torch.manual_seed(T + D)
    x = (torch.randn(T, D, device="cuda") * 3).to(dt)
    w = torch.randn(C, device="cuda") if wt else None
    got = be.rmsnorm(x, eps=1e-6, weight=w, weight_offset=off, head_dim=head_dim, scale=scale)
    want = _ref(x, None if w is None else w + off, 1e-6, C, scale)
    assert got.shape == x.shape and got.dtype in (torch.float32, x.dtype)
    if got.dtype == torch.float32:
        torch.testing.assert_close(got, want, rtol=1e-5, atol=1e-5)
    else:
        torch.testing.assert_close(got.float(), want, rtol=2e-2, atol=2e-2)


def test_rmsnorm_routes_kept(monkeypatch):
    from kyojin_core.backends.cuda.backend import CudaBackend
    be = CudaBackend("cuda")
    x, w = torch.randn(64, 256, device="cuda"), torch.randn(256, device="cuda")
    y = be.rmsnorm(x[:4], eps=1e-5, weight=w)                       # decode rows: the <= 8 route (rmsw2)
    torch.testing.assert_close(y, _ref(x[:4], w, 1e-5, 256), rtol=1e-5, atol=1e-5)
    split = be.rmsnorm(x, eps=1e-5, weight=torch.randn(128, device="cuda"), split=128)   # split: reference route
    assert split.shape == x.shape and torch.equal(split[:, 128:], x[:, 128:])
