import os
import pytest
torch = pytest.importorskip("torch")

pytestmark = pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA only")


@pytest.mark.parametrize("mode,heads,dim,scale_shape", [("scale_l2clip", 12, 128, (12, 1)), ("scale_l2clip", 12, 16, (12, 16)), ("l2clip", 4, 128, None)])
@pytest.mark.parametrize("T", [1, 5])
def test_head_norm_matches_torch_ref(mode, heads, dim, scale_shape, T):
    from kyojin_core.ext.portable_glue import head_clip
    from kyojin_core.backends.torch_ref import TorchRef
    g = torch.Generator(device="cuda").manual_seed(0)
    x = torch.randn(T, heads * dim, device="cuda", generator=g) * 3
    sc = None if scale_shape is None else torch.rand(*scale_shape, device="cuda", generator=g) + 0.5
    ref = TorchRef.head_norm_clip(object.__new__(TorchRef), x, heads=heads, dim=dim, mode=mode, clip=2.5, scale=sc)
    y = head_clip(x, heads=heads, dim=dim, mode=mode, clip=2.5, scale=None if sc is None else sc.broadcast_to(heads, dim).contiguous())
    assert y.dtype == ref.dtype
    assert torch.allclose(y.reshape(ref.shape), ref, rtol=1e-5, atol=1e-6), float((y.reshape(ref.shape) - ref).abs().max())


@pytest.mark.parametrize("mode,heads", [("rms", 4), ("scale_l2clip", 24)])
def test_cuda_backend_head_norm_clip(mode, heads):
    """CudaBackend.head_norm_clip (the per-node path of the non-captured backend) = TorchRef"""
    from kyojin_core.backends.cuda.backend import CudaBackend
    from kyojin_core.backends.torch_ref import TorchRef
    x = torch.randn(3, heads * 128, device="cuda") * 3
    sc = None if mode == "rms" else torch.rand(heads, 128, device="cuda") + 0.5
    kw = dict(heads=heads, dim=128, mode=mode, clip=1e-6 if mode == "rms" else 2.5, scale=sc)
    ref = TorchRef.head_norm_clip(object.__new__(TorchRef), x, **kw)
    torch.testing.assert_close(CudaBackend("cuda").head_norm_clip(x, **kw).reshape(ref.shape), ref, rtol=1e-5, atol=1e-6)
