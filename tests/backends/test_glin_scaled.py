"""block-scaled fp8 group_linear (o_a of ERNIE): the in-tile Triton kernel must equal the reference dequant + einsum for any T (GPU only)"""
import pytest
pytest.importorskip("torch")                                       # the torch-less venv skips this module, it does not error
import torch

pytestmark = pytest.mark.skipif(not torch.cuda.is_available(), reason="needs a GPU (Triton kernel)")


@pytest.mark.parametrize("T", [1, 5, 17, 64, 300])
def test_group_linear_scaled_fp8_matches_reference(T):
    from kyojin_core.backends import fuse_triton
    G, R, K = 4, 256, 512
    torch.manual_seed(0)
    w32 = torch.randn(G * R, K, device="cuda") * 0.5
    w = w32.to(torch.float8_e4m3fn)
    sc = (torch.rand(-(-G * R // 128), K // 128, device="cuda") + 0.5).float()
    w.fp8_scale = sc
    x = torch.randn(T, G * K, device="cuda").half()
    assert fuse_triton.group_linear_ok(x, G, w)
    y = fuse_triton.group_linear(x, groups=G, weight=w)
    full = sc.repeat_interleave(128, 0).repeat_interleave(128, 1)[:G * R, :K]
    ref = torch.einsum("tgk,grk->tgr", x.reshape(T, G, K), (w.float() * full).reshape(G, R, K).to(x.dtype)).reshape(T, G * R)
    assert (y.float() - ref.float()).abs().max() / ref.float().abs().max() < 2e-3
