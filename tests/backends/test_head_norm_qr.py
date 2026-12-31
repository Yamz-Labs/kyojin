"""ext.portable_qr_clip: the q and rel clips of an attention (+ temperature, + rel-bias table) in one launch equal the single portable_head_clip
launches and the torch reference."""
import pytest
pytest.importorskip("torch")
import torch

from kyojin_core.ext.portable_glue import head_clip, try_qr_clip

pytestmark = pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA / HIP")


@pytest.mark.parametrize("T", [1, 8])
def test_qr_clip_equals_single_launches(T):
    torch.manual_seed(T)
    q = torch.randn(T, 24 * 128, device="cuda") * 3
    r = torch.randn(T, 24 * 16, device="cuda") * 3
    qs, rs = torch.rand(24, 128, device="cuda") + 0.5, torch.rand(24, 16, device="cuda") + 0.5
    oq, orr = try_qr_clip(q, r, qs, rs, 5.0, 2.0, 24)
    assert torch.equal(oq, head_clip(q, heads=24, dim=128, mode="scale_l2clip", clip=5.0, scale=qs))
    assert torch.equal(orr, head_clip(r, heads=24, dim=16, mode="scale_l2clip", clip=2.0, scale=rs))


@pytest.mark.parametrize("flip", [False, True])
@pytest.mark.parametrize("dtype", [torch.float32, torch.float16])
def test_qr_clip_temperature_and_table(dtype, flip):
    torch.manual_seed(0)
    T, H, D, DR, ext = 3, 6, 128, 16, 1024
    q = torch.randn(T, H * D, device="cuda") * 3
    r = torch.randn(T, H * DR, device="cuda") * 3
    qs, rs = torch.rand(D, device="cuda") + 0.5, torch.rand(H, DR, device="cuda") + 0.5
    tau = torch.rand(T, device="cuda") + 1.0
    tbl = (torch.randn(DR, ext, device="cuda") * 0.1).to(dtype)
    oq, orr, ob = try_qr_clip(q, r, qs, rs, 5.0, 2.0, H, tau, tbl.t().contiguous() if flip else tbl)
    for got, x, s, thr, d in ((oq, q, qs.expand(H, D), 5.0, D), (orr, r, rs, 2.0, DR)):
        v = x.reshape(T, H, d) * s
        want = v * (thr / (v.norm(dim=-1, keepdim=True) + 1e-6)).clamp(max=1.0) * tau[:, None, None]
        torch.testing.assert_close(got, want, rtol=1e-5, atol=1e-6)
    torch.testing.assert_close(ob, torch.einsum("thj,je->the", orr, tbl.float()), rtol=1e-5, atol=1e-5)
