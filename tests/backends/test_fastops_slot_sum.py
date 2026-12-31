"""fastops_triton.slot_sum == x.view(R, K, H).sum(1).to(dtype) bit for bit (the gm_pf MoE combine + cast in one pass)."""
import pytest
pytest.importorskip("torch")
import torch

pytest.importorskip("triton")


def _ref(x, R, K, dt):
    return x.view(R, K, x.shape[-1]).sum(1).to(dt)


def test_slot_sum_cpu_fallback_is_the_torch_expression():
    from kyojin_core.backends.fastops_triton import slot_sum
    x = torch.randn(6 * 16, 40)
    assert torch.equal(slot_sum(x, 6, 16, torch.float16), _ref(x, 6, 16, torch.float16))


@pytest.mark.skipif(not torch.cuda.is_available(), reason="GPU kernel")
@pytest.mark.parametrize("R,K,H", [(4096, 16, 1536), (37, 16, 1536), (513, 8, 2048), (5, 4, 300), (7, 6, 64), (1, 10, 768), (3, 5, 768), (8, 7, 300)])
@pytest.mark.parametrize("dt", [torch.float16, torch.bfloat16, torch.float32])
def test_slot_sum_bitwise(R, K, H, dt):
    from kyojin_core.backends.fastops_triton import slot_sum
    torch.manual_seed(R + K + H)
    x = torch.randn(R * K, H, device="cuda") * torch.rand(R * K, 1, device="cuda") * 3
    assert torch.equal(slot_sum(x, R, K, dt), _ref(x, R, K, dt))
