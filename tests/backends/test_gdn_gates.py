import pytest

torch = pytest.importorskip("torch")

pytestmark = pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA/ROCm device")


@pytest.mark.parametrize("T,H", [(1, 32), (4, 32), (257, 48)])
def test_gdn_gates_match_torch(T, H):
    from kyojin_core.backends import kda_triton as kt
    a = torch.randn(T, H, device="cuda", dtype=torch.float16) * 8
    b = torch.randn(T, H, device="cuda", dtype=torch.bfloat16) * 4
    A_log, dt = torch.randn(H, device="cuda"), torch.randn(H, device="cuda", dtype=torch.bfloat16)
    g, beta = kt.gdn_gates(a, b, A_log, dt)
    g_ref = -torch.exp(A_log.float()) * torch.nn.functional.softplus(a.float() + dt.float())
    assert torch.allclose(g, g_ref, rtol=1e-5, atol=1e-6) and torch.allclose(beta, torch.sigmoid(b.float()), rtol=1e-5, atol=1e-6)
