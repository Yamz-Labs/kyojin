"""triton_qsa_score.scores: fp16 matrix-unit dots, fp32 accumulation; equal to the torch einsum form (GPU only)."""
import pytest

torch = pytest.importorskip("torch")
pytest.importorskip("triton")
pytestmark = pytest.mark.skipif(not torch.cuda.is_available(), reason="GPU only")


@pytest.mark.parametrize("H,P,dt", [(4, 700, torch.float32), (16, 2100, torch.float32), (8, 300, torch.float16)])
def test_scores_match_the_einsum_form(H, P, dt):
    from kyojin_core.backends import triton_qsa_score as qs
    g = torch.Generator(device="cuda").manual_seed(0)
    T, D = 70, 128
    q = torch.randn(T, H, D, generator=g, device="cuda").to(dt)
    bk = torch.randn(P, D, generator=g, device="cuda").to(dt)
    cc = torch.clamp(torch.arange(T, device="cuda") * 7 + 3, max=P)
    got = qs.scores(q, bk, cc, 0.0883)
    ref = torch.relu(torch.einsum("thd,pd->thp", q.half().float(), bk.half().float())).sum(1) * 0.0883
    ref = torch.where(torch.arange(P, device="cuda")[None] < cc[:, None], ref, torch.full_like(ref, float("-inf")))
    assert torch.equal(torch.isfinite(got), torch.isfinite(ref))
    torch.testing.assert_close(got, ref, rtol=2e-3, atol=2e-3)
