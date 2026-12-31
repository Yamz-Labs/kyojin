"""Gated delta-net prefill: fused conv + SiLU -> bf16 row."""
import pytest
torch = pytest.importorskip("torch")
pytest.importorskip("triton")
pytestmark = pytest.mark.skipif(not torch.cuda.is_available(), reason="GPU only")


def test_conv_silu_bf16_prefill_matches_torch_and_reads_hist():
    from kyojin_core.backends.kda_triton import conv_silu_bf16_prefill
    g = torch.Generator(device="cuda").manual_seed(0)
    for T, C in ((9, 300), (130, 1000), (2048, 4096)):
        m = torch.randn(T, C, device="cuda", generator=g).half()
        h = torch.randn(3, C, device="cuda", generator=g).half()
        w = torch.randn(C, 4, device="cuda", generator=g).half()
        w[:, 0] = 1.0
        ext = torch.cat([h, m]).float()
        ref = torch.nn.functional.silu(sum(ext[j:j + T] * w[:, j].float() for j in range(4)))
        y = conv_silu_bf16_prefill(m, h, w)
        assert y.dtype == torch.bfloat16 and y.shape == (T, C)
        assert (y.float() - ref).abs().max().item() <= 1e-2 * ref.abs().max().item()
        h2 = h.clone()
        h2[0] += 1.0
        assert (conv_silu_bf16_prefill(m, h2, w)[0].float() - y[0].float()).abs().max().item() > 0.1
