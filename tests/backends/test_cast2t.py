"""glue_triton.cast2t_bf16: the short-row GDN conv input (contiguous bf16 [B, C, T]) and the norm gate (bf16) in one launch, bit-identical to the
torch chain it replaces (x.transpose(1, 2).to(bf16).contiguous(), z.to(bf16)); and ext.gdn_fn.conv1d.MAX_CUDA_SEQLEN is the row bound the
CUDA blocks use for it."""
import pytest

torch = pytest.importorskip("torch")
if not torch.cuda.is_available():
    pytest.skip("cuda", allow_module_level=True)
pytest.importorskip("triton")


@pytest.mark.parametrize("B,T,C,H,D", [(1, 2, 10240, 48, 128), (1, 5, 10240, 48, 128), (2, 3, 384, 4, 64), (1, 32, 640, 5, 32)])
def test_cast2t_matches_the_torch_chain(B, T, C, H, D):
    from kyojin_core.backends.cuda.glue_triton import cast2t_bf16
    g = torch.Generator(device="cuda").manual_seed(B * 100 + T)
    a = (torch.randn((B, T, C), generator=g, device="cuda") * 7).half()
    z = (torch.randn((B, T, H * D), generator=g, device="cuda") * 3).half().view(B, T, H, D)
    ya, yz = cast2t_bf16(a, z)
    ra = a.transpose(1, 2).to(torch.bfloat16).contiguous()
    assert ya.shape == (B, C, T) and ya.is_contiguous() and ya.dtype == torch.bfloat16
    assert torch.equal(ya, ra)
    assert yz.shape == z.shape and yz.is_contiguous() and torch.equal(yz, z.to(torch.bfloat16))


def test_row_bound_is_the_conv_cuda_bound():
    from kyojin_core.backends.cuda import blocks_exl3_gdn_kda as BK
    from kyojin_core.ext.gdn_fn import conv1d
    assert BK._GS.CONV_SHORT_T == conv1d.MAX_CUDA_SEQLEN
