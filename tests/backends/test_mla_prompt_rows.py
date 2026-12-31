"""triton_attn_rows.mla_rows_attention (causal prompt rows over one latent key set) on a real GPU against fp64, at every latent width: the wide ones do
not fit the shared memory of a consumer card with 64-key tiles, so the launch must step its tiles down instead of failing."""
import pytest

torch = pytest.importorskip("torch")
pytest.importorskip("triton")
if not torch.cuda.is_available():
    pytest.skip("needs a CUDA / ROCm GPU", allow_module_level=True)

from kyojin_core.backends import triton_attn_rows as A


@pytest.mark.parametrize("sink", [False, True])
@pytest.mark.parametrize("dtype", [torch.float16, torch.float32])
@pytest.mark.parametrize("da,dr,H", [(128, 64, 8), (256, 32, 16), (512, 64, 64)])
def test_matches_fp64(da, dr, H, dtype, sink):
    T, n0, scale = 300, 1000, (da + dr) ** -0.5
    g = torch.Generator(device="cuda").manual_seed(3)
    q, K = ((torch.randn(*s, device="cuda", generator=g) * 0.7).to(dtype) for s in ((T, H, da + dr), (n0 + T, da + dr)))
    snk = torch.randn(H, device="cuda", generator=g) if sink else None
    out = A.mla_rows_attention(q, K, snk, scale, n0, da=da)
    s = torch.einsum("thd,nd->htn", q.double(), K.double()) * scale
    s = s.masked_fill(torch.arange(n0 + T, device="cuda")[None] > n0 + torch.arange(T, device="cuda")[:, None], float("-inf"))
    if sink:
        s = torch.cat([s, snk.double()[:, None, None].expand(-1, T, 1)], -1)
    want = torch.einsum("htn,nd->thd", s.softmax(-1)[..., :n0 + T], K[:, :da].double())
    assert out.dtype == dtype and float((out.double() - want).abs().max() / want.abs().max()) < 4e-3
