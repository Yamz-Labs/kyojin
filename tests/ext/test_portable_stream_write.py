"""portable_stream_write (one core for cuda / hip / Metal) == the elementwise chain, bit for bit (GPU only)"""
import pytest
torch = pytest.importorskip("torch")

pytestmark = pytest.mark.skipif(not torch.cuda.is_available(), reason="needs a GPU")


@pytest.mark.parametrize("dt", [torch.float16, torch.bfloat16, torch.float32])
@pytest.mark.parametrize("R,S,D", [(1, 3, 3072), (5, 4, 192), (33, 3, 3071), (700, 4, 1024)])
def test_stream_write_bit_equal_chain(dt, R, S, D):
    from kyojin_core.ext import portable_glue
    from kyojin_core.graph import stream_ops as SO
    from kyojin_core.graph.ops import get_ops
    g = torch.Generator(device="cuda").manual_seed(R)
    x = (torch.randn(R, S, D, device="cuda", generator=g) * 3).to(dt)
    u = (torch.randn(R, D, device="cuda", generator=g) * 3).to(dt)
    wl, rl = (torch.randn(S, device="cuda", generator=g) for _ in range(2))
    got = portable_glue.try_portable_stream_write(x, u, *SO.stream_write_gates(get_ops("torch"), wl, rl, 0.9, str(dt).split(".")[-1]))
    if got is None:
        pytest.skip("kyojin_ext not built")
    wr = (2 * torch.sigmoid(wl)).to(dt).float()[None, :, None]
    rt = (1 - 0.9 * torch.sigmoid(-rl)).to(dt).float()[None, :, None]
    xr = (x.float() * rt).to(dt).float()
    ref = (xr + u.float()[:, None, :] * wr).to(dt)
    assert torch.equal(got.float(), ref.float())
