import pytest
torch = pytest.importorskip("torch")
pytest.importorskip("triton")
pytestmark = pytest.mark.skipif(not torch.cuda.is_available(), reason="GPU only")


@pytest.mark.parametrize("T", [1, 2, 3, 5, 16, 17, 100])
def test_conv_norm_prefill_matches_torch(T):
    from kyojin_core.backends import kda_triton as kt
    H, D = 8, 64
    C = 3 * H * D
    g = torch.Generator(device="cuda").manual_seed(0)
    taps = torch.randn(C, 4, device="cuda", generator=g).half()
    h1 = torch.randn(3, C, device="cuda", generator=g).half(); h2 = h1.clone()
    for _ in range(2):
        mixed = torch.randn(T, C, device="cuda", generator=g).half()
        ext = torch.cat([h1, mixed], 0); h1.copy_(ext[-3:])
        y = torch.nn.functional.silu(sum(ext[j:j + T].float() * taps[:, j].float() for j in range(4)))
        q, k, v = [t.reshape(T, H, D) for t in y.split([H * D] * 3, -1)]
        q = q * torch.rsqrt((q * q).sum(-1, keepdim=True) + 1e-6) * D ** -0.5
        k = k * torch.rsqrt((k * k).sum(-1, keepdim=True) + 1e-6)
        qq, kk, vv = kt.kda_conv_norm_prefill(mixed, h2, taps, H, D, D, block_t=16)
        for a, b in ((q, qq), (k, kk), (v, vv)):
            assert (a - b).abs().max().item() < 1e-4
        assert torch.equal(h1, h2)


@pytest.mark.parametrize("T", [1, 9, 300])
def test_kda_gates_matches_torch(T):
    from kyojin_core.ext import portable_glue as kt
    H, D = 8, 64
    g = torch.Generator(device="cuda").manual_seed(1)
    f_lin = (torch.randn(T, H * D, device="cuda", generator=g) * 3).half()
    dt = torch.randn(H * D, device="cuda", generator=g)
    A_log = torch.randn(1, 1, H, 1, device="cuda", generator=g)
    f = f_lin.float() + dt.float().reshape(1, -1)
    ref = -5.0 * torch.sigmoid(torch.exp(A_log.float()).reshape(1, H, 1) * f.reshape(T, H, D))
    out = kt.kda_gates(f_lin, dt, A_log, -5.0, H, D)
    assert out.shape == (T, H, D) and out.dtype == torch.float32
    assert (out - ref).abs().max().item() < 1e-5
