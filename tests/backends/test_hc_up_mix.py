"""hc_up_mix.hip (fused hyper-connection up projection + stream combine) vs the torch formula, incl. a ragged row count."""
import pytest
torch = pytest.importorskip("torch")
pytestmark = pytest.mark.skipif(not (torch.cuda.is_available() and torch.version.hip), reason="ROCm GPU only")


def _ref(t, up, x, rs, nw, inv_hc):
    R, H, D = x.shape
    g = (t.double() @ up.double().T).reshape(R, H, D)
    xn = x.double() * rs.double().reshape(R, H, 1) * nw.double().reshape(1, H, D)
    return (torch.sigmoid(g) * xn).sum(1) * inv_hc


@pytest.mark.parametrize("R,D,rank", [(2048, 2560, 320), (77, 256, 128), (1, 64, 64)])
def test_hc_up_mix_matches_torch(R, D, rank):
    from kyojin_core.ext.hc_fn import hc_up_mix_hip as m
    if not m.supported():
        pytest.skip("not gfx11.5")
    g0 = torch.Generator(device="cuda").manual_seed(0)
    t = (torch.randn(R, rank, device="cuda", generator=g0) * 0.5).half()
    up = (torch.randn(4 * D, rank, device="cuda", generator=g0) * 0.05).half()
    x = torch.randn(R, 4, D, device="cuda", generator=g0).half()
    rs = torch.rand(R * 4, device="cuda", generator=g0) + 0.5
    nw = torch.rand(4 * D, device="cuda", generator=g0) + 0.5
    assert m.ok(t, up, x, 4)
    y = m.hc_up_mix(t, up, x, rs, nw, 0.25)
    ref = _ref(t, up, x, rs, nw, 0.25)
    assert y.dtype == torch.float16 and y.shape == (R, D)
    err = (y.double() - ref).abs().max().item()
    assert err <= 2e-3 * ref.abs().max().item() + 1e-3, err
    rs2 = rs.clone(); rs2[-1] *= 2.0                       # the last stream row of the last token reaches the output
    assert (m.hc_up_mix(t, up, x, rs2, nw, 0.25)[-1].double() - y[-1].double()).abs().max().item() > 1e-3


def test_hc_gated_mix_hip_path_matches_triton_path(monkeypatch):
    from kyojin_core.backends import fastops_triton as ft
    from kyojin_core.ext.hc_fn import hc_up_mix_hip as m
    if not m.supported():
        pytest.skip("not gfx11.5")
    g0 = torch.Generator(device="cuda").manual_seed(3)
    T, H, D, R = 300, 4, 256, 128
    x = torch.randn(T, H, D, device="cuda", generator=g0).half()
    norm = (torch.randn(H * D, device="cuda", generator=g0) * 0.1).bfloat16()
    down = (torch.randn(R, H * D, device="cuda", generator=g0) * 0.05).bfloat16()
    inject = (torch.randn(H, H * D, device="cuda", generator=g0) * 0.05).bfloat16()
    up = (torch.randn(H * D, R, device="cuda", generator=g0) * 0.05).bfloat16()
    from kyojin_core.backends.torch_ref import TorchRef
    kw = dict(hc=H, eps=1e-6, use_combine=True, norm=norm, down=down, up=up, inject=inject)
    m1, i1 = ft.hc_gated_mix(x, **kw)                                   # the WMMA up-mix kernel (fp16, gfx11.5)
    m0, i0 = TorchRef().hc_gated_mix(x.float(), **kw)                   # fp32 reference
    assert m1.dtype == torch.float16 and m1.shape == m0.shape == (T, D)
    assert (i1.float() - i0.float()).abs().max().item() <= 1e-2 * i0.float().abs().max().item()
    assert (m1.float() - m0.float()).abs().max().item() <= 1e-2 * m0.float().abs().max().item()


@pytest.mark.parametrize("T,D,rank", [(17, 2048, 256), (33, 256, 128), (130, 320, 64)])
def test_the_bits_do_not_depend_on_the_tile(T, D, rank):
    from kyojin_core.ext.hc_fn import hc_up_mix_hip as m
    if not m.supported():
        pytest.skip("not gfx11.5")
    g0 = torch.Generator(device="cuda").manual_seed(T)
    t, up = torch.randn(T, rank, device="cuda", generator=g0).half(), (torch.randn(4 * D, rank, device="cuda", generator=g0) * 0.05).half()
    x, rs, nw = torch.randn(T, 4, D, device="cuda", generator=g0).half(), torch.rand(T * 4, device="cuda", generator=g0) + 0.5, torch.rand(4 * D, device="cuda", generator=g0) + 0.5
    y = m.hc_up_mix(t, up, x, rs, nw, 0.25, tile=(4, 32))
    for tile, nbuf in (((1, 32), 1), ((1, 64), 1), ((2, 64), 1), ((1, 32), 2)):
        assert torch.equal(m.hc_up_mix(t, up, x, rs, nw, 0.25, nbuf=nbuf, tile=tile), y), (tile, nbuf)


@pytest.mark.parametrize("use_combine", [True, False])
@pytest.mark.parametrize("T,D,R", [(18, 2048, 256), (64, 3072, 128), (200, 2048, 256)])
def test_the_cut_projections_of_a_site_match_fp64(T, D, R, use_combine):
    """bf16 weights on matrix units: the partial sums and both epilogues in one launch, no further from fp64 than the 16-bit GEMM's rounding"""
    from kyojin_core.backends import fastops_triton as ft
    g0 = torch.Generator(device="cuda").manual_seed(T)
    K, rnd = 4 * D, lambda *a: torch.randn(*a, device="cuda", generator=g0)
    x, norm, down, up, inj = rnd(T, 4, D).half(), rnd(K) * 0.05, (rnd(R, K) * 0.02).bfloat16(), (rnd(K, R) * 0.05).bfloat16(), (rnd(4, K) * 0.02).bfloat16()
    if not ft._hc_cut_mm(down, torch.bfloat16):
        pytest.skip("no bf16 matrix units")
    out = ft.hc_gated_mix(x, hc=4, eps=1e-6, use_combine=use_combine, norm=norm, down=down, up=up, inject=inj if use_combine else None)
    xd = x.double()
    v = xd * torch.rsqrt(xd.pow(2).mean(-1, keepdim=True) + 1e-6) * (1 + norm.double().reshape(4, D))
    nf = v.reshape(T, K)
    mixed = (torch.sigmoid(torch.nn.functional.silu(nf @ down.double().T / 4) @ up.double().T).reshape(T, 4, D) * v).mean(1)
    got = out[0] if use_combine else out
    assert got.dtype == x.dtype and (got.double() - mixed).norm() <= 1e-3 * mixed.norm()
    if use_combine:
        gate = 2 * torch.sigmoid(nf @ inj.double().T / 4)
        assert out[1].dtype == torch.float32 and (out[1].double() - gate).norm() <= 1.5e-3 * gate.norm()
