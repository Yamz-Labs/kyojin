import pytest

torch = pytest.importorskip("torch")
if not torch.cuda.is_available():
    pytest.skip("GPU kernel", allow_module_level=True)
sm = pytest.importorskip("kyojin_core.backends.small_m_triton")
from kyojin_core.backends import mla_absorb as MA


def _q8_source(B, N, K, g, full=True, dt=torch.float32):
    """[B, N, K] values of Q8_0 blocks along K as a loader serves them (fp32 q * d, or that rounded to fp16): q in [-127, 127], |q| = 127 per block"""
    q = torch.randint(-127, 128, (B, N, K // 32, 32), device="cuda", generator=g).float()
    if full:
        q[..., 0] = 127.0 * torch.where(torch.rand(B, N, K // 32, device="cuda", generator=g) < 0.5, -1.0, 1.0)
    d = (torch.rand(B, N, K // 32, 1, device="cuda", generator=g) * 1e-3 + 1e-5).half().float()
    return (q * d).reshape(B, N, K).to(dt)


@pytest.mark.parametrize("sdt", [torch.float32, torch.float16])
@pytest.mark.parametrize("kn", [True, False])
@pytest.mark.parametrize("B,K,N,M,xdt", [(64, 192, 512, 1, torch.float32), (64, 512, 256, 1, torch.float16), (32, 512, 256, 4, torch.float32),
                                         (16, 192, 512, 16, torch.float16), (8, 96, 72, 3, torch.float32)])
def test_q8_absorb_bmm_matches_the_fp16_copy(B, K, N, M, xdt, kn, sdt):
    """lossless blocks: the fp16 weight values of the dequantised copy, the fp16-rounded result of bmm_small_m within fp32 accumulation order"""
    g = torch.Generator(device="cuda").manual_seed(B + K + M)
    src = _q8_source(B, N, K, g, dt=sdt)
    qs = sm.q8_blocks(src, kn=kn)
    assert qs is not None and qs[0].dtype == torch.int8
    q, s = (qs[0].transpose(1, 2), qs[1].transpose(1, 2)) if kn else qs
    assert s.shape == (B, N, K // 32)
    assert torch.equal((q.float().reshape(B, N, K // 32, 32) * s.float()[..., None]).half().reshape(B, N, K), src.half())   # the fp16 copy, value for value
    w16 = src.transpose(1, 2).contiguous().half()
    x = torch.randn(B, M, K, device="cuda", generator=g).to(xdt)
    ref = sm.bmm_small_m(x.half(), w16)
    out = sm.bmm_small_m_q8(x, *qs)
    assert out.dtype == xdt and out.shape == (B, M, N)
    tol = 2 * torch.finfo(torch.float16).eps * ref.float().abs() + 1e-6 * float(ref.float().abs().max())
    assert ((out.float() - ref.float()).abs() <= tol).all()
    assert torch.equal(out.float(), out.float().half().float())                  # rounded to fp16 like bmm_small_m's result


def test_q8_blocks_refuses_lossy_and_odd_k():
    g = torch.Generator(device="cuda").manual_seed(7)
    assert sm.q8_blocks(torch.randn(4, 64, 128, device="cuda", generator=g)) is None             # not Q8_0 values
    src = _q8_source(4, 64, 128, g, full=False)                                                   # max|q| < 127 blocks: kept only if exact
    qs = sm.q8_blocks(src, kn=False)
    assert qs is None or torch.equal((qs[0].float().reshape(4, 64, 4, 32) * qs[1].float()[..., None]).half().reshape(4, 64, 128), src.half())
    assert sm.q8_blocks(torch.randn(4, 64, 100, device="cuda", generator=g)) is None             # K % 32


def test_absorb_weights_registers_q8_only_for_exact_sources(monkeypatch):
    """split k_b / v_b dequantised from Q8_0 -> bmm_abs reads the blocks (same values as the fp16 path); a bf16-like source keeps the fp16 copy (ROCm defaults to 8-bit: pin 16 there)"""
    if getattr(torch.version, "hip", None):
        monkeypatch.setenv("KYOJIN_DENSE_BITS", "16")
    g = torch.Generator(device="cuda").manual_seed(3)
    H, R, nope, vd = 16, 128, 64, 96
    for exact, sdt in ((True, torch.float32), (True, torch.float16), (False, torch.float32)):
        cache = {}
        k_b = _q8_source(H, R, nope, g, dt=sdt) if exact else torch.randn(H, R, nope, device="cuda", generator=g)
        v_b = _q8_source(H, vd, R, g, dt=sdt) if exact else torch.randn(H, vd, R, device="cuda", generator=g)
        q = torch.randn(1, H, nope + 64, device="cuda", generator=g)
        _, _, kb_t, vb_t = MA.absorb_weights(cache, q, H, R, nope, k_b, v_b, None, f16=True)
        assert kb_t.dtype == torch.float16
        assert (MA._q8_of(kb_t) is not None) == exact and (MA._q8_of(vb_t) is not None) == exact
        x = torch.randn(H, 1, nope, device="cuda", generator=g)
        o = MA.bmm_abs(x, kb_t)
        ref = sm.bmm_small_m(x.half(), kb_t).float()
        assert o.dtype == torch.float32
        assert ((o - ref).abs() <= 2 * torch.finfo(torch.float16).eps * ref.abs() + 1e-6 * float(ref.abs().max())).all()
    del cache, kb_t, vb_t
