"""Prefill rows of the gated hyper-connection mixer (fastops_triton._hc_read: one pass over the stream for the [residual,] norm and the down / inject
products; _hc_up_streams: up projection / sigmoid / stream mean in one launch). Error vs an fp64 reference stays within the fp32 TorchRef's own error; the GEMM + combine pair (ROCm's prefill path) agrees."""
import pytest

torch = pytest.importorskip("torch")
if not torch.cuda.is_available():
    pytest.skip("GPU kernel", allow_module_level=True)
ft = pytest.importorskip("kyojin_core.backends.fastops_triton")


def _w(hc, D, R, wdt, seed):
    g = torch.Generator(device="cuda").manual_seed(seed)
    return dict(norm=(0.1 * torch.randn(hc * D, device="cuda", generator=g)).to(wdt),
                down=(torch.randn(R, hc * D, device="cuda", generator=g) / (hc * D) ** 0.5).to(wdt),
                up=(torch.randn(hc * D, R, device="cuda", generator=g) * 2.0 / R ** 0.5).to(wdt),
                inject=(torch.randn(hc, hc * D, device="cuda", generator=g) / (hc * D) ** 0.5).to(wdt))


def _x(T, hc, D, xdt, seed):
    g = torch.Generator(device="cuda").manual_seed(seed + 1)
    return (torch.randn(T, hc, D, device="cuda", generator=g) * (1.0 + 3.0 * torch.rand(T, hc, 1, device="cuda", generator=g))).to(xdt)


def _ref64(x, w, hc, eps):
    T, H, D = x.shape
    xf = x.double()
    normed = xf * torch.rsqrt(xf.square().mean(-1, keepdim=True) + eps) * (1.0 + w["norm"].double().reshape(H, D))
    nf = normed.reshape(T, H * D)
    mix = torch.nn.functional.silu(nf @ w["down"].double().T / H)
    mixed = (torch.sigmoid(mix @ w["up"].double().T).reshape(T, H, D) * normed).mean(1)
    return mixed, 2.0 * torch.sigmoid(nf @ w["inject"].double().T / H)


@pytest.mark.parametrize("xdt,wdt", [(torch.float16, torch.bfloat16), (torch.float16, torch.float16), (torch.bfloat16, torch.bfloat16),
                                     (torch.float32, torch.bfloat16)])
@pytest.mark.parametrize("T,hc,D,R", [(1024, 4, 2048, 256), (40, 4, 1000, 64), (77, 3, 384, 48), (9, 2, 130, 320)])
def test_pf_mix_within_fp32_reference_error(monkeypatch, xdt, wdt, T, hc, D, R):
    monkeypatch.setattr(ft, "_hc_pf_on", lambda: True)
    w = _w(hc, D, R, wdt, T + D)
    x = _x(T, hc, D, xdt, T + D)
    kw = dict(hc=hc, eps=1e-6, **w)
    calls = []
    real = ft._hc_read
    monkeypatch.setattr(ft, "_hc_read", lambda *a, **k: calls.append(1) or real(*a, **k))
    m, i = ft.hc_gated_mix(x, use_combine=True, **kw)
    assert calls, "prefill rows did not take the fused kernel"
    assert m.shape == (T, D) and i.shape == (T, hc) and m.dtype == i.dtype == xdt
    m64, i64 = _ref64(x, w, hc, 1e-6)
    from kyojin_core.backends.torch_ref import TorchRef
    rm, ri = TorchRef().hc_gated_mix(x, use_combine=True, **kw)
    scale = m64.abs().max().item()
    em, er = (m.double() - m64).abs().max().item(), (rm.double() - m64).abs().max().item()
    assert em <= 2.0 * er + 2e-3 * scale, (em, er, scale)
    ei, eri = (i.double() - i64).abs().max().item(), (ri.double() - i64).abs().max().item()
    assert ei <= 2.0 * eri + 2e-3, (ei, eri)
    m2 = ft.hc_gated_mix(x, use_combine=False, **kw)          # no inject gate
    assert m2.shape == (T, D) and (m2.double() - m64).abs().max().item() <= 2.0 * er + 2e-3 * scale


def test_pf_kernel_agrees_with_the_gemm_combine_pair(monkeypatch):
    T, hc, D, R = 300, 4, 512, 128
    w = _w(hc, D, R, torch.bfloat16, 5)
    x = _x(T, hc, D, torch.float16, 5)
    monkeypatch.setattr(ft, "_hc_pf_on", lambda: False)
    monkeypatch.setattr(ft, "_hc_read", lambda *a, **k: (_ for _ in ()).throw(AssertionError("pair path took the fused kernel")))
    m0, i0 = ft.hc_gated_mix(x, hc=hc, eps=1e-6, use_combine=True, **w)
    monkeypatch.undo()
    monkeypatch.setattr(ft, "_hc_pf_on", lambda: True)
    m1, i1 = ft.hc_gated_mix(x, hc=hc, eps=1e-6, use_combine=True, **w)
    assert (i1.float() - i0.float()).abs().max().item() <= 4e-3    # same gate math; another order of the sums: not bitwise
    assert (m1.float() - m0.float()).abs().max().item() <= 1e-2 * m0.float().abs().max().item()


def test_selection_is_static_by_backend():
    assert ft._hc_pf_on() == (not getattr(torch.version, "hip", None))


def test_cuda_backend_prefill_rows_take_fastops(monkeypatch):
    if getattr(torch.version, "hip", None):
        pytest.skip("CUDA backend dispatch")
    from kyojin_core.backends.cuda.backend import CudaBackend
    T, hc, D, R = 64, 4, 256, 64
    w = _w(hc, D, R, torch.bfloat16, 9)
    x = _x(T, hc, D, torch.float16, 9)
    calls = []
    real = type(ft.MIX).plan
    monkeypatch.setattr(type(ft.MIX), "plan", lambda k, s, x: calls.append(x.shape[0]) or real(k, s, x))
    be = CudaBackend.__new__(CudaBackend)
    be.hc_gated_mix(x, hc=hc, eps=1e-6, use_combine=True, **w)
    assert calls == [T]


@pytest.mark.parametrize("T,hc,D,R", [(1024, 4, 2048, 256), (77, 3, 384, 48)])
def test_pf_fp16_stream_bf16_weights_exact_in_fp16(monkeypatch, T, hc, D, R):
    """bf16 weights whose values are fp16 values (a fp16 checkpoint loaded as bf16) under the fp16 stream: the GEMMs run in fp16 like TorchRef.linear
    (bf16 operands rounded nf / mix to 8 bits: 5-9x TorchRef's error on q35 EXL3), so the error stays at TorchRef's own"""
    monkeypatch.setattr(ft, "_hc_pf_on", lambda: True)
    w = {k: v.to(torch.bfloat16) for k, v in _w(hc, D, R, torch.float16, T + 7).items()}
    for k in ("down", "up", "inject"):
        assert ft._hc_f16_exact(w[k])
    x = _x(T, hc, D, torch.float16, T + 7)
    kw = dict(hc=hc, eps=1e-6, **w)
    m, i = ft.hc_gated_mix(x, use_combine=True, **kw)
    m64, i64 = _ref64(x, w, hc, 1e-6)
    from kyojin_core.backends.torch_ref import TorchRef
    rm, ri = TorchRef().hc_gated_mix(x, use_combine=True, **kw)
    rel = lambda a, b: float((a.double() - b).norm() / b.norm())
    assert rel(m, m64) <= 1.25 * rel(rm, m64), (rel(m, m64), rel(rm, m64))
    assert rel(i, i64) <= 1.25 * rel(ri, i64) + 1e-6, (rel(i, i64), rel(ri, i64))


def test_f16_exact_rejects_wide_bf16():
    assert ft._hc_f16_exact(torch.tensor([1.0, -13.5, 2.0 ** -20], dtype=torch.bfloat16, device="cuda"))     # 2^-20: an fp16 subnormal, exact
    assert not ft._hc_f16_exact(torch.tensor([70000.0], dtype=torch.bfloat16, device="cuda"))
    assert not ft._hc_f16_exact(torch.tensor([1.0 + 2.0 ** -7], dtype=torch.bfloat16, device="cuda") * 2.0 ** -20)


@pytest.mark.parametrize("xdt,odt", [(torch.float16, torch.float16), (torch.bfloat16, torch.bfloat16), (torch.float16, torch.float32)])
@pytest.mark.parametrize("T,hc,D,R", [(33, 4, 256, 64), (300, 3, 390, 96), (1500, 4, 512, 128)])
def test_the_residual_is_folded_into_the_read(monkeypatch, xdt, odt, T, hc, D, R):
    """residual + mix in one pass: the stream has the bits of the residual block, the mix those of the two calls"""
    from kyojin_core.graph import glue_ops as GO
    monkeypatch.setattr(ft, "_hc_pf_on", lambda: True)
    w, xp = _w(hc, D, R, torch.bfloat16, T), _x(T, hc, D, xdt, T)
    xp[0, 0, 0] = 65504.0 if xdt == torch.float16 else 1e30                # a saturated value stays finite
    g = torch.Generator(device="cuda").manual_seed(1)
    post, out = 2 * torch.rand(T, hc, device="cuda", generator=g), torch.randn(T, D, device="cuda", generator=g).to(odt)
    out[0, 0] = 60000.0
    kw = dict(hc=hc, eps=1e-6, use_combine=True, **w)
    x, (m, i) = ft.hc_residual_gated_mix(xp, post, out, dtype=xdt, **kw)
    want = torch.empty_like(xp)
    GO.hc_norm(ft.MIX.g, want, w["norm"], 1e-6, rs_only=True, nf_dtype=xdt, res=(xp, post, out))
    assert torch.equal(x, want)
    m1, i1 = ft.hc_gated_mix(want, **kw)
    assert torch.equal(m, m1) and torch.equal(i, i1) and bool(torch.isfinite(m).all())


def test_the_bits_do_not_depend_on_the_tile(monkeypatch):
    monkeypatch.setattr(ft, "_hc_pf_on", lambda: True)
    T, hc, D, R = 200, 4, 512, 256
    w, x = _w(hc, D, R, torch.float16, 3), _x(T, hc, D, torch.float16, 3)
    tiles, first = {n: ft._hc_pf_tiles(n) for n in (64, 1024, 4096)}, None
    for t in tiles.values():
        monkeypatch.setattr(ft, "_hc_pf_tiles", lambda *a, t=t: t)
        got = ft.hc_gated_mix(x, hc=hc, eps=1e-6, use_combine=True, **w)
        first = first or got
        assert all(torch.equal(a, b) for a, b in zip(got, first)), t
