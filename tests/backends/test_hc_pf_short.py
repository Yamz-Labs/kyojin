"""hc prefill path (fastops_triton._hc_read, CUDA) at every short row count T 9..64 (prefill chunks, spec verify / MTP rows) vs TorchRef, a sync after
every call (an out-of-bounds access surfaces here, not in a later launch), and the same path captured in a CUDA graph and replayed."""
import pytest

torch = pytest.importorskip("torch")
if not torch.cuda.is_available() or getattr(torch.version, "hip", None):
    pytest.skip("CUDA prefill hc path", allow_module_level=True)
ft = pytest.importorskip("kyojin_core.backends.fastops_triton")
from kyojin_core.backends.torch_ref import TorchRef  # noqa: E402

HC, D, R = 4, 2048, 256                     # q35 shapes


def _w(seed, wdt=torch.bfloat16):
    g = torch.Generator(device="cuda").manual_seed(seed)
    return dict(norm=(0.1 * torch.randn(HC * D, device="cuda", generator=g)).float(),
                down=(torch.randn(R, HC * D, device="cuda", generator=g) / (HC * D) ** 0.5).to(wdt),
                up=(torch.randn(HC * D, R, device="cuda", generator=g) * 2.0 / R ** 0.5).to(wdt),
                inject=(torch.randn(HC, HC * D, device="cuda", generator=g) / (HC * D) ** 0.5).to(wdt))


def _x(T, seed, xdt=torch.float16):
    g = torch.Generator(device="cuda").manual_seed(seed + 1)
    return (torch.randn(T, HC, D, device="cuda", generator=g) * (1.0 + 3.0 * torch.rand(T, HC, 1, device="cuda", generator=g))).to(xdt)


@pytest.fixture(autouse=True)
def _prefill_path(monkeypatch):
    """9..16 rows take the few-row decode kernel when the ext has it (test_hc_gated_mix_dec covers it); this file tests the prefill path"""
    monkeypatch.setattr(ft, "_hc_dec_fn", lambda: None)


def _close(a, b, rel=2e-2):
    return (a.float() - b.float()).abs().max().item() <= rel * b.float().abs().max().item() + 1e-3


@pytest.mark.parametrize("use_combine", [True, False])
def test_hc_pf_every_short_T(monkeypatch, use_combine):
    w = _w(1)
    ref = TorchRef()
    calls = []
    real = ft._hc_read
    monkeypatch.setattr(ft, "_hc_read", lambda *a, **k: calls.append(a[0].T) or real(*a, **k))
    for T in range(9, 65):
        x = _x(T, T)
        kw = dict(hc=HC, eps=1e-6, use_combine=use_combine, **w)
        got = ft.hc_gated_mix(x, **kw)
        torch.cuda.synchronize()
        exp = ref.hc_gated_mix(x, **kw)
        got, exp = (got, exp) if use_combine else ((got,), (exp,))
        for g_, e_ in zip(got, exp):
            assert g_.shape == e_.shape and _close(g_, e_), (T, (g_.float() - e_.float()).abs().max().item())
    assert calls == list(range(9, 65))


@pytest.mark.parametrize("T", [9, 16, 48, 64])
def test_hc_pf_in_cuda_graph(T):
    w = _w(2)
    kw = dict(hc=HC, eps=1e-6, use_combine=True, **w)
    xs = torch.empty((T, HC, D), dtype=torch.float16, device="cuda")
    xs.copy_(_x(T, 7))
    ft.hc_gated_mix(xs, **kw)                                          # warm (Triton compile, weight caches) outside the capture
    torch.cuda.synchronize()
    g = torch.cuda.CUDAGraph()
    with torch.cuda.graph(g):
        out = ft.hc_gated_mix(xs, **kw)
    for s in (11, 12):
        x = _x(T, s)
        xs.copy_(x)
        g.replay()
        torch.cuda.synchronize()
        exp = ft.hc_gated_mix(x, **kw)
        torch.cuda.synchronize()
        assert torch.equal(out[0], exp[0]) and torch.equal(out[1], exp[1])
