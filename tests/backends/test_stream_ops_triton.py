"""fused wide-residual stream_read / stream_write (stream_read: fastops_triton, stream_write: the portable core) == TorchRef, bf16 and fp32 streams (GPU only)"""
import pytest
torch = pytest.importorskip("torch")

pytestmark = pytest.mark.skipif(not torch.cuda.is_available(), reason="needs a GPU")


@pytest.mark.parametrize("dt", [torch.bfloat16, torch.float32])
@pytest.mark.parametrize("T", [1, 5, 33])
def test_stream_ops_match_ref(dt, T):
    from kyojin_core.backends import fastops_triton as F
    from kyojin_core.backends.torch_ref import TorchRef
    ref = TorchRef()
    g = torch.Generator(device="cuda").manual_seed(T)
    x = torch.randn(T, 3, 3072, device="cuda", dtype=dt, generator=g)
    u = torch.randn(T, 3072, device="cuda", dtype=dt, generator=g)
    lg, wl, rl = (torch.randn(3, device="cuda", generator=g) for _ in range(3))
    nw = torch.rand(3072, device="cuda", generator=g).to(torch.bfloat16) + 0.5
    a, b = F.stream_read(x, lg, nw, 1e-5).float(), ref.stream_read(x, eps=1e-5, logit=lg, norm=nw).float()
    assert (a - b).abs().max() <= (2e-2 if dt == torch.bfloat16 else 1e-5) * b.abs().max()
    from kyojin_core.ext import portable_glue
    from kyojin_core.graph import stream_ops as SO
    from kyojin_core.graph.ops import get_ops
    c, d = portable_glue.try_portable_stream_write(x, u, *SO.stream_write_gates(get_ops("torch"), wl, rl, 0.1, str(dt).split(".")[-1])).float(), ref.stream_write(x, u, max_forget=0.1, write=wl, retention=rl).float()
    assert (c - d).abs().max() <= (1.6e-2 if dt == torch.bfloat16 else 1e-5) * d.abs().max()


@pytest.mark.parametrize("dt", [torch.bfloat16, torch.float16, torch.float32])
@pytest.mark.parametrize("T", [1, 7, 64])
@pytest.mark.parametrize("reads,two", [(1, False), (1, True), (2, True)])
def test_write_and_reads_in_one_launch_keep_their_bits(dt, T, reads, two, monkeypatch):
    from kyojin_core.backends import fastops_triton as F
    from kyojin_core.backends.torch_fastops import TorchFastOps
    from kyojin_core.backends.torch_ref import TorchRef

    class Be(TorchFastOps, TorchRef):
        pass
    be, g = Be("cuda"), torch.Generator(device="cuda").manual_seed(T)
    r = lambda *s: torch.randn(*s, device="cuda", dtype=dt, generator=g)      # noqa: E731
    kw = dict(eps=1e-5, max_forget=0.1, write=r(3), retention=r(3), logit=r(3), norm=r(3072))
    if reads == 2:
        kw.update(logit2=r(3), norm2=r(3072))
    x, u, v, ran, kernel = r(T, 3, 3072), r(T, 3072), r(T, 3072) if two else None, [], F.stream_write_read
    monkeypatch.setattr(F, "stream_write_read_wins", lambda *a: True)
    monkeypatch.setattr(F, "stream_write_read", lambda *a: ran.append(1) or kernel(*a))
    got, want = be.stream_write_read(x, u, v, **kw), be.write_then_read(x, u, v, **kw)
    assert bool(ran) == (dt != torch.float32) and len(got) == len(want) == 1 + reads and all(torch.equal(a, b) for a, b in zip(got, want))


def test_the_backend_of_the_card_takes_the_fused_write(monkeypatch):
    from kyojin_core.backends import fastops_triton as F
    from kyojin_core.backends.cuda.backend import CudaBackend
    from kyojin_core.backends.torch_rocm import TorchRocmBackend
    from kyojin_core.graph.exec import _implements
    assert all(_implements(b, "stream_write_read") for b in (CudaBackend, TorchRocmBackend))
    be, ran, kernel = (TorchRocmBackend if torch.version.hip else CudaBackend)("cuda"), [], F.stream_write_read
    monkeypatch.setattr(F, "stream_write_read_wins", lambda *a: True)
    monkeypatch.setattr(F, "stream_write_read", lambda *a: ran.append(1) or kernel(*a))
    r = lambda *s: torch.randn(*s, device="cuda", dtype=torch.bfloat16)       # noqa: E731
    got = be.stream_write_read(r(2, 3, 3072), r(2, 3072), None, eps=1e-5, max_forget=0.1, write=r(3), retention=r(3), logit=r(3), norm=r(3072))
    assert ran and [tuple(v.shape) for v in got] == [(2, 3, 3072), (2, 3072)]


@pytest.mark.parametrize("dt", [torch.float16, torch.float32])
@pytest.mark.parametrize("R,K,H", [(1, 8, 768), (5, 4, 520), (64, 10, 2048)])
def test_weighted_slots_in_one_launch(dt, R, K, H, monkeypatch):
    from kyojin_core.backends import fastops_triton as F
    from kyojin_core.graph.moe_block import combine
    from kyojin_core.graph.ops import get_ops
    g = torch.Generator(device="cuda").manual_seed(K)
    y, w = torch.randn(R, K, H, device="cuda", dtype=dt, generator=g), torch.rand(R, K, device="cuda", generator=g)
    o = get_ops("torch")
    monkeypatch.setattr(F, "WEIGHTED_SLOTS_FROM", {"tensor_core": 1, "wmma": 1})
    assert o.weighted_slots(y, w, torch.float16) is not None
    for out in (torch.float16, None):
        want, got = (y.float() * w[..., None]).sum(-2), combine(o, y, w, out)
        assert got.dtype == (out or torch.float32)
        assert (got.float() - want).abs().max() <= (2 ** -10 if out else 2 ** -20) * want.abs().max()     # fp32 multiply-adds: at most the last bit
