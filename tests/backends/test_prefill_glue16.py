"""16-bit stream prefill glue: per-row sigmoid gate, small bf16 weights as resident fp16 copies, fused PLE conv tail (vs the torch chain)."""
import pytest
torch = pytest.importorskip("torch")
pytest.importorskip("triton")
pytestmark = pytest.mark.skipif(not torch.cuda.is_available(), reason="GPU only")


def test_sigmoid_gate_row_gate_matches_torch():
    from kyojin_core.backends import fuse_triton as ft
    g0 = torch.Generator(device="cuda").manual_seed(0)
    x = torch.randn(37, 300, device="cuda", generator=g0).half()
    g = torch.randn(37, 1, device="cuda", generator=g0).half()
    ref = (x.float() * torch.sigmoid(g.float())).half()
    y = ft.sigmoid_gate(x, g)
    assert (y.float() - ref.float()).abs().max().item() <= 2e-3
    assert not torch.allclose(ft.sigmoid_gate(x, g.roll(1, 0)).float(), ref.float(), atol=1e-2)    # row t reads gate t


def _no_worse_than_cast(y, x, w):
    """a weight without an exact fp16 copy: the backend's route (scaled fp16 for many rows of a bf16 weight) is at least as close as bf16(x) @ w.T"""
    ref = x.float() @ w.float().T
    cast = (x.to(w.dtype) @ w.T).to(torch.float16)
    return y.dtype == torch.float16 and (y.float() - ref).abs().max() <= (cast.float() - ref).abs().max()


def test_linear_small_bf16_weight_fp16_copy(monkeypatch):
    from kyojin_core.backends.torch_ref import TorchRef
    b = TorchRef()
    g0 = torch.Generator(device="cuda").manual_seed(0)
    x = torch.randn(300, 256, device="cuda", generator=g0).half()
    w = (torch.randn(48, 256, device="cuda", generator=g0) * 0.05).bfloat16()
    ref = x.float() @ w.float().T
    y1 = b.linear(x, weight=w)
    assert y1.dtype == torch.float16
    assert (y1.float() - ref).abs().max().item() < 2e-2
    wt = w.clone(); wt[0, 0] = 1e-6                     # not exact in fp16 -> no resident copy
    assert _no_worse_than_cast(b.linear(x, weight=wt), x, wt)


def test_ple_conv_tail_matches_conv1d():
    from kyojin_core.backends.fuse_triton import ple_conv_tail
    g0 = torch.Generator(device="cuda").manual_seed(0)
    for T, C, K, dil in ((40, 300, 4, 3), (2048, 1024, 4, 3)):
        ST = (K - 1) * dil
        x = torch.randn(T, C, device="cuda", generator=g0).half()
        gv = torch.randn(T, C, device="cuda", generator=g0).half()
        nv = torch.randn(T, C, device="cuda", generator=g0).half()
        h = torch.randn(ST, C, device="cuda", generator=g0).half()
        w = (torch.randn(C, 1, K, device="cuda", generator=g0) * 0.5).half()
        seq = torch.cat([h, nv]).float()
        yc = torch.nn.functional.conv1d(seq.T.unsqueeze(0), w.float(), dilation=dil, groups=C)[0].T
        ref = x.float() + gv.float() + torch.nn.functional.silu(yc)
        y = ple_conv_tail(x, gv, nv, h, w.reshape(C, K), dil)
        assert y.dtype == torch.float16
        assert (y.float() - ref).abs().max().item() <= 1e-2 * ref.abs().max().item()
        h2 = h.clone(); h2[0] += 1.0
        assert (ple_conv_tail(x, gv, nv, h2, w.reshape(C, K), dil)[0].float() - y[0].float()).abs().max().item() > 1e-2   # hist row 0 feeds t = 0


def test_linear_small_weight_fp16_copy_exactness_rule(monkeypatch):
    """the resident fp16 copy is taken iff every weight value round-trips through fp16 (fp16 subnormals included), for bf16 and fp32 weights"""
    from kyojin_core.backends.torch_ref import TorchRef, _W16
    from kyojin_core.graph.weight_cache import held
    b = TorchRef()
    copy_of = lambda w: held(_W16, (w,), ("exact", torch.float16, w._version))[0]
    g0 = torch.Generator(device="cuda").manual_seed(1)
    x = torch.randn(300, 256, device="cuda", generator=g0).half()
    for dt in (torch.bfloat16, torch.float32):
        w = (torch.randn(48, 256, device="cuda", generator=g0) * 0.05).half().to(dt)
        w[0, :4] = torch.tensor([2.0 ** -24, -(2.0 ** -20), 3 * 2.0 ** -23, 2.0 ** -15], device="cuda").to(dt)     # fp16 subnormals, exact
        y = b.linear(x, weight=w)
        assert copy_of(w) is not None and y.dtype == torch.float16
        assert torch.equal(y, x @ w.half().T)
        wi = w.clone(); wi[0, 0] = 1e-6                     # not exact in fp16 -> no resident copy
        yi = b.linear(x, weight=wi)
        assert copy_of(wi) is None
        if dt == torch.bfloat16:
            assert _no_worse_than_cast(yi, x, wi)
        else:
            assert torch.equal(yi, (x.to(dt) @ wi.T).to(torch.float16))
    wf = (torch.randn(1, 256, device="cuda", generator=g0) * 0.05)       # fp32 values with more than 11 mantissa bits -> the cast path
    b.linear(x, weight=wf)
    assert copy_of(wf) is None
