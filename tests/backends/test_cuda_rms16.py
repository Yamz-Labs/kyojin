"""The 16-bit residual stream on CUDA: glue_triton.rms16 (norm stored in fp16, optionally with the residual add before it) keeps the bits of the launch
chain it replaces (rmsw2 -> .half() copy, torch fp16 add -> rmsw2 -> .half() copy), and the device table routes to it at any row count."""
# one card: NVIDIA only. The routes to rms16 are gated on Caps.fused_glue (false on ROCm), so a ROCm card never launches it.
from types import SimpleNamespace

import pytest

torch = pytest.importorskip("torch")
pytest.importorskip("triton")
pytestmark = pytest.mark.skipif(not torch.cuda.is_available() or bool(getattr(torch.version, "hip", None)), reason="needs an NVIDIA GPU")


def _rows(T, C, seed):
    g = torch.Generator(device="cuda").manual_seed(seed)
    h, o = ((torch.randn(T, C, device="cuda", generator=g) * 3).half() for _ in range(2))
    w1, w2 = (torch.randn(C, device="cuda", generator=g) for _ in range(2))
    return h, o, w1, w2


@pytest.mark.parametrize("C", [2048, 6656])
@pytest.mark.parametrize("T", [1, 8, 16, 40])
def test_rms16_bits_equal_the_replaced_chain(T, C):
    from kyojin_core.backends.cuda.glue_triton import rms16, rmsw2
    h, o, w, _ = _rows(T, C, T + C)
    r, y = rms16(o, w, 1e-5)
    assert r is None and y.dtype == torch.float16 and torch.equal(y, rmsw2(o, w, 1e-5)[0].half())
    r, y = rms16(h, w, 1e-5, b=o)
    assert torch.equal(r, h + o) and torch.equal(y, rmsw2(h + o, w, 1e-5)[0].half())


@pytest.mark.parametrize("T", [1, 40])
def test_rms16_over_an_fp32_residual(T, C=6656):
    """a pass with prompt rows: an fp32 residual, 16-bit block outputs; the sum is not rounded, the norm has the bits of the fp32 chain"""
    from kyojin_core.backends.cuda.glue_triton import rms16, rmsw2
    h, o, w, _ = _rows(T, C, T)
    h = h.float() * 1.0001
    r, y = rms16(h, w, 1e-5, b=o)
    assert r.dtype == torch.float32 and torch.equal(r, h + o.float()) and torch.equal(y, rmsw2(h + o.float(), w, 1e-5)[1])
    assert torch.equal(rms16(h, w, 1e-5)[1], rmsw2(h, w, 1e-5)[1])


def test_rms16_residual_saturates():
    from kyojin_core.backends.cuda.glue_triton import rms16
    h = torch.full((2, 64), 60000.0, device="cuda").half()
    r, y = rms16(h, torch.ones(64, device="cuda"), 1e-5, b=h)
    assert torch.equal(r, torch.full_like(h, 65504.0)) and torch.isfinite(y).all()


@pytest.mark.parametrize("wide", [False, True])
@pytest.mark.parametrize("T", [3, 16])
def test_stream_norm_add_norm_is_two_launches(T, wide):
    from kyojin_core.backends.cuda.backend import CudaBackend
    from kyojin_core.backends.cuda.glue_triton import rmsw2
    node = lambda id_, block, ins, outs, weights=None: SimpleNamespace(id=id_, block=block, ins=ins, outs=outs, weights=weights or {}, params={}, state=None)
    post = node("n0", "rmsnorm", ["o"], ["p"], {"weight": "post"})
    add = node("a1", "add", ["h", "p"], ["r"])
    pre = node("n1", "rmsnorm", ["r"], ["y"], {"weight": "pre"})
    be = CudaBackend()
    be.plan_graph(SimpleNamespace(nodes=[post, add, pre], required_blocks=lambda: {"add", "rmsnorm"}))
    h, o, w1, w2 = _rows(T, 2048, T)
    h, be._cur_half = h.float() if wide else h, wide
    for step in range(3):                                   # step 0 registers the norm weight, later steps fuse
        be._cur = post
        p = be.rmsnorm(o, eps=1e-8, weight=w1, out16=True)
        be._cur = add
        r = be.add(h, p)
        be._cur = pre
        y = be.rmsnorm(r, eps=1e-5, weight=w2, out16=True)
        assert p.dtype == y.dtype == torch.float16 and r.dtype == h.dtype
        assert torch.equal(p, rmsw2(o, w1, 1e-8)[0].half()) and torch.equal(r, h + p) and torch.equal(y, rmsw2(r, w2, 1e-5)[0].half())
        assert getattr(be, "_addn_hits", 0) == step
    be._cur = None
