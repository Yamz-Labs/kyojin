"""many-row router on the 16-bit stream: Triton fp16 x fp16 -> fp32 GEMM vs the fp32 reference, and the routed (sel, w) vs the fp32 path."""
import pytest
torch = pytest.importorskip("torch")
pytest.importorskip("triton")
pytestmark = pytest.mark.skipif(not torch.cuda.is_available(), reason="GPU only")


@pytest.mark.parametrize("M,N,K", [(2048, 512, 2560), (1024, 256, 2048), (37, 130, 300), (129, 64, 96)])     # (1024, 256): the small-grid 64 x 64 tiles
def test_mm_f16_f32_matches_fp64(M, N, K):
    from kyojin_core.backends.fastops_triton import mm_f16_f32
    g0 = torch.Generator(device="cuda").manual_seed(0)
    x = torch.randn(M, K, device="cuda", generator=g0).half()
    w = (torch.randn(N, K, device="cuda", generator=g0) * 0.05).half()
    y = mm_f16_f32(x, w)
    ref = x.double() @ w.double().T
    assert y.dtype == torch.float32 and y.shape == (M, N)
    assert (y.double() - ref).abs().max().item() <= 1e-5 * K ** 0.5 * ref.abs().max().item() + 1e-6


def test_route_f16mm_matches_fp32_route(monkeypatch):
    from kyojin_core.backends.torch_rocm import TorchRocmBackend
    b = TorchRocmBackend.__new__(TorchRocmBackend)
    g0 = torch.Generator(device="cuda").manual_seed(1)
    x = torch.randn(300, 256, device="cuda", generator=g0).half()
    r = (torch.randn(64, 256, device="cuda", generator=g0) * 0.1).half()
    s0, w0 = super(TorchRocmBackend, b).moe_route(x.float(), top_k=8, score="softmax", norm=True, scale=1.0, router=r)   # fp32 route
    s1, w1 = b.moe_route(x, top_k=8, score="softmax", norm=True, scale=1.0, router=r)
    a0, i0 = s0.sort(-1); a1, i1 = s1.sort(-1)
    assert (a0 == a1).float().mean().item() >= 0.999
    assert (w0.gather(1, i0) - w1.gather(1, i1)).abs().max().item() <= 1e-4


@pytest.mark.parametrize("score,norm,bias,E,k", [("softmax", True, False, 512, 10), ("sigmoid", True, True, 256, 8), ("softmax", False, False, 60, 4)])
def test_route_topk_matches_torch(score, norm, bias, E, k):
    from kyojin_core.backends.fastops_triton import route_topk
    from functools import partial
    from kyojin_core.graph.moe_block import route
    from kyojin_core.graph.ops import get_ops
    route_post = partial(route, get_ops("torch"))
    g0 = torch.Generator(device="cuda").manual_seed(2)
    logits = torch.randn(333, E, device="cuda", generator=g0) * 3
    b = torch.randn(E, device="cuda", generator=g0) * 0.1 if bias else None
    s0, w0 = route_post(logits, top_k=k, score=score, norm=norm, scale=2.5, bias=b)
    s1, w1 = route_topk(logits, k, score, norm, 2.5, bias=b)
    a0, i0 = s0.sort(-1); a1, i1 = s1.sort(-1)
    assert torch.equal(a0, a1)
    assert (w0.gather(1, i0) - w1.gather(1, i1)).abs().max().item() <= 1e-5 * 2.5


def _cuda_backend():
    if getattr(torch.version, "hip", None):
        pytest.skip("CUDA backend")
    from kyojin_core.backends.cuda.backend import CudaBackend
    return CudaBackend.__new__(CudaBackend)


@pytest.mark.parametrize("rdt", [torch.bfloat16, torch.float16])
def test_cuda_prefill_route_on_16bit_gemm(monkeypatch, rdt):
    from kyojin_core.backends import fastops_triton as ft
    from kyojin_core.backends import route_triton as rt
    be = _cuda_backend()
    g0 = torch.Generator(device="cuda").manual_seed(3)
    x = torch.randn(300, 512, device="cuda", generator=g0).half()
    r = torch.randn(128, 512, device="cuda", generator=g0) * 0.05
    r = (r.sign() * r.abs().clamp(min=2 ** -10)).to(rdt)                               # |w| >= 2**-10: the bf16 values are exact in fp16
    calls = []
    real = ft.mm_f16_f32
    monkeypatch.setattr(ft, "mm_f16_f32", lambda *a: calls.append(1) or real(*a))
    s1, w1 = be.moe_route(x, top_k=8, score="softmax", norm=True, scale=1.0, router=r)
    assert calls, "prefill rows did not take the 16-bit GEMM"
    s0, w0 = rt.route(x.float() @ r.float().T, top_k=8, score="softmax", norm=True, scale=1.0)
    a0, i0 = s0.sort(-1); a1, i1 = s1.sort(-1)
    assert (a0 == a1).float().mean().item() >= 0.999
    assert (w0.gather(1, i0) - w1.gather(1, i1)).abs().max().item() <= 1e-4


def test_cuda_route_inexact_router_keeps_fp32(monkeypatch):
    from kyojin_core.backends import fastops_triton as ft
    from kyojin_core.backends import route_triton as rt
    be = _cuda_backend()
    g0 = torch.Generator(device="cuda").manual_seed(4)
    x = torch.randn(64, 256, device="cuda", generator=g0).half()
    r = torch.randn(64, 256, device="cuda", generator=g0) * 0.05                       # fp32 values: no exact fp16 copy
    monkeypatch.setattr(ft, "mm_f16_f32", lambda *a: (_ for _ in ()).throw(AssertionError("inexact router took the 16-bit GEMM")))
    s1, w1 = be.moe_route(x, top_k=4, score="softmax", norm=True, scale=1.0, router=r)
    s0, w0 = rt.route(x.float() @ r.T, top_k=4, score="softmax", norm=True, scale=1.0)
    assert torch.equal(s0, s1) and torch.equal(w0, w1)


@pytest.mark.parametrize("T,E,k,grid", [(1, 512, 16, True), (7, 512, 16, True), (333, 256, 8, True), (2048, 512, 16, False)])
def test_route_topk_sigmoid_stable_matches_torch(T, E, k, grid):
    """sigmoid_stable in the fused kernel = the torch reference (stable descending sort, ties -> lowest id, w / clamp_min(sum, eps)):
    same ids in the same order (tie-heavy grid logits and continuous ones), weights to fp32 rounding"""
    from kyojin_core.backends.fastops_triton import route_topk
    from functools import partial
    from kyojin_core.graph.moe_block import route
    from kyojin_core.graph.ops import get_ops
    route_post = partial(route, get_ops("torch"))
    g0 = torch.Generator(device="cuda").manual_seed(3)
    logits = torch.randn(T, E, device="cuda", generator=g0) * 4
    b = torch.randn(E, device="cuda", generator=g0) / 8
    if grid:                                                                           # coarse grid: many exact score ties
        logits, b = logits.round() / 4, (b * 64).round() / 64
    eps = 2.0 ** -14
    s0, w0 = route_post(logits, top_k=k, score="sigmoid_stable", norm=True, scale=3.998, bias=b, eps=eps)
    s1, w1 = route_topk(logits, k, "sigmoid_stable", True, 3.998, bias=b, eps=eps)
    assert torch.equal(s0, s1)
    assert ((w0 - w1).abs() <= 4e-7 * w0.abs()).all()                                     # ~3 ulp: (sum + eps) instead of the clamp is 7e-6 off


@pytest.mark.parametrize("score", ["softmax", "sigmoid", "sigmoid_stable"])
@pytest.mark.parametrize("E,k", [(512, 16), (256, 8), (60, 4)])
def test_route_topk_nan_row_ids_in_range(score, E, k):
    """a non-finite router row (NaN logits) must still give k distinct in-range ids like torch (NaN first, ties -> lowest id), never the
    E sentinel: id E indexed the expert stack out of bounds (hy4 spec decode, 'index 512 is out of bounds for dimension 0 with size 512')"""
    from kyojin_core.backends.fastops_triton import route_topk
    g0 = torch.Generator(device="cuda").manual_seed(4)
    logits = torch.randn(5, E, device="cuda", generator=g0)
    logits[1] = float("nan")
    logits[3, ::7] = float("nan")
    for bias in (None, torch.randn(E, device="cuda", generator=g0) * 0.1):
        sel, w = route_topk(logits, k, score, True, 1.0, bias=bias)
        assert int(sel.min()) >= 0 and int(sel.max()) < E
        assert all(len(set(r)) == k for r in sel.tolist())
        assert torch.equal(sel[1], torch.arange(k, device="cuda"))
        assert not torch.isnan(w[[0, 2, 4]]).any()


@pytest.mark.parametrize("dt", [torch.float16, torch.float32])
@pytest.mark.parametrize("E,K", [(128, 2048), (256, 3072), (128, 4096)])
def test_router_logits_of_a_step_are_the_fp32_product_and_rows_are_independent(dt, E, K):
    """a bf16 router at 1..64 rows: as close to fp64 as the fp32 GEMM, a row has the same bits whatever rows are beside it"""
    from types import SimpleNamespace
    from kyojin_core.backends import wdtype_mm as WD
    from kyojin_core.backends.torch_rocm import TorchRocmBackend
    from kyojin_core.graph import device_dense as DD
    g = torch.Generator(device="cuda").manual_seed(E)
    w, x = (torch.randn(E, K, device="cuda", generator=g) * 0.05).bfloat16(), torch.randn(64, K, device="cuda", generator=g).to(dt)
    if WD.cut_mm(x, w) is None:
        pytest.skip("no bf16 matrix units")
    be = TorchRocmBackend("cuda")
    router = next(c for c in vars(DD).values() if isinstance(c, type) and "_scored" in vars(c))(be)
    lg = lambda x: router.logits(SimpleNamespace(x=x, router=w, n_routers=1, score="softmax", top_k=8, scale=None))
    y, ref = lg(x), x.double() @ w.double().T
    assert y.dtype == torch.float32 and (y.double() - ref).norm() / ref.norm() < 1e-6
    for m in (1, 3, 8, 9, 33):
        assert torch.equal(lg(x[:m]), y[:m]), m
