"""kernels/route_softmax: the fused decode softmax router equals the torch chain (softmax -> topk -> gather -> renorm -> scale).
GPU (CUDA + Triton); skipped elsewhere."""
import pytest

torch = pytest.importorskip("torch")
pytest.importorskip("triton")
if not torch.cuda.is_available():
    pytest.skip("CUDA only", allow_module_level=True)

from kyojin_core.backends.cuda.kernels import route_softmax as RS  # noqa: E402


def _ref(lg, k, norm, scale, eps=1e-20):
    p = torch.softmax(lg.float(), -1)
    sel = torch.topk(p, k, dim=-1).indices
    w = torch.gather(p, 1, sel)
    if norm:
        w = w / (w.sum(-1, keepdim=True) + eps)
    return sel, w * scale


@pytest.mark.parametrize("R,E,k,norm,scale,dt", [(1, 128, 8, True, 1.0, torch.float16), (4, 128, 8, True, 1.0, torch.float16),
                                                 (8, 64, 4, False, 2.5, torch.float32), (2, 256, 16, True, 1.0, torch.bfloat16),
                                                 (1, 60, 4, True, 1.0, torch.float16)])
def test_matches_torch_chain(R, E, k, norm, scale, dt):
    g = torch.Generator(device="cuda").manual_seed(R * 1000 + E)
    for _ in range(50):
        lg = (torch.randn(R, E, device="cuda", generator=g) * 3).to(dt)
        sel, w = RS.route_softmax_topk(lg, k, norm, scale, 1e-20)
        rs, rw = _ref(lg, k, norm, scale)
        assert sel.dtype == torch.int64 and w.dtype == torch.float32
        p = torch.softmax(lg.float(), -1)                              # same winners up to exact ties (fp16 / bf16 logits tie often; torch.topk
        torch.testing.assert_close(torch.gather(p, 1, sel), torch.gather(p, 1, rs), rtol=0, atol=0)   # orders tied entries arbitrarily)
        torch.testing.assert_close(w, rw, rtol=2e-6, atol=1e-7)


def test_ties_go_to_the_lowest_id():
    lg = torch.zeros(1, 128, device="cuda", dtype=torch.float16)
    sel, w = RS.route_softmax_topk(lg, 8, True, 1.0, 1e-20)
    assert sel.tolist() == [list(range(8))]
    torch.testing.assert_close(w, torch.full((1, 8), 0.125, device="cuda"))


def test_eligibility(monkeypatch):
    lg = torch.zeros(1, 128, device="cuda", dtype=torch.float16)
    assert RS.eligible(lg, 8, "softmax", None, 1.0)
    assert not RS.eligible(lg, 8, "sigmoid", None, 1.0)
    assert not RS.eligible(lg, 8, "softmax", torch.zeros(128), 1.0)          # biased selection: the torch chain
    assert not RS.eligible(lg, 8, "softmax", None, torch.ones(128))          # per-expert scale tensor
    assert not RS.eligible(torch.zeros(9, 128, device="cuda"), 8, "softmax", None, 1.0)   # prefill rows
    assert not RS.eligible(lg, 6, "softmax", None, 1.0)


@pytest.mark.parametrize("R,E,k,norm", [(1, 128, 8, True), (8, 128, 8, True), (3, 60, 4, False), (2, 256, 16, True)])
@pytest.mark.parametrize("nan", [False, True])
def test_same_bits_as_the_any_row_kernel(R, E, k, norm, nan):
    """fastops_triton.route_topk serves the other row counts of the same router: ids, fp32 weights and their fp16 twin must not depend on the kernel"""
    from kyojin_core.backends import fastops_triton as FT
    g = torch.Generator(device="cuda").manual_seed(E + R)
    for _ in range(20):
        lg = (torch.randn(R, E, device="cuda", generator=g) * 3).half().float()
        if nan:
            lg[0, 5] = float("nan")
        (s0, w0), (s1, w1) = FT.route_topk(lg, k, "softmax", norm, 1.5), RS.route_softmax_topk(lg, k, norm, 1.5, 1e-20)
        assert torch.equal(s0, s1) and int(s1.max()) < E
        for a, b in ((w0, w1), (w0._f16[0], w1._f16[0])):
            assert a.dtype == b.dtype and torch.equal(a.nan_to_num(-1.0), b.nan_to_num(-1.0))
