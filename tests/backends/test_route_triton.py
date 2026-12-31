import pytest

torch = pytest.importorskip("torch")

pytestmark = pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA/ROCm device")


@pytest.mark.parametrize("score", ["softmax", "sigmoid", "sqrtsoftplus"])
@pytest.mark.parametrize("T,E,K,bias,norm", [(1, 256, 8, False, True), (3, 128, 8, True, True), (5, 256, 8, True, False), (2, 64, 6, False, True)])
def test_route_matches_route_post(score, T, E, K, bias, norm):
    from kyojin_core.backends import route_triton as rt
    from functools import partial
    from kyojin_core.graph.moe_block import route
    from kyojin_core.graph.ops import get_ops
    route_post = partial(route, get_ops("torch"))
    torch.manual_seed(0)
    lg = torch.randn(T, E, device="cuda") * 3
    b = torch.randn(E, device="cuda") * 0.1 if bias else None
    sel, w = rt.route(lg, top_k=K, score=score, norm=norm, scale=1.5, bias=b)
    sel_r, w_r = route_post(lg, top_k=K, score=score, norm=norm, scale=1.5, bias=b)
    o, o_r = sel.argsort(-1), sel_r.argsort(-1)
    assert torch.equal(sel.gather(1, o), sel_r.gather(1, o_r))
    assert torch.allclose(w.gather(1, o), w_r.gather(1, o_r), rtol=1e-5, atol=1e-7)
