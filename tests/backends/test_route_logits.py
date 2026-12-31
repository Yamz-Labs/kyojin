"""the router epilogue of device_dense.DeviceRouter (Triton route_topk when it applies, else graph/moe_block.route) == graph/moe_block.route, selection and weights."""
import pytest
torch = pytest.importorskip("torch")

from kyojin_core.graph.ops import get_ops  # noqa: E402

from types import SimpleNamespace

from kyojin_core.graph.moe_block import route
from kyojin_core.graph.device_dense import DeviceRouter
from kyojin_core.backends.torch_tables import ROCM
from kyojin_core.graph.logits_op import RouteCall


def _route_logits(logits, top_k, score, norm, scale, bias, eps):
    p, c = DeviceRouter(SimpleNamespace(xp=torch, DEVICE=ROCM)), RouteCall(None, top_k, score, norm, scale, None, bias, eps)
    y = p.epilogue(c, logits)
    return p.shared(c, logits) if y is None else y


@pytest.mark.parametrize("score", ["softmax", "sigmoid", "sigmoid_stable"])
@pytest.mark.parametrize("norm", [False, True])
@pytest.mark.parametrize("rows", [1, 7, 40])
def test_route_logits_matches_route_post(score, norm, rows):
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    g = torch.Generator().manual_seed(rows)
    logits = torch.randn(rows, 128, generator=g).to(dev)
    bias = torch.randn(128, generator=g).to(dev)
    for b in (None, bias):
        s0, w0 = route(get_ops("torch"), logits, top_k=8, score=score, norm=norm, scale=1.5, bias=b, eps=1e-20)
        s1, w1 = _route_logits(logits, 8, score, norm, 1.5, b, 1e-20)
        assert torch.equal(s0.cpu(), s1.cpu())
        torch.testing.assert_close(w1.cpu(), w0.cpu(), rtol=1e-5, atol=1e-6)


def test_route_logits_scale_tensor_falls_back():
    logits = torch.randn(3, 64)
    sc = torch.rand(64)
    s0, w0 = route(get_ops("torch"), logits, top_k=4, score="softmax", norm=True, scale=sc)
    s1, w1 = _route_logits(logits, 4, "softmax", True, sc, None, 1e-20)
    assert torch.equal(s0, s1) and torch.equal(w0, w1)
