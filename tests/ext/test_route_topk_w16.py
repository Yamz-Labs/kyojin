"""route_topk emits the fp16 twin of the route weights in the same launch; half_w reads it (no cast launch) and falls back to the cast once w is written."""
import pytest
pytest.importorskip("torch")
import torch

pytestmark = pytest.mark.skipif(not torch.cuda.is_available(), reason="needs a GPU")


@pytest.mark.parametrize("score,norm", [("sigmoid", True), ("softmax", True), ("sigmoid_stable", True)])
def test_twin_bitwise_equals_cast(score, norm):
    from kyojin_core.backends import exl3_kernels as EK
    from kyojin_core.backends import fastops_triton as FT
    g = torch.Generator().manual_seed(3)
    logits = torch.randn(2, 256, generator=g).cuda()
    sel, w = FT.route_topk(logits, 8, score, norm, 2.5, bias=None)
    t = w._f16[0]
    assert torch.equal(t, w.to(torch.float16))
    assert EK.half_w(w).data_ptr() == t.data_ptr()                 # twin used: no cast
    w.mul_(1.0)                                                    # written: stale twin refused, cast path
    h = EK.half_w(w)
    assert h.data_ptr() != t.data_ptr() and torch.equal(h, w.reshape(-1, 8).to(torch.float16))
