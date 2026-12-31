import pytest

torch = pytest.importorskip("torch")

from kyojin_core.graph import block_math as BM
from kyojin_core.graph.ops import get_ops


@pytest.mark.parametrize("gdt", [torch.float32, torch.float16, torch.bfloat16])
def test_block_math_round_sigmoid_matches_old_cuda_graph_body(gdt):
    """plain body: x * torch.sigmoid(g)"""
    torch.manual_seed(0)
    x = torch.randn(5, 97) * 3
    g = (torch.randn(5, 97) * 4).to(gdt)
    assert torch.equal(BM.sigmoid_gate(get_ops("torch"), x, g, True), x * torch.sigmoid(g))
