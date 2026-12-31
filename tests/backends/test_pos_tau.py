"""the position temperature in one launch (backends/cuda/glue_small.pos_tau): the bits of the array library's op chain, on every torch card"""
import pytest

torch = pytest.importorskip("torch")
pytest.importorskip("triton")
if not torch.cuda.is_available():
    pytest.skip("needs a CUDA or ROCm card", allow_module_level=True)

from kyojin_core.backends.cuda import glue_small  # noqa: E402


@pytest.mark.parametrize("pdt", [torch.int64, torch.int32])
def test_pos_tau_bits_equal_the_op_chain_of_the_span_walker(pdt):
    from kyojin_core.graph.span_walk import SpanWalker
    pos = torch.cat([torch.arange(0, 300_000, 97), torch.tensor([8190, 8191, 8192, 16383, 1 << 20])]).to("cuda", pdt)
    for alpha, floor in ((0.1, 8192.0), (0.37, 3000.0)):
        chain, one = (SpanWalker(torch, None, tau=t)._tau(pos, alpha, floor) for t in (None, glue_small.pos_tau))
        assert chain.dtype == one.dtype == torch.float32 and torch.equal(chain, one)
        assert not torch.equal(chain, glue_small.pos_tau(pos - 1, alpha=alpha, floor=floor))


def test_the_table_of_either_card_hands_the_launch_to_the_walker():
    from kyojin_core.backends.torch_patterns import tau_launch
    from kyojin_core.backends.torch_tables import CUDA, ROCM, DeviceTable
    pos = torch.arange(9000, 9008, device="cuda")
    for table in (CUDA, ROCM):
        assert torch.equal(tau_launch(table)(pos, alpha=0.1, floor=8192.0), glue_small.pos_tau(pos, alpha=0.1, floor=8192.0))
    assert tau_launch(DeviceTable(blocks={}, capture_env=None)) is None
