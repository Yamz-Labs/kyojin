"""weights/fake_quant on the torch table: the GPU values equal the CPU ones (GPU only; the cross-library parity is tests/weights/test_block_quant_parity.py)."""
import pytest

torch = pytest.importorskip("torch")
pytestmark = pytest.mark.skipif(not torch.cuda.is_available(), reason="needs a GPU")

from kyojin_core.graph.ops import get_ops
from kyojin_core.weights import fake_quant as FQ


@pytest.mark.parametrize("fn,block", [(FQ.fp8_ue8m0, 32), (FQ.fp4_ue8m0, 32), (FQ.fp4_e4m3, 16)])
@pytest.mark.parametrize("dt", [torch.bfloat16, torch.float32])
def test_gpu_equals_cpu(fn, block, dt):
    x = (torch.randn(3, 5, 4 * block, generator=torch.Generator().manual_seed(0)) * 7).to(dt)
    o = get_ops("torch")
    got = fn(o, x.cuda(), block)
    assert got.dtype == dt and got.is_cuda
    assert torch.equal(got.cpu(), fn(o, x, block))
