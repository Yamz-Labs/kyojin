import pytest

torch = pytest.importorskip("torch")
if not torch.cuda.is_available():
    pytest.skip("GPU kernel", allow_module_level=True)
from kyojin_core import determinism as det


def _loop(y):
    out = y[:, 0].clone()
    for j in range(1, y.shape[1]):
        out += y[:, j]
    return out


@pytest.mark.parametrize("dt", [torch.float32, torch.float16, torch.bfloat16])
@pytest.mark.parametrize("T,k,D", [(2048, 9, 2560), (37, 8, 1000), (5, 2, 7)])
def test_fused_slot_sum_is_bitwise_the_loop(dt, T, k, D):
    g = torch.Generator(device="cuda").manual_seed(T + k)
    y = (torch.randn(T * k, D, device="cuda", generator=g) * torch.logspace(-3, 3, D, device="cuda")).to(dt).view(T, k, D)
    got = det.slot_sum(y)
    assert got.dtype == dt and got.shape == (T, D)
    assert torch.equal(got, _loop(y))
