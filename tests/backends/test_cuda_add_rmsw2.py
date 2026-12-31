"""glue_triton.add_rmsw2 (residual add + the next rmsnorm in one launch, KYOJIN_QG_ADDN): bit-identical to the unfused pair it replaces
(torch a + b, then rmsw2) at the served decode shapes."""
import pytest

torch = pytest.importorskip("torch")
pytest.importorskip("triton")
if not torch.cuda.is_available() or getattr(torch.version, "hip", None):
    pytest.skip("needs a CUDA device", allow_module_level=True)

from kyojin_core.backends.cuda.glue_triton import add_rmsw2, rmsw2  # noqa: E402


@pytest.mark.parametrize("bdt", [torch.float32, torch.float16, torch.bfloat16])
@pytest.mark.parametrize("T", [1, 3, 8])
@pytest.mark.parametrize("C", [5120, 2304])
def test_add_rmsw2_bits_equal_unfused(bdt, T, C):
    g = torch.Generator(device="cuda").manual_seed(T * C)
    a = torch.randn(T, C, device="cuda", generator=g) * 4
    b = (torch.randn(T, C, device="cuda", generator=g) * 2).to(bdt)
    w = torch.randn(C, device="cuda", generator=g) * 0.2 + 1
    r, y, y16 = add_rmsw2(a, b, w, 1e-6)
    r0 = a + b
    y0, y160 = rmsw2(r0, w, 1e-6)
    assert torch.equal(r, r0) and torch.equal(y, y0) and torch.equal(y16, y160)


def test_add_rmsw2_mutants_caught():
    g = torch.Generator(device="cuda").manual_seed(7)
    a, b = torch.randn(2, 5120, device="cuda", generator=g), torch.randn(2, 5120, device="cuda", generator=g)
    w = torch.randn(5120, device="cuda", generator=g) + 1
    _, y, _ = add_rmsw2(a, b, w, 1e-6)
    assert not torch.equal(y, rmsw2(a, w, 1e-6)[0])                 # residual dropped
    assert not torch.equal(y, rmsw2(a + b, w, 1e-5)[0])             # other eps
    assert not torch.equal(y, rmsw2(a + b, w.flip(0), 1e-6)[0])     # other weight
