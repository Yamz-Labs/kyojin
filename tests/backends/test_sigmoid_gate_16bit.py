# SPDX-License-Identifier: MIT
"""glue_triton.sigmoid_gate on 16-bit rows: one launch, the roundings of torch (the sigmoid to the type of the gate, the product to the type of x)."""
import pytest

torch = pytest.importorskip("torch")
if not torch.cuda.is_available():
    pytest.skip("GPU kernel", allow_module_level=True)
from kyojin_core.backends.cuda.glue_triton import sigmoid_gate  # noqa: E402

BF, HF, F32 = torch.bfloat16, torch.float16, torch.float32


@pytest.mark.parametrize("xdt,gdt", [(BF, BF), (HF, HF), (F32, BF), (F32, HF)])          # fp16 with bf16: torch promotes to fp32, the kernel is not taken
@pytest.mark.parametrize("T", [1, 8])
def test_the_gate_rounds_as_torch(T, xdt, gdt):
    r = torch.Generator(device="cuda").manual_seed(T)
    x = (torch.randn(T, 2048, device="cuda", generator=r) * 4).to(xdt)
    g = (torch.randn(T, 2048, device="cuda", generator=r) * 6).to(gdt)
    y, y16 = sigmoid_gate(x, g)
    s = torch.sigmoid(g.float()).to(gdt)
    ref = (x.float() * s.float()).to(xdt)
    ulp = 2.0 ** (-7 if BF in (xdt, gdt) else -10)
    off = (y.float() - ref.float()).abs()
    assert y.dtype == xdt and bool((off <= 2 * ulp * ref.float().abs() + 1e-7).all()) and float((off > 0).float().mean()) < 0.01          # expf of two libraries: a rare tie
    assert (y16 is None) == (xdt != F32) and (y16 is None or torch.equal(y16, y.half()))


def test_two_16_bit_types_take_the_reference():
    from types import SimpleNamespace
    from kyojin_core.backends import torch_fused_rows as FR
    be = SimpleNamespace(fused_ok=lambda x: True, glue=SimpleNamespace(sigmoid_gate=lambda x, g: pytest.fail("the kernel was taken")))
    x, g = torch.ones(1, 64, device="cuda", dtype=HF), torch.ones(1, 64, device="cuda", dtype=BF)
    assert FR.sigmoid_gate(be, x, g, round_sigmoid=True).dtype == F32
