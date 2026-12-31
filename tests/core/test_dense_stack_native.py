"""_DenseStack.mm: a bf16 / fp16 dense expert stack runs the GEMM in the weight dtype (no per-call fp32 copy)."""
import pytest
pytest.importorskip("torch")                                       # the torch-less venv skips this module, it does not error
import torch

import kyojin_core.backends.torch_ref as tr


def _ref(stack, e, x):
    return x @ stack.t[e].float().T


def test_half_stack_close_to_fp32():
    g = torch.Generator().manual_seed(0)
    t = (torch.randn(4, 48, 64, generator=g) * 0.05).to(torch.bfloat16)
    x = torch.randn(3, 64, generator=g)
    st = tr._DenseStack(t)
    y = st.mm(2, x)
    assert y.dtype == torch.float32 and y.shape == (3, 48)
    assert torch.allclose(y, _ref(st, 2, x), rtol=2e-2, atol=2e-2)


def test_fp32_stack_unchanged():
    t = torch.randn(2, 8, 16)
    x = torch.randn(2, 16)
    st = tr._DenseStack(t)
    assert torch.equal(st.mm(0, x), x @ t[0].T)
