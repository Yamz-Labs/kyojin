"""Shared LM-head epilogue: mult then softcap, identical to the per-backend code it replaced; last-row trim under head-last."""
import pytest

pytest.importorskip("torch")
import torch  # noqa: E402
from kyojin_core.graph.block_math import head_logits
from kyojin_core.graph.logits_op import head_rows
from kyojin_core.graph.ops import get_ops


def test_head_logits_matches_old():
    y = torch.randn(3, 50, generator=torch.Generator().manual_seed(1))
    for sc in (0.0, 30.0):
        for mult in (1.0, 0.25):
            ref = y * float(mult) if mult != 1.0 else y
            ref = sc * torch.tanh(ref / sc) if sc else ref
            assert torch.equal(head_logits(get_ops("torch"), y, sc, mult), ref)


def test_head_rows_trim():
    from kyojin_core.spec import state_iface as si
    x = torch.randn(1, 5, 4)
    assert head_rows(None, x).shape == x.shape
    si._HEAD_LAST[0] += 1
    try:
        assert head_rows(None, x).shape == (1, 1, 4) and torch.equal(head_rows(None, x), x[:, -1:, :])
    finally:
        si._HEAD_LAST[0] -= 1


@pytest.mark.skipif(not torch.cuda.is_available(), reason="needs a GPU")
@pytest.mark.parametrize("dt", [torch.float16, torch.bfloat16, torch.float32])
def test_bf16_head_read_in_place(dt):
    """a decode step of more than 8 rows on a bf16 head: fp32 logits of the stored weight, no second copy of it on the device"""
    import importlib
    from types import SimpleNamespace as NS
    from kyojin_core.backends import caps, torch_tables
    from kyojin_core.graph.device_dense import DeviceHead
    table = torch_tables.ROCM if caps.of(torch.device("cuda")).kind == "rocm" else torch_tables.CUDA
    op = NS(be=NS(xp=torch, DEVICE=table, kern_shared=lambda name: importlib.import_module("kyojin_core.backends." + name)))
    head = lambda x: DeviceHead.dense(op, NS(x=x, weight=w, vocab=20000))
    g = torch.Generator().manual_seed(2)
    w = (torch.randn(20000, 2048, generator=g) * 0.02).bfloat16().cuda()
    for T in (9, 16, 40):
        x = torch.randn(T, 2048, generator=g).to(dt).cuda()
        want = x.double() @ w.double().T
        head(x)
        torch.cuda.reset_peak_memory_stats()
        m0 = torch.cuda.memory_allocated()
        y = head(x)
        assert y.dtype == torch.float32 and (y.double() - want).abs().max() <= 1e-4 * want.abs().max(), T
        assert torch.cuda.max_memory_allocated() - m0 < w.nbytes, T
