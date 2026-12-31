# SPDX-License-Identifier: MIT
"""graph/device_dense: a copy of fewer bits refused (no free memory) on a prompt tail is asked again by the decode rows; CPU tensors, the packer stubbed."""
import sys
from types import ModuleType, SimpleNamespace

import pytest

torch = pytest.importorskip("torch")

import kyojin_core.backends as backends  # noqa: E402
from kyojin_core.backends import wdtype_mm  # noqa: E402
from kyojin_core.graph import device_dense as DD  # noqa: E402


@pytest.mark.parametrize("ask,rows", [(DD._w12_wide, 12), (DD._w12_wide, 32), (DD._w12, 12)])
def test_a_tail_refusal_is_not_kept(monkeypatch, ask, rows):
    free = [False]
    packer = ModuleType("block_exp_triton")
    packer.pack = lambda w, bits: ("planes", bits) if free[0] else None
    monkeypatch.setitem(sys.modules, "kyojin_core.backends.block_exp_triton", packer)
    monkeypatch.setattr(backends, "block_exp_triton", packer, raising=False)
    monkeypatch.setattr(wdtype_mm, "b8_ready", lambda: True)
    monkeypatch.setattr(DD, "fastops", lambda: SimpleNamespace(dense_gemv_ok=lambda *a: True))
    monkeypatch.delenv("KYOJIN_DENSE_BITS", raising=False)
    monkeypatch.delenv("KYOJIN_TRAINED_FP8", raising=False)
    be = SimpleNamespace(xp=torch, DEVICE=SimpleNamespace(block_exp=(8, 0), block_exp_wide=(9, 32)))
    w = torch.zeros(64, 1024, dtype=torch.bfloat16)
    x = torch.zeros(rows, 1024, dtype=torch.float16)
    assert ask(be, x, w) is None
    free[0] = True                                              # the prompt's transients are gone
    assert DD._w12(be, x[:1], w) == ("planes", 8)


def test_a_decode_refusal_is_kept(monkeypatch):
    calls = []
    packer = ModuleType("block_exp_triton")
    packer.pack = lambda w, bits: calls.append(bits)
    monkeypatch.setitem(sys.modules, "kyojin_core.backends.block_exp_triton", packer)
    monkeypatch.setattr(backends, "block_exp_triton", packer, raising=False)
    monkeypatch.setattr(DD, "fastops", lambda: SimpleNamespace())
    monkeypatch.delenv("KYOJIN_DENSE_BITS", raising=False)
    monkeypatch.delenv("KYOJIN_TRAINED_FP8", raising=False)
    be = SimpleNamespace(xp=torch, DEVICE=SimpleNamespace(block_exp=(8, 0), block_exp_wide=(9, 32)))
    w = torch.zeros(64, 1024, dtype=torch.bfloat16)
    x = torch.zeros(1, 1024, dtype=torch.float16)
    assert DD._w12(be, x, w) is None and DD._w12(be, x, w) is None
    assert calls == [8]


def test_past_32_rows_only_a_verify_pass_reads_the_copy(monkeypatch):
    """a prompt slice of 33 to 64 rows keeps the 16-bit weights; the drafted rows of a step read what plain decode reads"""
    from kyojin_core.spec.state_iface import verify_pass
    packer = ModuleType("block_exp_triton")
    packer.pack = lambda w, bits: ("planes", bits)
    monkeypatch.setitem(sys.modules, "kyojin_core.backends.block_exp_triton", packer)
    monkeypatch.setattr(backends, "block_exp_triton", packer, raising=False)
    monkeypatch.setattr(wdtype_mm, "b8_ready", lambda: True)
    monkeypatch.setattr(DD, "fastops", lambda: SimpleNamespace())
    monkeypatch.delenv("KYOJIN_DENSE_BITS", raising=False)
    monkeypatch.delenv("KYOJIN_TRAINED_FP8", raising=False)
    be = SimpleNamespace(xp=torch, DEVICE=SimpleNamespace(block_exp=(8, 0), block_exp_wide=(9, 64)))
    w = torch.zeros(64, 1024, dtype=torch.bfloat16)
    x = torch.zeros(65, 1024, dtype=torch.float16)
    got = {T: DD._w12_wide(be, x[:T], w) is not None for T in (9, 32, 33, 64, 65)}
    assert got == {9: True, 32: True, 33: False, 64: False, 65: False}
    with verify_pass():
        assert [DD._w12_wide(be, x[:T], w) is not None for T in (9, 33, 64, 65)] == [True, True, True, False]


def test_a_weight_asked_twice_in_one_projection_launch():
    from kyojin_core.backends import torch_kernels as TK
    from kyojin_core.backends.rocm.kernels import fused_proj as FP

    class Run:
        def run(self, segs, xs, T, round_to=None):
            for s in segs:
                s.out.copy_(xs[s.xi].float() @ s.w.float().T)
    k = TK.DeviceKernels("rocm", hip=True)
    k._kern, k._sized = lambda name: FP, lambda *a, **kw: Run()
    a, b = torch.randn(24, 256).to(torch.bfloat16), torch.randn(8, 256).to(torch.bfloat16)
    for T in (8, 12):
        x = torch.randn(T, 256)
        for y, w in zip(k.linear_bf16_multi(x, [a, b, a], {}), (a, b, a)):
            assert torch.allclose(y, x @ w.float().T, atol=1e-4)
