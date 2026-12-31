"""Grouped MoE prefill (graph/exl3_experts.py): the support rule and the dispatch gates. Values: tests/backends/test_exl3_moe_prefill_mma.py."""
import types

import pytest
pytest.importorskip("torch")                                       # the torch-less venv skips this module, it does not error
import torch

from kyojin_core.backends import exl3_kernels as mp

pytestmark = pytest.mark.filterwarnings("ignore")


def _stk(groups=((3, 3),), H=2048, I=2048, cbk=0):
    """cbk = the stack's codebook code (0 mul1, 1 mcg, 2 3inst)"""
    return types.SimpleNamespace(groups=list(groups), H=H, I=I, cbk=cbk)


def test_supported_rule(monkeypatch):
    ext = types.SimpleNamespace(exl3_moe_prefill_wmma=lambda *a: None)
    monkeypatch.setattr(mp.caps, "build", lambda: types.SimpleNamespace(exl3_moe_pf_wmma=True))
    assert mp.grouped_supported(_stk(), ext) and mp.grouped_supported(_stk(cbk=1), ext)
    assert not mp.grouped_supported(_stk(), types.SimpleNamespace())                  # ext without the fused entry
    assert not mp.grouped_supported(_stk(groups=((3, 3), (4, 3))), ext)               # mixed K needs exl3_moe_prefill_wmma_mixed
    ext.exl3_moe_prefill_wmma_mixed = ext.exl3_moe_prefill_wmma
    assert mp.grouped_supported(_stk(groups=((3, 3), (4, 3))), ext)
    assert not mp.grouped_supported(_stk(I=2000), ext)


def test_dispatch_gates():
    x, sel, w = torch.zeros(4, 128), torch.zeros(4, 2, dtype=torch.long), torch.ones(4, 2)
    assert mp.grouped_dispatch(object(), x, sel, w, None, None, None, 4.0, 25.0) is None          # CPU tensors: per-expert path


def test_sorted_path_dispatches_first(monkeypatch):
    """a prompt call goes to the grouped path when it returns a result, else runs its per-expert loop"""
    from kyojin_core.backends import exl3_kernels as K
    from kyojin_core.graph.exl3_experts import RoutedKernels, StackExperts
    from kyojin_core.graph.expert_pass import run_switch
    seen = []
    monkeypatch.setattr(K, "grouped_dispatch", lambda *a, **kw: seen.append(a) or torch.full((3, 8), 7.0))
    monkeypatch.setattr(K, "dec_moe_supported", lambda **k: False)                    # the prompt path for any row count
    y = run_switch(RoutedKernels(StackExperts(K, object(), (None, None, None)), "situ", 0.0, 4.0), torch.zeros(3, 8), torch.zeros(3, 2, dtype=torch.long), torch.ones(3, 2))
    assert len(seen) == 1 and torch.equal(y, torch.full((3, 8), 7.0))
