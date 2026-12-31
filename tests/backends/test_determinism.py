"""KYOJIN_DETERMINISTIC=1 (kyojin_core/determinism.py): fixed-order MoE combine of the expert-by-expert path (same sums as the index_add_ path),
default OFF path unchanged, torch deterministic mode set by the ROCm backend constructor only when asked."""
import types

import pytest
pytest.importorskip("torch")                                       # the torch-less venv skips this module, it does not error
import torch

from kyojin_core import determinism
from kyojin_core.backends import exl3_kernels as X
from kyojin_core.graph.exl3_experts import RoutedKernels, StackExperts
from kyojin_core.graph.expert_pass import run_switch


def test_combine_sorted_equals_index_add():
    g = torch.Generator().manual_seed(0)
    T, k, D, E = 37, 8, 24, 16
    sel = torch.stack([torch.randperm(E, generator=g)[:k] for _ in range(T)])
    order = torch.argsort(sel.reshape(-1), stable=True)
    ys = torch.randn(T * k, D, generator=g, dtype=torch.float64)
    ref = torch.zeros(T, D, dtype=torch.float64).index_add_(0, order // k, ys)
    out = determinism.combine_sorted(ys, order, T, k)
    assert torch.allclose(out, ref, rtol=0, atol=1e-12)
    per_slot = torch.empty_like(ys)
    per_slot[order] = ys                                            # pair (t, j) at row t * k + j
    seq = per_slot.view(T, k, D)[:, 0].clone()
    for j in range(1, k):
        seq += per_slot.view(T, k, D)[:, j]
    assert torch.equal(out, seq)                                    # slot order 0..k-1, explicit


def test_combine_sorted_row_exact():
    """a token's bits do not depend on how many tokens share the pass (fp32, the dtype of the real path)"""
    g = torch.Generator().manual_seed(3)
    T, k, D, E = 300, 10, 64, 128
    sel = torch.stack([torch.randperm(E, generator=g)[:k] for _ in range(T)])
    y = torch.randn(T * k, D, generator=g)                          # per (token, slot), token-major
    full_o = torch.argsort(sel.reshape(-1), stable=True)
    full = determinism.combine_sorted(y[full_o], full_o, T, k)
    for n in (1, 7, 129):
        o = torch.argsort(sel[:n].reshape(-1), stable=True)
        assert torch.equal(determinism.combine_sorted(y[:n * k][o], o, n, k), full[:n])


class _Mat:
    def __init__(self, n_out, n_in, E, g):
        self.n_experts = E
        self.w = [torch.randn(n_out, n_in, generator=g) * 0.2 for _ in range(E)]

    def get(self, e):
        return self.w[e]


@pytest.mark.parametrize("T", [5, 200])
def test_routed_prompt_path_flag_on_matches_off(monkeypatch, T):
    monkeypatch.setattr(X, "dec_moe_supported", lambda **k: False)                    # the prompt path for any row count
    monkeypatch.setattr(X, "grouped_dispatch", lambda *a, **k: None)
    monkeypatch.setattr(X, "_op", lambda owner, w, e=None, tag="": (lambda x, st: (x.float() @ w.T).half()))
    g = torch.Generator().manual_seed(1)
    E, k, D, F = 8, 2, 16, 12
    gate, up, down = _Mat(F, D, E, g), _Mat(F, D, E, g), _Mat(D, F, E, g)
    x = torch.randn(T, D, generator=g)
    sel = torch.stack([torch.randperm(E, generator=g)[:k] for _ in range(T)])
    w = torch.rand(T, k, generator=g)
    own = types.SimpleNamespace(dev="cpu")
    run = lambda: run_switch(RoutedKernels(StackExperts(X, own, (gate, up, down)), "situ", 0.0, 1.5, 2.0), x, sel, w)
    monkeypatch.delenv("KYOJIN_DETERMINISTIC", raising=False)
    off = run()
    monkeypatch.setenv("KYOJIN_DETERMINISTIC", "1")
    on = run()
    assert on.shape == off.shape == (T, D) and on.dtype == off.dtype == torch.float32
    assert torch.allclose(on, off, rtol=1e-6, atol=1e-6)
    assert torch.equal(on, run())


def _cuda_backend():
    from kyojin_core.backends.cuda.backend import CudaBackend
    return CudaBackend


def _rocm_backend():
    from kyojin_core.backends.torch_rocm import TorchRocmBackend
    return TorchRocmBackend


@pytest.mark.parametrize("cls", [_rocm_backend, _cuda_backend], ids=["rocm", "cuda"])
def test_backend_applies_torch_mode_only_when_asked(monkeypatch, cls):
    """shared TorchRef constructor: the HIP and the CUDA torch backends get the same switch (op-level, not per model / per device)"""
    TorchRocmBackend = cls()
    prev = (torch.are_deterministic_algorithms_enabled(), torch.is_deterministic_algorithms_warn_only_enabled())
    try:
        monkeypatch.delenv("KYOJIN_DETERMINISTIC", raising=False)
        TorchRocmBackend("cpu")
        assert torch.are_deterministic_algorithms_enabled() == prev[0]
        monkeypatch.setenv("KYOJIN_DETERMINISTIC", "1")
        TorchRocmBackend("cpu")
        assert torch.are_deterministic_algorithms_enabled() and torch.is_deterministic_algorithms_warn_only_enabled()
    finally:
        determinism.restore_torch(prev)
    assert torch.are_deterministic_algorithms_enabled() == prev[0]


def test_moe_experts_unsorted_no_atomic_combine(monkeypatch):
    """moe_experts (per-expert path): the combine must not use index_add_ (float atomics on CUDA = run-to-run noise); result = slot-order sum (mutant: the old index_add_ path raises here)"""
    monkeypatch.setattr(X, "_op", lambda owner, w, e=None, tag="": (lambda x, st: (x.float() @ w.T).half()))

    def boom(*a, **k):
        raise AssertionError("index_add_ in the MoE combine")
    monkeypatch.setattr(torch.Tensor, "index_add_", boom)
    g = torch.Generator().manual_seed(3)
    E, k, D, F, T = 8, 4, 16, 12, 9
    gate, up, down = _Mat(F, D, E, g), _Mat(F, D, E, g), _Mat(D, F, E, g)
    x = torch.randn(T, D, generator=g)
    sel = torch.stack([torch.randperm(E, generator=g)[:k] for _ in range(T)])
    w = torch.rand(T, k, generator=g)
    own = types.SimpleNamespace(dev="cpu")
    out = X.moe_experts(own, x, sel, w, act="silu", n_expert=E, expert=lambda e: (gate.w[e], up.w[e], down.w[e]))
    ref = torch.zeros(T, k, D)
    for t in range(T):
        for j in range(k):
            e = int(sel[t, j])
            xe = x[t:t + 1].half().float()                       # a bound linear reads fp16 rows (exl3_block.run_op)
            h = (torch.nn.functional.silu((xe @ gate.w[e].T).half().float()) * (xe @ up.w[e].T).half().float()).half()
            ref[t, j] = (h.float() @ down.w[e].T).half().float()[0] * w[t, j]
    assert torch.allclose(out, determinism.slot_sum(ref), rtol=1e-5, atol=1e-5)


def test_expert_pass_sort_matches_the_old_inline_grouping(monkeypatch):
    import torch
    from kyojin_core.graph.expert_pass import OneExpertPass
    from kyojin_core.graph.ops import get_ops
    sel, wt, x = torch.randint(0, 11, (37, 4), dtype=torch.int32), torch.rand(37, 4), torch.randn(37, 8)
    o = torch.argsort(sel.reshape(-1).long(), stable=True)
    ref_cnt = torch.bincount(sel.reshape(-1).long(), minlength=11).tolist()
    monkeypatch.setattr(torch, "bincount", lambda *a, **k: (_ for _ in ()).throw(AssertionError("bincount host sync")))
    s = OneExpertPass(get_ops("torch"), 11, None).sort(x, sel, wt)
    assert torch.equal(s.order, o) and s.runs == [(e, sum(ref_cnt[:e]), c) for e, c in enumerate(ref_cnt) if c]
    assert torch.equal(s.xs, x[o // 4]) and torch.equal(s.w, wt.reshape(-1)[o]) and torch.equal(s.ids.long(), sel.reshape(-1).long()[o])


def test_moe_experts_no_unique_or_nonzero_sync(monkeypatch):
    """exl3_kernels.moe_experts uses sort_offsets grouping (no torch.unique / per-expert nonzero host syncs)."""
    monkeypatch.setattr(X, "_op", lambda owner, w, e=None, tag="": (lambda x, st: (x.float() @ w.T).half()))
    monkeypatch.setattr(torch, "unique", lambda *a, **k: (_ for _ in ()).throw(AssertionError("torch.unique host sync")))
    monkeypatch.setattr(torch.Tensor, "nonzero", lambda *a, **k: (_ for _ in ()).throw(AssertionError("nonzero host sync")))
    g = torch.Generator().manual_seed(5)
    E, k, D, F, T = 8, 4, 16, 12, 9
    gate, up, down = _Mat(F, D, E, g), _Mat(F, D, E, g), _Mat(D, F, E, g)
    x = torch.randn(T, D, generator=g)
    sel = torch.stack([torch.randperm(E, generator=g)[:k] for _ in range(T)])
    w = torch.rand(T, k, generator=g)
    own = types.SimpleNamespace(dev="cpu")
    out = X.moe_experts(own, x, sel, w, act="silu", n_expert=E, expert=lambda e: (gate.w[e], up.w[e], down.w[e]))
    assert out.shape == (T, D) and torch.isfinite(out).all()
