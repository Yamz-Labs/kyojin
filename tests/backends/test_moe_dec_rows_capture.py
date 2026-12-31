"""RoutedKernels.route on the torch holder: graph capture must keep MoE on the capturable decode kernels."""
import types

import pytest
pytest.importorskip("torch")

import torch

pytest.importorskip("torch")
from kyojin_core.backends import exl3_kernels as ek
from kyojin_core.graph import exl3_experts as XE


def _cap(monkeypatch, value):
    monkeypatch.setattr(torch.cuda, "is_current_stream_capturing", lambda: value)


def _route(T, k, E):
    h = XE.StackExperts(ek, None, (types.SimpleNamespace(n_experts=E),) * 3)
    return XE.RoutedKernels(h, "swiglu").route(types.SimpleNamespace(T=T, k=k))


def test_route_policy_and_capture(monkeypatch):
    _cap(monkeypatch, False)
    # Driven by MoeCostTable (CUDA_DEFAULT / ROCM_DEFAULT), not hardcoded 16/128
    assert _route(1, 8, 512) == "solo"
    assert _route(3, 8, 512) == "grouped"
    assert _route(32, 8, 512) == "hot"          # > 16, pairs=256 <= 1024, E=512 > 0.53*256
    assert _route(64, 10, 512) == "prefill"     # >= pf_min=64 (was hardcoded 128 for SiTU)
    assert _route(12, 100, 512) == "prefill"    # pairs=1200 > max_pairs_big=1024
    assert _route(16, 8, 64) == "prefill"       # pigeonhole: 64 <= 0.53 * 128
    # Graph capture always stays on capturable decode kernels
    _cap(monkeypatch, True)
    assert _route(1, 100, 64) == "solo"
    assert _route(128, 100, 64) == "grouped"
