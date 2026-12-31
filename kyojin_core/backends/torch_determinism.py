# SPDX-License-Identifier: MIT
"""Torch/Triton determinism helpers for `kyojin_core.determinism`.

Loaded lazily from `determinism.py` so `kyojin_core.determinism` stays 100%
backend-neutral and importable without torch/triton.
"""
from __future__ import annotations

import os

import torch

from kyojin_core.backends import caps

_SS_K = []


def apply_torch(on: bool = True):
    """torch-level deterministic mode (process wide). Returns the previous state for restore_torch()."""
    prev = (torch.are_deterministic_algorithms_enabled(), torch.is_deterministic_algorithms_warn_only_enabled())
    if on:
        if caps.current(torch).cublas_workspace:
            os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")  # cuBLAS needs it for deterministic GEMMs (CUDA only)
        torch.use_deterministic_algorithms(True, warn_only=True)
    else:
        torch.use_deterministic_algorithms(False)
    return prev


def restore_torch(prev) -> None:
    torch.use_deterministic_algorithms(bool(prev[0]), warn_only=bool(prev[1]))


def slot_sum_gpu(y: torch.Tensor) -> torch.Tensor:
    import triton
    import triton.language as tl

    if not _SS_K:
        @triton.jit
        def _slot_sum_k(y_ptr, o_ptr, D, sy0, sy1, K: tl.constexpr, BD: tl.constexpr):
            r = tl.program_id(0).to(tl.int64)
            c = tl.program_id(1) * BD + tl.arange(0, BD)
            m = c < D
            base = y_ptr + r * sy0 + c
            acc = tl.load(base, mask=m, other=0.0)
            for j in tl.static_range(1, K):
                acc = acc + tl.load(base + j * sy1, mask=m, other=0.0)
            tl.store(o_ptr + r * D + c, acc, mask=m)
        _SS_K.append(_slot_sum_k)

    T, k, D = y.shape
    out = torch.empty(T, D, dtype=y.dtype, device=y.device)
    BD = 1024
    _SS_K[0][(T, triton.cdiv(D, BD))](y, out, D, y.stride(0), y.stride(1), K=k, BD=BD, num_warps=4)
    return out
