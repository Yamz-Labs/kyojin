"""Run-to-run determinism switch: KYOJIN_DETERMINISTIC=1 (default OFF, read per call; the default path is unchanged).
The MoE combine is always the fixed-order one; the torch mode is applied by the shared TorchRef constructor, so every
torch GPU backend built on it (ROCm TorchRocmBackend, CUDA CudaBackend) gets the same switch.

Sources of run-to-run differences with identical inputs on the torch GPU backends (cuda == hip), and what the switch does:
  * routed experts, many rows (expert by expert, > 128 rows): `out.index_add_(0, tok, ys)` adds the top-k pair
    outputs of a token with float atomics in a non-fixed order (torch lists index_add_ on CUDA tensors as non-deterministic).
    ON: `combine_sorted` = inverse permutation gather + sum over the k slots in slot order (no atomics).
  * torch fp32 / fp16 GEMMs (torch.mm / @ / einsum of the dense weights: hc gates mix at T >= 32, router, latents, attention prefill):
    torch's rocBLAS handle allows atomics unless deterministic algorithms are on (rocBLAS default rocblas_atomics_allowed: split-K
    solutions sum the K slices with atomics). ON: `apply_torch()` = torch.use_deterministic_algorithms(True, warn_only=True), which also
    makes torch's own index_add_ / index_put_(accumulate) / scatter_add_ deterministic. Called by the TorchRef constructor (CUDA and ROCm backends).
The served exllamav3 kernels are not touched: their split-K paths reduce in a fixed order (see tools/determinism_probe.py for the GPU check)."""
from __future__ import annotations

from kyojin_core import settings
import os

from kyojin_core.backends import caps


def enabled() -> bool:
    return settings.get("KYOJIN_DETERMINISTIC")


_PREV = []


def apply_torch(on: bool = True):
    """torch-level deterministic mode (process wide). Returns the previous state, pass it to restore_torch()."""
    from kyojin_core.backends import torch_determinism
    return torch_determinism.apply_torch(on)


def restore_torch(prev):
    from kyojin_core.backends import torch_determinism
    torch_determinism.restore_torch(prev)


def slot_sum(y):
    """[T, k, D] -> [T, D]: slot 0 + slot 1 + .. + slot k-1, one elementwise add per slot. The order is explicit, so a row's bits depend only on that
    row ("row-exact": not on T, the device's reduce-kernel config or the launch); torch's .sum(1) is run-to-run stable but its order is the
    reduce kernel's choice per shape. GPU tensors: one Triton pass with the same left-to-right adds in the input dtype (bitwise the same result,
    one read of y instead of k - 1 read-modify-write passes)."""
    if (caps.on_accel(y) and y.dim() == 3 and y.shape[1] > 1 and y.shape[0] > 0 and y.stride(2) == 1):
        try:
            return _slot_sum_gpu(y)
        except ImportError:
            pass
    out = y[:, 0]
    for j in range(1, y.shape[1]):
        out = out + y[:, j]
    return out


def unsort(ys, order):
    """ys [P, D] = the pairs in `order` -> pair order: one scatter to unique rows (a plain copy) instead of an inverse permutation + gather"""
    if hasattr(ys, "new_empty"):
        out = ys.new_empty(ys.shape)
    else:
        import numpy as np
        out = np.empty_like(ys)
    out[order] = ys
    return out


def combine_sorted(ys, order, T, k):
    """ys [T * k, D]: outputs of the (token, slot) pairs in `order` (= argsort of sel.reshape(-1)), already weighted.
    -> [T, D] = sum over the k slots of each token, in slot order (fixed reduction order, no atomics, row-exact)."""
    return slot_sum(unsort(ys, order).reshape(T, k, ys.shape[-1]))


def _slot_sum_gpu(y):
    from kyojin_core.backends import torch_determinism
    return torch_determinism.slot_sum_gpu(y)
