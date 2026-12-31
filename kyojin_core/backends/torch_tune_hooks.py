# SPDX-License-Identifier: MIT
"""Torch hooks for `kyojin_core.tune.{core,tunableop,dense_gemm}`.

Loaded lazily so `kyojin_core/tune/` stays 100% backend-neutral.
"""
from __future__ import annotations

import platform
import subprocess

from kyojin_core.backends import caps
from kyojin_core.tune.core import ArrayBackend


class TorchBackend(ArrayBackend):
    """torch tensors on one device (CUDA, ROCm/HIP or CPU)."""

    framework = "torch"

    def __init__(self, device="cuda"):
        import torch
        self.torch, self.device = torch, torch.device(device)
        self.caps = caps.of(self.device, torch)
        self.name = self.caps.kind if caps.on_accel(self.device) else "cpu"  # backend identity from the ONE capability table

    def validators(self) -> dict:
        t = self.torch
        v = {"backend": self.name, "torch": t.__version__}
        if self.device.type == "cpu":
            return {**v, "arch": platform.machine()}
        p = t.cuda.get_device_properties(self.device)
        arch = caps.device_arch(self.caps, p)
        return {**v, "arch": arch, "device": p.name, "runtime": str(t.version.hip or t.version.cuda)}

    def sync(self):
        if self.device.type != "cpu":
            self.torch.cuda.synchronize(self.device)

# ------------------------------------------------------------------------------------------------ tunableop
def tunableop_runtime_validators() -> dict | None:
    """The running stack's validators as torch writes them, None when TunableOp is not available."""
    try:
        import torch.cuda.tunable as tu
        return {str(k): str(v) for k, v in tu.get_validators()}
    except Exception:
        return None


TUNABLEOP_CHILD_SCRIPT = r"""
import sys, torch.cuda.tunable as tu
src, out = sys.argv[1], sys.argv[2]
tu.enable(True); tu.tuning_enable(True); tu.record_untuned_enable(False)
tu.set_filename(out, insert_device_ordinal=False)
tu.tune_gemm_in_file(src)
"""


def tunableop_tune_subprocess(python: str, src: str, part: str, timeout_s: float):
    """Run TunableOp GEMM tuning for `src` into `part` in a child process."""
    return subprocess.run(
        [python, "-c", TUNABLEOP_CHILD_SCRIPT, src, part],
        timeout=timeout_s,
        check=True,
        capture_output=True,
    )


# ------------------------------------------------------------------------------------------------ dense_gemm
def dense_gemm_make_inputs(device, bucket_rows: int):
    def inputs(key):
        import torch
        dt, n, k, mb = getattr(torch, key[0]), int(key[1]), int(key[2]), int(key[3])
        m = max(1, mb - bucket_rows // 2)
        g = torch.Generator(device="cpu").manual_seed(n * 131 + k)
        x = (torch.randn(m, k, generator=g) * 0.05).to(device=device, dtype=dt)
        w = (torch.randn(n, k, generator=g) * 0.05).to(device=device, dtype=dt)
        return x, w, w.t().contiguous(), mb
    return inputs
