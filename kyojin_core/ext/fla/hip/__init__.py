"""The hand-written ROCm kernels of the chunked linear attention: what their two launchers share."""
import ctypes
import sys

import torch

from kyojin_core.ext import jit


class HipOp:
    """one kernel's availability: off for the rest of the process after its first failure (no hipcc, no module, a failed launch)"""

    def __init__(self, name):
        self.name, self.failed = name, None

    def ready(self, device):
        return bool(torch.version.hip) and self.failed is None and jit.device_supported(device)

    def run(self, launch, *args, **kw):
        """launch(..), or None = the caller's Triton chain"""
        try:
            return launch(*args, **kw)
        except Exception as e:                                                       # noqa: BLE001
            self.failed = repr(e)
            print(f"{self.name}: HIP kernel disabled, Triton fallback: {e!r}", file=sys.stderr, flush=True)
            return None


def ckpt_list(ckpt):
    """None, one checkpoint dict {"s": fp32 state, "chunk": n} or a list of them -> list"""
    return [] if ckpt is None else list(ckpt) if isinstance(ckpt, (list, tuple)) else [ckpt]


def ckpt_slots(cks, slots, shape):
    """-> [(address, 64-row chunk count)] * slots for the state side-writes, unused slots (0, -1)"""
    assert len(cks) <= slots
    for c in cks:
        assert c["s"].dtype == torch.float32 and c["s"].is_contiguous() and tuple(c["s"].shape) == tuple(shape)
    return [(c["s"].data_ptr(), c["chunk"]) for c in cks] + [(0, -1)] * (slots - len(cks))


def ckpt_done(cks):
    for c in cks:
        c["ok"] = True


def ptr(t):
    return ctypes.c_void_p(0 if t is None else t.data_ptr())
