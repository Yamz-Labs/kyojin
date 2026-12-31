"""ctypes wrapper of lm_head_rows.hip (gfx11), compiled for one row width D: output head on stored bytes, T = 1..8 rows, softcap + argmax in the launch.

  LmHeadRows(dict(D=..)).run(fmt, x [T, D] f32, W, N, softcap, logits=True, cand=None) -> (logits [T, N] f32 | None, idx [T] int32, val [T] f32)
W: uint8 GGUF Q8_0 bytes [N, D / 32 * 34] (fmt "q8_0") or bf16 [N, D] ("bf16"); softcap 0 = none."""
import torch

from kyojin_core.weights.formats import Q8_0_FMT

from . import bind, launch, sized_lib

LDS = 63 * 1024                  # the fp16 rows of a launch sit in the 64 KB of LDS, the argmax exchange beside them


def takes(fmt, D: int, T: int) -> bool:
    """whole pairs of 32-value blocks (Q8_0) / whole 32-lane fragments (bf16) per row, and the rows fit the LDS"""
    return 1 <= T <= 8 and D % (64 if fmt == Q8_0_FMT else 256) == 0 and T * D * 2 <= LDS


class LmHeadRows:
    def __init__(self, sizes: dict, so=None):
        self.lib = L = sized_lib("liblm_head_rows.so", "INK2_HEAD_SO", "rh_head_size", sizes, "D", so)
        bind(L, rh_head_q8_launch="IPPIPFPPPPP", rh_head_bf16_launch="IPPIPFPPPPP")
        self._scr = {}

    def run(self, fmt, x, W, N, softcap=0.0, logits=True, cand=None):
        T, dev = x.shape[0], x.device
        assert x.dtype == torch.float32 and x.is_contiguous() and W.is_contiguous()
        hs = self._scr.get(str(dev))
        if hs is None:
            hs = self._scr[str(dev)] = torch.zeros(self.lib.rh_head_scratch_bytes(), dtype=torch.uint8, device=dev)
        lg = torch.empty(T, N, dtype=torch.float32, device=dev) if logits else None
        idx, val = torch.empty(8, dtype=torch.int32, device=dev), torch.empty(8, dtype=torch.float32, device=dev)
        launch(self.lib.rh_head_q8_launch if fmt == Q8_0_FMT else self.lib.rh_head_bf16_launch, T, x, W, N, cand, float(softcap or 0.0), lg, hs, idx, val)
        return lg, idx[:T], val[:T]
