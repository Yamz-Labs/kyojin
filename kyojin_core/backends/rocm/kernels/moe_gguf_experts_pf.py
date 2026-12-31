"""ctypes wrapper of moe_gguf_experts_pf.hip: expert-grouped WMMA prefill MoE (GGUF NVFP4 / Q8_0 bytes, or ModelOpt NVFP4 nibbles + e4m3 scale planes), any T (rows).
Compiled for one expert geometry (D, FF, top-k); D and FF are multiples of the 64-column stage.
moe(x [T, D] fp32, sel [T, K], wt [T, K], gu, dn, s_gu, s_dn, beta, lb, q8, fmt=None, gsc=None, dsc=None, inter=False) -> [T, D] fp32
(fmt 0 GGUF NVFP4, 1 Q8_0, 2 ModelOpt NVFP4; default from q8; s_gu / s_dn = per-expert fp32 factors or None). The plan (sort of the T*K pairs by expert, 64- or 128-row tiles: pf_tm_for; graph/grouped_experts) is built with torch ops on the device: no host sync."""
import ctypes
import os

import torch

from kyojin_core.backends.moe_sort import PaddedGrouped
from kyojin_core.graph.grouped_experts import run as run_grouped
from kyojin_core.graph.moe_plan import FMT_GGUF_NVFP4, RawCall, raw_fmt
from kyojin_core.graph.ops import get_ops

from . import bind, launch, sized_lib


def takes(D: int, FF: int, K: int) -> bool:
    return D % 64 == 0 and FF % 64 == 0 and 1 <= K <= 32


class RawWmma(PaddedGrouped):
    """2 WMMA launches; yh: the pair rows of the down product go through fp16"""

    def __init__(self, lib, c: RawCall, yh: bool):
        self.o, self.lib, self.yh = get_ops("torch"), lib, yh
        self.E, self.FF, self.D = int(c.gate_up.shape[0]), int(c.gate_up.shape[1]) // 2, int(c.down.shape[1])
        self.tile = 64 if c.fmt == FMT_GGUF_NVFP4 else lib.pf_tm_for(c.T * c.k, self.E)       # GGUF NVFP4 runs 256-wide columns, which need 64-row tiles

    def gate_up(self, c, t, x):
        h = torch.empty(t.n * self.tile, self.FF, dtype=torch.float16, device=x.device)
        launch(self.lib.pf_gu_launch4, self.tile, t.n, c.fmt, x, self.te, self.rowmap, c.gate_up, c.gsc, c.s_gate_up, h, c.beta, c.lb, int(c.inter))
        return h

    def down(self, c, t, h):
        y = torch.empty(c.T * c.k, self.D, dtype=torch.float16 if self.yh else torch.float32, device=h.device)
        launch(self.lib.pf_dn_launch4, self.tile, t.n, c.fmt, h, self.te, self.rowmap, c.w.float().contiguous(), c.down, c.dsc, c.s_down, y, int(self.yh))
        return y

    def slots(self, c, t, y):
        return y.view(c.T, c.k, self.D).sum(1, dtype=torch.float32)


class GgufMoeExpertsPF:
    def __init__(self, sizes: dict, so=None):
        self.lib = sized_lib("libmoe_gguf_experts_pf.so", "INK2_PF_SO", "pf_size", sizes, ("D", "FF", "K"), so)
        self.yh = os.environ.get("INK_PFY16", "1") != "0"
        bind(self.lib, pf_gu_launch4="IIIPPPPPPPFFIP", pf_dn_launch4="IIIPPPPPPPPIP")
        self.lib.pf_tm_for.argtypes = [ctypes.c_int, ctypes.c_int]

    def moe(self, x, sel, wt, gu, dn, s_gu, s_dn, beta, lb, q8, fmt=None, gsc=None, dsc=None, inter=False):
        c = RawCall(x, sel, wt, gu, dn, s_gu, s_dn, beta, lb, raw_fmt(q8, fmt), gsc, dsc, bool(inter))
        return run_grouped(RawWmma(self.lib, c, self.yh), c)
