# SPDX-License-Identifier: MIT
"""Many rows (prompt) of a quantized matrix, multiplied from the stored bytes: ext/csrc/prompt_rows.cu (CUDA tensor cores / gfx11 WMMA), one library per
weight format. No fp16 copy of the weights is written. Which call takes it: linear_route.PROMPT_ROWS_RANGE."""
from __future__ import annotations

import ctypes
from dataclasses import dataclass
from typing import Any

import torch

from kyojin_core.backends import caps as _caps
from kyojin_core.backends.fp4_rows import EXPERT_SCALE, scale_base
from kyojin_core.backends.linear_route import few_rows_as_prompt, prompt_rows_win
from kyojin_core.backends.rocm.kernels import bind, launch
from kyojin_core.backends.moe_sort import tile_table
from kyojin_core.graph.grouped_experts import Grouped, Takes
from kyojin_core.graph.ops import get_ops
from kyojin_core.weights.fq_formats import ROWS_MIN_K

_LIB: dict = {}


def lib(fmt, dev="cuda"):
    """the kernel library of `fmt` for this torch build (compiled on demand), None when it cannot be built or loaded here"""
    if fmt not in _LIB:
        try:
            from kyojin_core.ext.build import lib_so_path
            kind = _caps.of(torch.device(dev)).kind
            so = ctypes.CDLL(lib_so_path(kind, f"libprompt_{fmt}_{kind}.so"))
            _LIB[fmt] = bind(so, prompt_rows_launch="PPPFIPIIIIIIP", prompt_rows_window="", prompt_rows_align="", prompt_experts_tile="I", prompt_experts_by_input="",
                             prompt_experts_launch="IPPPPPPPPPPIPPIIIIIIILLLLLLLFFFFIIP")
        except (OSError, ValueError, RuntimeError, ImportError, AttributeError) as e:
            print(f"[kyojin] {fmt} prompt kernel unavailable ({type(e).__name__}: {str(e)[:160]}): dequant + GEMM", flush=True)
            _LIB[fmt] = None
    return _LIB[fmt]


def serves(m, rows: int, dev) -> bool:
    """`rows` rows times the matrix `m` run on this kernel on `dev`: it is the fastest there and reads this matrix"""
    return _caps.on_accel(dev) and prompt_rows_win(m.fmt, _caps.of(dev).matrix_unit, rows, m.n, _caps.fed(dev)) and reads(m)


def serves_few(m, rows: int, dev) -> bool:
    """a FEW_ROWS call of `rows` rows times `m` runs on this kernel instead (linear_route.FEW_ROWS_AS_PROMPT)"""
    return _caps.on_accel(dev) and few_rows_as_prompt(m.fmt, _caps.of(dev).matrix_unit, rows, m.n, m.k) and reads(m)


def reads(m) -> bool:
    """this kernel's library is there and takes the stored bytes of `m`"""
    if m.k < ROWS_MIN_K or not m.qs.is_contiguous() or not (m.meta is None or m.meta.is_contiguous()):
        return False
    so = lib(m.fmt)
    return so is not None and m.k % so.prompt_rows_window() == 0 and m.qs.data_ptr() % so.prompt_rows_align() == 0


def product(m, xh, out_dt):
    """fp16 rows xh [M, k] (contiguous) x W^T -> [M, n] in out_dt (fp16 saturated, or fp32)"""
    M = int(xh.shape[0])
    y = torch.empty((M, m.n), dtype=out_dt, device=xh.device)
    launch(lib(m.fmt).prompt_rows_launch, xh, m.qs, m.meta, float(m.gs), scale_base(m.fmt), y, int(out_dt == torch.float32), M, m.n, m.k, m.k, m.n)
    return y


KIND = {"situ": 0, "silu": 1, "swiglu": 1, "geglu": 2, "relu2_clamp": 3}
DOWN = 4
# mean rows per expert up to which the 32-row tile wins, by matrix unit. Tile of 128 rows / of 32, sm_86, 128 experts top 8 of 2048 x 1024, 8 | 16 | 32 | 64 rows an
# expert: NVFP4 2.5 | 2.5 | 1.9 | 1.2, Q4_K 2.4 | 2.5 | 1.9 | 1.15, Q6_K 1.7 | 1.9 | 1.6 | 0.98
THIN_ROWS = {"tensor_core": 48.0}
# ... times this for the formats that are still ahead at 64: 128 / 32 rows, sm_86, 128 | 256 experts top 8, 32 top 4: NVFP4 1.18 | 1.08 | 1.19, Q4_K 1.12 | 1.05 | 1.17,
# Q2_K 1.16 | 1.09 | 1.21 (Q8_0 0.97 | 0.90, Q6_K 0.96 | 0.86, IQ4 1.04 | 0.98); all behind at 96
THIN_MORE = dict.fromkeys(("nvfp4", "q4_k", "q2_k"), 4 / 3)


@dataclass
class ExpertRows:
    """The stored rows of one projection of every expert: at (up_at) int64 [E] address tables of the gate (up) rows, or qs / meta = the stack with eq / em bytes
    between experts and uq / um from a gate row to its up row. rq, rm: bytes between rows; meta_at: from the codes of a row to its scales when `at` is given."""
    fmt: str
    n: int
    k: int
    rq: int
    rm: int = 0
    at: Any = 0
    up_at: Any = 0
    qs: Any = 0
    meta: Any = 0
    fac: Any = 0
    eq: int = 0
    em: int = 0
    uq: int = 0
    um: int = 0
    meta_at: int = 0
    base: int = 0
    gs: float = 1.0
    by_input: bool = False      # the stack is stored by input (graph/packed_experts): rq, rm from one input, one chunk of 32 inputs, to the next

    @classmethod
    def table(cls, fmt, n: int, k: int, stride: int, scale_at: int, at, up_at=0):
        """ggml blocks or joined rows (fq_formats.joined_row) behind address tables"""
        base, gs = EXPERT_SCALE.get(fmt, (0, 1.0))
        return cls(fmt, n, k, stride, stride, at=at, up_at=up_at, meta_at=scale_at, base=base, gs=gs)

    @classmethod
    def packed(cls, m, n: int, up_row: int = 0, step: int = 1):
        """a graph/packed_experts.PackedExperts stack: `n` rows per expert, `step` stored rows apart, the up row `up_row` stored rows behind its gate row"""
        (base, gs), rq, rm = EXPERT_SCALE[m.mode], m.q.stride(1), m.scales.stride(1)
        return cls(m.mode, n, m.n_in, rq * step, rm * step, qs=m.q, meta=m.scales, fac=0 if m.factor is None else m.factor, eq=m.q.stride(0), em=m.scales.stride(0),
                   uq=rq * up_row, um=rm * up_row, base=base, gs=gs, by_input=m.by_input)

    def readable(self) -> bool:
        so = lib(self.fmt)
        if so is None or self.k % so.prompt_rows_window() or (self.by_input and not so.prompt_experts_by_input()):
            return False
        at = self.qs.data_ptr() if torch.is_tensor(self.qs) else 0
        return not any(v % so.prompt_rows_align() for v in (self.rq, self.eq, self.uq, at))


class PromptExperts(Grouped):
    """Routed experts of many rows on ext/csrc/prompt_rows.cu, any stored format: gate and up in one launch (the hidden rows stay grouped by expert), then down.
    A non-gated stack (relu2_clamp) has one matrix: `up`."""

    def __init__(self, E: int, up: ExpertRows, down: ExpertRows, act: str, limit=0.0, beta=0.0, linear_beta=0.0, takes=None, out_dtype=torch.float32):
        self.o, self.E, self.up, self.down_rows, self.act, self.out_dtype = get_ops("torch"), E, up, down, act, out_dtype
        self.shape = (float(beta), float(linear_beta), float(limit))
        self.takes, self.tile = takes or Takes((up.fmt,), (down.fmt,)), 0

    @staticmethod
    def of(E, up, down, act, dev, **kw):
        """the kernels of these stacks on `dev`, None without a matrix unit or for rows they do not read"""
        if not _caps.of(dev).matrix_unit or act not in KIND or not (up.readable() and down.readable()):
            return None
        return PromptExperts(E, up, down, act, **kw)

    def bind(self, c):
        most = THIN_ROWS.get(_caps.of(c.x.device).matrix_unit, 0.0) * THIN_MORE.get(self.up.fmt, 1.0)
        self.thin = int(c.T * c.k <= most * self.E)
        self.tile = lib(self.up.fmt).prompt_experts_tile(self.thin)

    def rows(self, c, t):
        self.tab = (*tile_table(t), t.order.to(torch.int32))
        x = c.x if c.x.dtype == torch.float16 else c.x.clamp(-65504.0, 65504.0).to(torch.float16)
        return x.contiguous()

    def _launch(self, kind, m, t, x, y, wt, div):
        launch(lib(m.fmt).prompt_experts_launch, kind, x, *self.tab, m.at, m.up_at, m.qs, m.meta, m.fac, m.base, wt, y, int(y.dtype == torch.float32), t.n, m.n, m.k, x.shape[1],
               y.shape[1], div, m.rq, m.rm, m.eq, m.em, m.uq, m.um, m.meta_at, m.gs, *self.shape, self.thin, int(m.by_input))
        return y

    def gate_up(self, c, t, x):
        return self._launch(KIND[self.act], self.up, t, x, torch.empty((t.n * self.tile, self.up.n), dtype=torch.float16, device=x.device), 0, c.k)

    def down(self, c, t, h):
        y = torch.empty((c.T * c.k, self.down_rows.n), dtype=torch.float32, device=h.device)
        return self._launch(DOWN, self.down_rows, t, h, y, c.w.reshape(-1).float().contiguous(), 1)

    def slots(self, c, t, y):
        if self.out_dtype == torch.float32:
            return y.view(c.T, c.k, y.shape[1]).sum(1)
        from kyojin_core.backends.fastops_triton import slot_sum
        return slot_sum(y, c.T, c.k, self.out_dtype)
