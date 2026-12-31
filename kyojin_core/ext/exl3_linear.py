# SPDX-License-Identifier: MIT
"""Self-contained EXL3 trellis linear wrapper over `kyojin_core.ext` (ROCm HIP & NVIDIA CUDA).

Derived from turboderp-org/exllamav3 (`modules/quant/exl3.py`, MIT License — see `kyojin_core/ext/LICENSE`).
Zero dependency on `KYOJIN_SERVED_TREE` or external `exllamav3` Python packages.
"""
from __future__ import annotations

from functools import cached_property

import torch

from kyojin_core.ext import load_ext  # noqa: F401
from kyojin_core.graph.exl3_linear import TorchExl3Linear, torch_knobs


class LinearEXL3(TorchExl3Linear):
    """Native EXL3 trellis linear on ROCm HIP (`exl3_dec_gemv` / `exl3_gemv` / decode + hgemm) and CUDA (`exl3_gemm` / decode + hgemm):
    the launches of graph/exl3_linear.TorchExl3Linear."""

    quant_type: str = "exl3"
    default_out_dtype = torch.float16
    knobs = torch_knobs()

    @cached_property
    def _few_set(self) -> frozenset:
        from kyojin_core.backends.fp4_rows import trellis_span
        return trellis_span(self.trellis, self._book)

    @cached_property
    def _split_set(self) -> frozenset:
        from kyojin_core.backends import exl3_rows
        return exl3_rows.bind([self])

    def _rows_ok(self, rows: int) -> bool:
        return rows in self._split_set

    def _split_rows(self, x2, rows: int, out_dtype):
        from kyojin_core.backends import exl3_rows
        y = self._out(x2, out_dtype)
        exl3_rows.launch(x2, [(self.trellis, self.suh, self.svh)], [y], self.K, self._book)
        return y

    def _few(self) -> frozenset:
        return self._few_set

    def _few_rows(self, x2, rows: int, out_dtype):
        from kyojin_core.backends.fp4_rows import trellis_product
        y = trellis_product(self.trellis, self._book, self._rotate(x2, out_dtype), self._out(x2, out_dtype))
        self.ext.had_r_128(y, y, None, self.svh, 1.0)
        return y

    def _one_launch(self, x2, y2, scratch, counters, **epi):
        self.ext.exl3_dec_gemv(x2, self.trellis, self.suh, self.svh, y2, scratch, counters, float(self.K), self.cbk, **epi)

    def _rows_launch(self, x2, y2, scratch, counters):
        self.ext.exl3_dec_gemv_r(x2, self.trellis, self.suh, self.svh, y2, scratch, counters, float(self.K), self.cbk)

    def _gemm_launch(self, x2, y2, a_had):
        self.ext.exl3_gemm(x2, self.trellis, y2, self.suh, a_had, self.svh, 0, self.mcg, self.mul1, 0)

    def _gemv_launch(self, x2, y2, a_had):
        self.ext.exl3_gemv(x2, self.trellis, y2, self.suh, a_had, self.svh, self.mcg, self.mul1)
