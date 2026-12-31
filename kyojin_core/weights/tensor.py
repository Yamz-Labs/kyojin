"""Tensor handle: stored bytes by canonical block name. Nothing here dequantises."""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Callable, Dict, Optional, Tuple

import numpy as np


@dataclass
class Tensor:
    """name: canonical block name. native: name in the file. fmt: stored format (lowercase: q4_k, q8_0, nvfp4,
    bf16, f16, f32, exl3, ...). shape: logical shape, torch order (out, in) for a matrix, (E, out, in) for stacked
    experts. For exl3 it is the dense (out, in) shape and `parts` holds trellis / suh / svh / mcg / mul1 / bias.
    `view()` returns the stored bytes as a uint8 array [*shape[:-1], row_bytes], a zero-copy mmap view."""
    name: str
    native: str
    fmt: str
    shape: Tuple[int, ...]
    nbytes: int
    _view: Callable[[], np.ndarray] = field(repr=False, default=None)
    parts: Dict[str, "Tensor"] = field(default_factory=dict)
    loc: Optional[Tuple[str, int]] = None          # (file path, absolute byte offset of the stored bytes): lets a reader pread without the mmap
    meta: dict = field(default_factory=dict)       # e.g. {"bits": 4} for exl3, {"dtype": "<i2"} for typed parts

    @property
    def ssd(self) -> bool:
        """Flagged by the name table (`ssd_rows`): a row table kept on the SSD, read by rows (weights.rowtable.SsdRowTable), never mapped."""
        return bool(self.meta.get("ssd"))

    def view(self) -> np.ndarray:
        if self.ssd:
            raise ValueError(f"{self.name}: SSD-resident row table, read it with SsdRowTable.from_source(ws, name), not view()")
        if self._view is None:
            raise ValueError(f"{self.name}: composite tensor ({self.fmt}); read .parts")
        v = self._view()
        if self.loc is not None and v.flags["C_CONTIGUOUS"] and v.dtype == np.uint8:
            from .residency import nocache_default, read_nocache
            if nocache_default():                                                   # owned bytes, no page-cache residency (weights held once)
                return read_nocache(self.loc[0], self.loc[1], np.empty(v.shape, np.uint8))
        return v

    def slice0(self, i: int) -> "Tensor":
        """Item i of the leading dim (one expert of a stacked tensor): same bytes, no copy."""
        n = self.shape[0]
        if not 0 <= i < n or len(self.shape) < 2:
            raise IndexError(f"{self.name}: index {i} of shape {self.shape}")
        return Tensor(f"{self.name}[{i}]", self.native, self.fmt, self.shape[1:], self.nbytes // n,
                      lambda: self.view()[i], meta=dict(self.meta))
