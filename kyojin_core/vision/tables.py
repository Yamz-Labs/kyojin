# SPDX-License-Identifier: MIT
"""name -> array view of the tensors of a vision tower, read with our safetensors reader. Framework-free: the caller's `from_raw(bytes view,
fmt, shape, key)` builds its backend's array."""
from __future__ import annotations

import os

from .base import TowerFormatError


def sidecar_files(base: str) -> list:
    """[the vision sidecar's name] when the pack directory has one. Readers list it FIRST: a tensor the pack itself holds wins."""
    from kyojin_core.weights.safetensors import VISION_SIDECAR
    return [VISION_SIDECAR] if os.path.isfile(os.path.join(base, VISION_SIDECAR)) else []


def open_vision_set(base: str):
    """safetensors.open_set of the pack plus its vision sidecar"""
    from kyojin_core.weights.safetensors import open_set
    infos, opened = open_set(base)
    for f in sidecar_files(base):
        side, more = open_set(os.path.join(base, f))
        infos, opened = {**side, **infos}, opened + more
    return infos, opened


_DENSE_FMTS = ("f64", "f32", "f16", "bf16")              # plain float storage; 8-bit floats and integers are quantized data that needs a scale


def dense(infos: dict, name: str) -> bool:
    """the reader that takes the stored values as they are"""
    return infos[name].fmt in _DENSE_FMTS


def require_readable(infos: dict, reads=dense) -> None:
    """Refuse at load, from the headers alone, a tower whose reader cannot decode a stored weight: it would fail at the first image, or
    take the packed bytes for values. `reads(infos, name)`: whether the reader decodes this `.weight` / `.bias` tensor."""
    for name in sorted(infos):
        if name.endswith(".trellis"):
            fmt = "EXL3"
        elif name.endswith((".weight", ".bias")) and not reads(infos, name):
            base, fmt = name.rsplit(".", 1)[0], infos[name].fmt
            scale = next((s for s in ("weight_scale_2", "weight_scale_inv", "weight_scale") if f"{base}.{s}" in infos), None)
            fmt = "NVFP4" if scale == "weight_scale_2" else f"{fmt} with {scale}" if scale else fmt
        else:
            continue
        raise TowerFormatError(f"the vision tower is quantized in a format this tower cannot read: {fmt} ({name}). "
                               "Use a pack whose vision tower is stored in BF16 or FP16")


class KeyTable:
    """`where`: name -> safetensors tensor info. A shard whose header cannot be read (still downloading) is listed in `unreadable`."""

    def __init__(self, base: str, files, from_raw, keep=lambda k: True, rename=lambda k: k):
        from kyojin_core.weights.safetensors import SafetensorsError, SafetensorsFile      # our reader (mmap views)
        self.from_raw, self.where, self.unreadable = from_raw, {}, []
        for f in files:
            try:
                sf = SafetensorsFile(os.path.join(base, f))
            except (SafetensorsError, ValueError, OSError):
                self.unreadable.append(f)
                continue
            for k, info in sf.infos.items():
                if keep(n := rename(k)):
                    self.where[n] = info                                                   # its file stays open through the info

    def get(self, key, default=None, rows=None, dense=False):
        """`dense`: the caller uses the values as they are, so a tensor in a quantized storage dtype counts as absent"""
        info = self.where.get(key)
        if info is None or (dense and info.fmt not in _DENSE_FMTS):
            return default
        from kyojin_core.weights.safetensors import raw
        b, shape = raw(info), tuple(info.shape)
        if rows is not None:
            b, shape = b[rows], (len(rows),) + shape[1:]
        return self.from_raw(b, info.fmt, shape, key)

    def __getitem__(self, key):
        v = self.get(key)
        if v is None:
            raise KeyError(key)
        return v

    def __contains__(self, key) -> bool:
        return key in self.where

    def __len__(self):
        return len(self.where)
