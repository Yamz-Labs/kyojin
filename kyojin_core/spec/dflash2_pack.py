"""DFlash2 `.pack` reference reader (pure numpy, backend agnostic).

Reference: GSQ-RCO-fork tag v0.42.0-gsq-rco.4 `qwen4exp_engine/dflash2.cpp`,
MIT License, Copyright (c) 2026 gufo contributors. This is an independent
numpy implementation of the same format/math.

The on-disk format is the one read by GSQ-RCO-fork's `OpenDflashPack`
(v0.42.0-gsq-rco.4, MIT, gufo contributors): header text after a 12-byte
`DF2P` / version 1 / header-size prefix, tensors in Q4_0 (GGML 32-value
blocks: f16 scale + 16 low/high nibble bytes), Q8_0 (GGML 32-value blocks:
f16 scale + 32 int8 bytes) or F32.  This module is a CPU reference only: it
reads the same bytes the GPU path uploads and dequantizes exactly with numpy.
"""
from __future__ import annotations

import struct
from dataclasses import dataclass
from typing import Dict, Tuple

import numpy as np

from kyojin_core.weights.ggml_dequant import dequant

Magic = b"DF2P"
Version = 1
HeaderBytes = 12
BlockLayout = {"q4_0": (32, 18), "q8_0": (32, 34)}   # quant -> (values, bytes) per block


def expected_nbytes(quant: str, elements: int) -> int:
    """stored bytes of `elements` values of a pack type (block-quantized per BlockLayout, else f32)"""
    lay = BlockLayout.get(quant)
    return (elements // lay[0]) * lay[1] if lay else elements * 4


PackTypes = ("q4_0", "q8_0", "f32")


class DFlash2PackError(ValueError):
    """Malformed or unsupported DFlash2 `.pack`."""


@dataclass(frozen=True)
class DFlash2Tensor:
    name: str
    quant: str
    shape: Tuple[int, int]
    offset: int          # byte offset from the start of tensor data
    nbytes: int
    data_offset: int = HeaderBytes  # absolute file offset added when loaded

    @property
    def elements(self) -> int:
        return self.shape[0] * self.shape[1]


def dequant_block(quant: str, raw: bytes | bytearray | memoryview | np.ndarray, shape: Tuple[int, ...] | None = None) -> np.ndarray:
    """stored `q4_0` / `q8_0` blocks (row-major, 32 values each) -> float32 through the one GGML decoder (weights/ggml_dequant)"""
    if quant not in BlockLayout:
        raise DFlash2PackError(f"unsupported DFlash2 pack tensor type {quant}")
    values, nbytes = BlockLayout[quant]
    b = np.frombuffer(raw, dtype=np.uint8)
    if b.size % nbytes:
        raise DFlash2PackError(f"{quant} data size {b.size} is not a multiple of {nbytes}")
    out = dequant(quant.upper(), b.reshape(-1, nbytes), values).reshape(-1)
    if shape is not None and int(np.prod(shape)) != out.size:
        raise DFlash2PackError(f"{quant} shape {shape} does not match {out.size} values")
    return out if shape is None else out.reshape(shape)


class DFlash2Pack:
    """Read-only DFlash2 `.pack`: text header config + named tensor table.

    `tensors` is keyed by the names stored in the file (e.g. `layers.0.self_attn.q_proj.weight`).
    """

    def __init__(self, path: str):
        with open(path, "rb") as f:
            self._data: bytes = f.read()
        self.path = str(path)
        self.size = len(self._data)
        self.config: Dict[str, str] = {}
        self.tensors: Dict[str, DFlash2Tensor] = {}
        self.data_offset = HeaderBytes
        self._parse()

    def close(self) -> None:
        return None

    def __enter__(self):
        return self

    def __exit__(self, *_: object):
        self.close()

    def _parse(self) -> None:
        data = self._data
        if self.size < HeaderBytes:
            raise DFlash2PackError("invalid DFlash2 pack header")
        if data[:4] != Magic or struct.unpack_from("<I", data, 4)[0] != Version:
            raise DFlash2PackError("invalid DFlash2 pack header")
        header_size = struct.unpack_from("<I", data, 8)[0]
        if header_size > self.size - HeaderBytes:
            raise DFlash2PackError("DFlash2 pack header exceeds file size")
        self.data_offset = HeaderBytes + int(header_size)
        try:
            header = data[HeaderBytes:self.data_offset].decode("utf-8")
        except UnicodeDecodeError as exc:
            raise DFlash2PackError("DFlash2 pack header is not UTF-8") from exc
        data_size = self.size - self.data_offset
        for raw_line in header.split("\n"):
            line = raw_line[:-1] if raw_line.endswith("\r") else raw_line
            if not line.strip():
                continue
            parts = line.split()
            tag = parts[0]
            name = parts[1] if len(parts) > 1 else ""
            if tag == "cfg":
                if not name:
                    continue
                # `getline(fields >> ws, value)`: rest of the line, no strip.
                rest = line.split(None, 2)
                value = rest[2] if len(rest) > 2 else ""
                self.config.setdefault(name, value)
            elif tag == "t":
                if len(parts) < 7:
                    raise DFlash2PackError("invalid DFlash2 pack tensor record")
                try:
                    quant = parts[2]
                    d0, d1, offset, nbytes = (int(x) for x in parts[3:7])
                except ValueError as exc:
                    raise DFlash2PackError("invalid DFlash2 pack tensor record") from exc
                if quant not in PackTypes:
                    raise DFlash2PackError(f"unsupported DFlash2 pack tensor type {quant}")
                if d0 <= 0 or d1 <= 0 or offset < 0 or nbytes < 0 or nbytes > data_size - offset:
                    raise DFlash2PackError("invalid DFlash2 pack tensor record")
                elements = d0 * d1
                if expected_nbytes(quant, elements) != nbytes or (quant in BlockLayout and elements % BlockLayout[quant][0]):
                    raise DFlash2PackError(f"DFlash2 pack tensor size mismatch: {name}")
                if name in self.tensors:
                    raise DFlash2PackError("duplicate DFlash2 pack tensor")
                self.tensors[name] = DFlash2Tensor(
                    name=name, quant=quant, shape=(d0, d1), offset=offset,
                    nbytes=nbytes, data_offset=self.data_offset,
                )
            elif tag == "end":
                break
            else:
                raise DFlash2PackError("unknown DFlash2 pack header record")

    def raw(self, name: str) -> bytes:
        """The stored bytes of a tensor."""
        info = self.tensors[name]
        start = info.data_offset + info.offset
        return self._data[start:start + info.nbytes]

    def tensor(self, name: str, shape: Tuple[int, ...] | None = None) -> np.ndarray:
        """Tensor as float32 in `shape` (default: the stored one); q4_0/q8_0 are dequantized with the CPU reference."""
        info = self.tensors.get(name)
        if info is None:
            raise KeyError(f"missing DFlash2 pack tensor {name}")
        shape = info.shape if shape is None else tuple(int(n) for n in shape)
        if info.elements != int(np.prod(shape)):
            raise DFlash2PackError(f"unexpected tensor {name} ({info.elements} != {'x'.join(map(str, shape))})")
        raw = self.raw(name)
        if info.quant == "f32":
            return np.frombuffer(raw, dtype="<f4").astype(np.float32, copy=True).reshape(shape)
        return dequant_block(info.quant, raw, shape)
