# SPDX-License-Identifier: MIT
"""The weight binding: what the stored-format weight loaders (hc_hybrid_hf / hc_hybrid_exl3) need from an array framework.

One interface, one implementation per framework (backends/torch_weights.TorchWeightBinding, backends/mlx_weights.MlxWeightBinding),
chosen by the backend: `Backend.weight_binding()` (kyojin_core/backend.py). The loaders call the methods of the binding they are given; frameworks are
imported inside the implementations' method bodies, never here.

  NAME            tag used in the bind report ("exl3-<NAME>")
  PACKED_EXPERTS  True: a layer's experts are one packed object (fused gather kernel); False: one matrix per expert, decoded on use
  DEVICE_UPLOAD   stored tensors may go to the device in their stored width before widening
  FP8_NATIVE      fp8 bytes + block-scale grid can be kept as is and read by the decode GEMV (f8_native)
  FP8_BLOCK       block-128 fp8 group_linear weights stay fp8 bytes + scale grid (fp8_block)
  NATIVE_EXL3     the framework has its own trellis linear / packed experts (exl3_linear, exl3_experts)
A method of a capability the framework lacks raises NotImplementedError; the loader checks the flag first.
"""
from __future__ import annotations

from typing import Any, Protocol, runtime_checkable

import numpy as np

from kyojin_core.graph.ops import get_ops


@runtime_checkable
class WeightBinding(Protocol):
    NAME: str
    PACKED_EXPERTS: bool
    DEVICE_UPLOAD: bool
    FP8_NATIVE: bool
    FP8_BLOCK: bool
    NATIVE_EXL3: bool

    @property
    def ops(self) -> Any:
        """the framework's OpTable (graph/ops.py)"""

    def tensor(self, a: Any, dt: str) -> Any:
        """float32 numpy -> framework tensor of dtype `dt` ('bf16' | 'bf16r' | 'f32' | ...); KeyError for a dtype the framework lacks"""

    def hc_raw_u8(self, path: str, key: str) -> Any:
        """tensor `key` of the safetensors shard `path`, its bytes as uint8 numpy (last dim in bytes)"""

    def exl3_source(self, path: str) -> Any:
        """the EXL3 pack reader this framework loads from"""

    def exl3_linear(self, parts: dict, factory: Any) -> Any:
        """NATIVE_EXL3: the framework's own trellis linear"""

    def exl3_experts(self, per: Any, beta: Any, linear_beta: Any, mm: Any) -> Any:
        """NATIVE_EXL3: the framework's packed EXL3 experts"""

    def fp8_block(self, u8: Any, scale: Any) -> Any:
        """FP8_BLOCK: fp8 bytes + float32 scale grid kept as stored"""

    def packed_experts(self, src: Any, layer: Any, n_expert: int, beta: Any, linear_beta: Any) -> Any:
        """PACKED_EXPERTS: all experts of a layer as one object"""


DTYPE_NAMES = {"bf16": "bfloat16", "bf16r": "bfloat16", "f16": "float16", "fp16": "float16", "f32": "float32", "f64": "float64"}

_ITEM = {"BOOL": 1, "U8": 1, "I8": 1, "F8_E4M3": 1, "F8_E5M2": 1, "F16": 2, "BF16": 2, "I16": 2, "U16": 2, "F32": 4, "I32": 4, "U32": 4,
         "F64": 8, "I64": 8, "U64": 8}


class BindingBase:
    """What every binding shares: the shard byte reader, and NotImplementedError for each capability a framework does not override."""
    PACKED_EXPERTS = False
    DEVICE_UPLOAD = False
    FP8_NATIVE = False
    FP8_BLOCK = False
    NATIVE_EXL3 = False
    DTYPES: tuple = ("bf16", "bf16r", "f32")

    @property
    def ops(self):
        return get_ops(self.NAME)

    def tensor(self, a, dt):
        if dt not in self.DTYPES:
            raise KeyError(dt)
        return self.ops.cast(self.ops.put(a), DTYPE_NAMES[dt])

    def hc_raw_u8(self, path, key):
        """tensor `key` of a safetensors shard as uint8 numpy, read from the file bytes (header + memmap), no framework"""
        from kyojin_core.weights.fastload import _st_header
        header, base = _st_header(path)
        dt, shape, s, e = header[key]
        raw = np.array(np.memmap(path, np.uint8, "r", offset=base + s, shape=(e - s,)))
        return raw.reshape(*shape[:-1], shape[-1] * _ITEM[dt]) if shape else raw

    def _no(self, what):
        raise NotImplementedError(f"{self.NAME} weight binding: no {what}")

    def exl3_linear(self, parts, factory):
        self._no("native EXL3 linear")

    def exl3_experts(self, per, beta, linear_beta, mm):
        self._no("native EXL3 experts")

    def fp8_block(self, u8, scale):
        self._no("fp8 block weight")

    def packed_experts(self, src, layer, n_expert, beta, linear_beta):
        self._no("packed experts")
