# SPDX-License-Identifier: MIT
"""torch weight binding: what the stored-format weight loaders (weights/hc_hybrid_*) need from the torch framework.
Interface: weights/binding.WeightBinding. Returned by the torch backends' weight_binding()."""
from __future__ import annotations

from kyojin_core.weights.binding import BindingBase


class TorchWeightBinding(BindingBase):
    NAME = "torch"
    DEVICE_UPLOAD = True
    FP8_NATIVE = True
    DTYPES = ("bf16", "bf16r", "f16", "fp16", "f32", "f64")

    def exl3_source(self, path):
        from kyojin_core.weights.hc_hybrid_exl3 import PackSource
        return PackSource(path, self)
