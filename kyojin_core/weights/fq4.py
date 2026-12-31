# SPDX-License-Identifier: MIT
"""fractional_q4 packed INT4 weights (QAT), format-generic: `<name>.weight_packed` uint8 [N, K/2] (low nibble = even column,
high nibble = odd column), `<name>.weight_scale` / `<name>.weight_offset` fp16 [N, K/256], dequant
`((q + offset) * scale)` groups of 256 along K. Used by pack loaders that materialize dense 16-bit weights (e.g. external
drafters reading a `packed_quant_config.json`-style safetensors directory)."""
from __future__ import annotations

GROUP = 256


def has_fq4(raw: dict, base: str) -> bool:
    return (base + ".weight_packed") in raw and (base + ".weight_scale") in raw and (base + ".weight_offset") in raw
