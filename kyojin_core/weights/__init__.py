"""Weight loaders by canonical block name (WP B3). GGUF / EXL3 / safetensors, stored bytes, no dequantisation."""
from .source import WeightSource, open_weights
from .tensor import Tensor

__all__ = ["open_weights", "WeightSource", "Tensor"]
