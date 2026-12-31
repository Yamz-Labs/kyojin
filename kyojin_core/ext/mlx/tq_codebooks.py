# SPDX-License-Identifier: MIT
"""TurboQuant codebooks for the MLX kernels: the one table of kv/tq_codebooks.py, restricted to the 4..6 bit widths the Metal kernels implement."""
from kyojin_core.kv.tq_codebooks import CODEBOOKS as _ALL, SIGNS

CODEBOOKS = {k: v for k, v in _ALL.items() if k[1] >= 4}

__all__ = ["CODEBOOKS", "SIGNS"]
