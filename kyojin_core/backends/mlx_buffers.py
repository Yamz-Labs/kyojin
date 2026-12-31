# SPDX-License-Identifier: MIT
"""MLX command-buffer size for serving (process-wide, read by MLX once when mlx.core is imported: call apply() before that).

MLX closes a Metal command buffer every ~50 ops by default and its eval waits once ~10 buffers are in flight. A decode step of a few thousand
launches is then ~60 buffers: the host encoder is throttled to the GPU's pace, so an eager step's async_eval returns only near the end of
the step (DS4.1 @8K: 19.9 ms of a 26.4 ms step) and the host cannot build the next step meanwhile; compiled steps pay a commit per ~50
launches. Larger buffers (100 ops / 2x that in MB) keep the encoder ahead: DS4.1 eager step async_eval 19.9 -> 8.1 ms,
Q35 compiled decode 5.85 -> 5.74 ms/token (M5 Ultra, tools/mac_dec_step.py). Much larger buffers start the GPU late (2000 ops: DS4.1 31.6 ms).
Values already in the environment win; machines under 24 GB keep them too (a large buffer keeps
the prefill temporaries of its ops alive until it completes).
Default 100 ops (was 200): DS4.1 plain 8K decode 52.8 vs 49.2 tok/s (+7%, 6 of 7 interleaved runs; 50 and 150 are not better); Q35 1K 172.3 vs 173.5 (-0.7%, noise)."""
from __future__ import annotations

import os
import sys

MIN_RAM = 24 * 2 ** 30


def _ram() -> int:
    try:
        return int(os.sysconf("SC_PAGE_SIZE")) * int(os.sysconf("SC_PHYS_PAGES"))
    except (ValueError, OSError, AttributeError):
        return 0


def apply(environ=None, ram: int | None = None) -> bool:
    env = os.environ if environ is None else environ
    ops = "100"
    if environ is None and "mlx.core" in sys.modules:
        return False
    if (ram if ram is not None else _ram()) < MIN_RAM:
        return False
    env.setdefault("MLX_MAX_OPS_PER_BUFFER", ops)
    env.setdefault("MLX_MAX_MB_PER_BUFFER", str(2 * int(ops)))
    return True
