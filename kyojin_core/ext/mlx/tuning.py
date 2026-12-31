# SPDX-License-Identifier: MIT
"""Chip-keyed kernel thresholds, scaled by the GPU core count (`gpu_cores`, `fill_tgs`, `fill_min_tiles`).

`chip()`: the verify-band thresholds, keyed by the device name and core count in chip_defaults.json (a measured chip) and otherwise scaled
from the Air's measurements by the GPU core count: `nax_ks_fill` groups of 4 simdgroups the few-row NAX matmul k-splits to (5 per core, doubled up to 16 rows: the Air's old
2 / 4-way choice on its large linears, and the best split at 16-64 rows on 64 cores), `nax_ks_weights` smallest linear (weights) that takes a split (16M on
the Air, where a smaller one already keeps the cores busy; a wider GPU is harder to fill: 5120x1024 R32 161 -> 45 us on 64 cores), `mma_max` rows served by the MMA GEMV (8: one fragment tile), `dense_fused_max` (only in a measured chip entry; absent = exl3_linear.DENSE_FUSED_MAX) rows up to which a dense prefill linear runs the fused NAX matmul (Apple M5 Air: 512; above it decode + MLX matmul wins, +4-10 % whole model at 768-1024 rows on 0.8B, 4B, 9B).
`sdpa_tpc` / `sdpa_min_n` / `sdpa_min_n1` are the split-K decode attention's (sdpa_dec.py): threadgroups per core, {head dim: smallest key count} for verify rows (or one int), and
{head dim: smallest key count} for one row.
`step_regions_wide` (0/1, default 0): the compiled decode-step regions (step_regions.py) also on the served solo step and on window /
TurboQuant caches (Air M5 4B 8K / 32K: served solo plain step 23.35 / 29.64 -> 22.56 / 28.84 ms fp16, 22.94 / 25.52 -> 22.25 / 24.88 TQ6; KL vs off 0.5-1.3e-4 on 4B / 9B,
below the fp16-vs-TQ6 floor 1.7-1.9e-4, top-1 100 %, tools/sr107.py SR107_CTX=2048; a solo session then no longer matches the same session in a 2-user batch)."""
from __future__ import annotations

import json
import re
from pathlib import Path

AIR_CORES = 10            # the GPU the constants were measured on (Apple M5, 10 cores)
_chip: dict | None = None


_CORES: list = []         # [count] once read: the count never changes in a process and the ioreg fork costs ~20 ms (it ran twice per EXL3 linear bound)


def gpu_cores() -> int:
    """GPU core count: ioreg's gpu-core-count, else the Air's (read once per process)."""
    if not _CORES:
        _CORES.append(_read_gpu_cores())
    return _CORES[0]


def _read_gpu_cores() -> int:
    try:
        import subprocess
        out = subprocess.run(["ioreg", "-rc", "AGXAccelerator"], capture_output=True, text=True, timeout=5).stdout
        m = re.search(r'"gpu-core-count"\s*=\s*(\d+)', out)
        if m:
            return int(m.group(1))
    except Exception:
        pass
    return AIR_CORES


FILL_PER_CORE = 8                                                     # threadgroups per GPU core the k-split fills to


def fill_tgs(off: int = 512) -> int:
    """Threadgroups a 1-row decode GEMV k-splits to: FILL_PER_CORE per GPU core, never below the 512 the constants were measured with on the 10-core
    Air (`off` is the floor). The GEMV's bandwidth follows the threadgroup count on a wide GPU: measured there (64 cores, 4-bit,
    dependent chain) 32 threadgroups 126 GB/s, 128 345, 512 897 of a ~1000 GB/s roof."""
    return max(off, FILL_PER_CORE * gpu_cores())


def fill_min_tiles(off: int = 8) -> int:
    """16-element k tiles a warp keeps when the k-split fills: 8 on the Air's 10 cores, and it falls with the core count because the same k depth has to
    feed 5-8x more threadgroups (2 from 64 cores up; never 1, a warp with one tile cannot hide its first load)."""
    c = gpu_cores()
    return off if c <= AIR_CORES else max(2, round(off * AIR_CORES / c))


def split_ways(groups: int, fill: int, most: int, least: int = 1) -> int:
    """Simdgroups that share the 32 output columns of a few-row product and split its k: the smallest power of two that gives the GPU `fill` simdgroups
    over `groups` column blocks, between `least` and `most`."""
    ws = least
    while groups * ws < fill and 2 * ws <= most:
        ws *= 2
    return ws


def chip() -> dict:
    """Chip-keyed defaults of the verify-band thresholds (see the module doc): chip_defaults.json[device name] over the Air's values scaled by core count."""
    global _chip
    if _chip is None:
        import mlx.core as mx
        c = gpu_cores()
        r = c / AIR_CORES
        d = dict(mma_max=8, nax_ks_fill=5 * c, nax_ks_weights=int(16_000_000 / r), cores=c)
        f = Path(__file__).parent / "chip_defaults.json"
        if f.exists():
            ent = json.loads(f.read_text()).get(str(mx.device_info().get("device_name", "")), {})
            if ent.get("cores", c) == c:                                    # a measured entry holds for its own core count only
                d.update(ent)
        _chip = d
    return _chip
