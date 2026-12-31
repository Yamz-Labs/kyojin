# SPDX-License-Identifier: MIT
"""The geometry the hand-written Metal sources are written for. Nothing is a model name. Which of the fused paths cover a config.json:
`python tools/mlx_geometry_report.py CONFIG.json`."""
from __future__ import annotations


class KERNEL:
    """Geometry the hand-written Metal sources are written for. One place per number; the gates in the kernel modules read these."""
    HC = 4                                # hyper-connection streams (mix kernels, decode block fusion)
    MIXES = 24                            # (2 + HC) * HC
    HEAD_DIM = 512                        # attention head width of the rope / kv / fq / wo_a kernels
    ROPE_DIMS = 64
    O_GROUPS = 8                          # wo_a groups
    IDX_HEADS = 32                        # indexer heads of the fused score kernel
    IDX_DIM = 128
    HIDDEN_MULT = 128                     # hidden % 128 (Hadamard / rope tiles)
    STAGE_MIN_HIDDEN = 4096               # suglue.stage_ok
    PF_NORM_HIDDEN = 5120                 # pf_glue.pre_norm_fq: one 1024-thread row, 4 lanes per thread over hidden = 5120 (written for exactly this width)
