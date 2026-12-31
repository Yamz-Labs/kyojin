# SPDX-License-Identifier: MIT
"""MLX binding of the one stepper (`engine/stepper_ops.Stepper`): the op table and the allocator cache tuning."""
from kyojin_core.backends.mlx_batch_decode import XP
from kyojin_core.engine import stepper_ops as ops


class Stepper(ops.Stepper):
    o = XP
    cache_policy = (16384, 16 * 2 ** 30)     # LongPromptCache: from rows, limit
