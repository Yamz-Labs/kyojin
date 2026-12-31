"""EXL3 weights on the MLX backend, bound BY WEIGHT FORMAT: the classes of graph/ bound to MLX."""
from __future__ import annotations

from kyojin_core.graph.exl3_block import ConcatExl3, KernelBoundExl3
from kyojin_core.graph.exl3_experts import RowExperts


class Exl3MlxLinear(KernelBoundExl3):
    FRAMEWORK = "mlx"


class Exl3MlxConcat(ConcatExl3):
    FRAMEWORK = "mlx"


class Exl3MlxExperts(RowExperts):
    FRAMEWORK = "mlx"
    LINEAR = Exl3MlxLinear
