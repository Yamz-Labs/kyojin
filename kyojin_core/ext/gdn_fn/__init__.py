# SPDX-License-Identifier: MIT
"""Self-contained GDN/KDA conv1d, delta-rule, and GatedRMSNorm over `kyojin_core.ext`."""
from __future__ import annotations

import torch

from kyojin_core.ext import load_ext
from kyojin_core.graph import block_math as _BM
from kyojin_core.graph.ops import get_ops
from .conv1d import causal_conv1d_update
from .gated_delta_rule import delta_rule_sessions, gated_delta_rule_fn
from .kda_gate import kda_gate


class GatedRMSNorm:
    """`exllamav3.modules.gated_rmsnorm.GatedRMSNorm` as the recurrent mixers call it: per-head RMS norm, weight, then the gate."""

    def __init__(self, config=None, key: str = "", rms_norm_eps: float = 1e-6, out_dtype: torch.dtype | None = None, gate_activation: str = "silu"):
        self.key = key
        self.rms_norm_eps = float(rms_norm_eps)
        self.out_dtype = out_dtype or torch.float16
        self.gate_activation = gate_activation
        self.weight: torch.Tensor | None = None

    def forward(self, x: torch.Tensor, params: dict | None = None, out_dtype: torch.dtype | None = None,
                gate: torch.Tensor | None = None) -> torch.Tensor:
        sigmoid = self.gate_activation == "sigmoid"
        out_dt = out_dtype or self.out_dtype
        is_hip = bool(getattr(torch.version, "hip", None))
        D = x.shape[-1]
        w = self.weight
        if x.is_cuda and x.dtype == torch.bfloat16 and x.is_contiguous() and w is not None and gate.is_contiguous():
            if (not is_hip and D % 4 == 0 and w.dtype in (torch.float32, torch.bfloat16) and gate.dtype in (torch.bfloat16, torch.float32)
                    and out_dt in (torch.float16, torch.float32)):
                ext = load_ext()
                if hasattr(ext, "gated_rms_norm"):
                    y = torch.empty_like(x, dtype=out_dt)
                    ext.gated_rms_norm(x, w, y, gate, self.rms_norm_eps, 0.0, 1, False, int(sigmoid))
                    return y
            # one launch for a plain per-head norm (ROCm: bit-exact to the torch chain below; CUDA: the fast rounding, fp16 gate, D <= 256)
            if (w.numel() == D and gate.shape == x.shape and D & (D - 1) == 0
                    and (D >= 128 if is_hip else D <= 256 and gate.dtype == torch.float16
                         and out_dt in (torch.float16, torch.bfloat16, torch.float32))):
                from .kda_norm import gated_rmsnorm
                y = torch.empty_like(x, dtype=out_dt)
                gated_rmsnorm(x, w, y, gate, self.rms_norm_eps, silu=not sigmoid, exact=is_hip)
                return y
        o = get_ops("torch")                                    # exact fp32 fallback (ROCm / non-contiguous / fp32 rows)
        return _BM.gated_rmsnorm(o, x.float(), gate, w, self.rms_norm_eps, self.gate_activation).to(out_dt)


__all__ = ["causal_conv1d_update", "delta_rule_sessions", "gated_delta_rule_fn", "GatedRMSNorm", "kda_gate"]
