"""The latent projections of the torch reference backend (mixin of TorchRef). Oracles: tests/ernie55/."""
from __future__ import annotations

import torch

from kyojin_core.graph.moe_block import LatentMoeBlocks


class TorchHcMoeOps(LatentMoeBlocks):
    def _latent_linear(self, a, m):
        return self.linear(a, weight=m)

    def _latent_ops(self, x, latent_in, latent_norm):
        def lin(a, m):                                           # stream dtype may differ from dense weights (fp16 drafter); the block returns the stream's
            y = a.to(m.dtype) @ m.T if torch.is_tensor(m) else self._latent_linear(a.to(x.dtype), m)
            return y if m is latent_in else y.to(x.dtype)
        return lin, None
