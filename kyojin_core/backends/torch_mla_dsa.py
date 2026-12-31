# SPDX-License-Identifier: MIT
"""torch side of the MLA-DSA composition (graph/mla_dsa.py): the weight GEMM, device allocation, the `attn_mla_dsa` mixin and the state."""
from __future__ import annotations

import torch

from kyojin_core.backends.torch_graph_ops import TorchOps
from kyojin_core.graph import mla_dsa as MD
from kyojin_core.graph.mla_dsa_state import DsaCache, DsaState


class TorchCacheOps(TorchOps):
    """array primitives of graph/mla_dsa_state.DsaCache on one device (tensors are mutable: copy = clone)"""
    def __init__(self, device="cpu"):
        super().__init__()
        self.device = torch.device(device)

    def zeros(self, shape, dtype, device=None): return torch.zeros(tuple(shape), dtype=dtype, device=self.device)
    def full(self, shape, value, dtype): return torch.full(tuple(shape), value, dtype=dtype, device=self.device)
    def arange(self, a, b, device=None, dtype=None): return torch.arange(a, b, dtype=dtype, device=device or self.device)
    def alias(self, x): return x
    def copy(self, x): return x.clone()


class TorchDsaOps(MD.DsaTable, TorchCacheOps):
    """the torch table of graph/mla_dsa.py; `be` supplies the weight GEMM (its kernels, row tiles and quantized weights)"""
    float32, int32, bool_ = torch.float32, torch.int32, torch.bool
    attend_tile = 256                                    # query rows per dense score tile of the exact attention

    def __init__(self, be):
        super().__init__(be.dev)
        self.be = be

    def lin(self, x, w):
        if not torch.is_tensor(w):
            return w(x) if callable(w) else self.be.linear(x, weight=w)
        dt = torch.promote_types(x.dtype, w.dtype)
        return self.be.linear(x.to(dt), weight=w.to(dt))

    def einsum(self, spec, a, b):
        dt = torch.promote_types(a.dtype, b.dtype)
        work = dt if a.is_cuda else torch.float32             # CPU: fp32 accumulate
        return torch.einsum(spec, a.to(work), b.to(work)).to(dt)


class _TorchDsaCache(DsaCache):
    ops = TorchCacheOps()          # enough to restore a snapshot; the first forward binds the backend's device table


class MlaDsaState(DsaState):
    """the engine keys snapshot / rewind on this class name (engine/state_kinds.py)"""
    _shared = {"last": -1, "cache": None}
    cache_cls = _TorchDsaCache


class TorchMlaDsa(MD.DsaBlock):
    """mix in before the reference backend class: `attn_mla_dsa` is graph/mla_dsa.DsaBlock over the torch table"""
    @property
    def dsa_ops(self):
        ops = self.__dict__.get("_dsa_ops")
        if ops is None:
            ops = self.__dict__["_dsa_ops"] = TorchDsaOps(self)
        return ops

    def _bind(self, states):
        for st in states:
            if "ops" not in st.cache.__dict__:
                st.cache.ops = self.dsa_ops

    def attn_mla_dsa(self, x, pos, *, state=None, **kw):
        self._bind((state,))
        with torch.no_grad():
            return super().attn_mla_dsa(x, pos, state=state, **kw)

    def attn_mla_dsa_batch(self, x, pos, *, states, rows: int = 1, **kw):
        if len(states) * rows > 1024:                       # Strix, 8 x 256 rows: the pooled projections measured 83.8 ms vs 79.2 ms per session
            return None
        self._bind(states)
        with torch.no_grad():
            return super().attn_mla_dsa_batch(x, pos, states=states, rows=rows, **kw)


__all__ = ["MlaDsaState", "TorchMlaDsa", "TorchDsaOps"]
