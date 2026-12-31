# SPDX-License-Identifier: MIT
"""MLX kernel objects and constructors of the pack providers (`kyojin_core.weights.pack_bind`, `pack_objects`, `array_bind`).
Binding, routing, row tables and expert stacks are written once in `kyojin_core.weights`."""
from __future__ import annotations

import mlx.core as mx
import numpy as np

from kyojin_core.backends.mlx_exl3 import Exl3MlxExperts
from kyojin_core.graph import packed_experts as PX
from kyojin_core.graph.ops import get_ops
from kyojin_core.weights.array_bind import ArrayKit
from kyojin_core.weights.pack_bind import NpGgufRowTable, NpRowTable, _Exl3MultiLinearBase, _PackWeightsBase, _QuantLinearBase
from kyojin_core.weights.pack_objects import GgufStack, PackedExpertsBase, StExpertStack


class _MlxKit(ArrayKit):
    def experts(self, w, s, mode, fac, rows, device):
        return PX.PackedExperts(mx.array(np.ascontiguousarray(w).view("<u4")), mx.array(np.ascontiguousarray(s)), mode, fac, rows)

    def row_ids(self, ids, device):
        ids = ids if isinstance(ids, mx.array) else mx.array(ids)
        return ids.reshape(-1).astype(mx.int32), ids.shape

    def pair_index(self, scales, weights, flat):
        return mx.repeat(mx.take(scales, flat, axis=0).astype(mx.int32) << 8, 8, axis=1) | mx.take(weights, flat, axis=0)

    def mxfp4_experts(self, weights, scales):
        out = PX.mxfp4_stack(self.o, weights, scales, word="<u4")
        mx.eval(*out.arrays())
        return out

    def foreign_linear(self):
        from kyojin_core.backends.mlx import _km
        return _km("foreign_linear")

    def foreign_gguf(self):
        from kyojin_core.backends.mlx import _km
        return _km("foreign_gguf")

    def exl3_stack(self, words, off, ks, suh, svh, kt, nt, cb, kt_of=None, nt_of=None):
        from kyojin_core.ext.mlx import moe as M
        return M.Stack(words, off, ks, suh, svh, kt, nt, cb, kt_of, nt_of)

    def gpu(self) -> bool:
        return bool(mx.metal.is_available() and mx.default_device().type == mx.DeviceType.gpu)

    def clear_cache(self) -> None:
        mx.clear_cache()


KIT = _MlxKit(get_ops("mlx"))
MlxRowTable, MlxGgufRowTable, MlxGgufStack = KIT.bound(NpRowTable), KIT.bound(NpGgufRowTable), KIT.bound(GgufStack)
MlxStExpertStack = StExpertStack


class MlxQuantLinear(_QuantLinearBase):
    """An MLX-native quantised linear as mlx-lm / mlx-community packs store it (nn.QuantizedLinear / QuantizedEmbedding)."""
    o = KIT.o

    def __call__(self, x):
        return mx.quantized_matmul(x, self.w, self.scales, self.biases, transpose=True, **self._kw())

    def _dequantize(self, w, scales, biases):
        return mx.dequantize(w, scales, biases, **self._kw())

    def gather_mm(self, x, idx):
        """x @ W[idx].T over a stacked [E, out, in] weight"""
        return mx.gather_qmm(x, self.w, self.scales, self.biases, rhs_indices=idx, transpose=True, **self._kw())


class MlxExl3MultiLinear(_Exl3MultiLinearBase):
    """Grouped EXL3 linear over G per-group slices (e.g. DS4.1 attn.o_a.slice.{0..G-1})."""
    o, kit = KIT.o, KIT

    def _group_kernel(self):
        from kyojin_core.ext.mlx import fused_group as FG
        return FG.Exl3MultiGroup([getattr(g, "inner", g) for g in self.groups])

    def _fq(self, x):
        from kyojin_core.backends.mlx_act_fakequant import fake_quant_fp8_ue8m0
        return fake_quant_fp8_ue8m0(x)


class MlxPackWeights(_PackWeightsBase):
    """Format-driven MLX weight provider over `WeightSource` (EXL3 / GGUF / safetensors): the kernel object constructors of `_PackWeightsBase`."""

    kit = KIT
    _make_exl3_multi = staticmethod(MlxExl3MultiLinear)
    _make_quant_linear = staticmethod(MlxQuantLinear)
    _make_exl3_moe = staticmethod(lambda stacks, n, fq_in=False: Exl3MlxExperts(stacks=stacks, n_expert=n, fq_in=fq_in))

    def _make_exl3_ud(self, stacks, n):
        return Exl3MlxExperts(stacks=stacks, n_expert=n, factory=self.exl3_factory)

    def _make_exl3_concat(self, linears):
        from kyojin_core.backends.mlx_exl3 import Exl3MlxConcat
        return Exl3MlxConcat(linears)

    def _make_q8mat(self, raw, shape):
        from kyojin_core.backends.mlx_mla import Q8Mat
        return Q8Mat.from_q8_0(raw, shape)

    def _make_exl3_linear(self, parts, out_features: int, in_features: int):
        from kyojin_core.backends.mlx_exl3 import Exl3MlxLinear
        return Exl3MlxLinear(parts, out_features, in_features, factory=self.exl3_factory)

    def _make_engram_table(self, rt, layer: int, group: list):
        from kyojin_core.backends.mlx_engram import SsdEngramTable
        return SsdEngramTable(rt, layer, group)


class PackedExperts(PackedExpertsBase):
    """hc_hybrid packed experts on the MLX grouped gather matmul"""
    o = KIT.o

    @property
    def SORT_MIN(self):
        from kyojin_core.backends.mlx_moe_experts import SORT_MIN
        return SORT_MIN

    def _qmm(self, x, w, idx, srt=False):
        return mx.gather_qmm(x, self.W[w], self.S[w], rhs_indices=idx, transpose=True, group_size=32, bits=4, mode="mxfp4", sorted_indices=srt)
