"""MLX primitives of the gated hyper-connection hybrid family (catalog: hc_gated_mix, qsa_indexer, ple_ngram). The block composition lives once
in graph/{qsa_allow,qsa_block,ple_block} (same op order and dtypes as the reference blocks of torch_ref, the spec): this file supplies the op table."""
from __future__ import annotations

from functools import partial

from kyojin_core.backends.mlx_graph_ops import MlxOps
from kyojin_core.ext.mlx import qsa_fold
from kyojin_core.graph import ple_block as _PB, qsa_allow as _QA, qsa_block as _QB
from kyojin_core.graph.hc_mix import GatedMixBlocks
from kyojin_core.graph.hc_swa_ops import KEEP_ROWS  # noqa: F401
from kyojin_core.graph.ops import get_ops

BLOCKS = {
    "hc_gated_mix": "grouped (1 + w) rmsnorm + low-rank silu/sigmoid gated stream mix (mx f32, reference op order)",
    "qsa_indexer": "block-mean top-k key indexer: rows pooled per compress block, scores relu(q . pooled).sum(heads), dense [T, S] allow mask (None while every block fits the budget)",
    "ple_ngram": "hashed n-gram row table (numpy hash) -> gated key / value mix + dilated depthwise conv over the hyper-connection streams",
}


class _HqpOps(_PB.ArrayPleOps, _QB.ArrayQsaOps, MlxOps):
    qsa_fold = qsa_fold

    def codebook(self):
        from kyojin_core.backends.mlx_pack_backend import KIT
        return KIT.codebook(None)


_OPS = _HqpOps()
DenseAllow = _QA.DenseAllow


class FixedQsaState(_QB.FixedQsaState):
    ops = get_ops("mlx")


class FixedPleState(_PB.FixedPleState):
    ops = _OPS


ple_feed = partial(_PB.ple_feed, _OPS)
ple_rows_dev = partial(_PB.ple_rows_dev, _OPS)


class HcQsaPleBlocks(GatedMixBlocks, _QB.QsaBlocks, _PB.PleBlocks):
    def mix_kit(self):
        from . import mlx_hc_metal as HM
        return HM.MixKit(self) if HM.enabled() else None

    def qsa_ops(self, x): return _OPS
    def ple_ops(self, x): return _OPS
