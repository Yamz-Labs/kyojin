# SPDX-License-Identifier: MIT
"""torch binding of the streaming DSA top-K (graph/tokidx_select): the library, the score chain and the kernels of backends/tokidx_stream_kernel."""
from __future__ import annotations

import torch

from kyojin_core.graph.tokidx_select import StreamSelect
from kyojin_core.graph.tokidx_plan import SAMPLE  # noqa: F401
from kyojin_core.backends.tokidx_scores import scores as _scores, tokidx_scores_torch as _scores_torch   # ONE indexer score chain (tokidx_scores)


class _Kernels:
    """the device kernels of the selection; loaded on first use (a CPU run never imports Triton)"""

    def ready(self):
        from kyojin_core.backends import key_pick
        return key_pick.lib() is not None

    def __getattr__(self, name):                       # fp16_bounds, scores, bound, candidates, pick: the native launches; collect, sample_scores: Triton
        from kyojin_core.backends import key_pick
        if hasattr(key_pick, name):
            return getattr(key_pick, name)
        from kyojin_core.backends import tokidx_stream_kernel as SK
        return getattr(SK, name)


_S = StreamSelect(torch, _Kernels(), scores=_scores, chain=_scores_torch)
topk_ids = _S.topk_ids
exact_rows = _S.exact_rows
topk_rows, pick_rows = _S.topk_rows, _S.pick_rows
_cands_torch, _bound = _S._cands_torch, _S._bound
