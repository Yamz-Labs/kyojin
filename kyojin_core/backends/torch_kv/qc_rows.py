# SPDX-License-Identifier: MIT
"""The framework hooks of selected-row attention over the packed store: SDPA and its causal bias.
Codec, selection, the prefill launch choice and the attention itself are written once in kyojin_core.kv.qc_rows."""
from __future__ import annotations

from kyojin_core.backends.torch_sdpa_prefill import causal_bias, gqa_sdpa  # noqa: F401  (causal_bias: a hook of kv/qc_rows)


def sdpa_gqa(q, k, v, mask, scale, groups: int):
    """SDPA with K / V on the n_kv heads (q on n_head = groups * n_kv), no repeated K / V (backends/torch_sdpa_prefill.gqa_sdpa)"""
    return gqa_sdpa(q, k, v, mask, scale)
