"""Backend-neutral sparse-indexer dispatch policy (zero framework imports).

Captures the SP18 universal invariant (commit `145d5379f`):
any decode or speculative-verify pass with ``1 <= rows <= VERIFY_MAX_ROWS``
MUST use the decode ``score_rows + fused topk`` path, never prefill ``argsort``.
"""

from __future__ import annotations

VERIFY_MAX_ROWS = 8


def choose_indexer_path(
    rows: int,
    n_keys: int,
    topk: int,
    *,
    is_cand_src: bool = False,
    uses_cand: bool = False,
    has_cand_ids: bool = False,
    sel_multi_min: int = 65536,
) -> str:
    """Choose one of ``"short_ctx"``, ``"decode_row"``, ``"verify_rows"``, or ``"prefill_flat"``.

    Invariant (SP18):
    - ``n_keys <= 0`` or ``n_keys <= topk`` -> ``"short_ctx"`` (no sparse selection needed).
    - ``rows <= 1`` -> ``"decode_row"``.
    - ``2 <= rows <= VERIFY_MAX_ROWS`` -> ``"verify_rows"`` (always fused decode path,
      regardless of `n_keys`, `sel_multi_min`, or candidate-mask flags).
    - ``rows > VERIFY_MAX_ROWS`` -> ``"prefill_flat"``.
    """
    _ = (is_cand_src, uses_cand, has_cand_ids, sel_multi_min)
    t = int(rows)
    n = int(n_keys)
    k = int(topk)

    if n <= 0 or n <= k:
        return "short_ctx"
    if t <= 1:
        return "decode_row"
    if t <= VERIFY_MAX_ROWS:
        return "verify_rows"
    return "prefill_flat"
