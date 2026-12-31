"""Host token-tail bookkeeping of the PLE n-gram step, shared by the MLX and torch / CUDA backends and the engine prefetch (pure numpy)."""
from __future__ import annotations

import numpy as np

KEEP_ROWS = 8      # most rows of one verify step: the PLE tails and the QSA ring keep this many extra rows so a partial rewind needs no replay


def ple_tail(prev, tok, ctx: int, eos: int):
    """host token tail of a PLE step: (hist = ctx context ids (eos-padded) + the new ids, kept tail of hist incl. KEEP_ROWS extra rows)"""
    tok = np.asarray(tok, dtype=np.int64).reshape(-1)
    p = np.asarray(() if prev is None else prev, dtype=np.int64).reshape(-1)[-ctx:] if ctx else tok[:0]
    hist = np.concatenate([np.full(max(0, ctx - p.size), int(eos), dtype=np.int64), p, tok])
    spare = max(KEEP_ROWS, tok.size) if tok.size <= 64 else KEEP_ROWS            # a wide verify step can drop any of its rows; a prompt chunk is never cut
    return hist, (hist[-(ctx + spare):].copy() if ctx else hist[:0])
