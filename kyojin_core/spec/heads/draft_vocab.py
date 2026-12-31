"""Reduced draft head: an MTP drafter's lm_head restricted to the first N vocabulary rows.

The drafter only proposes; the trunk verifies every draft on its full head, so the generated text is unchanged by construction. A
draft whose argmax would be an id >= N can no longer be proposed (one acceptance lost, never a different token). Per draft token the
head GEMV reads N / out_features of the head's bytes (Q27: the K5 head is 65 % of a depth-3 draft round on the RTX 3090).

EXL3 only: the head's output Hadamard works on 128-row blocks, so the first N rows (N a multiple of 256: the 1-2 row int8 GEMV needs
n % 256 == 0) are a self-contained EXL3 linear: trellis[:, :N / 16], svh[:N], suh / mcg / mul1 shared. The sub-head is a new core
Tensor with its own name and meta "draft_of" = the full head. CUDA (backends/exl3_kernels.DraftView):
no copy, the 1-2 row int8 GEMV reads the full head's tiles in place through a strided view (0 extra VRAM). Elsewhere the backend binds
those rows as their own weight (N / out_features of the head in VRAM: Q27 K5 head 795 MB, 98304 rows = 315 MB). V1: EXL3_DRAFT_VOCAB.

Default: N = 98304 (V1's EXL3_DRAFT_VOCAB) where the cut is read in place, a CUDA build with the zero-copy view (no VRAM,
no fit change), and on a unified-memory GPU build (caps.draft_head_copy: ROCm iGPU binds the rows as their own weight, N / out_rows
of the head, 126 MB for Q35's 248K x 2048 K5 head; gfx1151 Q35 spec ABBA +2..+14 % tok/s, tau unchanged); off elsewhere (CPU). Any non-EXL3 head,
or N >= vocab: the full head, unchanged. RTX Q27 8K spec ABAB: +7.4 % prose, +7.3 % code; logits bitwise at 1-2 rows."""
from __future__ import annotations

from kyojin_core.backends.fmt_kind import is_exl3
from kyojin_core.weights.tensor import Tensor

ALIGN = 256
DEFAULT_N = 98304


def _default_n() -> int:
    """the row count of the reduced head: DEFAULT_N where the reduced head costs no VRAM (CUDA, zero-copy view) or memory is
    unified (caps.draft_head_copy: the rows are bound as their own copy of the head), else 0"""
    try:
        from kyojin_core.backends import caps
        c = caps.current()
        if c.draft_head_copy:
            return DEFAULT_N
        if not c.draft_view:
            return 0
        return DEFAULT_N
    except Exception:                                      # noqa: BLE001 - no torch / no kernels module: the full head
        return 0


def draft_rows(vocab: int, out_rows: int) -> int:
    """the row count of the reduced head, aligned down to 256; 0 = off (no zero-copy view here, or not smaller than the real vocab)"""
    n = _default_n() // ALIGN * ALIGN
    return n if 0 < n < min(int(vocab), int(out_rows)) else 0


def cut_rows(vocab: int) -> int:
    """the rows a draft reads of a quantized copy of the head, by a view (no memory on any card): half the vocabulary and at least DEFAULT_N; 0 = all.
    A tokenizer numbers its tokens by how often they come, so the second half is rare: of a 262144-token one 3.0-3.8 % of English and code and
    4.9 % of French text lies past half, 5.2-5.5 % and 11.0 % past DEFAULT_N, which costs more accepted drafts than the rows it saves"""
    n = max(DEFAULT_N, int(vocab) // 2) // ALIGN * ALIGN
    return n if n < int(vocab) else 0


def _rows_part(p: Tensor, axis: int, n_out: int, n: int) -> Tensor:
    """part `p` whose dim `axis` spans the head's output rows (n_out of them; trellis tiles hold 16 rows each), cut to the first n rows.
    The stored view is uint8 [*shape[:-1], row_bytes]: an axis before the last cuts the view's same axis, the last axis cuts bytes."""
    per = n_out // int(p.shape[axis])                      # output rows per index on that axis (trellis 16, svh 1)
    k = n // per
    shape = tuple(int(s) for s in p.shape)
    new = shape[:axis] + (k,) + shape[axis + 1:]
    if axis == len(shape) - 1:
        row_bytes = p.nbytes // max(1, _prod(shape[:-1])) // shape[-1]     # bytes per element of the last axis
        view = lambda: p.view()[..., :k * row_bytes]
    else:
        sl = (slice(None),) * axis + (slice(0, k),)
        view = lambda: p.view()[sl]
    return Tensor(f"{p.name}#rows{n}", p.native, p.fmt, new, p.nbytes * k // shape[axis], view, meta=dict(p.meta))


def _prod(xs) -> int:
    r = 1
    for x in xs:
        r *= int(x)
    return r


def draft_head(weight, vocab: int):
    """(head weight, vocab) for the drafter's lm_head: the first N rows of an EXL3 head where the reduced head applies, else
    (weight, vocab) unchanged."""
    if not is_exl3(weight) or not isinstance(weight, Tensor):
        return weight, vocab
    parts = weight.parts or {}
    tr, sv = parts.get("trellis"), parts.get("svh")
    out_rows = int(weight.shape[0]) if weight.shape else 0
    n = draft_rows(vocab, out_rows)
    if not n or tr is None or sv is None or len(tr.shape) != 3 or int(tr.shape[1]) * 16 != out_rows or tuple(sv.shape) != (out_rows,):
        return weight, vocab
    sub = dict(parts, trellis=_rows_part(tr, 1, out_rows, n), svh=_rows_part(sv, 0, out_rows, n))
    shape = (n,) + tuple(int(s) for s in weight.shape[1:])
    return Tensor(f"{weight.name}#draft{n}", weight.native, weight.fmt, shape, weight.nbytes * n // out_rows,
                  parts=sub, meta=dict(weight.meta, draft_rows=n, draft_of=weight)), n
