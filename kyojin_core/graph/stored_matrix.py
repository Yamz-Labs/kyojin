# SPDX-License-Identifier: MIT
"""One weight matrix [n, k] kept in its stored bytes, or a stack of E of them, for every format and backend: which arrays it has and how rows are cut
and joined. A backend subclasses it with the launches that read these arrays; no array library here."""
from __future__ import annotations

from kyojin_core.graph.ops import get_ops


class StoredMatrix:
    """qs = the packed values, meta = the block scales, hi = the high bits some block formats keep apart, w = a dense matrix, w16 = a resident fp16 copy:
    one leading row per output (None: the format has none). gs = the global scale: a python float, an array of one, or with `rowgs` one per row."""
    OPS = ""                                                  # name of the array ops (graph/ops.get_ops)
    PER_ROW = ("w", "qs", "meta", "hi", "w16")
    fmt, n, k, E, rowgs = "", 0, 0, None, False
    fp16_rows = False                                         # its input is multiplied in fp16 at every row count, never rounded to int8
    w = qs = meta = hi = w16 = gs = None
    _views: dict

    @classmethod
    def of(cls, fmt: str, n: int, k: int, **parts):
        m = object.__new__(cls)
        m.fmt, m.n, m.k, m._views = fmt, n, k, {}
        m.__dict__.update(parts)
        return m

    def like(self, n: int, cut):
        """the same format over n other rows: every per-row array through `cut`; the global scale stays"""
        parts = {a: cut(v) for a in self.PER_ROW if (v := getattr(self, a)) is not None}
        return self.of(self.fmt, n, self.k, rowgs=self.rowgs, fp16_rows=self.fp16_rows, gs=cut(self.gs) if self.rowgs else self.gs, **parts)

    def span(self, lo: int, hi: int):
        """rows [lo, hi) as views (the matrix itself when they are all of them)"""
        return self if (lo, hi) == (0, self.n) else self.like(hi - lo, lambda a: a[lo:hi])

    @classmethod
    def grouped(cls, ms):
        """one matrix over the rows of same-format, same-k matrices, one after the other. None: their global scales differ and the format's launch
        applies one (a host-side scale)"""
        m0, o = ms[0], get_ops(cls.OPS)
        assert m0.qs is not None and all((m.fmt, m.k, m.E) == (m0.fmt, m0.k, None) for m in ms), "grouped: one non-dense format, one k, no expert stacks"
        gs, rowgs = m0.gs, False
        if isinstance(gs, float):
            if any(m.gs != gs for m in ms):
                return None
        elif gs is not None:
            gs, rowgs = o.concat([m.gs if m.rowgs else o.broadcast(m.gs.reshape(1), (m.n,)) for m in ms], 0), True
        parts = {a: o.concat([getattr(m, a) for m in ms], 0) for a in cls.PER_ROW if all(getattr(m, a) is not None for m in ms)}
        return cls.of(m0.fmt, sum(m.n for m in ms), m0.k, gs=gs, rowgs=rowgs, **parts)

    def arrays(self) -> list:
        return [a for a in (self.qs, self.meta, self.gs, self.w, self.w16, self.hi) if a is not None and not isinstance(a, float)]

    def nbytes(self) -> int:
        """the stored bytes (without the fp16 copy)"""
        return sum(a.nbytes for a in (self.qs, self.meta, self.gs, self.hi) if a is not None and not isinstance(a, float))
