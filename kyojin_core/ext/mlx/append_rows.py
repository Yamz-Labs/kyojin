"""The new key / value rows of N sessions (one each, or the M rows of a verify pass) into their own buffers, all of them in ONE launch that writes in place.

A functional slice update at a traced position is two launches (its offset, then the copy) behind each other per buffer: 24 serial stages per attention layer
of 8 sessions. Here each buffer is bound once and the kernel writes the row. The buffers are inputs of the launch, so the framework does not order a reader
behind it: `q`, which every reader of the new rows binds, is copied through the launch and carries the order; on the way it can take the order the attention reads it in (heads). The rows are read through their strides: slices
of one q | k | v product are not copied first. The caller owns the buffers (kv/own_rows)."""
from __future__ import annotations

import mlx.core as mx

from . import kernels as KN

BUFFERS = 31                                    # buffer arguments of one launch
STRIDED = 2                                     # up to so many sources are read through their strides (an argument each); more are bound contiguous


def slots(n_src: int) -> int:
    """most sessions of one launch of n_src rows each (positions, q in, q out, the sources and their strides take the other arguments)"""
    return (BUFFERS - 3 - n_src * (2 if n_src <= STRIDED else 1)) // n_src


def _source(n_src: int, n: int) -> str:
    out = ["const uint i = thread_position_in_grid.x, r = thread_position_in_grid.y, s = r / M;\nconst ulong p = ulong(at[r]);\nif (i < QN) qo[HEADS ? (ulong(s * HEADS + i / QD) * M + r % M) * QD + i % QD : ulong(r) * QN + i] = q[ulong(r) * QN + i];\n"]
    for s in range(n_src):
        src = f"long(r) * x{s}_strides[0] + long(i) * x{s}_strides[1]" if n_src <= STRIDED else f"ulong(r) * (A{s} * B{s}) + i"
        out.append(f"if (i < A{s} * B{s} && p < C{s}) {{\n  const ulong to = (ulong(i / B{s}) * C{s} + p) * B{s} + i % B{s};\n  const T{s} x = T{s}(float(x{s}[{src}]));\n  switch (s) {{\n")
        out += [f"    case {j}: const_cast<device T{s}*>(b{s}_{j})[to] = x; break;\n" for j in range(n)]
        out.append("  }\n}\n")
    return "".join(out)


def append_rows(rows: list, bufs: list, axes: list, at: mx.array, q: mx.array, heads: int = 0) -> mx.array:
    """rows[s] [N * M, ...], M rows of session 0, then of session 1, ..: row i -> row at[i] along axes[s] of bufs[s][i // M], in place. -> q [N * M, ...], after the writes
    (heads: q [N * M, heads * d] comes back as [N, heads, M, d])"""
    n, m, R = len(bufs[0]), len(rows), q.shape[0]
    assert n <= slots(m) and R % n == 0 and at.size == R
    tmpl, width = [("M", R // n), ("QN", q.size // R), ("HEADS", heads), ("QD", q.size // R // max(1, heads))], q.size // R
    for s, (bs, ax) in enumerate(zip(bufs, axes)):
        shape, a, b = bs[0].shape, 1, 1
        for d in shape[:ax]:
            a *= d
        for d in shape[ax + 1:]:
            b *= d
        assert rows[s].size == R * a * b and all(x.shape == shape and x.dtype == bs[0].dtype for x in bs)
        tmpl += [(f"A{s}", a), (f"B{s}", b), (f"C{s}", shape[ax]), (f"T{s}", bs[0].dtype)]
        width = max(width, a * b)
    names = ["at", "q"] + [f"x{s}" for s in range(m)] + [f"b{s}_{j}" for s in range(m) for j in range(n)]
    k = KN._kern(("append_rows", m, n), f"kyojin_append_rows_{m}_{n}", names, ["qo"], lambda: _source(m, n), "", ensure_row_contiguous=False)
    rows = [x if x.ndim == 2 else x.reshape(R, -1) for x in rows] if m <= STRIDED else [mx.contiguous(x) for x in rows]
    return k(inputs=[mx.contiguous(at.astype(mx.int32)), mx.contiguous(q), *rows, *(x for bs in bufs for x in bs)], template=tmpl, grid=(width, R, 1), threadgroup=(min(width, 256), 1, 1),
             output_shapes=[(n, heads, R // n, q.size // R // heads) if heads else q.shape], output_dtypes=[q.dtype])[0]
