# SPDX-License-Identifier: MIT
"""Shared dense linear product on token rows (MLX): y [R, N] = x [R, K] @ w [N, K].T for a stored [N, K] dense weight.

Operand order (the NT gemm of the DSA indexer, 3ab702867, generalized to every dense linear): MLX's matmul on
`x @ w.T` (w is a transposed view) falls off a cliff above 64 rows -- K=3072 N=8192 fp16 0.265 ms at R=64, 0.660 ms at
R=65 (2.5x for 1 % more rows), 0.557 ms at R=100 -- while the same product with the stored [N, K] weight on the left and
x.T on the right (both operands row-major along K: the NT form) stays flat (0.26-0.32 ms at R=65..200, 1.5-2.5x faster).

Bit-identical: `x @ w.T == (w @ x.T).T` on the GPU for R > ROWS and N >= COLS (mx.array_equal, maxabs 0.0, fp16 / bf16 /
fp32, shapes x R in 65..200). Below ROWS the two forms differ in rounding (different kernels), and for a tiny output
size (< COLS columns) the NT and the stock product pick different kernels too (measured: N 4 / 8 / 12 differ, N >= 16
identical, any K, R 65..200; the COLS floor keeps a cushion), so those shapes keep the stock product. The result is contiguous like the stock product:
the transpose view of the NT product carries a column-major layout and kernels fed that view take another path
(measured: the gdn fused kernel gave different bits on a strided input of the same values).
MLX runs `x @ w.T` in steps of 512 rows, so near a multiple of 512 it has no idle rows and wins (fp16 us, stock / NT: 5120x17408 R=512 999 / 1030, R=1024 1859 / 2003,
R=8192 14843 / 15574; 5120x5120 R=512 306 / 358; R=768 574 / 481): `stock_rows`, 16-bit weights only (fp32 R=512 186 / 137).
Any pack / quant kind whose batched rows reach a dense 16-bit or fp32 weight takes this: it is the one implementation
called by MLXBackend.linear / lm_head and ForeignLinear's decoded-fp16 product."""
from __future__ import annotations

ROWS = 64          # first row count where MLX's transposed-weight matmul takes its slow path; > ROWS switches to NT
COLS = 64          # output columns floor: below it the two operand orders run different kernels (bits differ)


def stock_rows(rows: int) -> bool:
    """`x @ w.T` leaves at most 1 / 12 of its last 512-row step idle"""
    return -rows % 512 * 12 <= rows


def nt_ok(x, w) -> bool:
    """The operand contract of the NT product: GPU, 2-D x [R > ROWS, K], w [N >= COLS, K] same dtype (x already cast), not a row count the stock product wins."""
    import mlx.core as mx
    return (x.ndim == 2 and w.ndim == 2 and x.shape[0] > ROWS and w.shape[0] >= COLS and x.dtype == w.dtype
            and not (w.dtype.size == 2 and stock_rows(x.shape[0])) and mx.default_device() == mx.gpu)


def nt(x, w):
    """(w @ x.T).T, contiguous (same layout as the stock product)."""
    import mlx.core as mx
    return mx.contiguous((w @ x.T).T)


def mm(x, w):
    """x [R, K] @ w [N, K].T (same dtype): NT operand order for R > ROWS (away from the multiples of 512), else x @ w.T."""
    if nt_ok(x, w):
        return nt(x, w)
    return x @ w.T
