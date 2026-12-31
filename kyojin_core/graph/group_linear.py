"""Grouped linear `y[t, g*R + r] = sum_k x[t, g, k] * w[g*R + r, k]` as one batched product per group, over an OpTable. The one form
behind every backend's widened / prompt-row path (which rows take a fused kernel instead stays with the backend: it is a hardware choice)."""
from __future__ import annotations


def group_gemm(o, x, w, groups: int):
    """x [T, G*K], w [G*R, K] (same dtype, or a dtype pair the matmul accepts) -> [T, G*R]; the weight is read once for all T rows"""
    T, N, K = x.shape[0], w.shape[0], w.shape[1]
    xg = o.permute(x.reshape(T, groups, K), 1, 0, 2)
    wg = o.permute(w.reshape(groups, N // groups, K), 0, 2, 1)
    return o.permute(o.bmm(xg, wg), 1, 0, 2).reshape(T, N)
