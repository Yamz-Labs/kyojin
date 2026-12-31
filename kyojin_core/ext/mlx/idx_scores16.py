# SPDX-License-Identifier: MIT
"""DSA / k-pool indexer scores of a prompt chunk with an fp16 matmul: score[t, p] = sum_h relu(iq[t, h] . pk[p] * d^-1/2) * w[t, h].
The stock form multiplies in fp32 (16-20 TF/s on the Mac GPU) and re-reads a [T, H, P] fp32 temporary; here the products come from ONE fp16 matmul (fp32 accumulate inside the GEMM,
fp16 output = half the temporary) and one reduction kernel sums relu * w over the heads in fp32 (thread = (row, 4 pools), coalesced over P). Selection-grade precision only (fp16 rounding of
the products, ~1e-3 relative): the top-k sets are what the attention reads, so the numerics gate is the set overlap with the fp32 scores (tools/bench_attn_mac_dsa_idx_pf.py).
Always on for prompt chunks (the stock fp32 scores remain for decode rows)."""
from __future__ import annotations


import mlx.core as mx
from . import kernels as KN

_SRC = r"""
    const int H = dims[0], P = dims[1];
    const uint p4 = thread_position_in_grid.x, t = thread_position_in_grid.y;
    if (p4 * 4 >= uint(P)) return;
    const device half* sp = s + ulong(t) * H * P + p4 * 4;
    float4 acc = float4(0.0f);
    for (int h = 0; h < H; ++h) {
        const float4 v = float4(*((const device half4*)(sp + ulong(h) * P)));
        acc += max(v * C, 0.0f) * w[t * H + h];
    }
    *((device float4*)(out + ulong(t) * P + p4 * 4)) = acc;
"""


def supported(iq, pk) -> bool:
    return mx.default_device() == mx.gpu and iq.ndim == 3 and pk.ndim == 2 and iq.shape[2] == pk.shape[1]


def scores(iq, pk, wt, d: int, c: float | None = None):
    """iq [T, H, d] f32/f16, pk [P, d], wt [T, H] f32 -> [T, P] f32 (P % 4 == 0)"""
    T, H, D = iq.shape
    P0 = pk.shape[0]
    if P0 % 4:
        pk = mx.concatenate([pk, mx.zeros((4 - P0 % 4, pk.shape[1]), dtype=pk.dtype)], axis=0)       # the reduce kernel is 4 pools per thread; padded pools are sliced off
    P = pk.shape[0]
    s = (iq.astype(mx.float16).reshape(T * H, D) @ pk.astype(mx.float16).T).reshape(T, H, P)
    c = float(d) ** -0.5 if c is None else float(c)                          # d^-1/2 for the GLM form; 1.0 where the scale is folded into w (foreign kpool form)
    k = KN._kern(("k", c), f"kyojin_idx_scores16_{abs(hash(c)) % 10**8}", "s w dims", "out", lambda: _SRC.replace("* C,", f"* {c!r}f,"), "")
    return k(inputs=[s, wt.astype(mx.float32), mx.array([H, P], dtype=mx.int32)], grid=(P // 4, T, 1), threadgroup=(64, 1, 1), output_shapes=[(T, P)], output_dtypes=[mx.float32])[0][:, :P0]
