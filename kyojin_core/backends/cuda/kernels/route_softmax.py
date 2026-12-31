"""Fused softmax router for decode rows (Triton, CUDA): softmax over the E expert logits, top-k (descending, ties -> lowest expert id),
optional renormalisation of the k winners (+ eps), x a float scale. One launch per call instead of torch's ~8 (float copy, softmax,
topk gather + sort, gather, sum, add, div, mul): Qwen3-MoE (qwen3-30b-a3b) decode spends ~0.57 ms per token on its 48 routers on an RTX 3090.

THE softmax select of 1..8 rows for every router port (graph/device_dense.decode_softmax). fastops_triton.route_topk (same sel / w / fp16 bits) keeps the other
row counts, scores and biases. Captured graph, E 128 top 8, 1 row, here -> there: RTX 3090 3.92 -> 4.97 us, Strix 4.12 -> 4.93 us (8 rows the same).

Not bit-identical to the torch chain (exp and sum order differ at the ulp level); gated by KL on the served model.
"""

import torch
import triton
import triton.language as tl

FIRES = {"route": 0}


@triton.jit
def _route_softmax_topk_k(L, SEL, W, W16, E, eps, scale, BE: tl.constexpr, K: tl.constexpr, NORM: tl.constexpr):
    r = tl.program_id(0)
    offs = tl.arange(0, BE)
    m = offs < E
    x = tl.load(L + r * E + offs, mask=m, other=-float("inf")).to(tl.float32)
    mx = tl.max(x, 0)
    ex = tl.where(m, tl.exp(x - mx), 0.0)
    p = ex / tl.sum(ex, 0)
    p = tl.where(p != p, 2.0, p)                    # NaN logits: rank first, as torch.topk (else no entry equals the maximum and the id is out of range)
    p = tl.where(m, p, -1.0)
    ko = tl.arange(0, K)
    sel = tl.zeros([K], dtype=tl.int64)
    w = tl.zeros([K], dtype=tl.float32)
    for i in tl.static_range(K):
        v = tl.max(p, 0)
        idx = tl.min(tl.where(p == v, offs, BE), 0)
        sel = tl.where(ko == i, idx.to(tl.int64), sel)
        w = tl.where(ko == i, v, w)
        p = tl.where(offs == idx, -2.0, p)
    w = tl.where(w > 1.5, float("nan"), w)
    if NORM:
        w = w / (tl.sum(w, 0) + eps)
    tl.store(SEL + r * K + ko, sel)
    tl.store(W + r * K + ko, w * scale)
    tl.store(W16 + r * K + ko, (w * scale).to(tl.float16))


def eligible(logits, top_k, score, bias, scale) -> bool:
    """softmax scores, no bias, a float scale, decode rows (1..8), E <= 256, k a power of two <= 16, CUDA"""
    return (score == "softmax" and bias is None and isinstance(scale, (int, float)) and torch.is_tensor(logits) and logits.is_cuda
            and logits.dim() == 2 and 1 <= logits.shape[0] <= 8 and 0 < logits.shape[1] <= 256 and 1 <= top_k <= 16 and top_k & (top_k - 1) == 0 and top_k <= logits.shape[1])


def route_softmax_topk(logits, top_k: int, norm: bool, scale: float, eps: float):
    """logits [R, E] (any float dtype) -> (sel int64 [R, k], w fp32 [R, k])"""
    R, E = logits.shape
    lg = logits.contiguous()
    sel = torch.empty(R, top_k, dtype=torch.int64, device=lg.device)
    w = torch.empty(R, top_k, dtype=torch.float32, device=lg.device)
    w16 = torch.empty(R, top_k, dtype=torch.float16, device=lg.device)
    _route_softmax_topk_k[(R,)](lg, sel, w, w16, E, float(eps), float(scale), BE=triton.next_power_of_2(E), K=top_k, NORM=bool(norm), num_warps=4)
    w._f16 = (w16, w._version)                      # twin read by exl3_kernels.half_w (stale once w is written)
    FIRES["route"] += 1
    return sel, w
