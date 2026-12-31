"""One-launch MoE router post-processing (CUDA & ROCm, capture-safe, zero host sync): fp32 logits [T, E] -> score (softmax | sigmoid | sqrtsoftplus),
(biased) top-k by k argmax passes, unbiased weights of the picks, optional renormalisation, scalar scale -> (sel int64 [T, k], w fp32 [T, k]).
Replaces the torch chain (score, add bias, topk + gatherTopK, gather, sum, div, mul: ~8 launches per MoE layer). `sel` comes out in descending score
order (torch.topk(sorted=False) is unordered; the expert sum is order-free).
BACKEND-ONLY: fastops_triton.route_topk gives the same bits here once it adds the norm in rank order, but is slower on RTX 3090 (E 128, top 8):
1 row 22.4 -> 24.9 us softmax, 27.8 -> 31.2 us sqrtsoftplus; 2048 rows 29.9 -> 32.0 us sqrtsoftplus."""
from __future__ import annotations

import torch
import triton
import triton.language as tl

from kyojin_core.backends.kda_triton import _softplus

_SCORES = {"softmax": 0, "sigmoid": 1, "sqrtsoftplus": 2}


@triton.jit
def _route_kernel(L_ptr, BIAS_ptr, SEL_ptr, W_ptr, E, scale, eps, K: tl.constexpr, BE: tl.constexpr, BK: tl.constexpr,
                  SCORE: tl.constexpr, HAS_BIAS: tl.constexpr, NORM: tl.constexpr):
    r = tl.program_id(0)
    e = tl.arange(0, BE)
    m = e < E
    l = tl.load(L_ptr + r * E + e, mask=m, other=-float("inf")).to(tl.float32)
    if SCORE == 0:
        ex = tl.exp(l - tl.max(l, axis=0))
        s = ex / tl.sum(ex, axis=0)
    elif SCORE == 1:
        s = 1.0 / (1.0 + tl.exp(-l))
    else:
        s = tl.sqrt(_softplus(l))
    sc = s
    if HAS_BIAS:
        sc = s + tl.load(BIAS_ptr + e, mask=m, other=0.0).to(tl.float32)
    sc = tl.where(m, sc, -float("inf"))
    ko = tl.arange(0, BK)
    wk = tl.zeros([BK], dtype=tl.float32)
    sk = tl.zeros([BK], dtype=tl.int64)
    tot = 0.0
    for k in tl.static_range(K):
        i = tl.argmax(sc, axis=0)
        v = tl.sum(tl.where(e == i, s, 0.0), axis=0)
        wk = tl.where(ko == k, v, wk)
        sk = tl.where(ko == k, i.to(tl.int64), sk)
        tot += v
        sc = tl.where(e == i, -float("inf"), sc)
    if NORM:
        wk = wk / (tot + eps)
    km = ko < K
    tl.store(W_ptr + r * K + ko, wk * scale, mask=km)
    tl.store(SEL_ptr + r * K + ko, sk, mask=km)


def route_ok(score, top_k, n_experts, scale, n_routers=1) -> bool:
    return (n_routers == 1 and score in _SCORES and not torch.is_tensor(scale) and 0 < top_k <= 16 and top_k <= n_experts <= 4096)


def route(logits: torch.Tensor, *, top_k: int, score: str, norm: bool, scale: float, bias=None, eps: float = 1e-20):
    T, E = logits.shape
    lg = logits.float().contiguous()
    sel = torch.empty((T, top_k), dtype=torch.int64, device=lg.device)
    w = torch.empty((T, top_k), dtype=torch.float32, device=lg.device)
    if T:
        b = bias.reshape(-1).contiguous() if bias is not None else lg
        _route_kernel[(T,)](lg, b, sel, w, E, float(scale), float(eps), K=top_k, BE=triton.next_power_of_2(E), BK=triton.next_power_of_2(top_k),
                            SCORE=_SCORES[score], HAS_BIAS=bias is not None, NORM=bool(norm), num_warps=4)
    return sel, w
