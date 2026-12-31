"""Many prompt rows of a grouped-query attention over a dense key range, causal or sliding window, in one flash kernel (CUDA + ROCm).

One program = BM consecutive rows of one head. Its keys are three runs: the tiles that some row no longer sees (low edge of the window), the tiles every
row sees (no mask, no bound), the tiles some row does not see yet (causal edge). No score matrix is stored: the cost is rows x window, whatever the chunk.
fp16 / bf16 dots, fp32 scores, softmax and sums."""
from __future__ import annotations

import torch
import triton
import triton.language as tl

from kyojin_core.backends.triton_row_ops import softmax_step
from kyojin_core.kv import dense_plan as DP
from kyojin_core.kv.packed_plan import pow2_ceil


@triton.jit
def _run(q, acc, m, l, K, V, sk, sv, lo, hi, end, pos, W, scale, D: tl.constexpr, PAD: tl.constexpr, BN: tl.constexpr, MASKED: tl.constexpr):
    """fold the key tiles [lo, hi); MASKED: every (row, key) pair is tested, keys from `end` on are not read"""
    d = tl.arange(0, PAD)
    for j in range(lo, hi, BN):
        n = j + tl.arange(0, BN)
        n64 = n.to(tl.int64)
        if MASKED:
            k = tl.load(K + n64[None, :] * sk + d[:, None], mask=(n[None, :] < end) & (d[:, None] < D), other=0.0)
        elif PAD > D:
            k = tl.load(K + n64[None, :] * sk + d[:, None], mask=d[:, None] < D, other=0.0)
        else:
            k = tl.load(K + n64[None, :] * sk + d[:, None])
        sc = tl.dot(q, k) * scale
        if MASKED:
            sc = tl.where((n[None, :] < end) & (n[None, :] <= pos[:, None]) & (n[None, :] > pos[:, None] - W), sc, -float("inf"))
        m, l, alpha, p = softmax_step(m, l, sc, True)
        if MASKED:
            v = tl.load(V + n64[:, None] * sv + d[None, :], mask=(n[:, None] < end) & (d[None, :] < D), other=0.0)
        elif PAD > D:
            v = tl.load(V + n64[:, None] * sv + d[None, :], mask=d[None, :] < D, other=0.0)
        else:
            v = tl.load(V + n64[:, None] * sv + d[None, :])
        acc = acc * alpha[:, None] + tl.dot(p.to(v.dtype), v)
    return acc, m, l


@triton.jit
def _gqa_prefill_kernel(Q, K, V, O, qt, qh, kn, kh, vn, vh, ot, oh, scale, T, N, W, GROUP,
                        D: tl.constexpr, PAD: tl.constexpr, BM: tl.constexpr, BN: tl.constexpr, HEADS_FIRST: tl.constexpr):
    r0 = tl.program_id(1 if HEADS_FIRST else 0) * BM
    h = tl.program_id(0 if HEADS_FIRST else 1)
    g = (h // GROUP).to(tl.int64)
    r = r0 + tl.arange(0, BM)
    d = tl.arange(0, PAD)
    live = (r[:, None] < T) & (d[None, :] < D)
    r64 = r.to(tl.int64)
    q = tl.load(Q + r64[:, None] * qt + h.to(tl.int64) * qh + d[None, :], mask=live, other=0.0)
    m = tl.full([BM], -float("inf"), tl.float32)
    l = tl.zeros([BM], tl.float32)
    acc = tl.zeros([BM, PAD], tl.float32)
    first = N - T + r0                                               # the key of the block's first row; rows past T keep the masks of a longer chunk
    pos = N - T + r
    end = tl.minimum(first + BM, N)
    lo = tl.maximum(first - W + 1, 0)
    a = lo + tl.cdiv(tl.maximum(first + BM - W, 0) - lo, BN) * BN    # from here on no row has dropped the key
    b = tl.maximum(lo + (first + 1 - lo) // BN * BN, a)              # up to here every row sees it
    Kg, Vg = K + g * kh, V + g * vh
    acc, m, l = _run(q, acc, m, l, Kg, Vg, kn, vn, lo, tl.minimum(a, end), end, pos, W, scale, D, PAD, BN, True)
    acc, m, l = _run(q, acc, m, l, Kg, Vg, kn, vn, a, b, end, pos, W, scale, D, PAD, BN, False)
    acc, m, l = _run(q, acc, m, l, Kg, Vg, kn, vn, b, end, end, pos, W, scale, D, PAD, BN, True)
    y = acc / tl.where(l > 0, l, 1.0)[:, None]
    tl.store(O + r64[:, None] * ot + h.to(tl.int64) * oh + d[None, :], y.to(O.dtype.element_ty), mask=live)


_FIT: dict = {}                                                      # (device, shape) -> tiles that launched
_HIP = bool(torch.version.hip)


def tiles(pad: int):
    """(rows, keys, warps, stages) per program. Sweep at 512 - 8192 rows, window 512 - 2048 and causal, 24 - 64 heads (RTX 3090 | gfx1151): head_dim 128
    8192 rows x window 2048: 2.7 ms at (128, 32, 4, 2), 3.2 - 5.4 the others | 12.0 at (64, 32, 4, 2), 12.6 at (128, 64, 8, 2); head_dim 256: 6.9 at
    (64, 64, 8, 1), 7.5 at (64, 32, 4, 2)"""
    if _HIP:
        return (64, 32, 4, 2) if pad <= 128 else (128, 32, 8, 2) if pad <= 256 else (32, 16, 4, 2)
    return (128, 32, 4, 2) if pad <= 128 else (64, 64, 8, 1) if pad <= 256 else (32, 32, 4, 2)


def _smaller(bm, bn, warps, stages):
    return (bm, bn, warps, 1) if stages > 1 else (bm, bn // 2, warps, 1) if bn > 16 else (bm // 2, bn, warps, 1) if bm > 16 else None


def covers(q, K, V) -> bool:
    return (DP.bind("THD NGD NGD", q, K, V) is not None and q.shape[1] % K.shape[1] == 0 and q.is_cuda and DP.floats(q, K, V, of=("float16", "bfloat16"))
            and all(x.stride(2) == 1 for x in (q, K, V)))


def prefill(q, K, V, scale: float, window: int = 0, tile=None):
    """q [T, H, D], K / V [N, H_kv, D] (any row and head strides): the last query sits on the last key -> [T, H, D] in the dtype of q.
    window: each row sees its last `window` keys (0 = all).
    ROCm launches the heads of a row block one after the other: heads of one key head read the same tiles while the shared cache of the APU holds them
    (window 512, 8192 rows: 12.8 -> 4.0 ms); on CUDA rows first is 0 - 13 % faster."""
    (T, H, D), (N, G, _) = q.shape, K.shape
    pad = max(16, pow2_ceil(D))
    y = torch.empty_like(q, memory_format=torch.contiguous_format)

    def launch(bm, bn, warps, stages):
        _gqa_prefill_kernel[(H, triton.cdiv(T, bm)) if _HIP else (triton.cdiv(T, bm), H)](
            q, K, V, y, q.stride(0), q.stride(1), K.stride(0), K.stride(1), V.stride(0), V.stride(1), y.stride(0), y.stride(1),
            float(scale) * 1.4426950408889634, T, N, int(window) or N + T, H // G, D=D, PAD=pad, BM=bm, BN=bn, HEADS_FIRST=_HIP, num_warps=warps, num_stages=stages)
        return y
    if tile:
        return launch(*tile)
    return DP.launch_fit(_FIT, (str(q.device), D, q.dtype), tiles(pad), _smaller, launch)
