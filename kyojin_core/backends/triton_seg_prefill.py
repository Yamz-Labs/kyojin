"""Many-row prefill kernel for the shared-KV row attention (triton_attn_rows.attn_rows, one key set): absorbed MLA over a latent K = V cache,
sliding window or causal, optional rope columns and sink. Config values only (window / ranges, latent dim, rope dim, heads); no model name.

attn_rows runs a long prefill through the split-K decode kernel: one row x 16 heads per program, every program re-reads its whole key range,
then a merge pass over fp32 partials [T, H, S, dv]. Here a program owns TT consecutive rows x BH heads (tile row m = r * BH + h: all heads share
the one KV head) and loops once over the union of its rows' ranges ([min lo, max hi): window W -> W + TT - 1 keys), each row masked by its own
[lo, hi). Online softmax in fp32 per tile row (p relative to the running key max, as triton_attn_rows); the sink joins the sum at the end in fp32
(as the split-K merge); the output is written directly (no partials, no merge). Same maths and roundings as _seg_kernel: fp16 (or bf16) dots, scores / softmax / accumulator fp32, p rounded to the
key dtype for the p . V dot. q may be fp32 (cast in the kernel) and the output takes q's dtype, so fp32 streams skip the cast round trip.

Hook: attn_rows sends T >= 64 rows of a single key set here (fewer rows: the split-K path). Rows under a key mask (attn_kernels.select_attend) come at
any count: no row tile is assumed full (rows past T are masked on every load and store).
Tiles (gfx1151 sweep, latent 512 + rope 64, 64 heads, window 512: 8 x 8 / 8 warps 12.4 ms vs 36.3 one-row split-K, 23.0 multi-row split-K):
Rows per tile 8, 8 heads, 32 keys, 128 q / key columns per dot, 8 warps. A launch refused with Triton OutOfResources (e.g. 8 x 8 x 32 tiles at latent 512 need 108 KB of shared memory on sm_86,
limit 99 KB) steps the tiles down (fit_ladder: BN, then BD, then rows x heads) and remembers the config that launched, per device and shape."""
from __future__ import annotations

import torch
import triton
import triton.language as tl

from kyojin_core.backends import caps
from kyojin_core.backends.common import make_min_rows_flag
from kyojin_core.backends.triton_row_ops import fold, qk, sink_join
from kyojin_core.kv import dense_plan as DP


@triton.jit
def _seg_pf_kernel(Q, K, LO, HI, SINK, MASK, O, sq_t, sq_h, sk, sm, so_t, so_h, scale, T,
                   TT: tl.constexpr, BH: tl.constexpr, DA: tl.constexpr, DR: tl.constexpr, BN: tl.constexpr, BD: tl.constexpr,
                   HAS_SINK: tl.constexpr, HAS_MASK: tl.constexpr, SPLIT: tl.constexpr):
    tb = tl.program_id(0)
    hb = tl.program_id(1)
    mi = tl.arange(0, TT * BH)
    t = tb * TT + mi // BH
    hh = hb * BH + mi % BH
    vm = t < T
    lov = tl.load(LO + t, mask=vm, other=0)
    hiv = tl.load(HI + t, mask=vm, other=0)
    gs = tl.min(tl.where(vm, lov, 2147483647), 0)
    ge = tl.max(hiv, 0)
    t64 = t.to(tl.int64)                                             # int64 pointer offsets: rows x row stride overflows int32 from ~46K rows
    qb = Q + t64[:, None] * sq_t + hh[:, None] * sq_h
    m = tl.full([TT * BH], float("-inf"), tl.float32)
    l = tl.zeros([TT * BH], tl.float32)
    acc = tl.zeros([TT * BH, DA], tl.float32)
    for j in range(gs, ge, BN):
        kk = j + tl.arange(0, BN)
        kl = kk < ge
        k64 = kk.to(tl.int64)
        # q / key tiles by BD columns (q re-read from L1 / L2: fewer live registers)
        sc = qk(qb, K, k64, kl, sk, tl.zeros([TT * BH, BN], tl.float32), vm[:, None], K, 0, DA, DR, BD, False, False)
        km = (kk[None, :] >= lov[:, None]) & (kk[None, :] < hiv[:, None]) & kl[None, :]
        if HAS_MASK:                                                 # per-row key selection (e.g. a sparse indexer's allow mask), AND-ed with [lo, hi)
            km = km & (tl.load(MASK + t64[:, None] * sm + k64[None, :], mask=km, other=0) != 0)
        v = tl.load(K + k64[:, None] * sk + tl.arange(0, DA)[None, :], mask=kl[:, None], other=0.0)
        m, l, acc = fold(m, l, acc, tl.where(km, sc * scale, float("-inf")), v, False, SPLIT)
    if HAS_SINK:                     # the sink joins at the end in fp32, as _merge_kernel: p stays relative to the key max (no fp16 underflow)
        m, l, f = sink_join(m, l, tl.load(SINK + hh).to(tl.float32))   # -inf sink on a row with no visible key: zeros, not NaN
        acc = acc * f[:, None]
    out = acc / tl.where(l > 0, l, 1.0)[:, None]
    tl.store(O + t64[:, None] * so_t + hh[:, None] * so_h + tl.arange(0, DA)[None, :], out.to(O.dtype.element_ty), mask=vm[:, None])


enabled = make_min_rows_flag(64)


def cfg(H: int):
    """(TT, BH, BN, WARPS): powers of two, BH divides H, TT * BH >= 16 (the tile-row count of tl.dot)"""
    tt, bh = 8, 8
    while bh > 1 and H % bh:
        bh //= 2
    tt = max(tt, 16 // bh)
    return tt, bh, 32, 8


def bd_of(da: int) -> int:
    return min(da, 128)


def fit_ladder(tt: int, bh: int, bn: int, bd: int, da: int):
    """the next smaller tiles after an OutOfResources launch, or None: BN halves down to 16, then BD down to 16 (still dividing da), then the
    tile rows TT * BH down to 16 (TT first; BH halving keeps it a divisor of H)"""
    if bn > 16:
        return tt, bh, bn // 2, bd
    if bd > 16 and da % (bd // 2) == 0:
        return tt, bh, bn, bd // 2
    if tt * bh > 16:
        return (tt // 2, bh, bn, bd) if tt > 1 and (tt // 2) * bh >= 16 else (tt, bh // 2, bn, bd)
    return None


_FIT: dict = {}                                                  # (device, shape, flags, requested tiles) -> tiles that launched


def device_ok(q, K) -> bool:
    return q.is_cuda and K.device == q.device


def ok(q, K, da, dr, mask=None) -> bool:
    """shapes the kernel covers (else the caller keeps its path): a GPU, power-of-two dv >= 16, caps.rope_width(dr), K [N, dv + dr],
    unit inner strides, dv a multiple of the BD column tile, mask [T, >= N] with a unit column stride"""
    d = DP.bind("THD ND", q, K, D=da + dr)
    if d is None or not device_ok(q, K):
        return False
    if mask is not None and not (DP.bind("T.", mask, T=d["T"]) and mask.shape[1] >= d["N"] and mask.stride(1) == 1 and mask.dtype in (torch.bool, torch.uint8)):
        return False
    return (q.stride(2) == 1 and K.stride(1) == 1 and da >= 16 and da & (da - 1) == 0 and caps.rope_width(dr) and da % bd_of(da) == 0
            and DP.floats(K) and DP.floats(q))


def seg_prefill(q, K, lo, hi, scale, sinks, da, mask=None, bn=None, residue=True):
    """q [T, H, da + dr] (fp16 / bf16 / fp32), K [N, da + dr] (one KV head, K = V on :da), lo / hi [T] -> out [T, H, da] in q.dtype.
    mask: optional [T, >= N] bool / uint8 per-row key selection (unit column stride), AND-ed with [lo, hi); a row with no visible key and
    no sink returns zeros. bn: keys per tile (default cfg); residue: bf16 p . V with the residue dot (triton_row_ops.pv)"""
    T, H, dk = q.shape
    dr = dk - da
    if K.dtype == torch.float32:
        K = K.half()
    tt, bh, tile, warps = cfg(H)
    bn, split = bn or tile, residue and K.dtype == torch.bfloat16
    bd = bd_of(da)
    out = torch.empty(T, H, da, dtype=q.dtype, device=q.device)
    if mask is not None:
        mask = mask.view(torch.uint8) if mask.dtype == torch.bool else mask
        assert mask.dim() == 2 and mask.shape[0] == T and mask.shape[1] >= K.shape[0] and mask.stride(1) == 1
    lo32, hi32 = lo.to(torch.int32).contiguous(), hi.to(torch.int32).contiguous()
    snk = sinks.float().contiguous() if sinks is not None else lo32
    key = (str(q.device), H, da, dr, q.dtype, K.dtype, sinks is not None, mask is not None, split, tt, bh, bn, bd, warps)

    def launch(tt, bh, bn, bd):
        _seg_pf_kernel[(triton.cdiv(T, tt), H // bh)](q, K, lo32, hi32, snk, mask if mask is not None else lo32, out,
                                                      q.stride(0), q.stride(1), K.stride(0), mask.stride(0) if mask is not None else 0,
                                                      out.stride(0), out.stride(1), float(scale), T,
                                                      TT=tt, BH=bh, DA=da, DR=dr, BN=bn, BD=bd, HAS_SINK=sinks is not None,
                                                      HAS_MASK=mask is not None, SPLIT=split,
                                                      num_warps=warps, num_stages=1)
        return out

    return DP.launch_fit(_FIT, key, (tt, bh, bn, bd), lambda *t: fit_ladder(*t, da), launch)
