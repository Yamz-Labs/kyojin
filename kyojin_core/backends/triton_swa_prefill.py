"""Many-row (prefill) sliding-window + pool attention in ONE Triton flash kernel (ERNIE-5.5 attn_swa_pool, T >= 64 rows).

Same maths as graph.swa_block.swa_blocks and the decode split-K kernel (triton_attn_rows.attn_rows): one KV head shared by all query heads,
k = v (the key row doubles as the value), one softmax over the visible window rows, the visible pool rows and the sink column.
  window: key row j (absolute position j + kbase) is visible from position p iff p - W < j + kbase <= p
  pool:   pool row j is visible from position p iff (j + 1) * ratio <= p + 1
Layout: one program = BT consecutive query tokens x BH heads (M = BT * BH rows). The heads share the keys, so the window slice of a program spans
only BT + W - 1 key rows (vs 2 W - 1 for 128 query rows of one head). Inputs are cast to fp16 (bf16 for bf16 streams, with the residue of p
carried in a second dot like the row kernels) for the dots; scores, softmax and the accumulator stay fp32. The sink starts the running max / sum
(m = sink, l = 1), so no merge pass is needed. Query positions are read from P on the device: no host sync."""
from __future__ import annotations


import torch
import triton
import triton.language as tl

from kyojin_core.backends.triton_row_ops import fold

LOG2E = 1.4426950408889634

SWA_PREFILL = dict(BT=8, BH=8, BN=16, warps=4, stages=1)    # launch config, gfx1151 sweep: 13.7 ms (n0 8K) / 20.1 ms (32K) per 2048-row layer vs 48 / 65 torch


@triton.jit
def _swa_tile(q_all, Kp, sk, kk, kmk, vis, m, l, acc, qscale, HD: tl.constexpr, CDT: tl.constexpr, SPLIT: tl.constexpr):
    # q resident, ONE key tile [BN, HD] serves as K (transposed) and as V (k = v)
    v = tl.load(Kp + kk[:, None] * sk + tl.arange(0, HD)[None, :], mask=kmk[:, None], other=0.0).to(CDT)
    return fold(m, l, acc, tl.where(vis, tl.dot(q_all, tl.trans(v)) * qscale, float("-inf")), v, True, SPLIT)


@triton.jit
def _swa_prefill_kernel(Q, K, PL, P, SINK, OUT, sq_t, sq_h, sk, sp, so_t, so_h, qscale, T, NK, NP, KBASE, W, RATIO,
                        HD: tl.constexpr, BT: tl.constexpr, BH: tl.constexpr, BN: tl.constexpr, CDT: tl.constexpr,
                        HAS_POOL: tl.constexpr, HAS_SINK: tl.constexpr, SPLIT: tl.constexpr):
    tb = tl.program_id(0)
    hb = tl.program_id(1)
    r = tl.arange(0, BT * BH)
    t = tb * BT + r // BH
    tv = t < T
    tc = tl.minimum(t, T - 1)
    h = hb * BH + r % BH
    pr = tl.load(P + tc)                                               # absolute position of each row
    pf = tl.load(P + tb * BT)
    pz = tl.load(P + tl.minimum(tb * BT + BT - 1, T - 1))
    qb = Q + tc[:, None] * sq_t + h[:, None] * sq_h
    q_all = tl.load(qb + tl.arange(0, HD)[None, :]).to(CDT)
    if HAS_SINK:
        m = tl.load(SINK + h).to(tl.float32) * 1.4426950408889634
        l = tl.full([BT * BH], 1.0, tl.float32)
    else:
        m = tl.full([BT * BH], -1e30, tl.float32)
        l = tl.zeros([BT * BH], tl.float32)
    acc = tl.zeros([BT * BH, HD], tl.float32)
    j0 = tl.maximum(pf - W + 1 - KBASE, 0)
    j1 = tl.minimum(pz - KBASE + 1, NK)
    for j in range(j0, j1, BN):
        kk = j + tl.arange(0, BN)
        kmk = kk < j1
        ka = kk[None, :] + KBASE
        vis = (ka <= pr[:, None]) & (ka > pr[:, None] - W)
        m, l, acc = _swa_tile(q_all, K, sk, kk, kmk, vis, m, l, acc, qscale, HD, CDT, SPLIT)
    if HAS_POOL:
        npz = tl.minimum((pz + 1) // RATIO, NP)
        npr = (pr + 1) // RATIO
        for j in range(0, npz, BN):
            kk = j + tl.arange(0, BN)
            kmk = kk < npz
            vis = kk[None, :] < npr[:, None]
            m, l, acc = _swa_tile(q_all, PL, sp, kk, kmk, vis, m, l, acc, qscale, HD, CDT, SPLIT)
    acc = acc / tl.where(l > 0, l, 1.0)[:, None]
    tl.store(OUT + tc[:, None] * so_t + h[:, None] * so_h + tl.arange(0, HD)[None, :], acc.to(OUT.dtype.element_ty), mask=tv[:, None])


def swa_prefill_ok(q):
    T, H, hd = q.shape
    c = SWA_PREFILL
    return q.is_cuda and hd >= 128 and hd & (hd - 1) == 0 and H % c["BH"] == 0


def _hip_swa(q, keys, pool, p, kbase, W, ratio, scale, sinks, has_pool):
    """gfx11 WMMA route (rocm/kernels/dsa_lat_gather_pf, MQA gathered form, value = key): the visible window rows then the visible pool rows of
    each query are one ascending id list into [keys ; pool] (fp16), q / out read and written in place ([T, H, hd] fp16 / bf16).
    None when not covered (not ROCm, a shape covers_shape refuses)."""
    T, H, hd = q.shape
    from . import caps as _caps
    if (not _caps.current(torch).hip_mm
            or q.dtype not in (torch.float16, torch.bfloat16, torch.float32) or T == 0):
        return None
    try:
        from .rocm.kernels import dsa_lat_gather_pf as hk
    except ImportError:
        return None
    if not hk.covers_shape(H, hd, hd, q.device):
        return None
    NK = keys.shape[0]
    NP = pool.shape[0] if has_pool else 0
    tab = torch.empty((NK + NP, hd), dtype=torch.float16, device=q.device)
    tab[:NK] = hk.f16(keys)
    if NP:
        tab[NK:] = hk.f16(pool)
    pr = p.long()
    j0 = (pr - W + 1 - kbase).clamp(min=0)
    nw = ((pr - kbase + 1).clamp(max=NK) - j0).clamp(min=0)
    npv = ((pr + 1) // int(ratio)).clamp(max=NP) if NP else torch.zeros_like(pr)
    c = torch.arange(int(W) + NP, device=q.device)
    idx = torch.where(c[None] < nw[:, None], j0[:, None] + c[None], NK + c[None] - nw[:, None])
    cnt = nw + npv
    idx = torch.where(c[None] < cnt[:, None], idx, 0).to(torch.int32)
    q_in = q.to(torch.float16) if q.dtype == torch.float32 else q
    out = torch.empty(T, H, hd, dtype=q_in.dtype, device=q.device)
    if not hk.latent_attn_into(q_in.transpose(0, 1), tab, idx, cnt.to(torch.int32), scale, sinks, out.transpose(0, 1)):
        return None
    return out.to(q.dtype) if out.dtype != q.dtype else out


def _triton_swa(q, keys, pool, p, kbase, W, ratio, scale, sinks, has_pool, c):
    """Portable Triton flash SWA+pool kernel (CUDA & ROCm)."""
    T, H, hd = q.shape
    bf = q.dtype == torch.bfloat16
    cdt = tl.bfloat16 if bf else tl.float16
    kt = torch.bfloat16 if bf else torch.float16                       # keys / pool are small (W - 1 + T and np rows): cast once, the kernel reads them per tile
    keys = keys.to(kt).contiguous()
    pl = pool.to(kt).contiguous() if has_pool else keys
    p = p.contiguous()
    sk = sinks.float().contiguous() if sinks is not None else p
    out = torch.empty(T, H, hd, dtype=q.dtype, device=q.device)
    BT, BH = int(c["BT"]), int(c["BH"])
    _swa_prefill_kernel[(triton.cdiv(T, BT), H // BH)](
        q, keys, pl, p, sk, out, q.stride(0), q.stride(1), keys.stride(0), pl.stride(0), out.stride(0), out.stride(1),
        float(scale) * LOG2E, T, keys.shape[0], pl.shape[0] if has_pool else 0, int(kbase), int(W), int(ratio or 1),
        HD=hd, BT=BT, BH=BH, BN=int(c["BN"]), CDT=cdt, HAS_POOL=has_pool, HAS_SINK=sinks is not None, SPLIT=bf,
        num_warps=int(c["warps"]), num_stages=int(c["stages"]))
    return out


def swa_prefill(q, keys, pool, p, kbase, W, ratio, scale, sinks, *, cfg=None):
    """q [T, H, hd], keys [N, hd] (rows at absolute positions kbase ..), pool [np, hd] or None, p [T] int64 absolute query positions (ascending),
    sinks [H] or None -> out [T, H, hd] in q.dtype. The kernel form of graph.swa_block.swa_blocks."""
    c = dict(SWA_PREFILL, **(cfg or {}))
    T, H, hd = q.shape
    if q.stride(2) != 1:
        q = q.contiguous()
    has_pool = pool is not None and pool.shape[0] > 0 and bool(ratio)
    if cfg is None:
        from .triton_dsa_ops import swa_prefill_stored
        pick = swa_prefill_stored(q.device, H, hd, int(W), int(ratio or 0), T, q.dtype, has_pool, sinks is not None)
        if pick != "triton":
            o = _hip_swa(q, keys, pool, p, kbase, W, ratio, scale, sinks, has_pool)
            if o is not None:
                return o
    return _triton_swa(q, keys, pool, p, kbase, W, ratio, scale, sinks, has_pool, c)
