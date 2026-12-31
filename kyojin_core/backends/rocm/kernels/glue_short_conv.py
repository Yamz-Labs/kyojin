"""Fused short causal conv glue: decode / verify rows on `ext.portable_short_conv` (portable_short_conv_core; the Metal entry, every row count,
is gpu_port_glue.short_conv), prompt rows on the Triton kernel below.

ONE launch per application and stream (K, V, attn-out, ffn-out): the 4 taps (static w [C, 4], + dyn [T, nh, 4] with lag 0 = current), divisor
sqrt((2 if dyn else 1) * 4 + 1), the history, and the epilogue of the step:
    EPI_NONE   conv output              EPI_ADD    residual + conv output
    EPI_L2CLIP l2 clip per 128-ch head  EPI_RMS    rms per 128-ch head
with the output cast (dtype of `out`) and row mapping (out row = (pos0 + t) % out_mod when out_mod > 0: straight into the attention ring).
History = ring [16, n_chan] fp32 indexed by position (row p % 16), so a T <= 8 verify leaves the 3 rows before pos0 intact and a spec rollback
is a reset of pos0. T <= 8 per call (batched decode: any number of one-token sequences)."""
import torch
import triton
import triton.language as tl

from kyojin_core import ext
from kyojin_core.graph.mixer_math import short_conv_div

RING = 16
EPI_NONE, EPI_ADD, EPI_L2CLIP, EPI_RMS = 0, 1, 2, 3
HEAD = 128            # channels per block = one kv head (the clip / rms reductions stay inside it)
_RING, _STORE, _ADD, _L2CLIP, _RMS, _BATCH, _PTAB = 1, 2, 8, 16, 32, 128, 256     # PORTABLE_SC_* of portable_glue.h / .cu
_EPI = {EPI_NONE: 0, EPI_ADD: _ADD, EPI_L2CLIP: _L2CLIP, EPI_RMS: _RMS}


def batch_rows_supported() -> bool:
    """True when the loaded portable_short_conv binding accepts seq_t for batched (B, T) rows."""
    try:
        return "seq_t" in (getattr(ext.load_ext().portable_short_conv, "__doc__", "") or "")
    except Exception:
        return False


def conv_fused(x, ring, w, pos0, out, dyn=None, res=None, epi=EPI_NONE, thr=0.0, eps=0.0, out_mod=0, out_strides=None, k=4, slotv=None, s_slot=0,
               seqb=False, ring_ptrs=None, rows=None):
    """x [T, C] fp32 (contiguous, C % 128 == 0); ring [16, n_chan] fp32 view starting at this stream's column (row stride = ring.stride(0));
    w [C, 4] fp32; pos0 device int32 or int64 [1]; slotv != None = batched decode/verify: x [B * rows, C] = rows (1..8) of each of B sequences,
    pos0 = [B] or [B * rows] positions (session b starts at pos0[b] or pos0[b * rows]), slotv = [B] ring slots, `ring` = the view of slot 0 and
    s_slot = elements between consecutive slots; ring_ptrs: int64 [B] = the data_ptr of each session's own ring; seqb: T rows of ONE slot slotv[0].
    out: (row, head, d) at row * out_strides[0] + head * out_strides[1] + d (default [T, C]). res [T, C] fp32 (EPI_ADD); thr (EPI_L2CLIP), eps (EPI_RMS)."""
    T, C = x.shape
    seq_t = 1 if rows is None else int(rows)
    if ring_ptrs is not None:
        assert slotv is None and not seqb and 1 <= seq_t <= 8 and T % seq_t == 0
        B = T // seq_t
        assert ring_ptrs.dtype == torch.int64 and ring_ptrs.numel() == B
        slotv = ring_ptrs
    batch = slotv is not None and not seqb
    if batch:
        assert 1 <= seq_t <= 8 and T % seq_t == 0
        B = T // seq_t
        assert slotv.numel() == B and pos0.numel() in (B, T)
    assert k == 4 and (T <= 8 or batch) and C % HEAD == 0 and x.stride(1) == 1 and ring.shape[0] == RING and ring.stride(1) == 1 and w.shape == (C, 4)    # size-ok: the ring this module allocates
    if out_strides is None:
        out_strides = (C, HEAD)
    assert dyn is None or (dyn.stride(1) == 4 and dyn.stride(2) == 1 and dyn.shape[2] == 4), "dyn must be [T, nh, 4] with head stride 4, lag stride 1"
    assert (epi == EPI_ADD) == (res is not None)
    flags = _RING | _STORE | _EPI[epi] | (_BATCH if batch else 0) | (_PTAB if ring_ptrs is not None else 0)
    kw = {"seq_t": seq_t} if batch and seq_t > 1 else {}
    ext.load_ext().portable_short_conv(x, ring, w, dyn, res, out, pos0, slotv, out_mod, out_strides[0], out_strides[1], s_slot,
                                       1.0 / short_conv_div(k, dyn is not None), float(eps if epi == EPI_RMS else thr), flags, **kw)
    return out


@triton.jit
def _taps(X, RINGP, DYN, w0, w1, w2, w3, c, t, T, pos0, s_x, s_ring, s_dyn, BLOCK: tl.constexpr, HAS_DYN: tl.constexpr, DYN_GROUP: tl.constexpr, RING: tl.constexpr):
    """the 4 causal taps of row t (tap j = 3 - lag multiplies position pos0 + t - lag; static + dynamic weights) -> (sum, x[t])"""
    acc = tl.zeros([BLOCK], dtype=tl.float32)
    xt = tl.load(X + t * s_x + c)
    for lag in tl.static_range(4):
        tt = t - lag                                     # row of x when >= 0, else history position pos0 + tt
        xv = tl.load(X + tt * s_x + c, mask=(tt >= 0) & (tt < T), other=0.0)
        hr = (pos0 + tt + RING * 2) % RING
        hv = tl.load(RINGP + hr * s_ring + c, mask=(tt < 0) & (pos0 + tt >= 0), other=0.0)
        v = xv + hv
        if lag == 0:
            acc += v * w3
        elif lag == 1:
            acc += v * w2
        elif lag == 2:
            acc += v * w1
        else:
            acc += v * w0
        if HAS_DYN:
            d = tl.load(DYN + t * s_dyn + (c // DYN_GROUP) * 4 + lag)
            acc += v * d
    return acc, xt


@triton.jit
def _conv_prefill_kernel(
    X, RINGP, W, DYN, OUT, pos0, T, s_x, s_ring, s_dyn, s_out, inv,
    BLOCK: tl.constexpr, BT: tl.constexpr, HAS_DYN: tl.constexpr, DYN_GROUP: tl.constexpr, RING: tl.constexpr,
):
    """any T >= 1 rows: grid (C // 128, cdiv(T, BT)), the ring only read.
    BACKEND-ONLY: prompt rows, new / old of portable_short_conv_core at T 2048 (16 rows per block): RTX 3090 1.43, Strix 1.83"""
    pid = tl.program_id(0)
    tb = tl.program_id(1)
    c = pid * BLOCK + tl.arange(0, BLOCK)
    w0 = tl.load(W + c * 4 + 0)
    w1 = tl.load(W + c * 4 + 1)
    w2 = tl.load(W + c * 4 + 2)
    w3 = tl.load(W + c * 4 + 3)
    t0 = tb * BT
    for dt in range(BT):
        t = t0 + dt
        if t < T:
            acc, xt = _taps(X, RINGP, DYN, w0, w1, w2, w3, c, t, T, pos0, s_x, s_ring, s_dyn, BLOCK, HAS_DYN, DYN_GROUP, RING)
            tl.store(OUT + t * s_out + c, (xt + acc) * inv)


def conv_prefill(x, ring, w, pos0: int, dyn=None, k=4):
    """any T >= 0 rows, then the last min(T, 16) rows of `x` go into the ring"""
    xc = x.float().contiguous()
    T, C = xc.shape
    wc = w.float().contiguous()
    assert k == 4 and C % HEAD == 0 and ring.shape[0] == RING and ring.stride(1) == 1 and wc.shape == (C, 4)    # size-ok: the ring this module allocates
    has_dyn = dyn is not None
    dc = dyn.float().contiguous() if has_dyn else xc
    nh = dc.shape[1] if has_dyn else 1
    if has_dyn:
        assert dc.stride(1) == 4 and dc.stride(2) == 1 and dc.shape[2] == 4
    inv = 1.0 / short_conv_div(k, has_dyn)
    out = torch.empty((T, C), dtype=torch.float32, device=xc.device)
    if T == 0:
        return out
    BT = 16
    _conv_prefill_kernel[(C // HEAD, triton.cdiv(T, BT))](
        xc, ring, wc, dc, out, int(pos0), T,
        xc.stride(0), ring.stride(0), dc.stride(0) if has_dyn else 0, out.stride(0), inv,
        BLOCK=HEAD, BT=BT, HAS_DYN=has_dyn, DYN_GROUP=C // nh, RING=RING, num_warps=2,
    )
    n = min(T, RING)
    pos_w = torch.arange(int(pos0) + T - n, int(pos0) + T, device=xc.device) % RING
    ring[pos_w] = xc[-n:]
    return out
