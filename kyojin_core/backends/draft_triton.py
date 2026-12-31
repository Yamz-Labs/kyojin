"""The two per-session loops of a block drafter as one launch each, over sessions that own their context rings (spec/heads/block_drafter):
  attend       a layer's block attention of N sessions: every query over its own session's ring and block rows
  ring_write   the new context rows of N sessions into their rings (slot = position % R)
A ring is k / v [NKV, R, D] in one float dtype and p [R] fp32 (the position each slot holds, negative: empty). The kernels reach each session's ring
through the int64 address table of torch_static_store.session_table (offsets from the first ring in memory)."""
from __future__ import annotations

import torch
import triton
import triton.language as tl

from kyojin_core.backends.caps import units
from kyojin_core.backends.torch_static_store import session_table


def _rings(rings):
    """-> (the three base tensors, table [N, 3]) of N sessions' (k, v, p); None: rings these kernels do not address"""
    k0, v0, p0 = rings[0]
    if (k0.dtype not in (torch.bfloat16, torch.float16, torch.float32) or p0.dtype != torch.float32
            or any(k.shape != k0.shape or v.shape != k0.shape or k.dtype != k0.dtype or v.dtype != k0.dtype or p.shape[0] != k0.shape[1]
                   or not (k.is_contiguous() and v.is_contiguous() and p.is_contiguous()) for k, v, p in rings)):
        return None
    bases, tab = session_table([[r[j] for r in rings] for j in range(3)], k0.device)
    return None if tab is None else (bases, tab)


@triton.jit
def _draft_attend_kernel(q_ptr, bk_ptr, bv_ptr, k_ptr, v_ptr, p_ptr, tab_ptr, a_ptr, o_ptr, m_ptr, l_ptr, R, NH, NKV, G, B, window, ctx_window, scale,
                         D: tl.constexpr, BM: tl.constexpr, BK: tl.constexpr, CH: tl.constexpr, CAUSAL: tl.constexpr, SPLIT: tl.constexpr):
    """grid (session x kv head, tile of BM query rows, part of the ring). The rows of one kv head are its G query heads x the B block rows:
    row r = head * B + block row. SPLIT > 1: each program reads its part of the ring (part 0 the block too) and leaves (max, mass, sum) for
    _draft_comb_kernel: a lone session's few programs then wait for one part each, not for every key in turn."""
    pid, tile, part = tl.program_id(0), tl.program_id(1), tl.program_id(2)          # "ieee": an fp32 ring keeps fp32 products (the default is tf32); 16-bit ones are exact either way
    n, h = pid // NKV, pid % NKV
    r = tile * BM + tl.arange(0, BM)
    rm = r < G * B
    j = r % B
    head = h * G + r // B
    d = tl.arange(0, D)
    at = ((n * B + j) * NH + head).to(tl.int64) * D
    ctype = k_ptr.dtype.element_ty
    q = (tl.load(q_ptr + at[:, None] + d[None, :], mask=rm[:, None], other=0.0) * scale).to(ctype)
    a = tl.load(a_ptr + n).to(tl.float32)
    kbase = tl.load(tab_ptr + n * 3) + h.to(tl.int64) * R * D
    vbase = tl.load(tab_ptr + n * 3 + 1) + h.to(tl.int64) * R * D
    pbase = tl.load(tab_ptr + n * 3 + 2)
    floor = a - ctx_window if ctx_window > 0 else 0.0 * a
    low = a + j.to(tl.float32) - window if window > 0 else 0.0 * j.to(tl.float32) - 1.0      # a causal sliding layer: each row's own window
    m = tl.full((BM,), -1e30, tl.float32)
    total = tl.zeros((BM,), tl.float32)
    acc = tl.zeros((BM, D), tl.float32)
    span = (R + SPLIT * CH - 1) // (SPLIT * CH) * CH
    for c0 in range(part * span, tl.minimum((part + 1) * span, R), CH):
        key = c0 + tl.arange(0, CH)
        km = key < R
        pos = tl.load(p_ptr + pbase + key, mask=km, other=-1.0)
        seen = (pos >= 0.0) & (pos < a) & (pos >= floor)
        if tl.sum(seen.to(tl.int32), axis=0) > 0:
            kk = tl.load(k_ptr + kbase + key[:, None].to(tl.int64) * D + d[None, :], mask=km[:, None], other=0.0)
            s = tl.dot(q, tl.trans(kk), input_precision="ieee")
            s = tl.where(seen[None, :] & (pos[None, :] > low[:, None]), s, float("-inf"))
            top = tl.maximum(m, tl.max(s, axis=1))
            old = tl.exp(m - top)
            prob = tl.exp(s - top[:, None])
            vv = tl.load(v_ptr + vbase + key[:, None].to(tl.int64) * D + d[None, :], mask=km[:, None], other=0.0)
            acc = acc * old[:, None] + tl.dot(prob.to(ctype), vv, input_precision="ieee")
            total = total * old + tl.sum(prob, axis=1)
            m = top
    if part == 0:                                                                            # the block's own rows
        key = tl.arange(0, BK)
        km = key < B
        own = (n * B + key) * NKV + h
        kk = tl.load(bk_ptr + own[:, None].to(tl.int64) * D + d[None, :], mask=km[:, None], other=0.0).to(ctype)
        vv = tl.load(bv_ptr + own[:, None].to(tl.int64) * D + d[None, :], mask=km[:, None], other=0.0).to(ctype)
        s = tl.dot(q, tl.trans(kk), input_precision="ieee")
        ok = km[None, :] & ((key[None, :] <= j[:, None]) if CAUSAL else (key[None, :] >= 0))
        s = tl.where(ok, s, float("-inf"))
        top = tl.maximum(m, tl.max(s, axis=1))
        old = tl.exp(m - top)
        prob = tl.exp(s - top[:, None])
        acc = acc * old[:, None] + tl.dot(prob.to(ctype), vv, input_precision="ieee")
        total = total * old + tl.sum(prob, axis=1)
        m = top
    if SPLIT == 1:
        tl.store(o_ptr + at[:, None] + d[None, :], acc / total[:, None], mask=rm[:, None])
    else:                                                                                    # partials, one plane per part, laid out as the output
        stride = tl.num_programs(0) // NKV * B * NH
        row = (n * B + j) * NH + head
        tl.store(m_ptr + part * stride + row, m, mask=rm)
        tl.store(l_ptr + part * stride + row, total, mask=rm)
        tl.store(o_ptr + (part * stride + row)[:, None].to(tl.int64) * D + d[None, :], acc, mask=rm[:, None])


@triton.jit
def _draft_comb_kernel(x_ptr, m_ptr, l_ptr, y_ptr, rows, D: tl.constexpr, SPLIT: tl.constexpr):
    """the output of a row from the SPLIT partials of _draft_attend_kernel"""
    r = tl.program_id(0)
    part = tl.arange(0, SPLIT)
    m = tl.load(m_ptr + part * rows + r)
    w = tl.exp(m - tl.max(m, axis=0))
    total = tl.sum(w * tl.load(l_ptr + part * rows + r), axis=0)
    d = tl.arange(0, D)
    acc = tl.zeros((D,), tl.float32)
    for c in range(SPLIT):
        pm = tl.load(m_ptr + c * rows + r)
        acc += tl.exp(pm - tl.max(m, axis=0)) * tl.load(x_ptr + (c * rows + r).to(tl.int64) * D + d)
    tl.store(y_ptr + r.to(tl.int64) * D + d, acc / total)


def attend(q, k, v, rings, anchors, *, window: int, ctx_window: int, causal: bool):
    """q [N, B, NH, D] and the block's own k / v [N, B, NKV, D], rotated; rings = N x (k, v, p); anchors int64 [N] = the position of each block's first
    row (a ring slot is read when 0 <= its position < the anchor) -> [N * B, NH * D] fp32. None: not served here (the per-session loop)"""
    N, B, NH, D = q.shape
    NKV = k.shape[2]
    if D & (D - 1) or D < 16 or NH % NKV or rings[0][0].shape[0] != NKV or rings[0][0].shape[2] != D:
        return None
    got = _rings(rings)
    if got is None:
        return None
    (ks, vs, ps), tab = got
    G = NH // NKV
    BM = min(64, max(16, triton.next_power_of_2(G * B)))
    q, k, v = q.contiguous(), k.contiguous(), v.contiguous()
    R, tiles, rows = rings[0][0].shape[1], (G * B + BM - 1) // BM, N * B * NH
    split, room = 1, units(q.device)
    while split < 8 and N * NKV * tiles * split * 2 <= room and R > split * 2 * 64:   # as many programs as the card has units, ring chunks allowing
        split *= 2
    out = torch.empty((split, rows, D) if split > 1 else q.shape, dtype=torch.float32, device=q.device)
    m, total = (torch.empty((split, rows), dtype=torch.float32, device=q.device) for _ in range(2)) if split > 1 else (out, out)
    _draft_attend_kernel[(N * NKV, tiles, split)](
        q, k, v, ks, vs, ps, tab, anchors.contiguous(), out, m, total, R, NH, NKV, G, B, int(window), int(ctx_window), D ** -0.5,
        D=D, BM=BM, BK=max(16, triton.next_power_of_2(B)), CH=64, CAUSAL=bool(causal), SPLIT=split, num_warps=4)
    if split > 1:
        y = torch.empty((rows, D), dtype=torch.float32, device=q.device)
        _draft_comb_kernel[(rows,)](out, m, total, y, rows, D=D, SPLIT=split, num_warps=1)
        out = y
    return out.reshape(N * B, NH * D)


@triton.jit
def _ring_write_kernel(x_k, x_v, pos_ptr, who_ptr, k_ptr, v_ptr, p_ptr, tab_ptr, R, NKV, D: tl.constexpr):
    """grid (row, kv head): row r of session who[r] into slot pos[r] % R of its ring; pos[r] < 0: the row is not written"""
    r, h = tl.program_id(0), tl.program_id(1)
    n = tl.load(who_ptr + r)
    pos = tl.load(pos_ptr + r)
    if pos >= 0:
        slot = pos % R
        d = tl.arange(0, D)
        src = (r * NKV + h).to(tl.int64) * D + d
        dst = (h.to(tl.int64) * R + slot) * D + d
        tl.store(k_ptr + tl.load(tab_ptr + n * 3) + dst, tl.load(x_k + src).to(k_ptr.dtype.element_ty))
        tl.store(v_ptr + tl.load(tab_ptr + n * 3 + 1) + dst, tl.load(x_v + src).to(v_ptr.dtype.element_ty))
        if h == 0:
            tl.store(p_ptr + tl.load(tab_ptr + n * 3 + 2) + slot, pos.to(tl.float32))


def ring_write(k, v, pos, who, rings) -> bool:
    """rows [T, NKV, D] of k / v at positions pos [T] into the ring of session who[r] (both int64, at most R rows a session, so no slot twice; a
    negative position: no write) -> False: not served here (nothing written)"""
    T, NKV, D = k.shape
    if D & (D - 1) or rings[0][0].shape[0] != NKV or rings[0][0].shape[2] != D:
        return False
    got = _rings(rings)
    if got is None:
        return False
    (ks, vs, ps), tab = got
    _ring_write_kernel[(T, NKV)](k.contiguous(), v.contiguous(), pos.contiguous(), who.contiguous(), ks, vs, ps, tab, rings[0][0].shape[1], NKV,
                                 D=D, num_warps=1)
    return True
