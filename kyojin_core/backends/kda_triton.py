# SPDX-License-Identifier: MIT
"""Portable Triton fused KDA / GDN decode & recurrence kernels for CUDA & ROCm.
- `kda_conv_norm_step`: single-launch T=1 in-place conv-history shift + depthwise conv + SiLU + L2-norm(q, k) + GQA expand.
- `kda_recurrence`: single-pass fused state recurrence over S [H, DK, DV] (supports per-channel KDA or scalar-head GDN decay).
- `kda_gated_rmsnorm`: single-launch per-head RMSNorm * weight * (sigmoid | silu)(z) -> output dtype.
All T=1 ops use static buffers with zero host sync and zero state reallocation (CUDA/HIP graph capture-safe)."""
from __future__ import annotations


import torch
import triton
import triton.language as tl

from kyojin_core.ext.gdn_fn.kda_norm import gated_rmsnorm
from kyojin_core.spec.kda_rec import xrec_views, xrec_width


@triton.jit
def _kda_slice(pid, rd, NK: tl.constexpr, DK: tl.constexpr, DV: tl.constexpr):
    """Channel slice of program pid over [q | k | v] -> (head, channel offsets, lane mask)."""
    if pid < NK:
        h = pid
        c0 = h * DK
        m = rd < DK
    elif pid < 2 * NK:
        h = pid - NK
        c0 = (NK + h) * DK
        m = rd < DK
    else:
        h = pid - 2 * NK
        c0 = 2 * NK * DK + h * DV
        m = rd < DV
    return h, c0 + rd, m


@triton.jit
def _kda_taps(W_ptr, offs, m, s_w0, s_w1):
    w0 = tl.load(W_ptr + offs * s_w0 + 0 * s_w1, mask=m, other=0.0).to(tl.float32)
    w1 = tl.load(W_ptr + offs * s_w0 + 1 * s_w1, mask=m, other=0.0).to(tl.float32)
    w2 = tl.load(W_ptr + offs * s_w0 + 2 * s_w1, mask=m, other=0.0).to(tl.float32)
    w3 = tl.load(W_ptr + offs * s_w0 + 3 * s_w1, mask=m, other=0.0).to(tl.float32)
    return w0, w1, w2, w3


@triton.jit
def _kda_norm_store(y, pid, h, rd, m, Q_ptr, K_ptr, V_ptr, s_qh, s_kh, s_vh,
                    NK: tl.constexpr, REP: tl.constexpr, Q_SCALE: tl.constexpr):
    """one channel slice of a row after conv + silu: L2-normed q / k heads (repeated to REP value heads), v as is"""
    if pid < NK:
        qn = y * (tl.math.rsqrt(tl.sum(y * y, axis=0) + 1e-6) * Q_SCALE)
        for r in tl.static_range(0, REP):
            tl.store(Q_ptr + (h * REP + r) * s_qh + rd, qn, mask=m)
    elif pid < 2 * NK:
        kn = y * tl.math.rsqrt(tl.sum(y * y, axis=0) + 1e-6)
        for r in tl.static_range(0, REP):
            tl.store(K_ptr + (h * REP + r) * s_kh + rd, kn, mask=m)
    else:
        tl.store(V_ptr + h * s_vh + rd, y, mask=m)


SESS_VERIFY = True


@triton.jit
def _kda_conv_norm_kernel(
    M_ptr, H_ptr, HREC_ptr, W_ptr, Q_ptr, K_ptr, V_ptr,
    T,
    s_h0, s_hrt, s_hr0,
    NK: tl.constexpr,
    NV: tl.constexpr,
    REP: tl.constexpr,
    DK: tl.constexpr,
    DV: tl.constexpr,
    DMAX: tl.constexpr,
    Q_SCALE: tl.constexpr,
    BT: tl.constexpr,
    RECORD_H: tl.constexpr = False,
    HOFF_ptr=None,
    HROFF_ptr=None,
    SESS: tl.constexpr = False,
    BLOCKS: tl.constexpr = False,
    ONE: tl.constexpr = False,
    HC: tl.constexpr = 1,
    HO: tl.constexpr = 0,
):
    """HC / HO: elements between two channels of a window row, and from the address in HOFF to the window (channel-major windows [C, W]: HC = W).
    M [T, C], W [C, 4], Q / K / V [rows, NV, d] are contiguous, so their strides follow from the shape constants (few parameters: Triton's
    launcher pays for each, and this is the decode launch). Causal conv(4 taps) + SiLU + L2-norm(q, k) over the rows [hist(3); mixed] (no concatenated copy), T >= 1 rows.
    pid 0 in [0, 2*NK + NV): disjoint channel slice per program -> race-free.
    BLOCKS (prefill): program_id(1) = block of BT rows; the window is left as it was (the caller writes it after the launch: the other blocks read it).
    else: one program walks the T rows and shifts hist in place; SESS: program_id(1) = session n (row n of M / Q / K / V, its own hist at
    address HOFF[n]); RECORD_H: the window after each row but the last goes to HREC (rewind target)."""
    pid = tl.program_id(0)
    t0 = tl.program_id(1) * BT if BLOCKS else 0
    s_mt = 2 * NK * DK + NV * DV                        # C
    s_w0, s_w1 = 4, 1
    s_qt, s_kt, s_vt = NV * DK, NV * DK, NV * DV
    s_qh, s_kh, s_vh = DK, DK, DV
    if SESS:
        n = tl.program_id(1)
        H_ptr = tl.multiple_of(tl.load(HOFF_ptr + n).to(tl.pointer_type(H_ptr.dtype.element_ty)), 16)   # session n's own window (address table, 64-byte aligned)
        if RECORD_H:
            HREC_ptr = tl.multiple_of(tl.load(HROFF_ptr + n).to(tl.pointer_type(HREC_ptr.dtype.element_ty)), 16)
        M_ptr += n * T * s_mt
        Q_ptr += n * T * s_qt
        K_ptr += n * T * s_kt
        V_ptr += n * T * s_vt
    rd = tl.arange(0, DMAX)
    h, offs, m = _kda_slice(pid, rd, NK, DK, DV)
    w0, w1, w2, w3 = _kda_taps(W_ptr, offs, m, s_w0, s_w1)
    if BLOCKS:
        # window rows t0 .. t0 + 2 of [hist(3); mixed]: a row below 3 is history, the others are mixed row r - 3 (masked loads, one of the two is live)
        h0 = (tl.load(H_ptr + (t0 + 0) * s_h0 + offs, mask=m & (t0 + 0 < 3), other=0.0).to(tl.float32)
              + tl.load(M_ptr + (t0 - 3) * s_mt + offs, mask=m & (t0 + 0 >= 3), other=0.0).to(tl.float32))
        h1 = (tl.load(H_ptr + (t0 + 1) * s_h0 + offs, mask=m & (t0 + 1 < 3), other=0.0).to(tl.float32)
              + tl.load(M_ptr + (t0 - 2) * s_mt + offs, mask=m & (t0 + 1 >= 3), other=0.0).to(tl.float32))
        h2 = (tl.load(H_ptr + (t0 + 2) * s_h0 + offs, mask=m & (t0 + 2 < 3), other=0.0).to(tl.float32)
              + tl.load(M_ptr + (t0 - 1) * s_mt + offs, mask=m & (t0 + 2 >= 3), other=0.0).to(tl.float32))
    else:
        H_ptr += HO
        h0 = tl.load(H_ptr + 0 * s_h0 + offs * HC, mask=m, other=0.0).to(tl.float32)
        h1 = tl.load(H_ptr + 1 * s_h0 + offs * HC, mask=m, other=0.0).to(tl.float32)
        h2 = tl.load(H_ptr + 2 * s_h0 + offs * HC, mask=m, other=0.0).to(tl.float32)

    if BLOCKS or ONE:
        rows = BT                                       # ONE (single token): straight-line, BT = 1
    else:
        rows = T                                        # a runtime bound: unrolled, the fp32 rows would contract differently
    for i in range(rows):
        t = t0 + i
        if t < T:
            x0 = tl.load(M_ptr + t * s_mt + offs, mask=m, other=0.0).to(tl.float32)
            y = h0 * w0 + h1 * w1 + h2 * w2 + x0 * w3
            y = y * tl.sigmoid(y)
            h0 = h1
            h1 = h2
            h2 = x0
            if RECORD_H:
                if t < T - 1:
                    base_r = HREC_ptr + t * s_hrt
                    tl.store(base_r + 0 * s_hr0 + offs, h0.to(HREC_ptr.dtype.element_ty), mask=m)
                    tl.store(base_r + 1 * s_hr0 + offs, h1.to(HREC_ptr.dtype.element_ty), mask=m)
                    tl.store(base_r + 2 * s_hr0 + offs, h2.to(HREC_ptr.dtype.element_ty), mask=m)
            _kda_norm_store(y, pid, h, rd, m, Q_ptr + t * s_qt, K_ptr + t * s_kt, V_ptr + t * s_vt, s_qh, s_kh, s_vh, NK, REP, Q_SCALE)

    if not BLOCKS:
        tl.store(H_ptr + 0 * s_h0 + offs * HC, h0.to(H_ptr.dtype.element_ty), mask=m)
        tl.store(H_ptr + 1 * s_h0 + offs * HC, h1.to(H_ptr.dtype.element_ty), mask=m)
        tl.store(H_ptr + 2 * s_h0 + offs * HC, h2.to(H_ptr.dtype.element_ty), mask=m)


def _conv_norm(mixed, hist, taps, n_k, n_v, dk, dv, rows, *, num_warps, BT=1, grid=(), h_rec=None, T=None, **kw):
    """the one launch of _kda_conv_norm_kernel -> fp32 q / k / v [rows, n_v, d]; grid: what follows the channel axis"""
    assert taps.shape[1] == 4 and n_v % n_k == 0
    dmax = triton.next_power_of_2(max(dk, dv))
    assert dmax <= 256
    q, k, v = (torch.empty((rows, n_v, d), dtype=torch.float32, device=mixed.device) for d in (dk, dk, dv))
    shape = dict(NK=n_k, NV=n_v, REP=n_v // n_k, DK=dk, DV=dv, DMAX=dmax, Q_SCALE=float(dk ** -0.5))
    rec = h_rec is not None and rows > 1
    hr = h_rec if rec else hist
    _kda_conv_norm_kernel[(2 * n_k + n_v, *grid)](
        mixed.contiguous(), hist, hr, taps.contiguous(), q, k, v, rows if T is None else T,
        hist.stride(0), hr.stride(0) if rec else 0, hr.stride(1) if rec else 0,
        **shape, BT=BT, RECORD_H=rec, num_warps=num_warps, **kw,
    )
    return q, k, v


def kda_conv_norm_step(
    mixed: torch.Tensor,
    hist: torch.Tensor,
    taps: torch.Tensor,
    n_k: int,
    n_v: int,
    dk: int,
    dv: int,
    h_rec: torch.Tensor | None = None,
    table: torch.Tensor | None = None,
    h_rec_table: torch.Tensor | None = None,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Single-launch T=1..8 capture-safe in-place conv shift + SiLU + Q/K L2-norm (+ GQA broadcast) + optional h_rec[0..T-2] snapshot.
    mixed: [T, C], hist: [3, C] (updated in-place), taps: [C, 4] -> (q [T, n_v, dk], k [T, n_v, dk], v [T, n_v, dv]) fp32.
    table (session_offsets): B sessions of T // B rows each on their own windows (`hist` the first); h_rec_table records each slot's h_rec in place."""
    T = int(mixed.shape[0])
    assert T >= 1 and hist.shape[0] == 3
    if table is not None:
        assert table.shape[0] > 0 and T % table.shape[0] == 0
        B = int(table.shape[0])
        R = T // B
        if R == 1:
            return _conv_norm(mixed, hist, taps, n_k, n_v, dk, dv, B, T=1, grid=(B,), num_warps=4, HOFF_ptr=table, SESS=True, ONE=True,
                              HC=hist.stride(1), HO=_into(hist) // hist.element_size())
        assert h_rec_table is None or h_rec_table.shape[0] == B
        return _conv_norm(mixed, hist, taps, n_k, n_v, dk, dv, T, T=R, grid=(B,), num_warps=4, h_rec=h_rec if h_rec_table is not None else None,
                          HOFF_ptr=table, HROFF_ptr=h_rec_table, SESS=True, ONE=False, HC=hist.stride(1),
                          HO=0 if (h_rec_table is not None or isinstance(hist, tuple)) else _into(hist) // hist.element_size())
    return _conv_norm(mixed, hist, taps, n_k, n_v, dk, dv, T, num_warps=4, h_rec=h_rec, ONE=T == 1)


def kda_conv_norm_prefill(
    mixed: torch.Tensor,
    hist: torch.Tensor,
    taps: torch.Tensor,
    heads: int,
    dk: int,
    dv: int,
    block_t: int = 32,
    n_v: int | None = None,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Prefill-length (any T) fused conv shift + SiLU + Q/K L2-norm; hist [3, C] updated in place (allocates: not capture-safe).
    mixed: [T, C], taps: [C, 4] -> (q, k, v) fp32 [T, heads, d]. n_v (a multiple of heads): gated delta-net layout [q: heads x dk | k: heads x dk | v: n_v x dv],
    q / k come back repeated to n_v heads, as the torch chain's repeat_interleave."""
    T = int(mixed.shape[0])
    assert hist.shape[0] == 3
    mixed = mixed.contiguous()
    out = _conv_norm(mixed, hist, taps, heads, heads if n_v is None else int(n_v), dk, dv, T, BT=block_t, num_warps=2,
                     grid=(triton.cdiv(T, block_t),), BLOCKS=True)
    # new window = the last 3 rows of [hist; mixed], written after the launch (stream order: the kernel above read the old one)
    if T >= 3:
        hist.copy_(mixed[-3:])
    else:
        hist.copy_(torch.cat([hist[T:], mixed], 0))
    return out


@triton.jit
def _kda_recurrence_kernel(
    S_ptr, SREC_ptr, Q_ptr, K_ptr, V_ptr, G_ptr, B_ptr, O_ptr,
    T,
    SIN_ptr,
    XK_ptr, XG_ptr, XV_ptr, XB_ptr, s_xt,
    s_sh, s_sk, s_sv,
    s_srect,
    s_qt, s_qh,
    s_kt, s_kh,
    s_vt, s_vh,
    s_gt, s_gh,
    s_bt, s_ot, s_oh,
    DK: tl.constexpr,
    DV: tl.constexpr,
    BV: tl.constexpr,
    G_SCALAR: tl.constexpr = False,
    RECORD_S: tl.constexpr = False,
    STORE_O: tl.constexpr = True,
    SOFF_ptr=None,
    SROFF_ptr=None, XROFF_ptr=None,
    NH=1,
    ZREC_ptr=None, ZN_ptr=None,
    SESS: tl.constexpr = False,
    KEEP: tl.constexpr = 0,
    SETTLE: tl.constexpr = False,
):
    if SESS:                                                  # flat session-major grid (sessions one after the other: their states stream from DRAM
        p = tl.program_id(0)                                  # ~15 % faster than a (H, DV blocks, N) grid); session n: its own state at address SOFF[n],
        nbv = tl.cdiv(DV, BV)                                 # T rows of q / k / v / g / beta / out per session
        n = p // (NH * nbv)
        h = (p // nbv) % NH
        bv = p % nbv
        S_ptr = tl.multiple_of(tl.load(SOFF_ptr + n).to(tl.pointer_type(S_ptr.dtype.element_ty)), 16)   # session n's own state (address table): aligned as the per-session call -> same layouts / sum order
        SIN_ptr = S_ptr
        if RECORD_S:
            SREC_ptr = tl.multiple_of(tl.load(SROFF_ptr + n).to(tl.pointer_type(SREC_ptr.dtype.element_ty)), 16)
            XR_ptr = tl.multiple_of(tl.load(XROFF_ptr + n).to(tl.pointer_type(tl.float32)), 16)
            XK_ptr = XR_ptr
            XG_ptr = XR_ptr + NH * DK
            XV_ptr = XR_ptr + 2 * NH * DK
            XB_ptr = XR_ptr + NH * (2 * DK + DV)
        Q_ptr += n * T * s_qt
        K_ptr += n * T * s_kt
        V_ptr += n * T * s_vt
        G_ptr += n * T * s_gt
        B_ptr += n * T * s_bt
        O_ptr += n * T * s_ot
    else:
        h = tl.program_id(0)
        bv = tl.program_id(1)
    rk = tl.arange(0, DK)
    rv = bv * BV + tl.arange(0, BV)
    vm = rv < DV

    if KEEP > 0:
        kept = tl.load(tl.load(ZN_ptr + n).to(tl.pointer_type(tl.int32)))
        if SETTLE:
            if kept == 0:                                     # nothing kept: the state is left alone (a session back on its own settles at every step)
                return
    s_off = h * s_sh + rk[:, None] * s_sk + rv[None, :] * s_sv
    s = tl.load(SIN_ptr + s_off, mask=vm[None, :], other=0.0).to(tl.float32)   # SIN = S, or a rewind's S0 snapshot (replay)
    if RECORD_S:                                              # rewind by replay: S0 once + the call's per-row inputs (KiB), not S per row
        tl.store(SREC_ptr + s_off, s, mask=vm[None, :])

    if KEEP > 0:                                              # lazy store: the session's kept rows (packed as spec/kda_rec.xrec_views) are applied again in registers
        X_ptr = tl.multiple_of(tl.load(ZREC_ptr + n).to(tl.pointer_type(tl.float32)), 16)
        s_x = NH * (2 * DK + DV + 1)
        for i in range(kept):
            x = X_ptr + i * s_x
            ki = tl.load(x + h * DK + rk)
            vi = tl.load(x + 2 * NH * DK + h * DV + rv, mask=vm, other=0.0)
            bi = tl.load(x + NH * (2 * DK + DV) + h)
            if G_SCALAR:
                s = s * tl.exp(tl.load(x + NH * DK + h))
            else:
                s = s * tl.exp(tl.load(x + NH * DK + h * DK + rk))[:, None]
            s = s + ki[:, None] * ((vi - tl.sum(s * ki[:, None], axis=0)) * bi)[None, :]

    for t in range(T):
        kt = tl.load(K_ptr + t * s_kt + h * s_kh + rk).to(tl.float32)
        qt = tl.load(Q_ptr + t * s_qt + h * s_qh + rk).to(tl.float32)
        vt = tl.load(V_ptr + t * s_vt + h * s_vh + rv, mask=vm, other=0.0).to(tl.float32)
        bt = tl.load(B_ptr + t * s_bt + h).to(tl.float32)

        if G_SCALAR:
            graw = tl.load(G_ptr + t * s_gt + h).to(tl.float32)
            gt = tl.exp(graw)
            s = s * gt
        else:
            graw = tl.load(G_ptr + t * s_gt + h * s_gh + rk).to(tl.float32)
            gt = tl.exp(graw)
            s = s * gt[:, None]
        if RECORD_S:
            tl.store(XV_ptr + t * s_xt + h * DV + rv, vt, mask=vm)
            if bv == 0:
                tl.store(XK_ptr + t * s_xt + h * DK + rk, kt)
                tl.store(XB_ptr + t * s_xt + h, bt)
                if G_SCALAR:
                    tl.store(XG_ptr + t * s_xt + h, graw)
                else:
                    tl.store(XG_ptr + t * s_xt + h * DK + rk, graw)
        proj = tl.sum(s * kt[:, None], axis=0)
        delta = (vt - proj) * bt
        s = s + kt[:, None] * delta[None, :]
        if STORE_O:
            o = tl.sum(s * qt[:, None], axis=0)
            tl.store(O_ptr + t * s_ot + h * s_oh + rv, o, mask=vm)

    if KEEP > 0 and not SETTLE:
        if kept < KEEP:                                       # this row joins the kept ones, the state in memory stays as it is (T = 1)
            x = X_ptr + kept * s_x
            tl.store(x + 2 * NH * DK + h * DV + rv, tl.load(V_ptr + h * s_vh + rv, mask=vm, other=0.0).to(tl.float32), mask=vm)
            if bv == 0:
                tl.store(x + h * DK + rk, tl.load(K_ptr + h * s_kh + rk).to(tl.float32))
                tl.store(x + NH * (2 * DK + DV) + h, tl.load(B_ptr + h).to(tl.float32))
                if G_SCALAR:
                    tl.store(x + NH * DK + h, tl.load(G_ptr + h).to(tl.float32))
                else:
                    tl.store(x + NH * DK + h * DK + rk, tl.load(G_ptr + h * s_gh + rk).to(tl.float32))
        else:
            tl.store(S_ptr + s_off, s, mask=vm[None, :])
    else:
        tl.store(S_ptr + s_off, s, mask=vm[None, :])


@triton.jit
def _kept_rows_kernel(ZN_ptr, KEEP: tl.constexpr):
    """after a lazy launch: one more kept row, none once the state was stored"""
    p = tl.load(ZN_ptr + tl.program_id(0)).to(tl.pointer_type(tl.int32))
    n = tl.load(p)
    tl.store(p, tl.where(n < KEEP, n + 1, 0))


KEPT_ROWS = 3        # rows a session keeps before its state is stored: 1 store in 4 steps


def put_off(Ss) -> bool:
    """are these states, rewritten by one launch, worth the kept rows (caps.lazy_state_bytes)?"""
    from kyojin_core.backends import caps
    return len(Ss) * Ss[0].numel() * 4 >= caps.build().lazy_state_bytes


def keep_buffers(S):
    """(kept input rows, their count) of a state [H, DK, DV] whose store is put off"""
    return S.new_zeros((KEPT_ROWS, xrec_width(*S.shape))), torch.zeros(16, dtype=torch.int32, device=S.device)


def kda_settle(S, zrec, zn, g_scalar: bool) -> None:
    """S := the state after its kept rows, none kept: the ops of the launches that kept them, so the bits of a store at every step. Capture-safe with a made table"""
    tabs = session_offsets([S]), session_offsets([zrec]), session_offsets([zn])
    if any(t is None for t in tabs):
        raise RuntimeError("a recurrent state with kept rows entered a capture before any eager step")
    _launch(S, S, S, None, zrec, zrec, zrec, zrec[:, :1], zrec, zrec[:1], 0, g_scalar, False, False, soff=tabs[0], keep=tabs[1:], settle=True)
    zn.zero_()


def _check_rows(S, q, k, v, g, beta) -> None:
    """shapes of q / k [T, H, DK], v [T, H, DV], g [T, H(, DK)], beta [T, H] over a state [H, DK, DV] fp32"""
    T, H, DK = q.shape
    DV = v.shape[-1]
    assert k.shape == (T, H, DK) and v.shape == (T, H, DV) and beta.shape == (T, H)
    assert (g.shape == (T, H) if g.dim() == 2 else g.shape == (T, H, DK))
    assert S.shape == (H, DK, DV) and S.dtype == torch.float32
    assert DK > 0 and (DK & (DK - 1)) == 0 and DK <= 256


def kda_recurrence(
    S: torch.Tensor,
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    g: torch.Tensor,
    beta: torch.Tensor,
    s_rec: torch.Tensor | None = None,
    out: torch.Tensor | None = None,
    x_rec: torch.Tensor | None = None,
    table: torch.Tensor | None = None,
    keep: tuple | None = None,
    rec_tables: tuple | None = None,
) -> torch.Tensor:
    """In-place KDA/GDN state recurrence: S [H, DK, DV] fp32; q/k [T, H, DK], g [T, H, DK] or [T, H], v [T, H, DV], beta [T, H] -> out [T, H, DV] fp32.
    Rewind records (spec/kda_rec: replay) when `s_rec` ([>=1, H, DK, DV] fp32) and `x_rec` ([>=T, xrec_width] fp32) are given with T > 1: the
    same single pass stores the state it starts from in s_rec[0] and its fp32 input rows in x_rec[:T] (kda_replay re-runs any first rows).
    `out`: a preallocated [T, H, DV] fp32 output with unit last stride (e.g. rows of a larger one), written and returned.
    table (session_offsets): row n is session n's one row on its own state, `S` the first of them; each row bitwise the per-session call.
    keep (tables of the sessions' keep_buffers): the state is written back one step in KEPT_ROWS + 1, the rows since then are kept and applied again: same bits"""
    T, H, DK = q.shape
    DV = v.shape[-1]
    g_scalar = g.dim() == 2
    _check_rows(S, q, k, v, g, beta)
    if out is None:
        out = torch.empty((T, H, DV), dtype=torch.float32, device=S.device)
    else:
        assert out.shape == (T, H, DV) and out.dtype == torch.float32 and out.stride(2) == 1
    if T == 0 or H == 0 or DV == 0:
        return out
    qc = q.float().contiguous()
    kc = k.float().contiguous()
    vc = v.float().contiguous()
    gc = g.float().contiguous()
    bc = beta.float().contiguous()
    if table is not None:
        assert table.shape[0] > 0 and T % table.shape[0] == 0
        B = int(table.shape[0])
        R = T // B
        assert keep is None or R == 1
        rec = s_rec is not None and x_rec is not None and R > 1 and rec_tables is not None
        if rec:
            assert rec_tables[0].shape[0] == B and rec_tables[1].shape[0] == B
            assert s_rec.shape[0] >= 1 and s_rec.shape[1:] == S.shape and s_rec.dtype == S.dtype and s_rec[0].stride() == S.stride()
            assert x_rec.shape[0] >= R and x_rec.shape[1] == xrec_width(H, DK, DV) and x_rec.dtype == torch.float32 and x_rec.stride(1) == 1
        _launch(S, S, s_rec[0] if rec else S, x_rec if rec else None, qc, kc, vc, gc, bc, out, R, g_scalar, rec, True, soff=table, keep=keep,
                sroff=rec_tables[0] if rec else None, xroff=rec_tables[1] if rec else None)
    else:
        rec = s_rec is not None and x_rec is not None and T > 1
        if rec:
            assert s_rec.shape[0] >= 1 and s_rec.shape[1:] == S.shape and s_rec.dtype == S.dtype and s_rec[0].stride() == S.stride()
            assert x_rec.shape[0] >= T and x_rec.shape[1] == xrec_width(H, DK, DV) and x_rec.dtype == torch.float32 and x_rec.stride(1) == 1
        _launch(S, S, s_rec[0] if rec else S, x_rec if rec else None, qc, kc, vc, gc, bc, out, T, g_scalar, rec, True, soff=None, keep=keep)
    if keep is not None:
        _kept_rows_kernel[(T,)](keep[1], KEEP=KEPT_ROWS, num_warps=1)
    return out


def _launch(S, s_in, s0, x, qc, kc, vc, gc, bc, out, T, g_scalar, rec, store_o, soff=None, keep=None, settle=False, sroff=None, xroff=None):
    """the one launch of _kda_recurrence_kernel. soff: session-batched flat grid, B * T rows of q .. out (session-major), each state at address soff[n]"""
    H, DK, DV = S.shape
    if x is not None:
        xk, xg, xv, xb = xrec_views(x, H, DK, DV, g_scalar)
        sx = x.stride(0)
    else:
        xk = xg = xv = xb = S
        sx = 0
    # Prefill recurrence: BV=64/nw=2 reads q/k/g once per 64 V columns instead of twice more
    # (T=8192 DV=128: 15.54 -> 12.12 ms; maxdiff 2.8e-9). Keep the single-step/verify/replay
    # (store_o False or rec) launches unchanged: replay must match its recorded kernel.
    fast = bool(store_o and not rec and T >= 512 and DV >= 64 and DK <= 128)
    BV = 64 if fast else (32 if DV >= 32 else max(16, triton.next_power_of_2(DV)))
    nw = 2 if fast else 4
    nbv = triton.cdiv(DV, BV)
    grid, sess = ((H, nbv), {}) if soff is None else ((int(soff.shape[0]) * H * nbv,), dict(SOFF_ptr=soff, SROFF_ptr=sroff, XROFF_ptr=xroff, NH=H, SESS=True))
    if keep is not None:
        sess.update(ZREC_ptr=keep[0], ZN_ptr=keep[1], KEEP=KEPT_ROWS, SETTLE=settle)
    _kda_recurrence_kernel[grid](
        S, s0, qc, kc, vc, gc, bc, out, T,
        s_in, xk, xg, xv, xb, sx,
        S.stride(0), S.stride(1), S.stride(2),
        0,
        qc.stride(0), qc.stride(1),
        kc.stride(0), kc.stride(1),
        vc.stride(0), vc.stride(1),
        gc.stride(0), 0 if g_scalar else gc.stride(1),
        bc.stride(0), out.stride(0), out.stride(1),
        DK=DK, DV=DV, BV=BV, G_SCALAR=g_scalar, RECORD_S=rec, STORE_O=store_o, num_warps=nw, **sess,
    )


def kda_replay(S: torch.Tensor, s0: torch.Tensor, x: torch.Tensor, keep: int, g_scalar: bool) -> None:
    """S := the state after the first `keep` recorded rows from S0 (spec/kda_rec.replay): the recording kernel's own per-row ops, reading
    its inputs back from the packed record x (same fp32 values, same strides), no output rows"""
    H, DK, DV = S.shape
    if keep <= 0:
        S.copy_(s0)
        return
    k, g, v, b = xrec_views(x[:keep], H, DK, DV, g_scalar)
    _launch(S, s0, S, None, k, k, v, g, b, S, int(keep), g_scalar, False, False)


def _into(h) -> int:
    """bytes from the aligned start of its block to a window (0: a buffer of its own; else a view into a wider one)"""
    return h.data_ptr() % 64


def session_offsets(ts, into: int = 0) -> torch.Tensor | None:
    """int64 device table of the tensors' addresses: one session-batched launch reaches every session's own state (absolute addresses: element offsets
    from one base go negative / past 2 GB between separate allocations, which the AMD backend's 32-bit buffer offsets do not hold).
    None = not available (unaligned, or a capture before any eager step: the caller keeps its per-session launches)."""
    from kyojin_core.backends.torch_static_store import address_table
    at = tuple(t.data_ptr() - into for t in ts)
    return None if any(p % 64 for p in at) else address_table(ts[0].device, at)      # the kernels assume 64-byte aligned sessions (allocator blocks: 512 B)


def session_tables(hists, Ss):
    """(address table of the histories, of the recurrent states) of sessions that share one layout, else None"""
    h0, S0 = hists[0], Ss[0]
    alike = lambda a, b: a.shape == b.shape and a.dtype == b.dtype and a.stride() == b.stride() and a.device == b.device
    if S0.dtype != torch.float32 or not (all(alike(h, h0) for h in hists) and all(alike(S, S0) for S in Ss)):
        return None
    if any(_into(h) != _into(h0) for h in hists):
        return None
    hoff, soff = session_offsets(hists, _into(h0)), session_offsets(Ss)
    return None if hoff is None or soff is None else (hoff, soff)


def kda_gated_rmsnorm(
    o: torch.Tensor,
    z: torch.Tensor,
    norm: torch.Tensor,
    eps: float,
    out_dtype: torch.dtype,
    gate_sigmoid: bool = True,
    rows_of: int | None = None,
) -> torch.Tensor:
    """Fused per-head RMSNorm * norm * (sigmoid | silu)(z) -> [T, H * DV] in `out_dtype`.
    rows_of: pick the kernel as for a call of `rows_of` rows (session-batched rows stay bitwise the per-session calls)."""
    T, H, DV = o.shape
    if T == 0 or H == 0 or DV == 0:
        return torch.empty((T, H * DV), dtype=out_dtype, device=o.device)
    assert DV <= 512 and z.shape == (T, H, DV)
    wc = norm.reshape(-1).contiguous()
    assert wc.numel() == DV, f"norm numel {wc.numel()} != DV {DV}"
    y = torch.empty((T, H, DV), dtype=out_dtype, device=o.device)
    # prefill / multi-row: 4 rows per program (one 128-wide row per program ran ~15-30 GB/s, this ~215 GB/s on gfx1151), else one
    gated_rmsnorm(o.contiguous(), wc, y, z.contiguous(), eps, silu=not gate_sigmoid, exact=False,
                  rows=4 if (T if rows_of is None else rows_of) * H >= 64 else 1, num_warps=4)
    return y.reshape(T, H * DV)


@triton.jit
def _conv_silu_bf16_kernel(M_ptr, H_ptr, W_ptr, Y_ptr, T, C, s_mt, s_ht, s_w0, s_w1, s_yt, BC: tl.constexpr, BT: tl.constexpr):
    """y[t, c] = silu(sum_j w[c, j] x[t + j - 3, c]) in bf16, x = [hist(3); mixed] read in place (no concat), fp32 accumulate."""
    c = tl.program_id(0) * BC + tl.arange(0, BC)
    t0 = tl.program_id(1) * BT
    m = c < C
    w0, w1, w2, w3 = _kda_taps(W_ptr, c, m, s_w0, s_w1)
    if t0 >= 3:
        x0 = tl.load(M_ptr + (t0 - 3) * s_mt + c, mask=m, other=0.0).to(tl.float32)
        x1 = tl.load(M_ptr + (t0 - 2) * s_mt + c, mask=m, other=0.0).to(tl.float32)
        x2 = tl.load(M_ptr + (t0 - 1) * s_mt + c, mask=m, other=0.0).to(tl.float32)
    else:
        x0 = tl.load(H_ptr + 0 * s_ht + c, mask=m, other=0.0).to(tl.float32)
        x1 = tl.load(H_ptr + 1 * s_ht + c, mask=m, other=0.0).to(tl.float32)
        x2 = tl.load(H_ptr + 2 * s_ht + c, mask=m, other=0.0).to(tl.float32)
    for i in range(BT):
        t = t0 + i
        if t < T:
            x3 = tl.load(M_ptr + t * s_mt + c, mask=m, other=0.0).to(tl.float32)
            a = x0 * w0 + x1 * w1 + x2 * w2 + x3 * w3
            y = a / (1.0 + tl.exp(-a))
            tl.store(Y_ptr + t * s_yt + c, y.to(Y_ptr.dtype.element_ty), mask=m)
            x0, x1, x2 = x1, x2, x3


def conv_silu_bf16_prefill(mixed: torch.Tensor, hist: torch.Tensor, taps: torch.Tensor, block_c: int = 256, block_t: int = 64,
                           dtype: torch.dtype = torch.bfloat16) -> torch.Tensor:
    """Prefill (T >= 3) causal 4-tap conv + SiLU over [hist; mixed] -> dtype (bf16 default) [T, C] (fp32 accumulate); hist [3, C] <- last 3 rows of mixed.
    The gated delta-net chunk kernel input row (q | k | v) without the L2-norm / head repeat."""
    T, C = mixed.shape
    assert T >= 3 and hist.shape == (3, C) and taps.shape == (C, 4) and mixed.stride(1) == 1 and hist.stride(1) == 1
    y = torch.empty((T, C), dtype=dtype, device=mixed.device)
    _conv_silu_bf16_kernel[(triton.cdiv(C, block_c), triton.cdiv(T, block_t))](
        mixed, hist, taps, y, T, C, mixed.stride(0), hist.stride(0), taps.stride(0), taps.stride(1), y.stride(0),
        BC=block_c, BT=block_t, num_warps=4)
    return y


@triton.jit
def _softplus(a):
    e = tl.exp(a)                                                          # torch softplus (threshold 20): log1p(exp(a));
    u = 1.0 + e                                                            # log(u) * e / (u - 1) is log1p(e), the bare log(u) loses a negative a
    return tl.where(a > 20.0, a, tl.where(u == 1.0, e, tl.log(u) * (e / (u - 1.0))))


@triton.jit
def _gdn_gates_kernel(A_ptr, B_ptr, ALOG_ptr, DT_ptr, G_ptr, BETA_ptr, N, H, BN: tl.constexpr):
    i = tl.program_id(0) * BN + tl.arange(0, BN)
    m = i < N
    h = i % H
    a = tl.load(A_ptr + i, mask=m, other=0.0).to(tl.float32) + tl.load(DT_ptr + h, mask=m, other=0.0).to(tl.float32)
    b = tl.load(B_ptr + i, mask=m, other=0.0).to(tl.float32)
    tl.store(G_ptr + i, -tl.exp(tl.load(ALOG_ptr + h, mask=m, other=0.0).to(tl.float32)) * _softplus(a), mask=m)
    tl.store(BETA_ptr + i, 1.0 / (1.0 + tl.exp(-b)), mask=m)


@triton.jit
def _gdn_gates_proj_kernel(X_ptr, WA_ptr, WB_ptr, ALOG_ptr, DT_ptr, G_ptr, BETA_ptr, H, D: tl.constexpr, sx, BD: tl.constexpr):
    p = tl.program_id(0)                                                   # [0, H): x . wa[h] -> g[h] ; [H, 2H): x . wb[h] -> beta[h]  (2H programs: twice the
    t = tl.program_id(1)                                                   # loads in flight of one program per head; each dot is reduced as before)
    is_b = p >= H
    h = tl.where(is_b, p - H, p)
    W_ptr = tl.where(is_b, WB_ptr, WA_ptr)
    acc = tl.zeros([1, BD], dtype=tl.float32)
    for d0 in range(0, D, BD):                                             # D constexpr: one specialisation per model width, unrolled loop
        d = d0 + tl.arange(0, BD)
        dm = d < D
        xv = tl.load(X_ptr + t * sx + d, mask=dm, other=0.0).to(tl.float32)[None, :]
        acc += tl.load(W_ptr + h * D + d[None, :], mask=dm[None, :], other=0.0).to(tl.float32) * xv
    y = tl.sum(acc, axis=1)
    o = tl.arange(0, 1)
    if is_b:
        tl.store(BETA_ptr + t * H + h + o, 1.0 / (1.0 + tl.exp(-y)))
    else:
        a = y + tl.load(DT_ptr + h + o).to(tl.float32)
        tl.store(G_ptr + t * H + h + o, -tl.exp(tl.load(ALOG_ptr + h + o).to(tl.float32)) * _softplus(a))


GATES_PROJ_ROWS = 16


def gdn_gates_proj_ok(x, wa, wb, A_log, dt_bias) -> bool:
    """decode / verify rows (T <= 16) of a gated delta-net whose a / b projections are plain stored matrices [H, D] (fp32 / fp16 / bf16) on x's CUDA device
    (ROCm: opt-in via KYOJIN_ROCM_GDN_GATES_PROJ=1 until gfx1151 ABBA proves it beats separate launches)"""
    alt = getattr(torch.version, "hip", None)
    env = __import__("os").environ.get("KYOJIN_ROCM_GDN_GATES_PROJ") if alt else None
    alt_ok = env == "1"
    return (x.is_cuda and (not alt or alt_ok)
            and x.dim() == 2 and 1 <= x.shape[0] <= GATES_PROJ_ROWS and x.stride(1) == 1
            and x.dtype in (torch.float32, torch.float16, torch.bfloat16)
            and all(torch.is_tensor(w) and w.dim() == 2 and w.is_contiguous() and w.device == x.device and w.dtype in (torch.float32, torch.float16, torch.bfloat16)
                    for w in (wa, wb))
            and wa.shape == wb.shape and wa.shape[1] == x.shape[1] and A_log.numel() == wa.shape[0] == dt_bias.numel())


def gdn_gates_proj(x: torch.Tensor, wa: torch.Tensor, wb: torch.Tensor, A_log: torch.Tensor, dt_bias: torch.Tensor):
    """gdn_gates(x @ wa.T, x @ wb.T, A_log, dt_bias) in ONE launch for gdn_gates_proj_ok rows (was gemv + reduce per projection + the gates launch):
    the projections are summed in fp32 and never rounded to the stream dtype (the two-step path rounds a / b to x's dtype first)"""
    T, D = x.shape
    H = wa.shape[0]
    g = torch.empty((T, H), dtype=torch.float32, device=x.device)
    beta = torch.empty_like(g)
    # one projection row per program (2H x T programs, latency-bound read of 2 x H x D); RTX 3090 T=1, L2-cold weights: q27 D 5120 H 48
    # 5.23 -> 4.01 us, q35 D 2048 H 32 3.20 -> 2.56 us vs one head per program; same values bit for bit when D % 512 == 0 (an ulp on a masked tail)
    _gdn_gates_proj_kernel[(2 * H, T)](x, wa, wb, A_log.reshape(-1).contiguous(), dt_bias.reshape(-1).contiguous(), g, beta, H, D, x.stride(0),
                                       BD=512, num_warps=4)
    return g, beta


def gdn_gates(a_raw: torch.Tensor, b_raw: torch.Tensor, A_log: torch.Tensor, dt_bias: torch.Tensor):
    """gated delta-net decay + write strength in one launch: g = -exp(A_log) * softplus(a + dt_bias), beta = sigmoid(b), fp32 [T, H]
    (replaces ~8 torch elementwise launches per layer: two fp32 casts, softplus, exp, neg-mul, sigmoid, adds)."""
    T, H = a_raw.shape
    a, b = a_raw.contiguous(), b_raw.contiguous()
    g = torch.empty((T, H), dtype=torch.float32, device=a.device)
    beta = torch.empty_like(g)
    N = T * H
    if N:
        _gdn_gates_kernel[(triton.cdiv(N, 256),)](a, b, A_log.reshape(-1).contiguous(), dt_bias.reshape(-1).contiguous(), g, beta, N, H, BN=256, num_warps=4)
    return g, beta
