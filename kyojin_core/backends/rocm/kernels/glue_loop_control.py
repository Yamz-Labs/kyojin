"""Fused looped-core controller + rms-norm glue ops (Triton, gfx1151; same file runs on CPU with TRITON_INTERPRET=1).

control(cur, msg) = (1 - tanh(F h)) * cur + tanh(G h) * msg,  h = Down [rms(cur); rms(msg)]   (Down [64, 4608], G / F [2304, 64], rms eps 1e-6)
torch chain = 20 aten launches per call (2 x rms 10, cat, 3 GEMV, 2 tanh, rsub, 2 mul, add), 96 calls per token (24 applications x 4 controllers), 2.36 MB of fp32 weights per call.
Each op has one `*_body`; the `*_multi_kernel` entries only add the stream offsets.
Fused = 2 launches:
  _down_kernel  grid 64 (one program per row of Down): both row sums of squares, the dot with the raw rows, the rms scale applied to the dot -> h [T, 64] fp32 scratch
  _out_kernel   grid 2304 / BD: tanh gates from the G / F tiles and h, combine with cur / msg -> out
The single weighted rms norm is ext.portable_rmsnorm; only its multi-stream form (`rms_w_multi`, CUDA) lives here.
Weights may be fp32 (default), fp16 or bf16 COPIES made at load (SpanWalker `ctrl`): the kernels convert to fp32 on load, so the 227 MB / token of controller weights halve. Gate: relL2 of the output vs the fp32 path (micro job).
T <= 32 rows per call (control_fused_multi stays T <= 8). No host sync, no allocation inside a call when `scratch` is given: graph safe.
BACKEND-ONLY: decode on a portable core was tried and dropped: new / old at T 8 on Strix 2.1 (T 1: 0.60-0.66; RTX 3090 0.34-0.76).
"""
import torch
import triton
import triton.language as tl

from kyojin_core.backends.glue_triton import _rms, _tanh


R = 64            # controller rank
BLK = 4096        # power of two >= D (2304), masked


# ---- horizontal batching: S <= 4 INDEPENDENT controllers / norms of one step (e.g. the q / k / v input streams of an attention) in the launches
# of one. Stream s = program_id(1); its tensors are addressed by element offsets relative to stream 0's (`_offs`: no stacking copy, no pointer
# table, graph safe: the offsets are fixed for fixed buffers). Each program runs exactly the single-stream body (same loads, reductions and
# num_warps), so every controller stream's output is bit-identical to its own control_fused launch.
@triton.jit
def _sel(s, o1, o2, o3):
    # offsets are multiples of 16 elements (host contract, _offs): the stream pointers keep the alignment the single-stream launch is
    # specialized on, so the loads vectorize the same way and the reductions run in the same order (bit-identical outputs)
    return tl.multiple_of((s == 1).to(tl.int64) * o1 + (s == 2).to(tl.int64) * o2 + (s == 3).to(tl.int64) * o3, 16)


@triton.jit
def _down_body(CUR, MSG, WD, H, T, s_cur, s_msg, eps, D: tl.constexpr, BLOCK: tl.constexpr, RK: tl.constexpr):
    r = tl.program_id(0)
    k = tl.arange(0, BLOCK)
    km = k < D
    dc = tl.load(WD + r * 2 * D + k, mask=km, other=0.0).to(tl.float32)
    dm = tl.load(WD + r * 2 * D + D + k, mask=km, other=0.0).to(tl.float32)
    for t in range(T):
        xc = tl.load(CUR + t * s_cur + k, mask=km, other=0.0)
        xm = tl.load(MSG + t * s_msg + k, mask=km, other=0.0)
        rc = tl.rsqrt(tl.sum(xc * xc, 0) / D + eps)
        rm = tl.rsqrt(tl.sum(xm * xm, 0) / D + eps)
        tl.store(H + t * RK + r, tl.sum(xc * dc, 0) * rc + tl.sum(xm * dm, 0) * rm)


@triton.jit
def _out_body(CUR, MSG, WG, WF, H, OUT, T, s_cur, s_msg, s_out, BD: tl.constexpr, RK: tl.constexpr):
    d = tl.program_id(0) * BD + tl.arange(0, BD)
    r = tl.arange(0, RK)
    g_tile = tl.load(WG + d[:, None] * RK + r[None, :]).to(tl.float32)
    f_tile = tl.load(WF + d[:, None] * RK + r[None, :]).to(tl.float32)
    for t in range(T):
        h = tl.load(H + t * RK + r)
        g = _tanh(tl.sum(g_tile * h[None, :], 1))
        f = _tanh(tl.sum(f_tile * h[None, :], 1))
        c = tl.load(CUR + t * s_cur + d)
        m = tl.load(MSG + t * s_msg + d)
        tl.store(OUT + t * s_out + d, (1.0 - f) * c + g * m)


@triton.jit
def _down_kernel(CUR, MSG, WD, H, T, s_cur, s_msg, eps, D: tl.constexpr, BLOCK: tl.constexpr, RK: tl.constexpr):
    _down_body(CUR, MSG, WD, H, T, s_cur, s_msg, eps, D, BLOCK, RK)


@triton.jit
def _out_kernel(CUR, MSG, WG, WF, H, OUT, T, s_cur, s_msg, s_out, BD: tl.constexpr, RK: tl.constexpr):
    _out_body(CUR, MSG, WG, WF, H, OUT, T, s_cur, s_msg, s_out, BD, RK)


@triton.jit(do_not_specialize=["c1", "c2", "c3", "m1", "m2", "m3", "w1", "w2", "w3"])
def _down_multi_kernel(CUR, MSG, WD, H, T, s_cur, s_msg, eps, c1, c2, c3, m1, m2, m3, w1, w2, w3, D: tl.constexpr, BLOCK: tl.constexpr, RK: tl.constexpr):
    s = tl.program_id(1)
    _down_body(CUR + _sel(s, c1, c2, c3), MSG + _sel(s, m1, m2, m3), WD + _sel(s, w1, w2, w3), H + s * 8 * RK, T, s_cur, s_msg, eps, D, BLOCK, RK)


@triton.jit(do_not_specialize=["c1", "c2", "c3", "m1", "m2", "m3", "g1", "g2", "g3", "f1", "f2", "f3"])
def _out_multi_kernel(CUR, MSG, WG, WF, H, OUT, T, s_cur, s_msg, s_out, s_outs, c1, c2, c3, m1, m2, m3, g1, g2, g3, f1, f2, f3,
                      BD: tl.constexpr, RK: tl.constexpr):
    s = tl.program_id(1)
    _out_body(CUR + _sel(s, c1, c2, c3), MSG + _sel(s, m1, m2, m3), WG + _sel(s, g1, g2, g3), WF + _sel(s, f1, f2, f3), H + s * 8 * RK,
              OUT + s.to(tl.int64) * s_outs, T, s_cur, s_msg, s_out, BD, RK)


@triton.jit(do_not_specialize=["s_outs", "x1", "x2", "x3", "w1", "w2", "w3"])
def _rmsw_multi_kernel(X, W, OUT, s_x, s_out, s_outs, x1, x2, x3, w1, w2, w3, eps, D: tl.constexpr, BLOCK: tl.constexpr):
    s = tl.program_id(1)
    t = tl.program_id(0)
    k = tl.arange(0, BLOCK)
    km = k < D
    y = _rms(tl.load(X + _sel(s, x1, x2, x3) + t * s_x + k, mask=km, other=0.0), D, eps)
    y = y * tl.load(W + _sel(s, w1, w2, w3) + k, mask=km, other=0.0)
    tl.store(OUT + s.to(tl.int64) * s_outs + t * s_out + k, y, mask=km)


def control_fused(cur, msg, wdown, wgain, wforget, out, scratch=None, eps=1e-6):
    """cur / msg [T, D] fp32 contiguous; wdown [64, 2D], wgain / wforget [D, 64] (fp32 / fp16 / bf16); out [T, D] fp32; scratch [32, 64] fp32 (allocated here when None). Returns out."""
    T, D = cur.shape
    assert T <= 32 and wdown.shape == (R, 2 * D) and wgain.shape == (D, R) and wforget.shape == (D, R) and D % 32 == 0
    assert cur.stride(1) == 1 and msg.stride(1) == 1 and out.stride(1) == 1
    h = scratch if scratch is not None else torch.empty(32, R, dtype=torch.float32, device=cur.device)
    assert h.shape[0] >= T and h.shape[1] >= R
    _down_kernel[(R,)](cur, msg, wdown, h, T, cur.stride(0), msg.stride(0), eps, D=D, BLOCK=BLK, RK=R, num_warps=4)
    BD = 32
    _out_kernel[(D // BD,)](cur, msg, wgain, wforget, h, out, T, cur.stride(0), msg.stride(0), out.stride(0), BD=BD, RK=R, num_warps=2)
    return out


@triton.jit
def _down_pf_kernel(CUR, MSG, WD, H, T, s_cur, s_msg, eps, D: tl.constexpr, BT: tl.constexpr, BK: tl.constexpr, RK: tl.constexpr):
    """h[t] = rms_scale(cur[t]) * (cur[t] @ Down_c^T) + rms_scale(msg[t]) * (msg[t] @ Down_m^T) for BT rows: ONE pass over cur / msg (the sums of squares
    and the bf16 WMMA dots share the loads; the rms scale is a per-row scalar applied after the dot, as in the decode `_down_kernel`)"""
    t = tl.program_id(0) * BT + tl.arange(0, BT)
    tm = t < T
    r = tl.arange(0, RK)
    kk = tl.arange(0, BK)
    acc_c = tl.zeros((BT, RK), dtype=tl.float32)
    acc_m = tl.zeros((BT, RK), dtype=tl.float32)
    ss_c = tl.zeros((BT,), dtype=tl.float32)
    ss_m = tl.zeros((BT,), dtype=tl.float32)
    for k0 in range(0, D, BK):
        k = k0 + kk
        xc = tl.load(CUR + t[:, None] * s_cur + k[None, :], mask=tm[:, None], other=0.0).to(tl.float32)
        xm = tl.load(MSG + t[:, None] * s_msg + k[None, :], mask=tm[:, None], other=0.0).to(tl.float32)
        ss_c += tl.sum(xc * xc, 1)
        ss_m += tl.sum(xm * xm, 1)
        wc = tl.load(WD + r[None, :] * (2 * D) + k[:, None]).to(tl.bfloat16)          # [BK, RK] = Down_c^T chunk
        wm = tl.load(WD + r[None, :] * (2 * D) + D + k[:, None]).to(tl.bfloat16)
        acc_c = tl.dot(xc.to(tl.bfloat16), wc, acc_c)
        acc_m = tl.dot(xm.to(tl.bfloat16), wm, acc_m)
    sc = tl.rsqrt(ss_c / D + eps)
    sm = tl.rsqrt(ss_m / D + eps)
    h = acc_c * sc[:, None] + acc_m * sm[:, None]
    tl.store(H + t[:, None] * RK + r[None, :], h, mask=tm[:, None])


@triton.jit
def _out_pf_kernel(CUR, MSG, WG, WF, H, OUT, T, s_cur, s_msg, s_out, BT: tl.constexpr, BD: tl.constexpr, RK: tl.constexpr):
    """[BT, BD] tile of (1 - tanh(h @ F^T)) * cur + tanh(h @ G^T) * msg: the two rank-64 gate products as split bf16 WMMA dots, coalesced row loads"""
    t = tl.program_id(1) * BT + tl.arange(0, BT)
    tm = t < T
    d = tl.program_id(0) * BD + tl.arange(0, BD)
    r = tl.arange(0, RK)
    h = tl.load(H + t[:, None] * RK + r[None, :], mask=tm[:, None], other=0.0)
    h_hi = h.to(tl.bfloat16)                                    # h = hi + lo to ~2^-17 relative: two bf16 WMMAs per gate are near-fp32 (bf16 weights
    h_lo = (h - h_hi.to(tl.float32)).to(tl.bfloat16)            # exact); an fp32 tl.dot runs on FMAs on gfx11 (out kernel 4.8 vs 0.26 ms)
    gt = tl.load(WG + d[None, :] * RK + r[:, None]).to(tl.bfloat16)                    # [RK, BD] = G^T tile
    ft = tl.load(WF + d[None, :] * RK + r[:, None]).to(tl.bfloat16)
    g = _tanh(tl.dot(h_lo, gt, tl.dot(h_hi, gt)))
    f = _tanh(tl.dot(h_lo, ft, tl.dot(h_hi, ft)))
    c = tl.load(CUR + t[:, None] * s_cur + d[None, :], mask=tm[:, None], other=0.0).to(tl.float32)
    m = tl.load(MSG + t[:, None] * s_msg + d[None, :], mask=tm[:, None], other=0.0).to(tl.float32)
    tl.store(OUT + t[:, None] * s_out + d[None, :], (1.0 - f) * c + g * m, mask=tm[:, None])


def control_prefill(cur, msg, wdown, wgain, wforget, eps=1e-6, out=None):
    """Prefill (T > 8) loop_control. cur / msg [T, D] fp32 / fp16 / bf16 (unit column stride, read in place: no fp32 copies); wdown [64, 2D], wgain / wforget [D, 64] (used as bf16, the
    prefill cache already stores bf16 copies); -> out [T, D] fp32.
    2 launches; relL2 vs the fp32 reference `control_ref` 1.24e-3 at T 2048, tested. D a multiple of 32."""
    T, D = cur.shape
    assert msg.shape == cur.shape and wdown.shape == (R, 2 * D) and wgain.shape == (D, R) and wforget.shape == (D, R) and D % 32 == 0
    if cur.stride(1) != 1:
        cur = cur.contiguous()
    if msg.stride(1) != 1:
        msg = msg.contiguous()
    wdown, wgain, wforget = wdown.contiguous(), wgain.contiguous(), wforget.contiguous()
    h = torch.empty((T, R), dtype=torch.float32, device=cur.device)
    out = torch.empty((T, D), dtype=torch.float32, device=cur.device) if out is None else out
    # gfx1151 T 2048 D 2304: down 0.19 ms (195 GB/s on cur + msg), out 0.26 ms (218 GB/s, = a torch add of the same bytes). Larger tiles spill (out
    # BT 64 x BD 128: 1.17 ms)
    if T == 0:
        return out
    BT, BD = 16, 64 if D % 64 == 0 else 32
    _down_pf_kernel[(triton.cdiv(T, BT),)](cur, msg, wdown, h, T, cur.stride(0), msg.stride(0), eps, D=D, BT=BT, BK=BD, RK=R, num_warps=4)
    _out_pf_kernel[(D // BD, triton.cdiv(T, BT))](cur, msg, wgain, wforget, h, out, T, cur.stride(0), msg.stride(0), out.stride(0), BT=BT, BD=BD, RK=R, num_warps=4)
    return out


SMAX = 4


def _offs(ts):
    """element offsets of ts[1:] relative to ts[0] (same dtype), padded to 3; None unless every offset is a multiple of 16 elements and ts[0]
    is 16-byte aligned (the alignment the kernels assume, see _sel)"""
    b, es = ts[0].data_ptr(), ts[0].element_size()
    if b % 16:
        return None
    o = []
    for t in ts[1:]:
        d = t.data_ptr() - b
        if d % (16 * es):
            return None
        o.append(d // es)
    return o + [0] * (3 - len(o))


def _same(ts, shape, dtype=None, stride0=None):
    return all(t.shape == shape and t.stride(-1) == 1 and (dtype is None or t.dtype == dtype) and (stride0 is None or t.stride(0) == stride0)
               and t.device == ts[0].device for t in ts)


def control_multi_ok(curs, msgs, wds, wgs, wfs) -> bool:
    """CUDA only: on gfx1151 a load far from / below the base pointer returns zeros, so streams addressed by offset come out empty.
    S in 2..SMAX independent decode controllers the multi kernels take (fp32 [T <= 8, D] rows with one row stride per role, one weight dtype)"""
    S = len(curs)
    if torch.version.hip is not None or not (2 <= S <= SMAX and len(msgs) == len(wds) == len(wgs) == len(wfs) == S):
        return False
    T, D = curs[0].shape
    wd = wds[0]
    return (T <= 8 and D % 32 == 0 and D <= BLK and _same(curs, (T, D), torch.float32, curs[0].stride(0)) and _same(msgs, (T, D), torch.float32, msgs[0].stride(0))
            and _same(wds, (R, 2 * D), wd.dtype, 2 * D) and _same(wgs, (D, R), wd.dtype, R) and _same(wfs, (D, R), wd.dtype, R)
            and all(_offs(ts) is not None for ts in (curs, msgs, wds, wgs, wfs)))


def control_fused_multi(curs, msgs, wds, wgs, wfs, out, scratch=None, eps=1e-6):
    """S independent control_fused calls in 2 launches. out [S, T, D] fp32 (unit column stride); scratch [S, 8, 64] fp32 (allocated when None).
    Stream s of out equals control_fused(curs[s], msgs[s], wds[s], wgs[s], wfs[s]) bit for bit."""
    S = len(curs)
    T, D = curs[0].shape
    assert control_multi_ok(curs, msgs, wds, wgs, wfs) and out.shape == (S, T, D) and out.stride(2) == 1
    h = scratch if scratch is not None else torch.empty(S, 8, R, dtype=torch.float32, device=curs[0].device)
    c, m, w = _offs(curs), _offs(msgs), _offs(wds)
    _down_multi_kernel[(R, S)](curs[0], msgs[0], wds[0], h, T, curs[0].stride(0), msgs[0].stride(0), eps, *c, *m, *w, D=D, BLOCK=BLK, RK=R, num_warps=4)
    BD = 32
    _out_multi_kernel[(D // BD, S)](curs[0], msgs[0], wgs[0], wfs[0], h, out, T, curs[0].stride(0), msgs[0].stride(0), out.stride(1), out.stride(0),
                                    *c, *m, *_offs(wgs), *_offs(wfs), BD=BD, RK=R, num_warps=2)
    return out


def rms_w_multi_ok(xs, ws) -> bool:
    S = len(xs)
    if torch.version.hip is not None or not (2 <= S <= SMAX and len(ws) == S):
        return False
    T, D = xs[0].shape
    return (T <= 8 and D <= BLK and _same(xs, (T, D), torch.float32, xs[0].stride(0)) and _same(ws, (D,), torch.float32)
            and _offs(xs) is not None and _offs(ws) is not None)


def rms_w_multi(xs, ws, out, eps):
    """S independent weighted rms norms (one eps) in one launch; out [S, T, D] fp32; stream s = portable rmsnorm of (xs[s], ws[s]) to fp32 rounding (~7e-8).
    BACKEND-ONLY: CUDA horizontal batching; 3 streams 13.8 us vs 25.5 us as 3 portable launches (RTX 3090)"""
    S = len(xs)
    T, D = xs[0].shape
    assert rms_w_multi_ok(xs, ws) and out.shape == (S, T, D) and out.stride(2) == 1
    _rmsw_multi_kernel[(T, S)](xs[0], ws[0], out, xs[0].stride(0), out.stride(1), out.stride(0), *_offs(xs), *_offs(ws), eps, D=D, BLOCK=BLK, num_warps=4)
    return out
