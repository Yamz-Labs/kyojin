"""
One-launch gated RMS norm of a recurrent mixer, the one Triton body: the T = 1 / prefill rows of kda_triton and the plain per-head
norm of ext.gdn_fn.GatedRMSNorm (gate applied after the weighted norm; norm.cu is not built on ROCm):

    h = x.float() * rsqrt(mean(x.float()^2) + eps)
    y = (h * w.float() * (silu | sigmoid)(g.float())).to(y.dtype)

exact (ROCm) is bit-exact vs torch's chain: exp via libdevice without FMA contraction, rsqrt as fp64 1/sqrt (torch's is correctly
rounded), the row sum in torch's reduce_kernel order (NT = 32 threads x float4), and an explicit RNE fp16 rounding
that keeps the sign of zero (bitwise check via int16 views, scratch/dg/s6_check.py).
Imported lazily: Triton compiles on first use.
"""
import torch
import triton
import triton.language as tl
from triton.language.extra import libdevice


@triton.jit
def _pair(q, BR: tl.constexpr, N: tl.constexpr):
    return tl.sum(tl.reshape(q, (BR, N // 2, 2)), axis = 2)


@triton.jit
def _torch_rowsum(x_ptr, o_r, m, D: tl.constexpr, BR: tl.constexpr, NT: tl.constexpr):
    t = tl.arange(0, NT)
    a0 = tl.zeros((BR, NT), tl.float32); a1 = tl.zeros((BR, NT), tl.float32)
    a2 = tl.zeros((BR, NT), tl.float32); a3 = tl.zeros((BR, NT), tl.float32)
    for i in tl.static_range(D // (4 * NT)):
        b = o_r[:, None] * D + (i * NT + t[None, :]) * 4
        v = tl.load(x_ptr + b + 0, mask = m, other = 0.0).to(tl.float32); a0 += v * v
        v = tl.load(x_ptr + b + 1, mask = m, other = 0.0).to(tl.float32); a1 += v * v
        v = tl.load(x_ptr + b + 2, mask = m, other = 0.0).to(tl.float32); a2 += v * v
        v = tl.load(x_ptr + b + 3, mask = m, other = 0.0).to(tl.float32); a3 += v * v
    q = ((a0 + a1) + a2) + a3
    if NT >= 64: q = _pair(q, BR, 64)
    if NT >= 32: q = _pair(q, BR, 32)
    if NT >= 16: q = _pair(q, BR, 16)
    if NT >= 8: q = _pair(q, BR, 8)
    if NT >= 4: q = _pair(q, BR, 4)
    if NT >= 2: q = _pair(q, BR, 2)
    return tl.reshape(q, (BR,))


@triton.jit(do_not_specialize = ["R"])
def gated_rmsnorm_kernel(
    x_ptr, g_ptr, w_ptr, y_ptr, R, eps,
    D: tl.constexpr, BD: tl.constexpr, BR: tl.constexpr, NT: tl.constexpr, SILU: tl.constexpr, EXACT: tl.constexpr,
):
    i_r = tl.program_id(0).to(tl.int64)
    o_r = i_r * BR + tl.arange(0, BR)
    o_d = tl.arange(0, BD)                             # BD: the next power of two of the row width D
    m = (o_r[:, None] < R) & (o_d[None, :] < D)
    p = o_r[:, None] * D + o_d[None, :]
    xf = tl.load(x_ptr + p, mask = m, other = 0.0).to(tl.float32)
    gf = tl.load(g_ptr + p, mask = m, other = 0.0).to(tl.float32)      # loads first: 5 % faster on gfx1151 than loading g after the row sum
    w = tl.load(w_ptr + o_d, mask = o_d < D, other = 0.0).to(tl.float32)
    if NT > 0:
        # torch's reduce_kernel order for a contiguous 128-wide row: NT threads, each loads float4 vectors
        # (4 accumulators, one per lane), folds them ((a0 + a1) + a2) + a3, then a pairwise tree across threads
        ss = _torch_rowsum(x_ptr, o_r, o_r[:, None] < R, D, BR, NT)
    else:
        ss = tl.sum(xf * xf, axis = 1)
    var = ss * (1.0 / D) + eps
    if EXACT:
        # torch.rsqrt is correctly rounded on ROCm; libdevice.rsqrt (v_rsq_f32) differs by an ulp on ~11% of inputs.
        # 1/sqrt in fp64 rounded to fp32 matches it bit for bit (scratch/dg/s6_exact.py); one per row, so cheap
        r = (1.0 / tl.sqrt(var.to(tl.float64))).to(tl.float32)
    else:
        r = tl.rsqrt(var)
    h = xf * r[:, None]
    h = h * w[None, :]
    if EXACT:
        if SILU:
            h = h * (gf / (1.0 + libdevice.exp(-gf)))  # torch silu: x / (1 + exp(-x))
        else:
            h = h * (1.0 / (1.0 + libdevice.exp(-gf)))
    else:
        h = h * (gf * tl.sigmoid(gf) if SILU else tl.sigmoid(gf))
    if EXACT and y_ptr.dtype.element_ty == tl.float16:
        # Triton's fp32 -> fp16 cast on gfx1151 is not round-to-nearest-even on ties (~1e3 of 16.7M values off by
        # an ulp, fp_downcast_rounding = "rtne" does not change it). Round in fp32 first so the cast is exact:
        # normal range via the integer RNE trick on the low 13 mantissa bits, subnormal range via the 0.5 add/sub trick
        u = h.to(tl.uint32, bitcast = True)
        u = ((u + 0xFFF + ((u >> 13) & 1)) >> 13) << 13
        hn = u.to(tl.float32, bitcast = True)
        a = tl.abs(h)
        hs = (a + 0.5) - 0.5  # ulp(0.5) = 2^-24: RNE to the fp16 subnormal grid
        # restore the sign from the bits, not via h < 0: -0.0 must stay -0.0 (x == 0 with w < 0, or an underflowed gate)
        hs = (hs.to(tl.uint32, bitcast = True) | ((u >> 31) << 31)).to(tl.float32, bitcast = True)
        h = tl.where(a < 6.103515625e-05, hs, hn)
    tl.store(y_ptr + p, h.to(y_ptr.dtype.element_ty), mask = m)


def gated_rmsnorm(x: torch.Tensor, w: torch.Tensor, y: torch.Tensor, g: torch.Tensor, eps: float, *, silu: bool, exact: bool,
                  rows: int = 8, num_warps: int = 2) -> None:
    """
    y = x rsqrt(mean(x^2) + eps) w * (silu | sigmoid)(g), one launch of `rows` rows per program. x: (..., D) contiguous; g: same shape,
    contiguous; w: (D,); y: same shape as x, written in place. One weight row (groups = 1), gate after the norm.
    exact: bit for bit torch's fp32 chain (D a power of two >= 128); else the fast rounding (tl.rsqrt / tl.sigmoid, plain fp16 cast).
    """
    D = x.shape[-1]
    R = x.numel() // D
    # enable_fp_fusion = False: no FMA contraction, so x*x, the sum and the scaling match torch's separate kernels
    kw = dict(enable_fp_fusion = False) if exact else {}
    gated_rmsnorm_kernel[(triton.cdiv(R, rows),)](x, g, w, y, R, float(eps), D, triton.next_power_of_2(D), rows, 32 if exact else 0, silu, exact,
                                                 num_warps = num_warps, **kw)
