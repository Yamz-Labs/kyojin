# Per-head L2 norm of the q / k rows, read straight from a strided view of the conv output ([B, T, H, D] with any token pitch), so the
# prefill takes no contiguous copy of q / k. A plain contiguous tensor is the H * D pitch case.
import torch
import triton
import triton.language as tl

# One fixed launch (8 rows per program, 8 warps = one row per warp): the sum over D rounds differently for other (BT, num_warps)
# (1 ulp bf16 on about 4 elements in a million), so a timing-picked config made the result depend on the autotune cache.
L2_BT, L2_WARPS = 8, 8


@triton.jit(do_not_specialize=["T"])
def l2norm_strided_kernel(x, y, eps, T, S, D: tl.constexpr, H: tl.constexpr, BD: tl.constexpr, BT: tl.constexpr):
    # rows o_t = token * H + head; input row address token * S + head * D (S = token pitch in elements), output contiguous
    i_t = tl.program_id(0).to(tl.int64)
    o_t = i_t * BT + tl.arange(0, BT)
    o_d = tl.arange(0, BD)
    m_t = o_t < T * H
    m_x = m_t[:, None] & (o_d[None, :] < D)
    p_x = x + (o_t // H)[:, None] * S + (o_t % H)[:, None] * D + o_d[None, :]
    p_y = y + o_t[:, None] * D + o_d[None, :]
    b_x = tl.load(p_x, mask=m_x, other=0.0).to(tl.float32)
    b_rstd = 1 / tl.sqrt(tl.sum(b_x * b_x, 1) + eps)
    b_y = b_x * b_rstd[:, None]
    tl.store(p_y, b_y.to(p_y.dtype.element_ty), mask=m_x)


def strided_ok(x):
    B, T, H, D = x.shape
    return x.stride(3) == 1 and x.stride(2) == D and x.stride(1) >= H * D and (B == 1 or x.stride(0) == T * x.stride(1)) \
        and x.stride(1) % 8 == 0 and x.storage_offset() % 8 == 0


def l2norm_strided(x, eps=1e-6):
    """x [B, T, H, D] with unit column / head strides (contiguous or strided_ok) -> contiguous normalised copy in x's dtype"""
    B, T, H, D = x.shape
    y = torch.empty((B, T, H, D), dtype=x.dtype, device=x.device)
    # rows of batch item b start at b * T * S; for B > 1 the flat row -> (token, head) map still holds because stride(0) == T * stride(1)
    l2norm_strided_kernel[(triton.cdiv(B * T * H, L2_BT),)](
        x=x, y=y, eps=eps, T=B * T, S=x.stride(1), D=D, H=H, BD=triton.next_power_of_2(D), BT=L2_BT, num_warps=L2_WARPS)
    return y
