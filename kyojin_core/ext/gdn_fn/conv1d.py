import torch
from .. import load_ext as _load_ext

# BACKEND-ONLY: short bf16 rows (decode, SD verify) keep the C++ op: the Triton kernel is not bit-equal (max abs 3.9e-3) and is
# slower eager (RTX 3090, dim 8192: T=1 31.7 vs 4.0 us, T=32 33.4 vs 19.5 us), though faster under graph replay (2.0 vs 3.3 us)
MAX_CUDA_SEQLEN = 32
MAX_CUDA_K = 16

import triton
import triton.language as tl


@triton.jit
def _causal_conv1d_update_slotted_kernel(
    x,
    conv_state,
    slots,
    weight,
    bias,
    out,
    dim: tl.constexpr,
    seq_len,             # runtime: chunk length varies per job; only masks and address math
    sxb, sxd, sxs,       # x strides (batch, channel, time): x may be a transposed fp16 view
    state_size: tl.constexpr,
    conv_kernel_size: tl.constexpr,
    history: tl.constexpr,
    has_bias: tl.constexpr,
    BLOCK_D: tl.constexpr,
    BLOCK_S: tl.constexpr,
    BLOCK_K: tl.constexpr,
    BLOCK_STATE: tl.constexpr,
    OUTPUT: tl.constexpr,
    STATE: tl.constexpr,
    TILED: tl.constexpr,
):
    """program (batch, channel tile, time tile). OUTPUT: causal conv taps over [conv_state | x] for the tile, + bias, SiLU, into out (bsz, seq, dim);
    STATE: advance conv_state [slot] (after the output, which reads the old one)."""
    pid_b = tl.program_id(0)
    pid_d = tl.program_id(1)
    offs_d = pid_d * BLOCK_D + tl.arange(0, BLOCK_D)
    slot = tl.load(slots + pid_b)
    mask_d = offs_d < dim

    if OUTPUT:
        offs_s = tl.arange(0, BLOCK_S)
        if TILED:                                    # one time tile (decode): offsets known at compile time
            offs_s += tl.program_id(2) * BLOCK_S
        mask_s = offs_s < seq_len
        acc = tl.zeros((BLOCK_D, BLOCK_S), dtype = tl.float32)
        for k in range(BLOCK_K):
            if k < conv_kernel_size:
                src_t = offs_s + k + 1
                from_x = src_t >= conv_kernel_size
                x_t = src_t - conv_kernel_size
                state_vals = tl.load(
                    conv_state + (slot * dim + offs_d[:, None]) * state_size + src_t[None, :],
                    mask = mask_d[:, None] & mask_s[None, :] & (src_t[None, :] < conv_kernel_size),
                    other = 0.0,
                )
                x_vals = tl.load(
                    x + pid_b * sxb + offs_d[:, None] * sxd + x_t[None, :] * sxs,
                    mask = mask_d[:, None] & mask_s[None, :] & from_x[None, :] & (x_t[None, :] >= 0),
                    other = 0.0,
                )
                x_vals = x_vals.to(conv_state.dtype.element_ty)
                vals = tl.where(from_x[None, :], x_vals, state_vals)
                w = tl.load(weight + offs_d * conv_kernel_size + k, mask = mask_d, other = 0.0)
                acc += vals * w[:, None]
        if has_bias:
            b = tl.load(bias + offs_d, mask = mask_d, other = 0.0)
            acc += b[:, None]
        acc = acc * tl.sigmoid(acc)
        tl.store(out + (pid_b * seq_len + offs_s[None, :]) * dim + offs_d[:, None], acc, mask = mask_d[:, None] & mask_s[None, :])

    if STATE:
        offs_state = tl.arange(0, BLOCK_STATE)
        mask_state = offs_state < state_size
        history_write_size = tl.where(state_size < conv_kernel_size + seq_len, state_size, conv_kernel_size + seq_len)
        state_write_size = tl.where(history, history_write_size, conv_kernel_size)
        dst_start = tl.where(history, state_size - state_write_size, 0)
        history_src_start = tl.where(conv_kernel_size + seq_len > state_size, conv_kernel_size + seq_len - state_size, 0)
        no_history_start = seq_len
        src_t = tl.where(history, history_src_start + offs_state - dst_start, no_history_start + offs_state)
        valid_state = (offs_state >= dst_start) & (offs_state < dst_start + state_write_size)
        from_x = src_t >= conv_kernel_size
        x_t = src_t - conv_kernel_size
        state_vals = tl.load(
            conv_state + (slot * dim + offs_d[:, None]) * state_size + src_t[None, :],
            mask = mask_d[:, None] & valid_state[None, :] & (src_t[None, :] >= 0) & (src_t[None, :] < conv_kernel_size),
            other = 0.0,
        )
        x_vals = tl.load(
            x + pid_b * sxb + offs_d[:, None] * sxd + x_t[None, :] * sxs,
            mask = mask_d[:, None] & valid_state[None, :] & from_x[None, :] & (x_t[None, :] >= 0),
            other = 0.0,
        )
        x_vals = x_vals.to(conv_state.dtype.element_ty)
        new_state = tl.where(from_x[None, :], x_vals, state_vals)
        tl.store(
            conv_state + (slot * dim + offs_d[:, None]) * state_size + offs_state[None, :],
            new_state,
            mask = mask_d[:, None] & mask_state[None, :] & valid_state[None, :],
        )


@triton.jit
def _causal_conv1d_update_slotted_decode_kernel(x, conv_state, slots, weight, bias, out, dim: tl.constexpr, seq_len, sxb, sxd, sxs,
                                                state_size: tl.constexpr, conv_kernel_size: tl.constexpr, history: tl.constexpr,
                                                has_bias: tl.constexpr, BLOCK_D: tl.constexpr, BLOCK_S: tl.constexpr, BLOCK_K: tl.constexpr,
                                                BLOCK_STATE: tl.constexpr):
    """the decode entry (one time tile, output then state) of _causal_conv1d_update_slotted_kernel; a short signature on purpose: Triton's
    launcher pays for every parameter"""
    _causal_conv1d_update_slotted_kernel(x, conv_state, slots, weight, bias, out, dim, seq_len, sxb, sxd, sxs, state_size, conv_kernel_size,
                                         history, has_bias, BLOCK_D, BLOCK_S, BLOCK_K, BLOCK_STATE, True, True, False)


@triton.jit
def _causal_conv1d_update_slotted_output_k4_kernel(
    x,
    conv_state,
    slots,
    weight,
    bias,
    out,
    dim: tl.constexpr,
    seq_len,
    sxb, sxd, sxs,
    state_size: tl.constexpr,
    has_bias: tl.constexpr,
    BLOCK_D: tl.constexpr,
    BLOCK_S: tl.constexpr,
):
    pid_b = tl.program_id(0)
    pid_d = tl.program_id(1)
    pid_s = tl.program_id(2)

    offs_d = pid_d * BLOCK_D + tl.arange(0, BLOCK_D)
    mask_d = offs_d < dim
    w0 = tl.load(weight + offs_d * 4 + 0, mask = mask_d, other = 0.0)
    w1 = tl.load(weight + offs_d * 4 + 1, mask = mask_d, other = 0.0)
    w2 = tl.load(weight + offs_d * 4 + 2, mask = mask_d, other = 0.0)
    w3 = tl.load(weight + offs_d * 4 + 3, mask = mask_d, other = 0.0)
    if has_bias:
        b = tl.load(bias + offs_d, mask = mask_d, other = 0.0)

    t0 = pid_s * BLOCK_S
    x_base = x + pid_b * sxb + offs_d * sxd
    if pid_s == 0:
        slot = tl.load(slots + pid_b)
        st_base = conv_state + (slot * dim + offs_d) * state_size
        v0 = tl.load(st_base + 1, mask = mask_d, other = 0.0)
        v1 = tl.load(st_base + 2, mask = mask_d, other = 0.0)
        v2 = tl.load(st_base + 3, mask = mask_d, other = 0.0)
    else:
        v0 = tl.load(x_base + (t0 - 3) * sxs, mask = mask_d, other = 0.0).to(conv_state.dtype.element_ty)
        v1 = tl.load(x_base + (t0 - 2) * sxs, mask = mask_d, other = 0.0).to(conv_state.dtype.element_ty)
        v2 = tl.load(x_base + (t0 - 1) * sxs, mask = mask_d, other = 0.0).to(conv_state.dtype.element_ty)

    out_base = out + pid_b * seq_len * dim + offs_d
    for s in tl.static_range(BLOCK_S):
        t = t0 + s
        m = mask_d & (t < seq_len)
        v3 = tl.load(x_base + t * sxs, mask = m, other = 0.0).to(conv_state.dtype.element_ty)
        acc = tl.zeros((BLOCK_D,), dtype = tl.float32)
        acc += v0 * w0
        acc += v1 * w1
        acc += v2 * w2
        acc += v3 * w3
        if has_bias:
            acc += b
        acc = acc * tl.sigmoid(acc)
        tl.store(out_base + t * dim, acc, mask = m)
        v0 = v1
        v1 = v2
        v2 = v3


CONV_WIDE_TILE = (1024, 4, 8)  # (BLOCK_D, BLOCK_S, num_warps), gfx1151 sweep


def causal_conv1d_update_slotted_triton(
    x: torch.Tensor,
    conv_state: torch.Tensor,
    slots: torch.Tensor,
    weight: torch.Tensor,
    bias: torch.Tensor | None = None,
    history: bool = False,
) -> torch.Tensor:
    """x [bsz, dim, seq] (any strides) -> [bsz, seq, dim] in conv_state's dtype; conv_state [slot] advanced in place"""
    if not x.is_cuda:
        raise RuntimeError("causal_conv1d_update_slotted_triton requires CUDA tensors")
    if not conv_state.is_contiguous() or not weight.is_contiguous():
        raise RuntimeError("causal_conv1d_update_slotted_triton requires contiguous conv_state and weight")
    if conv_state.device != x.device:
        raise RuntimeError(f"conv_state is on {conv_state.device}, expected {x.device}")
    if slots.device != x.device:
        raise RuntimeError(f"slots is on {slots.device}, expected {x.device}")
    if weight.device != x.device:
        raise RuntimeError(f"weight is on {weight.device}, expected {x.device}")
    if bias is not None and bias.device != x.device:
        raise RuntimeError(f"bias is on {bias.device}, expected {x.device}")

    bsz, dim, seq_len = x.shape
    sxb, sxd, sxs = x.stride()
    state_size = conv_state.shape[-1]
    conv_kernel_size = weight.shape[-1]
    if slots.shape != (bsz,):
        raise ValueError("slots must be [bsz]")
    if conv_state.dim() != 3 or conv_state.size(1) != dim:
        raise ValueError("conv_state must be [num_slots, dim, state_size]")
    if weight.shape[0] != dim or (bias is not None and bias.shape != (dim,)):
        raise ValueError("weight must be [dim, conv_kernel_size], bias [dim]")
    if not conv_kernel_size <= min(state_size, MAX_CUDA_K):
        raise ValueError("causal_conv1d_update_slotted_triton needs conv_kernel_size <= min(state_size, 16)")
    # x is cast to the state dtype in-kernel (fp16 views skip a separate transpose-cast pass)
    out = torch.empty((bsz, seq_len, dim), dtype = conv_state.dtype, device = x.device)
    b = bias if bias is not None else weight
    block_k = triton.next_power_of_2(conv_kernel_size)
    block_state = triton.next_power_of_2(state_size)

    def launch(block_d, block_s, num_warps, *, output, state):
        grid = (bsz, triton.cdiv(dim, block_d), triton.cdiv(seq_len, block_s) if output else 1)
        _causal_conv1d_update_slotted_kernel[grid](
            x, conv_state, slots, weight, b, out, dim, seq_len, sxb, sxd, sxs, state_size, conv_kernel_size, history, bias is not None,
            BLOCK_D = block_d, BLOCK_S = block_s, BLOCK_K = block_k, BLOCK_STATE = block_state, OUTPUT = output, STATE = state, TILED = grid[2] > 1,
            num_warps = num_warps,
        )

    with torch.cuda.device(x.device):
        if seq_len <= 256:
            _causal_conv1d_update_slotted_decode_kernel[(bsz, triton.cdiv(dim, 32))](
                x, conv_state, slots, weight, b, out, dim, seq_len, sxb, sxd, sxs, state_size, conv_kernel_size, history, bias is not None,
                BLOCK_D = 32, BLOCK_S = triton.next_power_of_2(seq_len), BLOCK_K = block_k, BLOCK_STATE = block_state, num_warps = 4,
            )
            return out
        # the prefill x is the fp16 (bsz, dim, seq) view of a (bsz, seq, dim) projection (channel stride 1) and the output is transposed,
        # so a wide channel tile coalesces both the loads and the stores. Same per-element tap order: bit-exact (scratch/dg/s7_conv_mb*.py)
        if not getattr(torch.version, "hip", None) and sxd == 1 and conv_kernel_size == 4:
            bd_k4, bs_k4 = 256, 32
            _causal_conv1d_update_slotted_output_k4_kernel[(bsz, triton.cdiv(dim, bd_k4), triton.cdiv(seq_len, bs_k4))](
                x, conv_state, slots, weight, b, out, dim, seq_len, sxb, sxd, sxs, state_size, bias is not None,
                BLOCK_D = bd_k4, BLOCK_S = bs_k4, num_warps = 4,
            )
        else:
            launch(*(CONV_WIDE_TILE if sxd == 1 else (32, 256, 4)), output = True, state = False)
        launch(32, 1, 4, output = False, state = True)
    return out


def causal_conv1d_update(
    mixed_qkv: torch.Tensor,
    conv_state: torch.Tensor,
    recurrent_slots: torch.Tensor,
    conv1d_weight: torch.Tensor,
    conv1d_bias: torch.Tensor,
    history: bool = False,
):
    bsz, dim, seqlen = mixed_qkv.shape

    if conv_state is None:
        assert not history
        conv_state = torch.zeros((bsz, dim, conv1d_weight.shape[-1]), dtype = torch.bfloat16, device = mixed_qkv.device)
        dummy_slots = True
    else:
        dummy_slots = False

    # A non-bf16 or strided mixed_qkv (the fp16 (bsz, dim, seq) transposed view of the projection) is
    # read and cast in-kernel by the Triton path; the short-sequence CUDA path needs contiguous bf16
    if mixed_qkv.is_cuda and seqlen <= MAX_CUDA_SEQLEN and \
            (mixed_qkv.dtype != torch.bfloat16 or not mixed_qkv.is_contiguous()):
        # one copy, not cast then contiguous; .to() returns a strided bf16 view as it is, whatever memory_format says
        mixed_qkv = mixed_qkv.contiguous() if mixed_qkv.dtype == torch.bfloat16 else mixed_qkv.to(torch.bfloat16, memory_format = torch.contiguous_format)

    if (
        mixed_qkv.is_cuda and
        seqlen <= MAX_CUDA_SEQLEN and
        conv1d_weight.shape[-1] <= MAX_CUDA_K and
        mixed_qkv.dtype == torch.bfloat16 and
        conv_state.dtype == torch.bfloat16 and
        conv1d_weight.dtype == torch.bfloat16 and
        (conv1d_bias is None or conv1d_bias.dtype == torch.bfloat16)
    ):
        out = torch.empty((bsz, seqlen, dim), dtype = torch.bfloat16, device = mixed_qkv.device)
        _load_ext().cuda_causal_conv1d_update(
            mixed_qkv,
            conv_state,
            None if dummy_slots else recurrent_slots,
            conv1d_weight,
            conv1d_bias,
            out,
            True,
            history,
        )
        return out

    if dummy_slots:
        recurrent_slots = torch.arange(bsz, device = mixed_qkv.device)
    mixed_qkv = causal_conv1d_update_slotted_triton(
        mixed_qkv,
        conv_state,
        recurrent_slots,
        conv1d_weight,
        conv1d_bias,
        history = history,
    )

    return mixed_qkv
