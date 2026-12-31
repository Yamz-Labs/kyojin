"""Relative-bias table for prefill rows (Triton; runs on CUDA, and on CPU tensors under TRITON_INTERPRET=1 for the unit test).
  bias_table16(R, table, extent)   R [M, H, RK] @ table[:extent].T -> fp16 [M, H, extent]: fp32 products, one rounding (= the fp32 table .half()),
                                   written once at half width (no fp32 [M, H, extent] table + cast pass)."""

import torch
import triton
import triton.language as tl


FIRES = {"bias_table16": 0}


@triton.jit
def _bias_table16_k(R, TB, OUT, M, E, s_tb_e, RK: tl.constexpr, BM: tl.constexpr, BE: tl.constexpr):
    m = tl.program_id(0) * BM + tl.arange(0, BM)
    e = tl.program_id(1) * BE + tl.arange(0, BE)
    r = tl.arange(0, RK)
    mm, me = m < M, e < E
    a = tl.load(R + m.to(tl.int64)[:, None] * RK + r[None, :], mask=mm[:, None], other=0.0)          # [BM, RK]
    b = tl.load(TB + e[None, :] * s_tb_e + r[:, None], mask=me[None, :], other=0.0)                  # [RK, BE] (stored [extent, RK])
    acc = tl.dot(a, b, input_precision="ieee")                                                       # fp32 FMA, no TF32: the fp32 table's values
    tl.store(OUT + m.to(tl.int64)[:, None] * E + e[None, :], acc.to(tl.float16), mask=mm[:, None] & me[None, :])


def bias_table16(R, table, extent):
    """R [M, H, RK] (any float, RK a power of two >= 16), table [>= extent, RK] (stored layout, row e = distance e) -> fp16 [M, H, extent]"""
    M, H, RK = R.shape
    Rf = R.float().contiguous().reshape(M * H, RK)
    tb = table.float()
    if tb.stride(1) != 1:
        tb = tb.contiguous()
    out = torch.empty(M, H, int(extent), dtype=torch.float16, device=R.device)
    FIRES["bias_table16"] += 1
    BM, BE = 64, 256
    _bias_table16_k[(triton.cdiv(M * H, BM), triton.cdiv(int(extent), BE))](Rf, tb, out, M * H, int(extent), tb.stride(0), RK=RK, BM=BM, BE=BE, num_warps=4)
    return out
