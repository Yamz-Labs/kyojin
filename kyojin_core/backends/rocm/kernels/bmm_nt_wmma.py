# SPDX-License-Identifier: MIT
"""Strided batched NT GEMM on the gfx11 fp16 WMMA (bmm_nt_wmma.hip): out[b] = a[b] @ b[b].T read and written in place through strided views
(fp16 / bf16 operands converted to fp16 while staged, fp32 accumulation), so the transposed / cast copies that torch.einsum / bmm make
around a head-major GEMM are not needed."""
from __future__ import annotations

import ctypes

import torch

from . import bind, cached_lib, launch

_LIB = []
_KIND = {torch.float16: 0, torch.bfloat16: 1}


def _bind(lib):
    bind(lib, bmm_nt_launch="PIPIPIIIIIILILILIP")


def _lib():
    return cached_lib(_LIB, "libbmm_nt_wmma.so", _bind)


def _ok(x, rank: int = 3) -> bool:
    return (x.dim() == rank and x.dtype in _KIND and x.stride(-1) == 1 and x.data_ptr() % 16 == 0
            and all(s % 8 == 0 for s in x.stride()[:-1]))


def enabled(device) -> bool:
    return (torch.device(device).type == "cuda"
            and bool(getattr(torch.version, "hip", None)) and _lib() is not None)


def bmm_nt(a, b, out, tail: int = 0) -> bool:
    """a [nb, M, K + tail], b [nb, N, K], out [nb, M, N + tail] (fp16 / bf16 strided views, last dim contiguous, strides multiple of 8,
    16-byte aligned bases; out fp16 when tail > 0): out[..., :N] = a[..., :K] @ b.T (fp32 accumulation, fp16 operands),
    out[..., N:] = a[..., K:] (converted). Returns False (nothing written) when not covered."""
    if not enabled(a.device) or not (_ok(a) and _ok(b) and _ok(out)):
        return False
    nb, M, KA = a.shape
    N, K = b.shape[1], b.shape[2]
    if (b.shape[0] != nb or out.shape[0] != nb or out.shape[1] != M or KA != K + tail or out.shape[2] != N + tail
            or K % 32 or tail % 8 or (tail and out.dtype != torch.float16) or nb > 65535):
        return False
    launch(_lib().bmm_nt_launch, a, _KIND[a.dtype], b, _KIND[b.dtype], out, _KIND[out.dtype], M, N, K, tail, nb,
           a.stride(0), a.stride(1), b.stride(0), b.stride(1), out.stride(0), out.stride(1))
    return True
