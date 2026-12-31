# SPDX-License-Identifier: MIT
"""Many rows (prompt) of a matrix in a packed 4-bit format, multiplied from the stored bytes: ext/csrc/w4_gemm.cu (CUDA tensor cores / gfx11 WMMA).
No fp16 copy of the weights is written. Which call takes it: linear_route.prompt_route."""
from __future__ import annotations

import ctypes

import torch

from kyojin_core import settings
from kyojin_core.backends import caps as _caps
from kyojin_core.backends import linear_route as _lr
from kyojin_core.backends.rocm.kernels import bind, launch
from kyojin_core.weights.formats import NVFP4_FMT
from kyojin_core.weights.fq_formats import one_scale_row_bytes

FMT_ID = {"q4_k": 0, NVFP4_FMT: 2}
ONE_SCALE_ID = 1
PACK_BLOCKS = 1 << 18           # Q4_K blocks repacked at a time (bounded scratch on the device)
K_ALIGN = {"q4_k": 256, NVFP4_FMT: 64}
_LIB: list = []


def _hip() -> bool:
    return bool(getattr(torch.version, "hip", None))


def unit() -> str:
    """the matrix unit the tiles of this build run on: the key of linear_route.PACKED_GEMM"""
    return _lr.WMMA if _hip() else _lr.TENSOR_CORE


def lib():
    """the kernel library of this build (compiled on demand), None when it cannot be built or loaded here"""
    if not _LIB:
        try:
            from kyojin_core.ext.build import lib_so_path
            so = ctypes.CDLL(lib_so_path("rocm", "libw4_gemm.so") if _hip() else lib_so_path("cuda", "libw4_gemm_cuda.so"))
            _LIB.append(bind(so, w4_gemm_f16="IPPPFPIIIIIPIP", w4_gemm_splits="IIII", w4_gemm_quant="PPPIIIP", w4_gemm_i8="PPPPIIIIP"))
        except (OSError, ValueError, RuntimeError, ImportError, AttributeError) as e:
            print(f"[kyojin] packed 4-bit GEMM unavailable ({type(e).__name__}: {str(e)[:160]}): dequant + GEMM", flush=True)
            _LIB.append(None)
    return _LIB[0]


def one_scale_rows(blocks: torch.Tensor, k: int):
    """Q4_K rows [n, k / 256 * 144] -> the same values in the one-scale form [n, one_scale_row_bytes(k)] (ext/csrc/q4_rows.cuh), or None: a block whose
    8 sub-blocks do not share one scale and one min, or whose scale fp16 does not hold exactly"""
    n, nb, width = int(blocks.shape[0]), k // 256, one_scale_row_bytes(k)
    if not width:
        return None
    out = None
    for lo in range(0, n, max(1, PACK_BLOCKS // nb)):
        b = blocks[lo:lo + max(1, PACK_BLOCKS // nb)].reshape(-1, nb, 144)
        a, c, d = b[..., 4:8], b[..., 8:12], b[..., 12:16]
        sc = torch.cat([a & 63, (d & 15) | ((a >> 6) << 4)], -1)
        mn = torch.cat([c & 63, (d >> 4) | ((c >> 6) << 4)], -1)
        head = b[..., :4].contiguous().view(torch.float16)
        exact = head[..., :1].float() * sc[..., :1]
        scale = exact.to(torch.float16)
        if not bool(((sc == sc[..., :1]).all() & (mn == mn[..., :1]).all() & (scale.float() == exact).all())):
            return None
        if out is None:
            out = blocks.new_zeros((n, width))
        o = out[lo:lo + b.shape[0]]
        o[:, :128 * nb] = b[..., 16:].reshape(-1, 128 * nb)
        o[:, 128 * nb:132 * nb] = torch.cat([scale, head[..., 1:]], -1).contiguous().view(torch.uint8).reshape(-1, 4 * nb)
        o[:, 132 * nb:133 * nb] = mn[..., 0]
    return out


def is_one_scale(m) -> bool:
    """the stored form of a Q4_K matrix, told by its row width"""
    return m.fmt == "q4_k" and m.qs.dim() == 2 and int(m.qs.shape[1]) == one_scale_row_bytes(m.k)


def route(m, rows: int, dev) -> str:
    """linear_route.prompt_route for the matrix `m` on `dev`; DEQUANT_GEMM when the kernel does not read this matrix or is not there"""
    if m.fmt not in FMT_ID or not _caps.on_accel(dev) or m.k % K_ALIGN[m.fmt] or m.k < 256 or m.qs.data_ptr() & 15 or not m.qs.is_contiguous():
        return _lr.DEQUANT_GEMM
    r = _lr.prompt_route(m.fmt, unit(), rows, m.n, is_one_scale(m) and settings.get("KYOJIN_PF_INT8") == 1, _caps.fed(dev))
    return r if r == _lr.DEQUANT_GEMM or lib() is not None else _lr.DEQUANT_GEMM


def int8_rows(xh):
    """fp16 rows [M, K] -> (int8 codes [M, K], (scale, scale * sum) fp32 [M, K / 256, 2]): symmetric, one scale per row and 256 values.
    Relative error of a product against the exact route: 0.7 % on Gaussian rows; on the prompt activations of a served 52-layer model median 0.9-1.9 % per
    shape, worst product 3.1 %, worst single row 15 %. Opt-in: no output quality check has passed yet"""
    M, K = int(xh.shape[0]), int(xh.shape[1])
    q = torch.empty((M, K), dtype=torch.int8, device=xh.device)
    s = torch.empty((M, K // 256, 2), dtype=torch.float32, device=xh.device)
    launch(lib().w4_gemm_quant, xh, q, s, M, K, K)
    return q, s


def product(m, xh, codes=None):
    """fp16 rows xh [M, k] (contiguous) x W^T -> fp16 [M, n], saturated. `codes` = int8_rows(xh): the int8 route"""
    M, n, k = int(xh.shape[0]), m.n, m.k
    pitch = n + (n & 1)
    y = torch.empty((M, pitch), dtype=torch.float16, device=xh.device)
    if codes is not None:
        launch(lib().w4_gemm_i8, codes[0], codes[1], m.qs, y, M, n, k, pitch)
    else:
        so, fmt = lib(), ONE_SCALE_ID if is_one_scale(m) else FMT_ID[m.fmt]
        s = so.w4_gemm_splits(fmt, M, n, k)         # few blocks for the card: slabs of K into fp32 planes, summed by a second launch
        part = torch.empty((s, M, pitch), dtype=torch.float32, device=xh.device) if s > 1 else None
        launch(so.w4_gemm_f16, fmt, xh, m.qs, m.meta, float(m.gs), y, M, n, k, k, pitch, part, s)
    return y if pitch == n else y[:, :n].contiguous()
