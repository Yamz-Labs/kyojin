# SPDX-License-Identifier: MIT
"""Many rows (prompt) of a stored 4-bit matrix multiplied in int8 after a 256-point rotation of both operands: ext/csrc/rot8_gemm.cu (CUDA).
An approximation, on by default (KYOJIN_PF_INT8=2; 0 = exact), for the MLP matrices only (linear_route.mlp_scope): attention and the head stay exact. Nothing stays on the card after the call: codes and scales are scratch of one output tile."""
from __future__ import annotations

import ctypes

import torch

from kyojin_core import settings
from kyojin_core.backends import caps as _caps
from kyojin_core.backends import linear_route as _lr
from kyojin_core.backends import w4_gemm as _w4
from kyojin_core.backends.rocm.kernels import bind, launch
from kyojin_core.weights.formats import NVFP4_FMT

BLOCK = 256                    # size-ok: points of the transform
K_MAX = (2 ** 31 - 1) // 127 ** 2    # int32 sums of 127 x 127 products
TILE_ALIGN = 128
N_ALIGN = 2                    # the product stores its columns in pairs
SCRATCH_BYTES = 208 << 20      # of one call. The fp16 tile of the exact route takes 208 MiB at 6656 values a row, 254 at 19968
_LIB: list = []


def lib():
    """the kernel library (compiled on demand), None when it cannot be built or loaded here"""
    if not _LIB:
        try:
            from kyojin_core.ext.build import lib_so_path
            _LIB.append(bind(ctypes.CDLL(lib_so_path("cuda", "librot8_gemm_cuda.so")), rot8_rows_f16="PPPIIP", rot8_rows_nvfp4="PPFPPIIP",
                             rot8_dot="PPPPPPPIIIIP"))
        except (OSError, ValueError, RuntimeError, ImportError, AttributeError) as e:
            print(f"[kyojin] rotated int8 GEMM unavailable ({type(e).__name__}: {str(e)[:160]}): exact products", flush=True)
            _LIB.append(None)
    return _LIB[0]


def tile_columns(M: int, n: int, k: int, sides: int = 1) -> int:
    """output columns per tile: the scratch (int8 rows of both operands, `sides` weights) stays under SCRATCH_BYTES, in equal tiles; 0 = no room"""
    room = (SCRATCH_BYTES - M * k) // (k * sides) // TILE_ALIGN * TILE_ALIGN
    if room <= 0:
        return 0
    parts = -(-n // room)
    return min(room, -(-n // (parts * TILE_ALIGN)) * TILE_ALIGN)


def serves(m, rows: int, dev) -> bool:
    """on (KYOJIN_PF_INT8=2, the default), inside an MLP block, a shape it wins at, and the kernels are there"""
    if not _lr.in_mlp() or settings.get("KYOJIN_PF_INT8") != 2 or m.fmt != NVFP4_FMT or not _caps.on_accel(dev):
        return False
    if not _lr.rot8_wins(m.fmt, _w4.unit(), rows, m.n) or m.n % N_ALIGN or m.k % BLOCK or m.k > K_MAX or not isinstance(m.gs, float) or not tile_columns(rows, m.n, m.k, 2):
        return False
    return m.qs.is_contiguous() and m.meta.is_contiguous() and not m.qs.data_ptr() & 15 and lib() is not None


def _run(ms, xh):
    """fp16 [M, n] of the rows xh and one weight (its product, saturated) or two (silu(first product) * second product): the rows are rotated once, the sums never
    leave the registers of the product"""
    so, dev, M, n, k = lib(), xh.device, int(xh.shape[0]), ms[0].n, ms[0].k
    step = tile_columns(M, n, k, len(ms))
    new = lambda dt, *shape: torch.empty(shape, dtype=dt, device=dev)
    y, xq, xs = new(torch.float16, M, n), new(torch.int8, M, k), new(torch.float32, M)
    launch(so.rot8_rows_f16, xh, xq, xs, M, k)
    codes = [(new(torch.int8, step, k), new(torch.float32, step)) for _ in ms]
    for lo, hi in _lr.tile_ranges(n, step):
        for m, (wq, ws) in zip(ms, codes):
            t = m.span(lo, hi)
            launch(so.rot8_rows_nvfp4, t.qs, t.meta, m.gs, wq, ws, hi - lo, k)
        launch(so.rot8_dot, xq, xs, *codes[0], *(codes[1] if len(ms) > 1 else (0, 0)), y[:, lo:hi], M, hi - lo, k, n)
    return y


def product(m, xh):
    """fp16 rows xh [M, k] (contiguous) x W^T -> fp16 [M, n], saturated"""
    return _run((m,), xh)


def glu(gate, up, xh):
    """fp16 silu(rows @ gate^T) * (rows @ up^T) of two weights that both serve these rows: the bits of two products and the activation"""
    return _run((gate, up), xh)
