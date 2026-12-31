# SPDX-License-Identifier: MIT
"""Decode rows (T <= 8) on dense bf16 / fp16 weights: one launch of ext/csrc/dense_rows.cu for all the products that read the same rows, with the casts around
them, the gated activation of an MLP and the residual add done inside. Same roundings as `(x.to(w.dtype) @ w.T).to(out)`, fp32 sums."""
from __future__ import annotations

import ctypes

import torch

from kyojin_core.backends import caps as _caps

MAX_ROWS, MAX_SEG = 8, 12
_DT = {torch.float16: 0, torch.bfloat16: 1, torch.float32: 2}
_LIB: list = []
# (warps of a block, first row count with two weight rows per warp), by the vendor's compiler. us per layer, 24 cold layers, K 1024 .. 3584:
# RTX 3090: two rows at T 8 24.0 -> 21.7 (gdn projections), at T 1 a loss of 2 to 7 %; gfx1151: two rows never win (T 1 65.7 -> 83.1), 16 warps at T 8 87.7 -> 79.3
_SHAPE = {"cuda": lambda T: (8, T >= 4), "rocm": lambda T: (16 if T == 8 else 8, False)}

# Past this row count the matrix product wins where the memory outruns the fp32 lanes (caps.fed). sm_80, product / this launch, 3 | 4 | 8 rows: 4096 x 12288 0.99 | 0.91 | 0.67,
# 12288 x 4096 0.76 | 0.90 | 0.46, 5120 x 17408 1.00 | 0.99 | 0.68, 2048 x 5120 0.93 | 0.87 | 0.63.
# Several products in one launch keep it to 4 rows: ms of a whole step (32 layers, 4096 wide), product / launch, 4 | 8 rows 14.0/12.6 | 15.0/19.1
FED_ROWS = 4


def last_rows(dev) -> int:
    return FED_ROWS if _caps.fed(dev) else MAX_ROWS


class _Seg(ctypes.Structure):
    _fields_ = [(n, ctypes.c_void_p) for n in ("w", "u", "add", "y")] + [(n, ctypes.c_int) for n in ("rows", "first", "ydt", "adt")]


class _Params(ctypes.Structure):
    _fields_ = [("x", ctypes.c_void_p)] + [(n, ctypes.c_int) for n in ("K", "T", "nseg", "blocks", "xdt", "warps", "slice", "pad")] + [("s", _Seg * MAX_SEG)]


def lib():
    """the library of this vendor, None when it cannot be built or loaded"""
    if not _LIB:
        so = None
        try:
            from kyojin_core.ext.build import lib_so_path
            vendor = "rocm" if torch.version.hip else "cuda"
            so = ctypes.CDLL(lib_so_path(vendor, f"libdense_rows_{vendor}.so"))
            so.dense_rows_launch.argtypes = [ctypes.c_void_p, ctypes.c_int, ctypes.c_int, ctypes.c_void_p]
            if so.dense_rows_sizeof() != ctypes.sizeof(_Params):
                raise ValueError("another layout of the parameters")
        except (OSError, RuntimeError, ValueError, ImportError, AttributeError) as e:
            so = None
            print(f"[kyojin] dense_rows: library unavailable ({type(e).__name__}: {str(e)[:160]})", flush=True)
        _LIB.append(so)
    return _LIB[0]


def takes(x, *ws) -> bool:
    """rows x [T <= 8, K] and weights [N, K] of one 16-bit type, whole rows of 16-byte words"""
    w = ws[0]
    return (torch.is_tensor(x) and x.is_cuda and x.dim() == 2 and 1 <= x.shape[0] <= last_rows(x.device) and x.dtype in _DT and x.is_contiguous()
            and x.data_ptr() % 16 == 0 and len(ws) <= MAX_SEG
            and torch.is_tensor(w) and w.dtype in (torch.bfloat16, torch.float16) and x.shape[1] % 8 == 0
            and all(torch.is_tensor(v) and v.dim() == 2 and v.dtype == w.dtype and v.shape[1] == x.shape[1] and v.device == x.device and v.is_contiguous()
                    and v.data_ptr() % 16 == 0 for v in ws)
            and lib() is not None)


def products(x, ws, outs, ups=None, adds=None, *, warps=None, pair=None, slice=1024):
    """[x @ w.T for w in ws] in one launch, outs: the dtype of each. ups: silu(x @ w.T) * (x @ up.T) instead; adds: tensors added to the results"""
    T, K = x.shape
    n_warps, two = _SHAPE["rocm" if torch.version.hip else "cuda"](T)
    if T <= 2 and _caps.fed(x.device) and all(w.shape[0] >= 16 * _caps.units(x.device) for w in ws):
        two = True          # sm_80, one | two weight rows a warp, us at 1 row: 12288 x 4096 70.0 | 62.6, 4096 x 4096 26.2 | 24.6, 5120 x 17408 103.6 | 100.2; two leave units idle at 4096 x 1024. 3 rows of a whole step: 12.4 | 13.9 ms
    warps, pair = warps or n_warps, not ups and (two if pair is None else pair)
    P, blk, ys, own = _Params(), 0, [], warps * (2 if pair else 1)          # own: weight rows of a block
    for i, w in enumerate(ws):
        n = w.shape[0]
        y = torch.empty((T, n), dtype=outs[i], device=x.device)
        a = None if adds is None else adds[i]
        P.s[i] = _Seg(w.data_ptr(), ups[i].data_ptr() if ups else None, None if a is None else a.data_ptr(), y.data_ptr(), n, blk, _DT[outs[i]],
                      0 if a is None else _DT[a.dtype])
        blk += -(-n // own)
        ys.append(y)
    P.x, P.K, P.T, P.nseg, P.blocks, P.xdt, P.warps, P.slice = x.data_ptr(), K, T, len(ws), blk, _DT[x.dtype], warps, min(slice, K)
    rc = lib().dense_rows_launch(ctypes.byref(P), _DT[ws[0].dtype], 2 if ups else int(pair), torch.cuda.current_stream().cuda_stream)
    if rc:
        raise RuntimeError(f"dense_rows_launch: {rc}")
    return ys


def rows_products(x, ws, outs, ups=None, adds=None):
    """products() where the kernel takes the rows and the weights, else None"""
    return products(x, ws, outs, ups, adds) if takes(x, *ws, *(ups or ())) else None


def linear(x, w, out=None):
    """x [.., K] @ w.T with the roundings of `x.to(w.dtype) @ w.T`, as `out` (default: the type of the weight, what that product returns); None outside the contract"""
    rows = x.reshape(-1, x.shape[-1]) if x.dim() != 2 else x
    y = rows_products(rows, [w], [out or w.dtype])
    return None if y is None else y[0] if x.dim() == 2 else y[0].view(*x.shape[:-1], -1)
