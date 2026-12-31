# SPDX-License-Identifier: MIT
"""1..8 decode rows by a matrix of bf16 values read as 8.25 or 12.25 bits a weight (graph/block_exp) on the torch cards, one Triton launch.
8.25: codes int8 [N, K]; steps uint8 [N, K / 32]; the base of the steps. 12.25, every load contiguous: low uint8 [N, K]; high uint8 [N, K / 2], byte j = high nibble of weight j | that of weight j + K / 2 << 4; top uint8 [N, K / 32].
A program owns one output row and decodes its weights once for the T <= 8 rows of x: a row's sums do not depend on T.
us, the served route before -> this, 1 row: gfx1151 18432x3072 527 -> 409, 3072x1536 49 -> 36; RTX 3090 147 -> 106, 16.1 -> 13.4.
12.25 -> 8.25 bits, gfx1151, 1 row / 8 rows: 18432x3072 377 -> 254 / 504 -> 405, 3072x12288 260 -> 214 / 333 -> 310, 4096x3072 89 -> 60 / 115 -> 101,
3072x1536 34 -> 25 / 54 -> 40. 11.25 bits on the same card: 349 / 549, 268 / 388, 82 / 131, 32 / 49."""
from __future__ import annotations

import ctypes

import torch
import triton.language as tl
import triton

from kyojin_core.backends import caps
from kyojin_core.backends.fastops_triton import _amd_gpu, _round16
from kyojin_core.backends.linear_route import WMMA
from kyojin_core.backends.rocm.kernels import launch
from kyojin_core.graph import block_exp as BX
from kyojin_core.weights import residency

_PACK_ROWS = 4096


@triton.jit
def _weights(lo, nib, top, U: tl.constexpr):
    """U units of 32 weights in fp32"""
    h = (lo.to(tl.int32) << 3) | ((nib & 7) << 11) | ((nib & 8) << 12)
    f = tl.reshape(h.to(tl.uint16).to(tl.float16, bitcast=True).to(tl.float32), (U, 32))
    return tl.reshape(f * (top.to(tl.int32) << 23).to(tl.float32, bitcast=True)[:, None], (U * 32,))


@triton.jit
def _gemv12_k(x_ptr, lo_ptr, hi_ptr, top_ptr, y_ptr, N, K, T: tl.constexpr, TP: tl.constexpr, BLOCK: tl.constexpr, U: tl.constexpr, XC: tl.constexpr):
    n = tl.program_id(0)
    H = K // 2
    row = n.to(tl.int64)
    lo, hi, top = lo_ptr + row * K, hi_ptr + row * H, top_ptr + row * (K // 32)
    rows = tl.arange(0, TP)
    acc = tl.zeros((TP,), dtype=tl.float32)
    for k0 in range(0, H, BLOCK):
        o = k0 + tl.arange(0, BLOCK)
        m = o < H
        u = k0 // 32 + tl.arange(0, U)
        mu = u < H // 32
        q = tl.load(hi + o, mask=m, other=0).to(tl.int32)
        wa = _weights(tl.load(lo + o, mask=m, other=0), q & 15, tl.load(top + u, mask=mu, other=0), U)
        wb = _weights(tl.load(lo + H + o, mask=m, other=0), q >> 4, tl.load(top + H // 32 + u, mask=mu, other=0), U)
        xo = rows[:, None] * K + o[None, :]
        mx = (rows < T)[:, None] & m[None, :]
        xa = tl.load(x_ptr + xo, mask=mx, other=0.0).to(tl.float32)
        xb = tl.load(x_ptr + H + xo, mask=mx, other=0.0).to(tl.float32)
        # the products pass a run-time mask: fused into the sums by the compiler or not, they would round by T and by x's dtype
        acc += tl.sum(tl.where(mx, xa * wa[None, :], 0.0) + tl.where(mx, xb * wb[None, :], 0.0), axis=1)
    acc = _round16(acc, XC)
    tl.store(y_ptr + rows.to(tl.int64) * N + row, acc.to(y_ptr.dtype.element_ty), mask=rows < T)


@triton.jit
def _gemv8_k(x_ptr, q_ptr, s_ptr, y_ptr, N, K, base, T: tl.constexpr, TP: tl.constexpr, BLOCK: tl.constexpr, U: tl.constexpr, XC: tl.constexpr):
    n = tl.program_id(0)
    row = n.to(tl.int64)
    qp, sp = q_ptr + row * K, s_ptr + row * (K // 32)
    rows = tl.arange(0, TP)
    acc = tl.zeros((TP,), dtype=tl.float32)
    for k0 in range(0, K, BLOCK):
        o = k0 + tl.arange(0, BLOCK)
        m = o < K
        u = k0 // 32 + tl.arange(0, U)
        s = ((tl.load(sp + u, mask=u < K // 32, other=0).to(tl.int32) + base) << 19).to(tl.float32, bitcast=True)
        w = tl.reshape(tl.reshape(tl.load(qp + o, mask=m, other=0).to(tl.float32), (U, 32)) * s[:, None], (BLOCK,))
        mx = (rows < T)[:, None] & m[None, :]
        x = tl.load(x_ptr + rows[:, None] * K + o[None, :], mask=mx, other=0.0).to(tl.float32)
        acc += tl.sum(tl.where(mx, x * w[None, :], 0.0), axis=1)            # the run-time mask: as in _gemv12_k
    acc = _round16(acc, XC)
    tl.store(y_ptr + rows.to(tl.int64) * N + row, acc.to(y_ptr.dtype.element_ty), mask=rows < T)


_KIND = {torch.float32: 0, torch.bfloat16: 1, torch.float16: 2}
_COLS: list = []


def _cols_lib():
    """ext/csrc/live_cols.cu, None when it cannot be built or loaded here"""
    if not _COLS:
        try:
            from kyojin_core.backends.rocm.kernels import bind
            from kyojin_core.ext.build import lib_so_path
            kind = caps.of(torch.device("cuda")).kind
            _COLS.append(bind(ctypes.CDLL(lib_so_path(kind, f"liblive_cols_{kind}.so")), live_cols_rows="", live_cols_launch="PIPPIPIIIIIP", live_experts_launch="PPIPPLLPPPFIIIIP"))
        except (OSError, ValueError, RuntimeError, ImportError, AttributeError) as e:
            print(f"[kyojin] product by input unavailable ({type(e).__name__}: {str(e)[:160]}): by output", flush=True)
            _COLS.append(None)
    return _COLS[0]


def rows_a_launch(planes) -> int:
    """rows one decode launch reads the planes for (live_cols.cu: MOST)"""
    return _cols_lib().live_cols_rows() if len(planes) == 4 else 8


def by_input(N: int, K: int, dev) -> bool:
    """the 8.25-bit copy of [N, K] is stored by input (ext/csrc/live_cols.cu: an input that is zero in every row is not read): the shapes where that wins with no zero at all:
    rows of a multiple of 4096 bytes, which the product by output reads at 140 to 190 GB/s for 205 to 230 at other lengths, and columns that are not of a multiple of 2048 (2048 itself wins).
    gfx1151, us, 1 / 4 / 8 rows, by output -> by input -> with the zeros of a clamped ReLU2 on text: 3072x4096 90 / 95 / 124 -> 62 / 74 / 92 -> 34 / 70 / 93, 3072x12288
    214 / 233 / 337 -> 180 / 207 / 262 -> 65 / 162 / 249; 2048x8192 111 / 118 / 163 -> 103 / 118 / 141. Stored matrices of other packs: 2048x4096 62 / 65 / 82 -> 54 / 56 / 63, 7168x8192 322 / 337 / 465 -> 286 / 312 / 378.
    By output stays: 4096x6144 121 / 140 / 197 -> 153 / 154 / 171, 6144x12288 402 / 446 / 688 -> 496 / 538 / 650, 2304x9216 105 / 117 / 172 -> 115 / 125 / 154, 5120x5120 122 / 160 / 243 -> 126 / 135 / 163,
    12288x3072 171 / 208 / 306 -> 290 / 304 / 331. sm_86, 3072x12288: 53 / 89 / 167 -> 129 / 148 / 189, it wins under a quarter of live inputs only"""
    return K % 4096 == 0 and 2048 <= N < K and (N == 2048 or N % 2048 != 0) and N % 64 == 0 and caps.of(torch.device(dev)).matrix_unit == WMMA and _cols_lib() is not None


def _unit_tops(b):
    """fp32 patterns (int32) of the largest |weight| / 127 of each unit"""
    return (b.float().abs().reshape(b.shape[0], -1, BX.UNIT).amax(-1) / 127).view(torch.int32)


def _pack8(w):
    N, K = w.shape
    tops = torch.cat([_unit_tops(w[a:a + _PACK_ROWS]) for a in range(0, N, _PACK_ROWS)])
    code, base = BX.steps(torch, tops, int(tops.max()))
    q = torch.empty((N, K), dtype=torch.int8, device=w.device)
    for a in range(0, N, _PACK_ROWS):
        s = ((code[a:a + _PACK_ROWS] + base) << 19).view(torch.float32)
        v = w[a:a + _PACK_ROWS].float().reshape(-1, K // BX.UNIT, BX.UNIT) / s[..., None]
        q[a:a + _PACK_ROWS] = v.round_().clamp_(-127, 127).to(torch.int8).reshape(-1, K)
    return q, code.to(torch.uint8), base


def _bf16_values(w) -> bool:
    if w.dtype == torch.bfloat16:
        return True
    return all(torch.equal(r.to(torch.bfloat16).to(r.dtype), r) for r in w.split(_PACK_ROWS))


def _used(total: int, dev) -> int:
    """device bytes taken, counting the weights of the pack that are still to come (lazy loads: a copy is made at a matrix's first read)"""
    owed = max(0, int(residency.PACK_DEVICE_BYTES or 0) - torch.cuda.memory_allocated(dev))
    return total - caps.alloc_free_bytes(dev) + owed


def pack(w, bits: int = 12, cols=None):
    """the planes of w [N, K], K > 512: bits 8 (codes, steps, base), 12 (low, high, top); None: some weight is not a bf16 number (8 bits: or is not in
    2^-100..2^100), or the model fills the card. cols: the 8-bit planes by input, (codes [K, N], steps [K / 32, N], base, True); default: `by_input`"""
    if bits == 8:
        total = torch.cuda.mem_get_info(w.device)[1]
        if not BX.fits(_used(total, w.device), total, w, 0, headroom=BX.keep_free(total)) or not _bf16_values(w) or not 2.0 ** -100 < float(w.abs().max()) < 2.0 ** 100:
            return None
        q, s, base = _pack8(w)
        return (q.t().contiguous(), s.t().contiguous(), base, True) if (by_input(*w.shape, w.device) if cols is None else cols) else (q, s, base)
    total = torch.cuda.mem_get_info(w.device)[1]
    if not BX.fits(_used(total, w.device), total, w, headroom=BX.keep_free(total)):
        return None
    N, K = w.shape
    out = [torch.empty((N, c), dtype=torch.uint8, device=w.device) for c in (K, K // 2, K // BX.UNIT)]
    for a in range(0, N, _PACK_ROWS):
        r = w[a:a + _PACK_ROWS]
        b = r.to(torch.bfloat16)
        if b.dtype != r.dtype and not torch.equal(b.to(r.dtype), r):
            return None
        v, top = BX.codes(torch, b.contiguous().view(torch.int16).to(torch.int32))
        hi = v >> 8
        for o, p in zip(out, (v & 255, hi[:, :K // 2] | hi[:, K // 2:] << 4, top)):
            o[a:a + _PACK_ROWS] = p.to(torch.uint8)
    return tuple(out)


def gemv(x, planes, xround=None, out_dtype=None, through=True, out=None):
    """x [T, K] of a float dtype -> [T, N] in out_dtype (default: xround, else x's); xround: x is cast to that 16-bit dtype first, the result goes through it
    (through False: straight to out_dtype); out: written there, in its dtype"""
    cols, T = len(planes) == 4, x.shape[0]
    N, K = planes[0].shape[::-1] if cols else planes[0].shape
    code = {None: 0, torch.bfloat16: 1, torch.float16: 2}
    dt = out.dtype if out is not None else out_dtype or xround or x.dtype
    x = (x if xround is None else x.to(xround)).contiguous()      # not rounded on load: the order of a tile's sum follows the dtype it loads
    y = torch.empty((T, N), dtype=dt, device=x.device) if out is None else out
    XC = code[xround] if through and xround not in (None, dt) else 0
    if cols:
        launch(_cols_lib().live_cols_launch, x, _KIND[x.dtype], planes[0], planes[1], planes[2], y, _KIND[dt], XC, T, N, K)
        return y
    if isinstance(planes[2], int):
        B, nw = (1024, 4) if K >= 4096 else (512, 2)
        _gemv8_k[(N,)](x, planes[0], planes[1], y, N, K, planes[2], T=T, TP=triton.next_power_of_2(T), BLOCK=B, U=B // BX.UNIT, XC=XC, num_warps=nw)
        return y
    # one tile per width for every T (a row's bits). gfx1151 [3072, 4096] 1 row 125 -> 101 us with the wide tile; [18432, 3072] 8 rows 493 with the narrow one, 605 wide
    B, nw = (1024, 4) if K >= 4096 else (512, 2)
    TP = triton.next_power_of_2(T)
    if TP == 4 and nw == 4 and _amd_gpu(x.device):
        TP = 8                          # gfx1151 [3072, 4096] 4 rows: 178 us as a 4-row tile, 8 rows 126; RTX 3090 32 and 48
    _gemv12_k[(N,)](x, *planes, y, N, K, T=T, TP=TP, BLOCK=B, U=B // BX.UNIT, XC=XC,
                    num_warps=nw)
    return y
