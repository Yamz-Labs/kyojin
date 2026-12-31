"""x @ w.T on the STORED bf16 weight with fp32 accumulation and an fp32 result, without widening the weight (no per-token read + write + read of an fp32 copy, no resident fp32 copy).

The activation x (fp32) is split into three bf16 pieces (8 + 8 + 8 mantissa bits = the 24 of fp32, exact to 2^-27 relative); the pieces are stacked as rows of ONE matmul
[3T, K] x [K, N] with out_dtype=float32 (bf16 products are exact in fp32, accumulation is fp32), then summed: the weight is read once, at its stored width.
Needs torch.mm(..., out_dtype=) (CUDA / ROCm builds that have aten::mm.dtype); anywhere else mm_wdtype returns None and the caller keeps its old path.
Default on for CUDA builds (GPU A/B 30/11), off on other ROCm builds. Only bf16 weights (fp16 pieces would need range checks).

ROCm gfx11 (hip_mm, always on there): torch.mm(out_dtype=float32) is a ~4 TF fallback there (gfx1151) and the old
widening runs an SGEMM without WMMA, so the split is done in rocm/kernels/wd_mm.hip: x is split into bf16 pieces while it is staged (fp32 3, fp16 2, bf16 1),
the pieces x the stored weight run on the bf16 WMMA, every 16-wide k step is summed into the fp32 accumulator outside the WMMA (the WMMA's own
accumulation would cost 10x the error). gfx1151, K 4096: rel. error 6e-7 vs 2.6e-6 for the fp32 SGEMM; 2048 x 4096 @ 1024: 7.1 -> 2.0 ms, T 2..16 2x."""
from __future__ import annotations

import contextlib
import math
import threading

import torch

from kyojin_core.backends import caps

_BAD: set = set()                      # device types where torch.mm(out_dtype=) failed once: stop trying
_W12: dict = {}                        # derived block_exp planes for large bf16-exact decode weights on hip_mm


from kyojin_core.backends.common import make_cap_flag
from kyojin_core.backends.rocm.kernels import bind, cached_lib
from kyojin_core.graph import block_exp as BX
from kyojin_core.graph.ops import get_ops
from kyojin_core.ext.portable_glue import try_portable_rows_cast
from kyojin_core.graph.swa_block import bf16_pieces
from kyojin_core.graph.weight_cache import derived

enabled = make_cap_flag(
    caps.build,
    "wdtype_mm",
    "ON for CUDA builds of torch, OFF on ROCm builds until their own A/B.",
)


def _native_mm(a, b):
    return torch.mm(a, b, out_dtype=torch.float32)


def available(device) -> bool:
    """flag on and torch.mm(out_dtype=float32) works on this device type (probed once with a 2 x 2 product); callers check it BEFORE building a raw device copy of a weight"""
    if caps.build().hip_mm and caps.on_accel(torch.device(device)) and _hip_lib() is not None:      # mm_wdtype takes hip_mm there
        return True
    if not enabled():
        return False
    dev = torch.device(device).type
    if dev in _BAD:
        return False
    try:
        a = torch.ones(2, 2, dtype=torch.bfloat16, device=device)
        return _native_mm(a, a).dtype == torch.float32
    except (RuntimeError, TypeError, NotImplementedError):
        _BAD.add(dev)
        return False


_HIP: list = []


def _bind(lib):
    bind(lib, wdmm_api="", wdmm_launch="PIIPPIIIIIIIIIIIIP", wdmm8_launch="PIIIPPIIPIIIIIIIIIP")
    if lib.wdmm_api() != 10:
        raise RuntimeError("wd_mm: api")


def _hip_lib():
    """libwd_mm.so (gfx11 bf16 WMMA); None off ROCm, on other archs, or when it cannot be built"""
    return cached_lib(_HIP, "libwd_mm.so", _bind, "WD_MM_SO")


_XKIND = {torch.float32: (0, 3, 16), torch.float16: (1, 2, 8), torch.bfloat16: (2, 1, 8)}   # kind, bf16 pieces of an exact split, row alignment (bytes)
_XKIND_F16 = {torch.float16: (3, 1, 8), torch.float32: (4, 1, 16)}      # under an fp16 weight: one fp16 piece (an fp32 x is rounded: one_piece only)


ROT = 3        # block b of 128 weight rows starts its walk over K at column 384 * b: blocks that walk K together read the same memory channel


def wdmm_tile(M: int, N: int, K: int, pieces: int, ldw: int = 0):
    """(rows of a block tile / 32, K step, start steps inside a block) of the wd_mm launch, gfx1151 sweep. A long K step reads the weight in long bursts, a
    tall tile reads it once for more rows: that needs enough blocks left to fill the card. Rows of a weight a multiple of 4096 bytes apart lie on ONE memory
    channel: each quarter of the block's rows then walks K from its own start (32 rows, us: 5120x2048 465 -> 125, 4096x4096 414 -> 193)."""
    blocks = ((N + 127) // 128) * ((M + 63) // 64)
    if K % 64 or (M >= 1024 and N <= 512 and pieces < 3):      # few columns, many rows: the compute decides, not the reads
        return (2 if M >= 512 and N >= 512 else 1), 32, 1
    aliased = (ldw or K) % 2048 == 0 and blocks >= 8           # fewer blocks: staging x four times costs more than the channels give
    if pieces == 1:
        if 32 < M <= 64 and blocks >= (32 if aliased else 64):
            return 2, 32, 4
        if aliased and M <= 64:
            return 1, 64, 4
        if M <= 32:
            return 1, (64 if K % 128 or M > 16 else 128), 1
        return (2, 32, 1) if blocks >= 64 else (1, 64, 1)
    if aliased and M <= 32 and (pieces == 2 or K < 4096):      # three pieces x four starts fit the LDS at 32 columns only, too short a read for long rows
        return 1, (64 if pieces == 2 else 32), 4
    return (2 if M > 32 and blocks >= 32 else 1), 64, 1


def wdmm_cuts(M: int, N: int, K: int) -> int:
    """pieces of the K columns, each its own blocks (partial fp32 sums, then one sum launch): few output columns leave most of the card idle while a few blocks walk a
    long row. As many as fill it, 256 columns at least; the same for every row count up to 64, so a row does not depend on the rows beside it. gfx1151, us, bf16 GEMM ->
    this: 260x8192 9 rows 226 -> 27, 32 rows 231 -> 31, 256 rows 268 -> 108; 132x8192 32 rows 150 -> 20; 260x12288 398 -> 47; 768x3072 101 -> 33. One launch -> cut:
    router 256x3072 32 rows 51 -> 14, 128x2048 35 -> 12, 256 rows 37 -> 20; 2048x4096 64 rows 147 -> 138. From 3072 output columns on the blocks fill the card: a cut loses."""
    if N > 2048 or M > (64 if N > 512 else 256):
        return 1
    blocks, most, c = (N + 127) // 128, 64 if N <= 512 else 32, 1
    if M > 64:
        blocks, most = blocks * ((M + 31) // 32), 64 if K < 8192 else 400
    while c < 16 and 2 * c * blocks <= most and K % (256 * c) == 0 and K // (2 * c) >= 256:
        c *= 2
    return c


_YKIND = {(None, torch.float32): 0, (None, torch.float16): 1, (None, torch.bfloat16): 2, (torch.bfloat16, torch.float16): 3, (torch.bfloat16, torch.float32): 4,
          (torch.bfloat16, torch.bfloat16): 2, (torch.float16, torch.float16): 1}       # (rounding of the result, its dtype) -> y_kind of wd_mm.hip


def wide_f16_ok(M, N, K, ldw):
    """fp16 weight [N, K] (ldw elements a row): the rows the product beats the vendor GEMM on. gfx1151, us, GEMM -> this: [2048, 2048] 9 rows 144 -> 54, 32 rows 147 -> 62,
    128 rows 213 -> 80; [2048, 8192] 32 rows 379 -> 230; [2048, 2560] 16 rows 82 -> 55; [3072, 3072] 96 rows 261 -> 130. Not on: few columns past 32 rows ([2048, 512] 64 rows
    22 -> 32), a tall weight the GEMM reads at the memory rate ([5120, 2560] 16 rows 125 -> 129) or whose tall tile is half full ([8192, 2048] 33 rows 284 -> 310), and past
    64 rows rows off the 4 KB grid or long ones ([2560, 2560] 128 rows 88 -> 97, [2048, 4096] 151 -> 200)"""
    if N > 4096 and ((K < 4096 and ldw % 2048) or 32 < M <= 48):
        return False
    return M <= 32 or (K >= 1024 and (M <= 64 or (M <= 128 and K <= 3072 and ldw % 1024 == 0)))


def wide_rows_mm(x, w, rnd, out):
    """hip_mm for rows of a batched step (9+) in one launch with the casts of a 16-bit GEMM inside: x rounded to `rnd` (bf16 | fp16 = x's own dtype) as it is
    staged, the fp32 sum rounded to `rnd` and stored as `out`. None = hip_mm's refusals, and fp32 rows that half fill the tall tile of a large weight (the GEMM is 2 to 5 % faster there)."""
    M, (N, K) = x.numel() // max(1, x.shape[-1]), w.shape
    if x.dtype == torch.float32 and rnd == torch.bfloat16 and 32 < M <= 64 and wdmm_tile(M, N, K, 1, w.stride(0))[0] == 2:
        if M <= 48 and w.stride(0) % 2048:
            return None
        x = x.to(rnd)                                          # four starts stage x four times: from 2 bytes an element, not 4
    return hip_mm(x, w, one_piece=rnd == torch.bfloat16, y_kind=_YKIND[rnd, out], out=out)


def b8_tile(N: int, K: int, stride: int, pieces: int, cuts: int):
    """(K step, start steps inside a block) of the 8.25-bit launch, the same for every row count (a row's bits). `stride`: bytes between two rows of the code
    plane; a multiple of 4096 puts them on one memory channel (wdmm_tile's rule, in bytes: a code is one byte), so each quarter of a block starts its own walk
    (gfx1151, ms: 16384x4096 0.61 -> 0.53). Else the longest K step: 128 beats 64 by 5 to 12 % on the rows of two packs"""
    k = K // cuts
    if stride % 4096 == 0 and k >= 512 and ((N + 127) // 128) * cuts >= 8:
        return (32 if pieces == 3 else 64), 4
    return (128 if k % 128 == 0 else 64 if k % 64 == 0 else 32), 1


def b8_ready() -> bool:
    return bool(caps.build().hip_mm and _hip_lib() is not None)


def b8_rows(x, planes, xround=None, out_dtype=None, through=True, tile=None):
    """x [T <= 64, K] of a float dtype times the 8.25-bit planes of graph/block_exp (by output or by input, as block_exp_triton.pack returns them) -> [T, N] with
    block_exp_triton.gemv's dtypes and roundings, in one launch that reads the codes once. None where refused. tile: (K step, starts) for a sweep"""
    cols = len(planes) == 4
    q, s, base = planes[:3]
    N, K = q.shape[::-1] if cols else q.shape
    if x.dim() != 2 or x.shape[1] != K or not 1 <= x.shape[0] <= 64 or x.dtype not in _XKIND or x.device != q.device or K % 64 or (cols and N % 4) or not b8_ready():
        return None
    dt = out_dtype or xround or x.dtype
    kind, _, align = _XKIND[x.dtype]
    x2 = x.contiguous()
    if x2.data_ptr() % align:
        x2 = x2.clone()
    stream = xround or x.dtype
    wh = stream == torch.float16
    pieces = 3 if stream == torch.float32 else 1
    rnd = xround if through and xround not in (None, dt) else None
    T = x2.shape[0]
    cuts = wdmm_cuts(T, N, K)
    y_kind = None if cuts > 1 else _YKIND.get((rnd, dt))
    y = torch.empty((cuts, T, N), dtype=torch.float32 if y_kind is None else dt, device=x.device)
    ks, hp = tile or b8_tile(N, K, N if cols else K, pieces, cuts)
    if T > 32 and not tile:            # two row tiles a block: 64 columns a step (the K step leaves a row's bits alone). gfx1151 16896x3072, 40 rows, us, K step 128 -> 64:
        ks = min(ks, 64)               # 504 -> 375; the 16-bit weight in place 554
    rc = _hip_lib().wdmm8_launch(x2.data_ptr(), kind, pieces, int(wh), q.data_ptr(), s.data_ptr(), base, int(cols), y.data_ptr(), T, N, K, K, ks, hp, ROT,
                                 y_kind or 0, cuts, torch.cuda.current_stream(x.device).cuda_stream)
    if rc != 0:
        if T <= 32 or tile:
            return None
        parts = [b8_rows(x[i:i + 32], planes, xround, out_dtype, through) for i in (0, 32)]      # a tile the LDS refuses at two row tiles (3 pieces x 4 starts)
        return None if any(p is None for p in parts) else torch.cat(parts, 0)
    if y_kind is not None:
        return y[0]
    y = y.sum(0) if cuts > 1 else y[0]                         # fp32 partial sums, then the casts
    return (y if rnd is None else y.to(rnd)).to(dt)


def _hip_block_exp(x2, w):
    """large bf16-exact weights on hip_mm decode rows (M <= 8): 8.25/12.25-bit planes via block_exp_triton, cached per weight; None when disabled / ineligible"""
    if not (caps.build().hip_mm and w.dtype in (torch.bfloat16, torch.float16) and w.shape[1] > 512):
        return None
    bits = BX.bits(w, x2.dtype)
    if bits == 16:
        return None
    from . import torch_tables
    limits = torch_tables.ROCM.block_exp
    if not BX.takes(x2.shape[0], limits, w):
        return None
    try:
        from . import block_exp_triton as B
    except ImportError:
        return None
    planes = derived(_W12, w, ("block_exp", bits), lambda: B.pack(w, bits), eager=True)
    return None if planes is None else B.gemv(x2, planes, out_dtype=torch.float32)


def hip_mm(x, w, one_piece=False, y_kind=0, out=torch.float32, parts=False, block_exp=False):
    """x [..., K] fp32 / fp16 / bf16, w [N, K] bf16 (or fp16 under an fp16 x; one_piece: an fp32 x rounded to fp16) on a ROCm device -> x.float() @ w.float().T as fp32 [..., N] on rocm/kernels/wd_mm.hip, or None
    (not ROCm / not gfx11, flag off, K % 32, unaligned or strided rows: the caller keeps its path).
    parts: the partial sums [cuts, M, N] as they are (the caller's next launch adds them up), None where the product is not cut"""
    half = w.dtype == torch.float16
    xkind = _XKIND_F16 if half else _XKIND
    if not caps.on_accel(x) or w.dtype not in (torch.bfloat16, torch.float16) or w.dim() != 2 or x.dim() < 1 or x.dtype not in xkind or x.device != w.device:
        return None
    if half and x.dtype == torch.float32 and not one_piece:
        return None
    N, K = w.shape
    if x.shape[-1] != K or K % 32 or K == 0 or N == 0 or w.stride(1) != 1 or w.stride(0) % 8 or w.data_ptr() % 16:
        return None
    lead = x.shape[:-1]
    x2 = x.reshape(-1, K)
    M = x2.shape[0]
    kind, pieces, align = xkind[x.dtype]
    pieces = 1 if one_piece else pieces
    if M == 0 or x2.stride(1) != 1 or (x2.stride(0) * x2.element_size()) % align or x2.data_ptr() % align:
        return None
    if M <= 8 and N > 512 and K >= 1024 and y_kind == 0 and not one_piece:
        # decode rows: the WMMA tile is 32 rows tall (a 1-row product leaves it ~97 % idle, ~43 GB/s); try block_exp (8.25/12.25-bit) for large
        # bf16-exact weights first, else one output row per program, wide K burst (gemv_triton._gemv_1row, ~200 GB/s). fp16 / bf16 x bf16 products are exact in fp32: same result up to the fp32 summation order.
        if block_exp and (y := _hip_block_exp(x2, w)) is not None:
            return y.reshape(*lead, N)
        from . import gemv_triton as _gt
        if _gt.gemv_ok(x2, w, 1):
            return _gt.gemv(x2, w, 1, torch.float32).reshape(*lead, N)
    lib = _hip_lib()
    if lib is None:
        return None
    cuts = wdmm_cuts(M, N, K)
    if parts and cuts == 1:
        return None
    if cuts > 1:                                               # the partial sums stay fp32, and so does their sum: the casts of y_kind come after it
        y, rnd, y_kind = torch.empty(cuts, M, N, device=x.device), torch.bfloat16 if y_kind in (2, 3, 4) else out, 0
        tile = (1, 64, 4 if pieces < 3 and M <= 64 and N >= 256 and w.stride(0) % 2048 == 0 and K // cuts >= 512 else 1)
    else:
        y, tile = torch.empty(M, N, dtype=out, device=x.device), wdmm_tile(M, N, K, pieces, w.stride(0))
    rc = lib.wdmm_launch(x2.data_ptr(), kind, pieces, w.data_ptr(), y.data_ptr(), M, N, K, x2.stride(0), w.stride(0), N, *tile, ROT, y_kind, cuts,
                         torch.cuda.current_stream(x.device).cuda_stream)
    if rc != 0:
        return None
    if parts:
        return y
    return (y if cuts == 1 else y.sum(0).to(rnd).to(out)).reshape(*lead, N)


def cut_mm(x, w):
    """hip_mm for the rows of a step on few output columns, where cutting K beats the other fp32 products of a router, or None. gfx1151, us, 1..8 rows: 256x3072 GEMV
    23-29, this 14; 9..64 rows: fp16 pairs in Triton 23-42, this 12-18; 512 columns lose past 64 rows (54 / 90)"""
    M = x.numel() // max(1, x.shape[-1])
    if not caps.build().hip_mm or w.shape[0] > (512 if M <= 64 else 256) or wdmm_cuts(M, *w.shape) == 1:
        return None
    return hip_mm(x, w)


def mm_f32(x, w):
    """x.float() @ w.float().T (fp32 result): hip_mm on ROCm gfx11 when it applies, else the widening (CUDA behaviour unchanged)"""
    y = hip_mm(x, w) if caps.build().hip_mm else None
    return y if y is not None else x.float() @ w.float().T


def mm_wdtype(x, w, mm=None):
    """x [..., K] float, w [N, K] bf16 (stored) -> x.float() @ w.float().T as fp32 [..., N], or None when the fast path does not apply (flag off, other dtype, no mm.dtype).
    `mm(a, b)` (bf16 [M, K] x bf16 [K, N] -> fp32) is injectable for CPU tests (an fp32 emulation is mathematically the same product)."""
    if w.dtype != torch.bfloat16 or w.dim() != 2 or x.shape[-1] != w.shape[1]:
        return None
    if mm is None and caps.on_accel(x) and caps.build().hip_mm:
        y = _half_mm(x, w)
        y = hip_mm(x, w) if y is None else y
        if y is not None:
            return y
    if not enabled():
        return None
    dev = x.device.type
    if mm is None:
        if not available(x.device):
            return None
        mm = _native_mm
    lead = x.shape[:-1]
    x2 = x.reshape(-1, x.shape[-1]).float()
    T = x2.shape[0]
    pieces = torch.cat(bf16_pieces(get_ops("torch"), x2, 3), 0)   # [3T, K] bf16
    try:
        y = mm(pieces, w.t())
    except (RuntimeError, TypeError, NotImplementedError):
        _BAD.add(dev)
        return None
    return y.reshape(3, T, -1).sum(0).reshape(*lead, -1)


_SHIFT: dict = {}
SCALED_ROWS = 2.0      # rows x (N + K) / (N K) from which the casts of x and of the result cost more than one pass over the weight ...
SPREAD_ROWS = 0.55     # ... and where the stored stride of K also slows the GEMM (row_pad): gfx1151 wins 9-30 % at 0.58-0.63, loses at 0.39-0.42 for N > K
# On a card with a row_period, for 256 to 2047 rows. The bf16 GEMM and the casts lose earlier there, and the fp16 GEMM into more than 4224 columns is slow: it goes by blocks
# of that many. gfx1151, [N, K], weights in no cache, ms, casts -> rewrite: 512 rows [1536, 3072] 0.34 -> 0.21, [3072, 768] 0.12 -> 0.10, [3072, 4096] 0.73 -> 0.55,
# [3072, 12288] 3.07 -> 2.08, but 300 rows [3072, 4096] 0.40 -> 0.47; [16896, 3072] whole / by blocks: 512 rows 1.90 -> 3.18 / 2.18, 1024 rows 3.42 -> 5.30 / 3.42,
# 1536 rows 5.36 -> 7.21 / 4.72, 2048 rows 7.15 -> 6.06 / 6.17
NARROW, NARROW_ROWS, BLOCK_ROWS = 4224, 0.2, 0.5      # output columns of a block, SCALED_ROWS of a weight of one block, and of one of several (its block's N)
# One block whose stored stride of K slows the bf16 GEMM too (row_pad): casts sooner, for LONG_K input columns or more, or with N and K both multiples of 2048 (4 KB
# strides: one memory channel). gfx1151, ms, bf16 -> rewrite: [3072, 16384] 414 rows 3.4 -> 2.6; [2560, 12288] 256 rows 1.17 -> 1.02; [2048, 6144] 282 rows 0.83 -> 0.58;
# [4096, 4096] 333 rows 1.04 -> 0.79. The others keep NARROW_ROWS: 299 rows [2560, 5120] 0.41 -> 0.55, 304 rows [3072, 4096] 0.41 -> 0.49, 369 rows [3072, 9216]
# 0.78 -> 1.11, 417 rows [4096, 7168] 1.06 -> 1.39; so does a K off that stride ([3072, 16896], 512 rows 2.5 -> 3.6)
LONG_K, SPREAD_NARROW_ROWS = 10240, 0.12
SPREAD = 64            # elements between two spread rows


def row_pad(K: int, dev) -> int:
    """elements to put between the rows of an fp16 GEMM operand of K columns: rows a multiple of caps.row_period bytes apart meet on few memory channels
    (gfx1151, 8192 rows, x and w spread against dense, ms: 12288 x 3072 53.2 -> 19.4, 2048 x 8192 13.3 -> 8.1, 4096 x 6656 17.6 -> 12.8, 3072 x 16384
    26.6 -> 22.3; 6656 and 5120 columns within 4 %)"""
    period = caps.of(dev).row_period
    return SPREAD if period and 2 * K % period == 0 else 0


_SAME = threading.local()      # .held = [x, its spread copy or None] while a same_rows(x) block runs on this thread


@contextlib.contextmanager
def same_rows(x):
    """the caller reads the rows of x through several products and does not write x inside the block: scaled_mm spreads them once, not once per weight"""
    held = getattr(_SAME, "held", None)
    if held is not None and held[0] is x:
        yield
        return
    _SAME.held = [x, None]
    try:
        yield
    finally:
        _SAME.held = held


def _spread_rows(x, pad: int):
    held = getattr(_SAME, "held", None)
    if held is None or held[0] is not x or not pad:
        return spread(x, pad)
    if held[1] is None:
        held[1] = spread(x, pad)
    return held[1]


def _shift(w):
    """the power of two that brings the largest |w| into fp16's exact range and no higher: 0 from 2 ** -7 up (what fp16 drops of a smaller entry is under 2 ** -18 of
    the largest), at most 14 below, negative past 2 ** 15; None for a weight that is not finite. Not up to 2 ** 15: cuBLAS keeps partial sums in fp16 on narrow outputs,
    BEFORE its factor (3090, 3072 columns, shift 14, outputs under 32: 58 inf of 1500 x 24 rows of a real gate, 100759 of 1500 x 256; none at 0..11, same error)"""
    top = float(w.abs().max())
    if not math.isfinite(top):
        return None
    e = math.frexp(top)[1]                                     # top in [2 ** (e - 1), 2 ** e)
    return 15 - e if e > 15 else min(14, max(0, -6 - e))


def _half_mm(x, w):
    """hip_mm of 256 fp16 prompt rows or more and a small stored bf16 weight (a router), written as fp16 for the call (scaled_mm's copy): one product instead of
    two, or of the three of an fp32 copy of the rows. gfx1151, [512, 3072], ms, three -> this: 512 rows 0.19 -> 0.11, 8192 rows 3.20 -> 1.33, both 2.6e-7 from the
    exact sums. None = not this call"""
    if x.dtype != torch.float16 or w.dtype != torch.bfloat16 or x.numel() < 256 * x.shape[-1] or w.numel() > 1 << 22:
        return None
    s = derived(_SHIFT, w, "shift", lambda: _shift(w), eager=True)
    w16 = None if s is None else try_portable_rows_cast(w, 2.0 ** s)
    y = None if w16 is None else hip_mm(x, w16)
    return y if y is None or s == 0 else y.mul_(2.0 ** -s)


def scaled_mm(x, w):
    """prompt rows x [M, K] fp16 times a stored bf16 weight [N, K] -> fp16: the weight is written once per call as fp16(w * 2 ** s) (8 bits of bf16 fit the 11 of
    fp16 down to 2 ** -32 of the largest value) and the fp16 GEMM takes 2 ** -s as its factor. Against bf16(x) @ w.T with the result cast back: no pass over x and
    the result, and x keeps its 11 bits (error 2e-4 instead of 2.5e-3). None = the caller's route"""
    if not (caps.on_accel(x) and x.dtype == torch.float16 and w.dtype == torch.bfloat16 and x.dim() == w.dim() == 2 and x.device == w.device):
        return None
    N, K = w.shape
    M, pad, B, least = x.shape[0], row_pad(K, x.device), N, SCALED_ROWS
    if 256 <= M < 2048 and caps.of(x.device).row_period:
        parts = -(-N // NARROW)
        B, least = -(-N // (128 * parts)) * 128, BLOCK_ROWS if parts > 1 else SPREAD_NARROW_ROWS if pad and (K >= LONG_K or N % 2048 == K % 2048 == 0) else NARROW_ROWS
    elif pad:
        least = SPREAD_ROWS
    if M * (min(B, N) + K) < least * min(B, N) * K:
        return None
    s = derived(_SHIFT, w, "shift", lambda: _shift(w), eager=True)
    if s is None:
        return None
    xs, y = None, torch.empty((M, N), dtype=torch.float16, device=x.device)
    for a in range(0, N, B):
        w16 = try_portable_rows_cast(w[a:a + B], 2.0 ** s, pad)
        if w16 is None:
            return None
        xs = _spread_rows(x, pad) if xs is None else xs
        torch.addmm(y[:, a:a + B], xs, w16.t(), beta=0, alpha=2.0 ** -s, out=y[:, a:a + B])
    return y


def spread(x, pad: int):
    """fp16 x [R, K] with `pad` elements between its rows (x itself for 0, or without the native launch)"""
    y = try_portable_rows_cast(x, pad=pad) if pad else None
    return x if y is None else y
