# SPDX-License-Identifier: MIT
"""Decode rows (T <= 16) on EXL3 trellis weights: one launch of ext/csrc/quant/exl3_rows.cu (small weights) or exl3_dense_rows.cu for all the products that
read the same rows, both rotations inside. The weights share the input width, the bitrate and the codebook; their widths are free (multiples of 128)."""
from __future__ import annotations

import ctypes

import torch

from kyojin_core.backends import caps as _caps

MAX_ROWS, MAX_SEG, MAX_SPLIT = 8, 8, 16
DENSE_ROWS, DENSE_PARTS = 16, 16                           # rows and parts of k of exl3_dense_rows.cu
EXPERT_ROWS, MAX_EXPERT_SPLIT = 4, 6                       # rows and parts of k of the expert launches
SHARED = 48 << 10                                          # bytes of shared memory a block may ask for
BITS = (2, 3, 4, 5, 6, 8)
BOOKS = {"3inst": 0, "mcg": 1, "mul1": 2}                  # the numbers of quant/codebook.cuh
_LIB: dict = {}
_DENSE: dict = {}                                          # the same for exl3_dense_rows.cu: device -> [(rotated rows, sums of the parts)]
_SCRATCH: dict = {}                                        # device -> [(partial rows, arrival counters)], the largest last; captured graphs keep the older ones


class _Seg(ctypes.Structure):
    _fields_ = [(n, ctypes.c_void_p) for n in ("w", "suh", "svh", "y")] + [(n, ctypes.c_int) for n in ("chunks", "first", "chunk0", "f32")]


class _Params(ctypes.Structure):
    _fields_ = ([(n, ctypes.c_void_p) for n in ("x", "part", "ctr")] + [(n, ctypes.c_int) for n in ("K", "T", "nseg", "S", "ldx", "pad")]
                + [("up2", ctypes.c_uint32 * 16), ("s", _Seg * MAX_SEG)])


class _Experts(ctypes.Structure):
    _fields_ = ([(n, ctypes.c_void_p) for n in "x sel rw gw gs gv uw us uv dw ds dv act part ctr out".split()]
                + [(n, ctypes.c_int) for n in ("R", "topk", "H", "I", "Sa", "Sb")] + [("limit", ctypes.c_float), ("pad", ctypes.c_int), ("up2", ctypes.c_uint32 * 16)])


class _Groups(ctypes.Structure):
    _fields_ = ([(n, ctypes.c_void_p) for n in "x sel rw gw gs gv uw us uv dw ds dv had act down plan out".split()]
                + [(n, ctypes.c_int) for n in ("R", "topk", "H", "I")] + [("limit", ctypes.c_float)])


class _DenseSeg(ctypes.Structure):
    _fields_ = [(n, ctypes.c_void_p) for n in ("w", "suh", "svh", "y")] + [(n, ctypes.c_int) for n in ("N", "first", "f32", "w_n")]


class _Dense(ctypes.Structure):
    _fields_ = [(n, ctypes.c_void_p) for n in ("x", "had", "part")] + [(n, ctypes.c_int) for n in ("K", "T", "nseg", "S", "blocks", "pad")] + [("s", _DenseSeg * MAX_SEG)]


def _load(name: str, params, ints: int):
    """the launcher `name`_launch(params, ints.., stream), None when it cannot be built or loaded (no source for this vendor included)"""
    if name not in _LIB:
        fn = None
        if torch.cuda.is_available() and not torch.version.hip:
            try:
                from kyojin_core.ext.build import lib_so_path
                so = ctypes.CDLL(lib_so_path("cuda", f"lib{name}_cuda.so"))
                fn = getattr(so, name + "_launch")
                fn.argtypes = [ctypes.c_void_p, *[ctypes.c_int] * ints, ctypes.c_void_p]
                if getattr(so, name + "_sizeof")() != ctypes.sizeof(params):
                    raise ValueError("another layout of the parameters")
            except (OSError, RuntimeError, ValueError, ImportError, AttributeError) as e:
                fn = None
                print(f"[kyojin] {name}: library unavailable ({type(e).__name__}: {str(e)[:160]})", flush=True)
        _LIB[name] = fn
    return _LIB[name]


def lib():
    return _load("exl3_rows", _Params, 3)


def experts_lib():
    return _load("exl3_expert_rows", _Experts, 3)


def groups_lib():
    return _load("exl3_expert_groups", _Groups, 3)


def dense_lib():
    return _load("exl3_dense_rows", _Dense, 2)


def _shared(T: int, K: int, s: int) -> int:
    return T * (2048 + (-(-K // (16 * s)) + 16) * 64)


def split(chunks: int, units: int, K: int, T: int = 1) -> int:
    """parts of k per 128-column chunk: the fewest that leave the busiest of the card's `units` compute units the least work, among those whose block
    holds its rows in shared memory (rows x (partials of 4 warps + 4 bytes per input))"""
    fits = [s for s in range(1, min(MAX_SPLIT, K // 128) + 1) if _shared(T, K, s) <= SHARED]
    return min(fits, key=lambda s: (-(-chunks * s // units) / s, s), default=0)


def _units(device) -> int:
    return torch.cuda.get_device_properties(device).multi_processor_count


def reserve(device, chunks: int) -> tuple:
    """scratch of a launch of `chunks` chunks at MAX_ROWS rows. Called when a weight or a group is bound: never first inside a graph capture"""
    n = chunks * MAX_SPLIT if chunks < 2 * _units(device) else 4 * chunks
    held = _SCRATCH.setdefault(str(device), [])
    if not held or held[-1][1].numel() < n:
        held.append((torch.empty(n * MAX_ROWS * 128, device=device), torch.zeros(n, dtype=torch.int32, device=device)))
    return held[-1]


def takes(trellis, suh, svh, bits, kin: int) -> bool:
    """a weight the kernel runs: whole bitrate, whole 128-column chunks both ways, both sign vectors in fp16"""
    return (isinstance(bits, int) and bits in BITS and trellis.is_cuda and trellis.dtype == torch.int16 and trellis.is_contiguous()
            and tuple(trellis.shape[::2]) == (kin // 16, 16 * bits) and kin % 128 == 0 and trellis.shape[1] % 8 == 0
            and all(v is not None and v.dtype == torch.float16 and v.is_contiguous() for v in (suh, svh)) and lib() is not None)


# Where the memory outruns the lanes (caps.fed) a large weight leaves this kernel at the decode. sm_80, trellis launch / this one, us, 5120 x 17408, 1 | 2 rows: 2 bits 77/86 | 79/97,
# 4 bits 68/86 | 68/98, 6 bits 76/101 | 77/149, 8 bits 81/108 | 81/122; 4096 x 4096 stays: 4 bits 25/20 | 26/21, 8 bits 31/28 | 31/28
FED_WEIGHTS = 32 << 20


def pays(rows: int, weights: int, bits: int, book: str, fed: bool = False, siblings: int = 1) -> bool:
    """where the launch of exl3_rows.cu beats the others (us on an RTX 3090, 24 cold weights, trellis GEMM / GEMV -> it). One row: 8.4 M weights 3 bits 21.3 ->
    12.3, 16.8 M 6 bits 31.6 -> 23.6; mul1 4 bits 16.8 M 18.4 -> 20.3 (its GEMV sums integers). 4 rows: 16.8 M 4 bits 25.1 -> 23.8. 8 rows: 8.4 M 3 bits 21.9 ->
    18.2, 4 bits 17.4 -> 18.4. Above these sizes the parts of exl3_dense_rows.cu win (`kernel`)"""
    if fed and weights > FED_WEIGHTS:
        return False
    if rows == 1:
        return not (book == "mul1" and bits in (4, 5) and weights > 4 << 20)
    if rows > 4:
        return rows <= MAX_ROWS and weights * bits < 32 << 20
    return weights * bits < (65 if siblings == 1 else 48) << 20 or rows == 2 and siblings == 1 and bits <= 4 and weights <= 32 << 20


WIDE = 5120                                                # columns from which the few-row product (fp4_rows.trellis_product) fills the card without parts of k


HEAD = 65536                                               # columns of an output head: the trellis GEMM is the slowest launch there


def few_from(k: int, n: int, bits: int, book: str) -> int:
    """the first row count of the few-row product on a lone k x n weight. us on an RTX 3090, 3 | 4 bits, the launches above -> it: 2048 x 8192, 2 rows 31.2 -> 16.4 |
    30.1 -> 17.1; 17408 x 5120, 1 row 66 -> 52 | 58 -> 58, 2 rows 72 -> 56 | 74 -> 59, 8 rows (GEMM) 73 -> 61 | 75 -> 70; 8192 x 4096, 4 rows 38 -> 31 | 38 -> 32; 2048 x 151936, 1 row 212 -> 171 | 319 -> 192, 8 rows (GEMM) 364 -> 188 |
    331 -> 206; 6 bits, 16 rows 389 -> 311"""
    if n >= HEAD:
        return 1 if bits <= 4 else MAX_ROWS + 1
    if _gemm_wide(n, bits, book):
        return DENSE_ROWS + 1
    if bits <= 4 and n >= WIDE:
        return 1 if bits <= 3 else 2
    if bits <= 4 and n >= 4096 and k * n * bits > 64 << 20:
        return 3
    return MAX_ROWS + 1 if _short(k, n) else DENSE_ROWS + 1


def few_rows(k: int, n: int, bits: int, book: str) -> frozenset:
    """the row counts below those of linear_route._TRELLIS_ROWS that the few-row product serves on a lone weight (`kernel` is asked first). us on an RTX 3090, the
    trellis GEMM -> it, 20 | 28 rows at 3 bits: 2048 x 2048 21 -> 15 | 24 -> 15, 4096 x 4096 30 -> 25 | 40 -> 27, 8192 x 4096 47 -> 46 | 63 -> 52, 17408 x 5120
    101 -> 101 | 143 -> 125, 5120 x 17408 97 -> 110 | 129 -> 124; 6 bits 4096 x 4096 32 -> 31 | 44 -> 31, 2048 x 8192 28 -> 30 | 41 -> 35;
    2048 x 151936, 20 rows, 3 | 4 | 6 bits 693 -> 340 | 726 -> 298 | 844 -> 418"""
    small = n >= HEAD or k * n <= 16 << 20 and (bits <= 4 or n <= 4096)
    return frozenset(range(few_from(k, n, bits, book), DENSE_ROWS + 1)) | frozenset(range(DENSE_ROWS + 1 if small else 25, 33))


def _gemm_wide(n: int, bits: int, book: str, siblings: int = 1) -> bool:
    """the trellis GEMM keeps 3 to 24 rows; two rows go to the parts, one row and output heads never come here (`kernel`, `few_from`). us on an RTX 3090, 5120 x 17408, 2 | 8 | 16 rows, GEMM, few, parts: 6 bits 90 | 96 | 102, 113 | 125 | 110,
    85 | 100 | 101; 4 bits mul1 62 | 63 | 70, 66 | 68 | 85, 65 | 73 | 70, but mcg 82 | 86 | 94, 77 | 81 | 97, - | - | 81.
    4 bits mul1, 5120 x (17408 + 17408), 4 | 8 | 16 rows: 117 | 121 | 148, parts 123 | 131 | 140; 4096 x (12288 + 12288) 77 | 83 | 87, parts 71 | 74 | 81"""
    return 16384 <= n < HEAD and (bits > 4 or bits == 4 and book == "mul1" and n >= 16384 * siblings)


def _short(k: int, n: int) -> bool:
    return k <= 2048 and n >= 2 * k                        # parts of k would be a few steps long: 9 to 16 rows stay on the few-row product


def kernel(rows: int, k: int, n: int, bits: int, book: str, siblings: int = 1, fed: bool = False) -> str:
    """the launch of `rows` rows on `siblings` weights of k inputs and n columns together: "rows" (exl3_rows.cu), "parts" (exl3_dense_rows.cu), "" = neither.
    us on an RTX 3090, 4 bits, before -> parts, 2 | 4 | 8 | 16 rows. Siblings: 5120 x
    (6144 + 1024 + 1024) 47 -> 34 | 40 -> 34 | 41 -> 36 | 49 -> 39; 2048 x (4096 + 4096) 30 -> 18 | 32 -> 18 | 24 -> 19 | 27 -> 20. Lone, 16 rows: 5120 x 1280
    19.3 -> 11.8, 4096 x 4096 27.7 -> 21.6, 8192 x 4096 43.5 -> 34.0, 17408 x 5120 82 -> 67. From fp32: 2.9e-4, the GEMM 6e-4 .. 2.9e-3"""
    few, first = few_from(k, n, bits, book) if siblings == 1 else DENSE_ROWS + 1, siblings > 1 and rows == 1 and k * n <= 64 << 20 and not fed
    if first and k * n >= 16 << 20:                        # one row, 2 | 3 siblings of 4096 | 6144 + 2 x 1024 columns: 21 -> 19 | 35 -> 32
        return "parts"
    wide = _gemm_wide(n, bits, book, siblings)
    if not (few <= rows and n >= WIDE or siblings == 1 and (bits > 4 and n >= WIDE and (rows == 1 or _short(k, n)) or n >= HEAD) or rows > 1 and wide) and pays(rows, k * n, bits, book, fed, siblings):
        return "rows"
    if rows > DENSE_ROWS or fed and k * n > FED_WEIGHTS or wide and (rows > 2 or siblings > 1 and bits > 4):
        return ""
    if rows == 1 and siblings == 1:                        # 6 bits, 2048 x 8192 31.7 -> 22.5, 5120 x 17408 96 -> 85, 2048 x 151936 302 -> 287
        return "parts" if bits > 4 and n >= WIDE and not (book == "mul1" and bits == 5 and n < HEAD) else ""
    if rows == 1:
        return "parts" if first and k * n >= 12 << 20 else ""
    return "" if few <= rows and (rows <= MAX_ROWS or _short(k, n) or n >= HEAD) else "parts"


def _names(linears) -> tuple:
    i0 = linears[0]
    return i0.in_features, sum(i.out_features for i in linears), i0.K, "mcg" if i0.mcg else "mul1" if i0.mul1 else "3inst"


def bind(linears) -> frozenset:
    """the row counts these launches serve for these linears, their scratch made now"""
    if not 0 < len(linears) <= MAX_SEG or not all(takes(i.trellis, i.suh, i.svh, i.K, i.in_features) for i in linears):
        return frozenset()
    dev, (k, n, bits, book) = linears[0].trellis.device, _names(linears)
    room, parts = reserve(dev, n // 128)[1].numel(), dense_lib() is not None

    def serves(t):
        how = kernel(t, k, n, bits, book, len(linears), _caps.fed(dev))
        return parts if how == "parts" else how == "rows" and 0 < split(n // 128, _units(dev), k, t) * (n // 128) <= room
    rows = frozenset(t for t in range(1, DENSE_ROWS + 1) if serves(t))
    if parts and rows:
        blocks = sum(-(-i.out_features // 256) for i in linears)
        dense_reserve(dev, len(linears), k, blocks, dense_parts(blocks, k, _units(dev), bits))
    return rows


def launch(x, weights, outs, bits: int, book: str) -> None:
    """outs[i] [T, N_i] (fp16 | fp32) = x [T, K] fp16 @ W_i^T, weights: (trellis, suh, svh) each"""
    T, K = x.shape
    if kernel(T, K, 16 * sum(w[0].shape[1] for w in weights), bits, book, len(weights), _caps.fed(x.device)) == "parts":
        return dense(x, weights, outs, bits, book)
    P, chunks = _Params(), [w[0].shape[1] // 8 for w in weights]
    total = sum(chunks)
    S = split(total, _units(x.device), K, T)
    part, ctr = reserve(x.device, total)
    if not S or total * S > ctr.numel():
        raise ValueError(f"exl3_rows: {T} rows of {K} inputs do not fit a block")
    at = 0
    for i, ((tr, suh, svh), y, n) in enumerate(zip(weights, outs, chunks)):
        P.s[i] = _Seg(tr.data_ptr(), suh.data_ptr(), svh.data_ptr(), y.data_ptr(), n, at * S, at, int(y.dtype == torch.float32))
        at += n
    P.x, P.part, P.ctr, P.K, P.T, P.nseg, P.S, P.ldx = x.data_ptr(), part.data_ptr(), ctr.data_ptr(), K, T, len(weights), S, K
    rc = lib()(ctypes.byref(P), bits, BOOKS[book], total * S, torch.cuda.current_stream().cuda_stream)
    if rc:
        raise RuntimeError(f"exl3_rows_launch: {rc}")


def expert_split(units: int, K: int, cards: int, rows: int = 1) -> int:
    """parts of k of the units of an expert launch: the fewest that keep one and a half blocks on each compute unit (two are resident). us of A + B on an
    RTX 3090, 8 experts 2048 x 768 at 3 bits: one row 1 / 2 / 3 parts of A 49.7 / 47.1 / 47.3, 2 / 3 parts of B + 4; 4 rows 1 / 2 parts 140 / 143"""
    fits = next((s for s in range(1, MAX_EXPERT_SPLIT + 1) if _shared(min(rows, 2), K, s) <= SHARED), 0)      # a block holds one or two rows
    return max(fits, min(MAX_EXPERT_SPLIT, K // 128, -(-3 * cards // (2 * units)))) if fits else 0


# bits -> the row counts where the two launches beat the fused kernel (exl3_moe_coop). us a layer on an RTX 3090, 8 experts 2048 x 768, rows drawn from 28 experts,
# fused -> these, 1 / 2 / 4 rows: 3 bits 62.2 -> 50.5, 96.4 -> 75.0, 134.7 -> 121.6; 4 bits 54.4 -> 52.2, 89.5 -> 79.0, 126.4 -> 123.1 (4096 x 1536: 384 -> 397);
# 5 bits 68.9 -> 58.1, 110 -> 144; 6 bits 67.0 -> 62.6, 109 -> 142; 8 bits 69.0 -> 76.0. Above 4 bits two rows need more registers than two resident blocks have
EXPERTS_PAY = {2: (1, 2, 3, 4), 3: (1, 2, 3, 4), 4: (1, 2, 3), 5: (1,), 6: (1,)}
EXPERTS_PAY_MUL1 = {2: (1, 2, 3), 3: (1, 2, 3, 4), 4: (2, 3), 5: (1,)}               # the fused kernel sums integers there: 4 bits 1 row 52.0 -> 53.0


def experts_take(x, topk: int, H: int, I: int, bits, bits_down, book: int) -> bool:
    """routed experts of one block the two launches run: whole bitrates, whole 128-column chunks"""
    rows = (EXPERTS_PAY_MUL1 if book == BOOKS["mul1"] else EXPERTS_PAY).get(max(bits, bits_down), ())
    return (x.is_cuda and x.shape[0] in rows and 1 <= topk <= 64 and H % 128 == 0 and I % 128 == 0 and bits in BITS and bits_down in BITS
            and expert_split(1, H, 1, 2) > 0 and expert_split(1, I, 1, 2) > 0 and experts_lib() is not None)


def experts(x, sel, w, tables, *, I: int, bits: int, bits_down: int, book: int, limit: float, bufs: dict):
    """[R, H] fp32 = sum_k w_k * down_k(silu(gate_k x) * up_k x): x [R, H] fp16, sel [R, topk] int64, w [R, topk] fp16; tables: of gate, up, down, the device
    tables (trellis, input signs, output signs) of addresses per expert. bufs: where the block's scratch lives, made at the first (eager) call"""
    (R, H), topk, dev = x.shape, sel.shape[1], x.device
    cards, most = _units(dev), EXPERT_ROWS * topk
    S = lambda rows: (expert_split(2 * rows * topk * (I // 128), H, cards, rows), expert_split(rows * topk * (H // 128), I, cards, rows))
    key = ("expert_rows", topk, H, I)
    if key not in bufs:
        parts = max(r * topk * max(2 * I * a, H * b) for r in range(1, EXPERT_ROWS + 1) for a, b in (S(r),))
        bufs[key] = (torch.empty((most, I), dtype=torch.float16, device=dev), torch.empty(parts, device=dev),
                     torch.zeros(most * max(I, H) // 128, dtype=torch.int32, device=dev))
    act, part, ctr = bufs[key]
    out = torch.empty((R, H), device=dev)
    P = _Experts(x.data_ptr(), sel.data_ptr(), w.data_ptr(), *[t.data_ptr() for m in tables for t in m[:3]], act.data_ptr(), part.data_ptr(), ctr.data_ptr(),
                 out.data_ptr(), R, topk, H, I, *S(R), limit)
    rc = experts_lib()(ctypes.byref(P), bits, bits_down, book, torch.cuda.current_stream().cuda_stream)
    if rc:
        raise RuntimeError(f"exl3_expert_rows_launch: {rc}")
    return out


GROUP_PAIRS, PLAN_HEAD, PLAN_W = 512, 4, 18                # pairs (row, rank) of a launch of expert groups; its plan: 4 ints, then 18 a group


# Pairs from which they win. us a layer on an RTX 3090, 128 experts of 2048 x 768, 8 a row, others -> these, 2 | 4 | 8 | 16 | 32 rows: 3 bits 82 -> 81 | 119 -> 123 |
# 228 -> 185 | 382 -> 284 | 458 -> 390; 4 bits 80 -> 83 | 127 -> 113 | 221 -> 185 | 350 -> 280 | 445 -> 373; 32 experts of 2048 x 2048, 4 a row, 8 | 16 | 32 rows,
# 4 bits: 254 -> 217 | 338 -> 304 | 394 -> 322; 64 rows of either, 4 bits, the prompt launches -> these: 612 -> 452, 447 -> 336. From fp32: 8.3e-4 .. 1.0e-3 -> 5.5e-4
GROUPS_FROM = 64


def groups_take(x, rows: int, topk: int, H: int, I: int, bits, bits_down) -> bool:
    """routed experts of one block the grouped launches run"""
    return (x.is_cuda and GROUPS_FROM <= rows * topk <= GROUP_PAIRS and H % 128 == 0 and I % 128 == 0 and bits in BITS and bits_down in BITS and groups_lib() is not None)


def groups(x, sel, w, tables, *, I: int, bits: int, bits_down: int, book: int, limit: float, bufs: dict):
    """`experts` for more rows: the pairs of one expert share its decode, up to 16 of them"""
    (R, H), topk, dev = x.shape, sel.shape[1], x.device
    key = ("expert_groups", topk, H, I)
    n = GROUP_PAIRS // topk * topk
    if key not in bufs:
        half = lambda *s: torch.empty(s, dtype=torch.float16, device=dev)
        bufs[key] = half(2 * n, H), half(n, I), torch.empty((n, H), device=dev), torch.empty(PLAN_HEAD + n * PLAN_W, dtype=torch.int32, device=dev)
    out = torch.empty((R, H), device=dev)
    P = _Groups(x.data_ptr(), sel.data_ptr(), w.data_ptr(), *[t.data_ptr() for m in tables for t in m[:3]], *[b.data_ptr() for b in bufs[key]], out.data_ptr(), R, topk, H, I, limit)
    rc = groups_lib()(ctypes.byref(P), bits, bits_down, book, torch.cuda.current_stream().cuda_stream)
    if rc:
        raise RuntimeError(f"exl3_expert_groups_launch: {rc}")
    return out


def dense_parts(blocks: int, K: int, units: int, bits: int) -> int:
    """parts of k per 256-column block: the least work of the busiest compute unit, a part costing its steps of 32 inputs plus the three that fill its ring; blocks
    past those its shared memory keeps wait for a turn, a turn costing 0.8 of a full one at least; a lone block
    leaves its unit a tenth idle; the sums of a part cost 1 %. us on an RTX 3090, 2 rows, 1 / 2 / 3 / 4 / 5 / 6 / 8
    parts, 4 bits: 5120 x 17408 77 / 67 / 65 / 65 / 77 / 79 / 65, 8192 x 4096 103 / 55 / 40 / 31 / 27 / 37 / 30, 17408 x 5120 214 / 115 / 78 / 61 / 80 / 78 / 62,
    5120 x (17408 + 17408) 130 / 130 / 152 / 119 / - / 118"""
    steps, room = K // 32, (80 << 10) // ((1024 + 1024 * bits) * (4 if bits <= 4 else 3))

    def work(s):
        q = -(-blocks * s // units)
        tail = q % room if q > room else 0
        turns = q - tail + max(tail, 0.8 * room) if tail else max(q, 1.1)
        return (steps / s + 3) * turns * (1 + 0.01 * s)
    return min(range(1, min(DENSE_PARTS, max(1, steps // 6)) + 1), key=work)


def dense_reserve(device, weights: int, K: int, blocks: int, parts: int) -> tuple:
    """(rotated rows, sums of the parts) of a launch at DENSE_ROWS rows: made when a weight is bound, never first inside a graph capture"""
    held = _DENSE.setdefault(str(device), [])
    need = weights * DENSE_ROWS * K, parts * blocks * DENSE_ROWS * 256
    if not held or any(b.numel() < n for b, n in zip(held[-1], need)):
        need = [max([n] + [h[j].numel() for h in held]) for j, n in enumerate(need)]
        held.append((torch.empty(need[0], dtype=torch.float16, device=device), torch.empty(need[1], device=device)))
    return held[-1]


def _trellis_wn(tr, bits: int) -> int:
    """trellis column stride N_full of a column-prefix view (K // 16, N // 16, 16 * bits), or ValueError for an unsupported layout"""
    s0, s1, s2 = tr.stride()
    w = 16 * bits
    if tr.dim() != 3 or tr.shape[2] != w or s2 != 1 or s1 != w or s0 % w != 0:
        raise ValueError(f"exl3_dense_rows: unsupported strided trellis shape={tuple(tr.shape)} stride={tr.stride()} bits={bits}")
    return (s0 // w) * 16


def dense_view_args(trellis, suh, svh, bits, book: str, kin: int, n: int):
    """(bits, book, w_n) when exl3_dense_rows can run (trellis, suh, svh) including a column-prefix strided view, else None"""
    if not (isinstance(bits, int) and bits in BITS and book in BOOKS and kin > 0 and kin % 128 == 0 and n > 0 and n % 128 == 0):
        return None
    if not (trellis is not None and suh is not None and svh is not None and trellis.is_cuda and trellis.dtype == torch.int16
            and tuple(trellis.shape) == (kin // 16, n // 16, 16 * bits)
            and suh.dtype == torch.float16 and suh.is_contiguous() and suh.numel() == kin
            and svh.dtype == torch.float16 and svh.is_contiguous() and svh.numel() == n
            and dense_lib() is not None):
        return None
    try:
        w_n = 0 if trellis.is_contiguous() else _trellis_wn(trellis, bits)
    except ValueError:
        return None
    if w_n and (w_n < n or w_n % 16):
        return None
    return bits, book, w_n


def reserve_dense_view(trellis, suh, svh, bits, book: str, kin: int, n: int) -> None:
    """eagerly size dense_reserve for a single-segment view outside graph capture"""
    args = dense_view_args(trellis, suh, svh, bits, book, kin, n)
    if args is None or torch.cuda.is_current_stream_capturing():
        return
    blocks = -(-n // 256)
    dense_reserve(trellis.device, 1, kin, blocks, dense_parts(blocks, kin, _units(trellis.device), args[0]))


def dense(x, weights, outs, bits: int, book: str, w_n=None) -> None:
    """outs[i] [T, N_i] (fp16 | fp32) = x [T, K] fp16 @ W_i^T, T <= 16; weights: (trellis, suh, svh) each.
    w_n: optional trellis column stride (int or per-weight sequence; 0 = contiguous N_i; inferred from a strided view when None)."""
    (T, K), P, at = x.shape, _Dense(), 0
    if w_n is None:
        wns = [0 if tr.is_contiguous() else _trellis_wn(tr, bits) for tr, _, _ in weights]
    elif isinstance(w_n, int):
        wns = [w_n] * len(weights)
    else:
        wns = list(w_n)
    if len(wns) != len(weights):
        raise ValueError(f"exl3_dense_rows: w_n length {len(wns)} != weights length {len(weights)}")
    for i, ((tr, suh, svh), y, wn) in enumerate(zip(weights, outs, wns)):
        n = tr.shape[1] * 16
        if n <= 0 or n % 128:
            raise ValueError(f"exl3_dense_rows: N={n} must be a positive multiple of 128")
        if wn and (wn < n or wn % 16):
            raise ValueError(f"exl3_dense_rows: invalid trellis stride w_n={wn} for N={n}")
        P.s[i] = _DenseSeg(tr.data_ptr(), suh.data_ptr(), svh.data_ptr(), y.data_ptr(), n, at, int(y.dtype == torch.float32), int(wn))
        at += -(-n // 256)
    S = dense_parts(at, K, _units(x.device), bits)
    P.x, P.had, P.part = x.data_ptr(), *[b.data_ptr() for b in dense_reserve(x.device, len(weights), K, at, S)]
    P.K, P.T, P.nseg, P.S, P.blocks = K, T, len(weights), S, at
    rc = dense_lib()(ctypes.byref(P), bits, BOOKS[book], torch.cuda.current_stream().cuda_stream)
    if rc:
        raise RuntimeError(f"exl3_dense_rows_launch: {rc}")
