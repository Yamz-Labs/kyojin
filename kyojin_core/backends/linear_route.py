"""One route table for a quantized linear call on the native foreign-quant path (CUDA and ROCm read the same table).

route(fmt, rows, gemv_maxm, kq_gemv_fmts, few) -> one of
  FEW_ROWS  few[0]..few[1] rows: one read of the stored weights on the matrix unit (`few`: the device's range for this format and shape, () = no kernel)
  GEMV      1..gemv_maxm rows (NVFP4: 1..16): q8_1 GEMV, one weight read for all rows
  GEMV_MT_Q8  9..16 rows of Q8_0: multi-token q8_1 GEMV
  GEMV_MT_KQ  9..16 rows of a K-quant / IQ-quant with a q8_1 GEMV: two launches, weights read once per launch
  DEQUANT_GEMM  everything else: row-tiled transient fp16 dequant + GEMM (prefill, lm_head)
Inside `text_start` the GEMV routes give way to DEQUANT_GEMM. No torch, no device. The thresholds are inputs so the tests can pin the table.
"""
FEW_ROWS = "few_rows"
GEMV = "gemv"
GEMV_MT_Q8 = "gemv_mt_q8"
GEMV_MT_KQ = "gemv_mt_kq"
DEQUANT_GEMM = "dequant_gemm"

import contextlib
import threading

from kyojin_core.weights.formats import BYTE_FORMATS, MXFP4_FMT, NVFP4_FMT, Q8_0_FMT
from kyojin_core.weights.fq_formats import KQ_FMT_ID, ROUTED_ROWS_FMTS, ROWS_ONLY_FMTS

MULTI_ROW_MAX = 16


# Row counts (first, last) the one-read product of the stored weights (backends/fp4_rows) wins at, by matrix unit and format. Measured old / new time on
# K x N 5120 x 17408 and 2048 x 5120, the worse of the two decides (sm_86 | gfx11):
#   8 rows    Q2_K 9.9 | 2.3, IQ2_XXS 6.0 | 5.0, IQ4_XS 1.6 | 1.6, other IQ 2.0-2.5 | 1.5-2.5, Q6_K 2.3 | 0.6, Q3_K Q5_K Q4_K 1.1-1.2 | 0.6-0.8, Q8_0 1.0 | 0.9
#   32 rows   1.7-6.1 | 1.9-7.1        64 rows   1.1-3.5 | 1.4-4.8 (2048 columns: Q4_K 33-64 rows 3.0); wide matrices on gfx11: PROMPT_ROWS_RANGE goes first
# gfx11 Q3_K .. Q6_K, Q8_0 and NVFP4 up to 16 rows: the int8 matrix instruction takes them (_kq_wmma, _q8_wmma, _nv4_wmma).
TENSOR_CORE, WMMA = "tensor_core", "wmma"
# sm_86 with the interleaved read of ext/csrc/fp4_rows.cu, int8 rows / few-row, us at 1 | 2 | 8 rows, K x N 6656 x 39936 and 19968 x 6656:
#   NVFP4 207/180 | 214/184 | 316/201 and 96/96 | 155/96 | 216/105      Q4_K 229/212 | 315/214 | 258/228 and 110/131 | 139/132 | 181/138
#   Q6_K  289/276 | 503/283 | 978/287 and 148/175 | 195/177 | 447/201   IQ4_XS 258/231 and 158/128 at one row
#   Q8_0  325/355 | 328/359 | 363/371 and 170/205 | 182/205 | 224/211: the int8 rows stay up to 8
_FEW_FROM = {TENSOR_CORE: {NVFP4_FMT: 1, "q2_k": 2, "q3_k": 2, "q4_k": 2, "q4_one": 9, "q5_k": 2, "q6_k": 2, Q8_0_FMT: 9, "iq4_xs": 1, "iq4_nl": 4, "iq2_xxs": 2, "iq2_xs": 4, "iq2_s": 4,
                           "iq3_xxs": 4, "iq3_s": 4, "iq1_m": 2},
             WMMA: {NVFP4_FMT: 4, "q2_k": 2, "q3_k": 17, "q4_k": 17, "q5_k": 17, "q6_k": 17, Q8_0_FMT: 2, "iq4_xs": 5, "iq4_nl": 4, "iq2_xxs": 2, "iq2_xs": 4, "iq2_s": 6,
                    "iq3_xxs": 6, "iq3_s": 6, "iq1_m": 4}}
# gfx11 with the interleaved read, us int8 / few-row, 6656 x 4608 and 19968 x 6656: Q8_0 2 rows 212/199, 899/813, 16 rows 230/203, 1046/833; IQ4_XS 4 rows 146/129,
# 523/570, 5 rows 206/132, 692/558; Q2_K 2 rows 443/366 on the wide one
FEW_ROWS_RANGE = {(unit, fmt): (first, 64) for unit, by in _FEW_FROM.items() for fmt, first in by.items()}
FEW_ROWS_RANGE |= {(unit, fmt): (1, 64) for unit in _FEW_FROM for fmt in ROWS_ONLY_FMTS}      # no other kernel reads them

# (width, first row count of the few-row kernel past it), narrow to wide. One-scale Q4_K, sm_86, us int8 / few-row at 2 | 4 | 8 | 9 rows, K x N: 4096 x 6656 34/22 | 33/22 |
# 44/24 | 45/27, 6656 x 39936 234/200 | 222/201 | 240/208 | 289/216, 8192 x 8192 63/65 | 64/65 | 86/72 | 97/69, 19968 x 6656 107/130 | 170/133 | 164/134 | 201/144.
# 17 rows on, against the packed GEMM: 2.2-3.2 x to 32 rows, 1.6-2.3 x to 64
# NVFP4, gfx11, 4 | 8 | 16 rows: 6656 x 4608 129/101 | 136/102 | 136/103, 6656 x 39936 872/765 | 821/782 | 886/820, but 8192 x 8192 292/320 | 295/320 | 290/335
_FEW_WIDE = {(TENSOR_CORE, "q4_one"): ((2048, 2), (6656, 4)), (WMMA, NVFP4_FMT): ((6656, 17),)}
# gfx11, the same matrix: the int8 rows win to 16 rows (0.53-0.84 x); against the packed GEMM, 6656 x 6656 | 2048 x 5120 | 19968 x 6656: 17 rows 1.85 | 1.59 | 1.55 x,
# 32 rows 1.73 | 1.46 | 1.52 x, 48 rows 1.26 | 0.93 | 1.39 x (before the interleaved read; with it 17 rows 2.1-2.4 x, 32 rows 1.8-2.2 x, 48 rows 1.0-1.8 x)
FEW_ROWS_RANGE[WMMA, "q4_one"] = (17, 48)


# The same crossing where the memory outruns the lanes of a multiprocessor (caps.fed). sm_80, 108 units, 1.8 TB/s, int8 / few-row time at 5120 x 17408 | 2048 x 5120 |
# 17408 x 5120 | 4096 x 4096: 1 row Q4_K 1.84 | 1.62 | 1.55 | 1.23, Q5_K 2.00 | 1.41 | 1.59 | 1.39, Q6_K 1.94 | 1.75 | 1.77 | 1.70, IQ4_NL 1.36 | 1.23 | 1.34 | 1.11;
# 3 rows Q8_0 1.13 | 1.30 | 1.08 | 1.0, Q3_K 1.41 | 1.52 | 1.98 | 1.37 (8 rows Q8_0 1.30 | 1.41 | 1.40 | 1.41); the other formats cross where sm_86 does
_FEW_FROM_FED = {(TENSOR_CORE, f): n for f, n in (("q4_k", 1), ("q5_k", 1), ("q6_k", 1), ("iq4_nl", 1), (Q8_0_FMT, 3), ("q3_k", 3))}


def few_range(fmt: str, unit: str, k: int = 0, fed: bool = False) -> tuple:
    r = FEW_ROWS_RANGE.get((unit, fmt), ())
    if r and fed and (unit, fmt) in _FEW_FROM_FED:
        return min(r[0], _FEW_FROM_FED[unit, fmt]), r[1]
    first = [f for wide, f in _FEW_WIDE.get((unit, fmt), ()) if k > wide]
    return (first[-1], r[1]) if r and first else r


# Where a matrix whose input must stay fp16 (projections of a recurrent block) is served from its stored bytes instead of decoded to fp16 at load: the few-row kernel
# from the first row, the prompt kernel past it. Dense fp16 / stored, us, gfx11, K x N 2048 x 8192:
#   Q4_K  1 row 181/86, 8 rows 213/85, 16 rows 280/86, 64 rows 297/98, 512 rows 832/535, 2048 rows 3313/1978
#   Q6_K  1 row 181/130, 8 rows 215/129, 16 rows 279/130, 64 rows 292/139, 512 rows 804/635
# Error against fp64: 2.1e-4 on both, the rounding of the fp16 store (int8 rows: 5e-3).
# sm_86 the same shape: Q4_K 8 rows 47/20, 32 rows 47/40, but 64 rows 48/72, 512 rows 172/217, 2048 rows 604/784: only when KYOJIN_STORED_ROWS asks for it
STORED_FP16_UNITS = frozenset({WMMA})

# Width from which a Q8_0 projection leaves the segmented launch (int8 and scales split) for the few-row kernel on the stored bytes. gfx1151, us, segmented / few-row
# at 1 | 2 | 4 | 8 rows, weights cold, N x K:
#   2048 x 4096  90/49 | 93/50 | 96/50 | 93/56      4096 x 4096  155/109 | 157/106 | 163/106 | 162/124      8192 x 4096  263/209 | 275/211 | 273/199 | 296/254
#   (8192 + 512 + 512) x 2048, one segmented launch against three  121/119 | 135/150 | 123/122 | 122/123
# Error against fp64: 1e-7 segmented, 2e-4 few-row (the weight rounded to fp16).
STORED_SEGMENT_K = 4096


# Rows of a layer of routed experts the same kernel wins at, slots grouped by expert (fp4_rows.ExpertRows), by matrix unit and stored format: (first row count, mean
# rows per expert up to which it goes on past 64 rows). Measured old / new time, 128 experts top 8 of 2048 x 1024, 32 top 4 of 2048 x 2048, 256 top 8 of 1536 x 768:
#   sm_86   1 row Q4_K Q5_K Q6_K IQ4 1.0-1.3, NVFP4 2.2, MXFP4 1.5; 16 rows 1.0-2.4; 17-64 rows Q3_K Q4_K Q5_K 2.3-3.2, Q6_K 4.5-7, the others 8-17;
#           past 64 rows, against the 32-row tile of the prompt kernel (prompt_rows.THIN_ROWS), 6 | 8 | 16 rows an expert: NVFP4 0.99 | 0.84 | 0.45,
#           Q6_K 1.03 | 0.83, Q8_0 0.89 | 0.72 | 0.38, IQ4 1.1 | 0.91 | 0.47, Q2_K IQ2_XXS 1.3 | 1.03 | 0.55
#   gfx11   up to 8 rows the int8 matrix instruction wins (0.5-0.9); 16 rows 0.7-1.2; 17-64 rows Q3_K Q4_K Q5_K 1.0-1.5, Q6_K 1.4-1.8, the others 15-22
#           past 64 rows, against the prompt kernels, 8 | 12 rows an expert: NVFP4 2.0 | 1.1, MXFP4 2.4 | 1.3, Q6_K 1.0 | 1.0, IQ4 1.0 | 0.5, Q2_K 1.0 | 0.6, IQ2_XXS 1.2 | 0.6
#   formats of ROUTED_ROWS_FMTS, few-row / prompt kernel, 128 experts top 8 of 2048 x 768, us at 64 | 96 | 128 rows (4 | 6 | 8 rows an expert):
#           sm_86 Q4_0 574/729 | 708/746 | 939/750, MXFP4 511/718 | 634/729 | 857/744, IQ1_S 490/787 | 605/785 | 811/782, FP8 928/941 | 1129/953 | 1469/966
#           gfx11 at 128 | 192 rows: Q4_0 2142/2243 | 3996/2317, FP8 3414/4310 | 6402/4245, MXFP4 2067/2791 | 3793/2808
_EXPERT_ROWS = {
    TENSOR_CORE: {NVFP4_FMT: (1, 6), MXFP4_FMT: (1, 6), "q2_k": (3, 8), "q3_k": (8, 6), "q4_k": (1, 6), "q5_k": (1, 6), "q6_k": (1, 6), "iq4_xs": (1, 6), "iq4_nl": (1, 6),
                  "iq2_xxs": (8, 8), "iq2_xs": (9, 8), "iq2_s": (17, 8), "iq3_xxs": (10, 6), "iq3_s": (15, 6), "iq1_m": (12, 8), **dict.fromkeys(BYTE_FORMATS, (1, 3))},
    WMMA: {NVFP4_FMT: (1, 24), MXFP4_FMT: (9, 16), "q2_k": (17, 8), "q3_k": (14, 8), "q4_k": (11, 4), "q5_k": (8, 4), "q6_k": (13, 8), "iq4_xs": (16, 8), "iq4_nl": (9, 8),
           "iq2_xxs": (17, 10), "iq2_xs": (17, 10), "iq2_s": (17, 10), "iq3_xxs": (17, 10), "iq3_s": (17, 10), "iq1_m": (17, 10), "q8_0": (1, 8)}}
for _u, _last in ((TENSOR_CORE, 6), (WMMA, 8)):
    _EXPERT_ROWS[_u] |= {f: (1, _last) for f in ROUTED_ROWS_FMTS if f not in _EXPERT_ROWS[_u]}
# Rows that kernel keeps whatever the mean. One byte a weight on sm_86, few-row / prompt us, top 8: 64 experts of 2048 x 512, FP8 32 rows 340/418, 64 rows 521/426,
# Q8_0 352/423 | 529/440; 256 experts of 2048 x 768, FP8 96 rows 1711/1682, 128 rows 1883/1715, Q8_0 1737/1734 | 1982/1839
_EXPERT_ROWS_ALWAYS = {(TENSOR_CORE, f): 32 for f in BYTE_FORMATS}
_TWO_INNER_FROM = {TENSOR_CORE: 1, WMMA: 8}      # gate and up in two formats: the other kernel reads the format of every block at run time


# (row, expert) pairs of one few-row launch. More pairs go in slices and every slice reads its experts again: slices x experts stays within SLICED_EXPERTS.
# Few-row / prompt kernel, NVFP4, top 8, us. gfx1151: 128 experts, 256 rows (2 slices) 5889 / 6208; 256 experts, 128 rows (1) 10295 / 13001, 192 rows (2)
# 19858 / 13576. sm_86: 256 experts, 128 rows (1) 3116 / 3908, 192 rows (2) 5688 / 3993
EXPERT_SLOTS, SLICED_EXPERTS = 1024, 256


# The same first row on stacks whose narrower input has at most this many columns: (columns, first row). MXFP4, gfx11, one GEMV per slot / one read per distinct
# expert, us, every row its own experts | rows that share half of them: 512 experts top 10 of 768 x 4096, 4 rows 715/633 | 615/525, 8 rows 1470/1236 | 1130/786;
# 128 top 8 of 2048 x 1024, 4 rows 317/339 | 232/194, 8 rows 555/559 | 415/212; 64 top 4 of 2048 x 2048, 4 rows 312/332, 8 rows 545/555
# The two kernels round apart (6e-4 relative), so no first row lies inside a verify pass (2 to 8 rows): each of its rows has the bits of the one-row step. Whole layer, us, one GEMV
# per slot / one read per distinct expert, at 1 | 2 | 4 | 6 | 8 rows: 512 x 768 x 4096 233/228 | 442/419 | 908/764 | 1352/1079 | -/1432, 128 x 2048 x 1024 285/364 | 432/481 | 469/556 | 703/746 | -/952
_NARROW_EXPERT_ROWS = {WMMA: {MXFP4_FMT: (768, 1)}}


def expert_rows(unit: str, rows: int, slots: int, experts: int, *fmts: str, width: int = 0) -> bool:
    """`rows` rows of `slots` experts each, out of `experts` stored in `fmts` ([gate,] up, down), are that kernel's; width: the narrower input, 0 = not known"""
    by = _EXPERT_ROWS.get(unit, {})
    if not all(f in by for f in fmts):
        return False
    if len(fmts) == 3 and not ROUTED_ROWS_FMTS.isdisjoint(fmts):                   # three stacks behind address tables: no other few-row kernel reads these
        first = 1
    else:
        first = _TWO_INNER_FROM[unit] if len(fmts) == 3 and fmts[0] != fmts[1] else max(by[f][0] for f in fmts)
        few = _NARROW_EXPERT_ROWS.get(unit, {})
        if width and all(f in few and width <= few[f][0] for f in fmts):
            first = min(first, max(few[f][1] for f in fmts))
    always = min(_EXPERT_ROWS_ALWAYS.get((unit, f), 64) for f in fmts)
    return first <= rows and (rows <= always or rows * slots <= min(experts * min(by[f][1] for f in fmts), EXPERT_SLOTS * max(1, SLICED_EXPERTS // experts)))


# EXL3 trellises on the same kernel (rotations around it): (first row count by k2 = 2 x bits, last row count), by matrix unit. Old / new time at a warm clock, mul1:
#   sm_86 against the trellis GEMM, K x N 5120 x 17408, 9-24 | 32 | 64 | 192 rows: 1-4 bits 0.9-1.0 | 1.0-1.1 | 1.2-1.3 | 1.5, 5-6 bits 0.8-0.9 | 1.0 | 1.3 | 1.55;
#   2048 x 4096: 1.7 at 32 rows, 2.0 at 64. Fewer rows by shape: exl3_rows.few_rows. 7 bits lose at 64. Half bits have no GEMM: 5.5 from 1 row. Past 192 rows decode + GEMM wins.
#   gfx11 against the row kernels and decode + GEMM, 9 | 16 | 64 rows: 4 bits 1.1 | 1.8 | 2.7, 6 bits 2.1 | 2.4 | 2.8; 1 and 1.5 bits 5.5 from 1 row (no row kernel reads them). Up to 8 rows the row kernels stay:
#   a row has the bits of the one-row launch there. 128 rows: 1.4 on that matrix, 0.6 on 2048 x 4096
_TRELLIS_ROWS = {TENSOR_CORE: ({2: 29, 3: 1, 4: 29, 5: 1, 6: 29, 7: 1, 8: 29, 10: 33, 12: 33}, 192),
                 WMMA: ({2: 1, 3: 1, 4: 9, 5: 9, 6: 9, 7: 9, 8: 9, 10: 9, 12: 9, 14: 9, 16: 9}, 64)}
_TRELLIS_3INST_FROM = {WMMA: 17}      # its row kernel there multiplies decoded pairs in the dot instruction, up to 16 rows at 1.0-1.1


def trellis_range(unit: str, k2: int, book: str) -> tuple:
    """(first, last) row count of the few-row kernel for a trellis of k2 / 2 bits, () = none"""
    first, last = _TRELLIS_ROWS.get(unit, ({}, 0))
    if k2 not in first:
        return ()
    return max(first[k2], _TRELLIS_3INST_FROM.get(unit, 0) if book == "3inst" and k2 > 2 else 0), last


_TEXT_START = [0]


@contextlib.contextmanager
def text_start(rows: int):
    """a forward that reads the first `rows` tokens of a text. The first token carries activations hundreds of times the others (a massive value); the int8 blocks
    of the GEMV routes (ggml's q8_1, 127 steps of the largest of 32) then lose its neighbours: 14 % on the MLP output of a Q8_0 model, 25 % on the logits of a
    prompt of one token. Such a short prompt takes the fp16 product; a longer one does already"""
    _TEXT_START[0] += rows <= MULTI_ROW_MAX
    try:
        yield
    finally:
        _TEXT_START[0] -= rows <= MULTI_ROW_MAX


def route(fmt: str, rows: int, gemv_maxm: int, kq_gemv_fmts, few: tuple = (), prompt: bool = False) -> str:
    """the kernel family of `rows` rows. few: the row counts of the few-row kernel on this matrix; prompt: the prompt kernel serves this call (DEQUANT_GEMM asks it first)"""
    if prompt:
        return DEQUANT_GEMM
    if few and few[0] <= rows <= few[1]:
        return FEW_ROWS
    if _TEXT_START[0]:
        return DEQUANT_GEMM
    if rows <= gemv_maxm or (rows <= MULTI_ROW_MAX and fmt == NVFP4_FMT):
        return GEMV
    if gemv_maxm < rows <= MULTI_ROW_MAX and fmt == Q8_0_FMT:
        return GEMV_MT_Q8
    if gemv_maxm < rows <= MULTI_ROW_MAX and fmt in kq_gemv_fmts:
        return GEMV_MT_KQ
    return DEQUANT_GEMM


# Tile policy of the dequant + GEMM route (one place for every backend reading this table).
DEQUANT_TILE_N = 16384   # output rows per transient fp16 weight tile: <= 65535 (grid.y limit of the dequant kernels), bounded scratch


# Prompt rows of a packed 4-bit matrix multiplied from the stored bytes (backends/w4_gemm) instead of dequant + GEMM: (first output column count, last row
# count) it wins at, by matrix unit and format. Measured old / new time, K 6656 and 19968 (sm_86 | gfx11):
#   Q4_K   4096 columns: 17 rows 1.7 | 3.1, 512 1.5 | 1.5, 2048 1.07 | 1.00, 4096 0.94 | 1.00; 2048 columns and fewer lose from 2048 rows on
#   NVFP4  its dequant is cheap: sm_86 19968 columns 2.0 to 128 rows, 1.28 at 512, 0.84 at 2048, 4096 columns 0.9; gfx11 4096 columns 2.0 to 128 rows, 1.12 at 512
#   int8 activations (one-scale Q4_K; approximate, setting KYOJIN_PF_INT8): 1024 columns 1.2-1.8 | 1.0-3.3, 4096 5 | 6.7 at 17 rows, 1.7 | 1.15 at 2048
PACKED_GEMM = "packed_gemm"
PACKED_GEMM_INT8 = "packed_gemm_int8"
#   NVFP4 / sm_86 with 32 columns a warp, packed / dequant + GEMM as served, K x N 6656 x 19968: 256 rows 658/1110, 512 1465/2068, 1024 2873/3245, 2048 5627/5621;
#   2048 x 5120: 128 rows 59/69, 256 67/108, 512 123/134; 4096 x 4096: 128 rows 112/105, 256 122/179, 512 216/226, 1024 429/408
# steps (first output column count, first row count, last row count)
PACKED_GEMM_RANGE = {(TENSOR_CORE, "q4_k"): ((4096, 1, 2048),), (WMMA, "q4_k"): ((4096, 1, 4096),), (TENSOR_CORE, NVFP4_FMT): ((4096, 129, 512), (5120, 65, 512), (16384, 1, 1024)),
                     (WMMA, NVFP4_FMT): ((4096, 1, 512),)}
PACKED_INT8_MIN_COLS = 1024

# Prompt rows of ANY stored format multiplied from the stored bytes (backends/prompt_rows) instead of dequant + GEMM: steps (first output column count, first
# row count, last row count) it wins at, by matrix unit and format. Measured old / new time, K x N 5120 x 17408 and 2048 x 5120 (one step each):
#   sm_86   65 rows  K, IQ, Q8_0 2.3-3.3 and 1.2-1.8    128 rows  2.2-3.1 and 1.2-1.8    256 rows  1.2-1.6 and 1.5-2.1    512 rows  0.95-1.3 and 0.86-1.2
#           1024 rows 0.77-0.97. Q4_0 .. IQ1_S 1.55-1.7 at 128 rows, 0.85-0.98 at 256; 0.9-0.95 at 5120 columns. Q4_K and NVFP4 0.7-0.96: PACKED_GEMM keeps them
#   gfx11   65 rows  4.3-6.8 and 1.5-3.0    128 rows  3-5 and 1.4-2.8    512 rows  1.5-1.8 and 1.07-1.4    1024 rows  1.3-1.6 and 0.9-1.3
#           2048 rows  1.03-1.2 and 0.95-1.4    8192 rows  0.93-1.08. IQ1_M 0.9 at 2048 rows. Q4_0 .. IQ1_S at 5120 columns 0.87-0.97 at 512 rows
#           Q4_K against PACKED_GEMM 1.0-1.5 wide, 1.02-1.08 at 4096 and 5120 columns, 129 to 512 rows. NVFP4 0.87-0.94 against it, 1.08-1.4 against dequant + GEMM
#   1024 columns lose on both (0.3-1.3): one or two column blocks, the card idles
PROMPT_ROWS = "prompt_rows"
PROMPT_ROWS_RANGE = {(TENSOR_CORE, f): ((4096, 65, 256), (16384, 65, 512)) for f in ("q2_k", "q6_k", "iq4_xs", "iq2_xxs", "iq2_s", "iq3_xxs", "iq3_s")}
PROMPT_ROWS_RANGE |= {(TENSOR_CORE, f): ((4096, 65, 512),) for f in ("iq2_xs",)} | {(TENSOR_CORE, f): ((3072, 65, 256), (4096, 65, 512)) for f in ("q3_k", "q5_k")} | {(TENSOR_CORE, f): ((4096, 65, 256),) for f in ("iq4_nl", "iq1_m", Q8_0_FMT)}
PROMPT_ROWS_RANGE |= {(TENSOR_CORE, f): ((16384, 65, 128),) for f in ROWS_ONLY_FMTS} | {(WMMA, f): ((4096, 65, 256), (16384, 65, 2048)) for f in ROWS_ONLY_FMTS}
PROMPT_ROWS_RANGE |= {(WMMA, f): ((4096, 65, 2048),) for f in ("q5_k", Q8_0_FMT, "iq4_xs", "iq4_nl", "iq2_xxs", "iq2_xs", "iq2_s", "iq3_xxs", "iq3_s")}
PROMPT_ROWS_RANGE |= {(WMMA, "q2_k"): ((4096, 65, 2048), (16384, 65, 8192)), (WMMA, "q4_k"): ((4096, 65, 128), (16384, 65, 8192)), (WMMA, "iq1_m"): ((4096, 65, 256), (16384, 65, 512)),
                      (WMMA, NVFP4_FMT): ((6144, 513, 8192),)} | {(WMMA, f): ((4096, 65, 512), (8192, 65, 2048)) for f in ("q3_k", "q6_k")}
# Blocks of 256 columns (sm_86), prompt kernel / dequant + GEMM as served, us at 6656 x 19968 | 4096 x 4096 | 2048 x 5120:
#   512 rows   Q8_0 1823/2298 | 284/267 | 164/155   Q2_K 1422/2196 | 220/258 | 139/165   IQ2_XXS 1606/2189 | 249/263 | 146/154   Q6_K 1782/2212 | 281/258 | 187/167
#   1024 rows  Q2_K 3136/3506 | 481/458 | 280/263   Q3_K 3535/3699   the others 0.87-0.98
PROMPT_ROWS_RANGE[TENSOR_CORE, Q8_0_FMT] += ((16384, 65, 512),)
PROMPT_ROWS_RANGE |= {(TENSOR_CORE, "q2_k"): ((4096, 65, 512), (16384, 65, 1024)), (TENSOR_CORE, "iq2_xxs"): ((4096, 65, 512),)}
#   sm_86, 3072 and 3584 columns, 65-256 rows   Q5_K 1.1-1.6, Q3_K 1.0-1.45; Q4_K 1.0, Q6_K and IQ4_XS 0.87-1.1; 2048 columns lose (0.65-0.95)
#   gfx11 Q3_K Q6_K, 8192 and 12288 columns   1024 rows 1.4-2.4, 2048 rows 1.5-1.8
# Up to 64 rows the same kernel against the few-row one (Q4_K from 33 rows: PACKED_GEMM); it goes first where both serve. Old / new on gfx11, K x N:
#   33-64 rows   5120 x 17408 Q4_K 1.6-1.9, others 1.04-1.6    2048 x 5120 1.1-1.9    4096 x 4096 Q4_K Q3_K 1.4-1.6, IQ Q8_0 1.0-1.2, Q5_K 0.95-0.99, Q6_K 0.96 at 33
#   17-32 rows   17408 columns 1.03-1.37, IQ2_XXS 1.03, IQ3_XXS 0.92; Q6_K 1.15-1.4 from 4096 columns on
#   9-16 rows    17408 columns Q2_K 1.45, IQ4_XS 1.34, IQ4_NL IQ2_S 1.13, IQ3_S 1.10. IQ1_M loses everywhere, and so do 2048 columns (0.2-0.9)
# sm_86: the few-row kernel wins at every count (0.14-0.63)
_WIDE_FROM = {"q2_k": 9, "iq4_xs": 9, "iq4_nl": 9, "iq2_s": 9, "iq3_s": 9, "q3_k": 17, "q4_k": 17, "q5_k": 17, "q6_k": 17, Q8_0_FMT: 17, "iq2_xs": 17, "iq2_xxs": 33, "iq3_xxs": 33}
PROMPT_ROWS_RANGE |= {(WMMA, f): PROMPT_ROWS_RANGE[WMMA, f] + ((5120 if f in ("q5_k", "q6_k") else 4096, 33, 64), (16384, first, 64)) for f, first in _WIDE_FROM.items()}
PROMPT_ROWS_RANGE[WMMA, "q6_k"] += ((4096, 17, 32), (4096, 48, 64))
# Narrow matrices on gfx11 against dequant + GEMM, K 512 to 4096:   2048 columns  65 rows 1.3-2.4, 128 rows 1.07-1.67, 256 rows 1.2-1.9; Q6_K Q8_0 IQ1_M 0.75-1.2 from 128 rows on
#   3072 columns  65 rows 1.7-4.2, 128 rows 1.3-2.4, 256 rows 1.3-1.95    512 rows  Q4_K Q5_K IQ4 1.05-1.54, the others 0.74-1.5
PROMPT_ROWS_RANGE |= {(WMMA, f): PROMPT_ROWS_RANGE[WMMA, f] + ((3072 if f in ("q6_k", Q8_0_FMT, "iq1_m") else 2048, 65, 512 if f in ("q4_k", "q5_k", "iq4_xs", "iq4_nl") else 256),)
                      for f in (*_WIDE_FROM, "iq1_m")}


# Dequant + GEMM takes over sooner where the memory outruns the lanes (caps.fed): last row count of the other two there. sm_80, prompt kernel / dequant + GEMM, us at 512 rows,
# K x N 5120 x 17408 | 17408 x 5120 | 4096 x 4096: Q3_K 934/932 | 1002/895 | 247/188, Q5_K 995/1111 | 1079/1074 | 269/219, Q6_K 961/858, IQ4_XS 1002/865, IQ3_S 1020/919
# (256 rows 494/703 and up). Packed / dequant + GEMM: NVFP4 512 rows 670/555, 256 rows 343/399; Q4_K 2048 rows 2554/2171 | 2516/2079 | 497/404, 1024 rows 1310/1464 | 1322/1453 | 309/290
_FED_PROMPT_LAST, _FED_PROMPT_WIDE = 256, {"q5_k": (16384, 512)}
_FED_PACKED_RANGE = {"q4_k": ((4096, 1, 1024),), NVFP4_FMT: ((16384, 1, 256),)}


# NVFP4 on gfx11, the prompt kernel against the two others (old / new, matrices of 6144 .. 19968 values a row, not powers of two):
#   33-64 rows, few-row kernel   16384 columns on 1.12-1.39   13312 columns 0.82-1.01   3072 and 5120 wide inputs 0.65-0.75
#   65-96 rows, packed GEMM      8704 columns on 1.1-1.4; 128 rows 0.8-1.0
#   513 rows on, dequant + GEMM  K x N 4096..19968 x 6144..19968: 640 rows 1.3-3.7, 1024 1.2-1.6, 4096 1.03-1.16; 8192 1.02-1.05 (16384 x 6144: 0.96);
#                                16384 rows 0.85-1.03, so the range stops at 8192. Under 6144 columns: 8192 rows 0.92 at K 16384
PROMPT_ROWS_RANGE[WMMA, NVFP4_FMT] += ((8192, 65, 96),)
# (columns, values a row, first row, last row) where it takes a call of the FEW_ROWS route. The route itself stays: stacked siblings keep their one launch,
# and the width that counts is the width of the matrix that launch reads
FEW_ROWS_AS_PROMPT = {(WMMA, NVFP4_FMT): ((16384, 6144, 33, 64),)}


def few_rows_as_prompt(fmt: str, unit: str, rows: int, cols: int, k: int) -> bool:
    return any(cols >= c and k >= w and first <= rows <= last for c, w, first, last in FEW_ROWS_AS_PROMPT.get((unit, fmt), ()))


def prompt_rows_win(fmt: str, unit: str, rows: int, cols: int, fed: bool = False) -> bool:
    if fed and unit == TENSOR_CORE and rows > _FED_PROMPT_LAST:
        wide, last = _FED_PROMPT_WIDE.get(fmt, (0, 0))
        if rows > last or cols < wide:
            return False
    return any(cols >= c and first <= rows <= last for c, first, last in PROMPT_ROWS_RANGE.get((unit, fmt), ()))


def prompt_route(fmt: str, unit: str, rows: int, cols: int, int8: bool, fed: bool = False) -> str:
    """DEQUANT_GEMM rows of a packed 4-bit matrix, refined: PACKED_GEMM (exact), PACKED_GEMM_INT8 (`int8`: asked for and the matrix allows it)"""
    if int8 and cols >= PACKED_INT8_MIN_COLS:
        return PACKED_GEMM_INT8
    steps = _FED_PACKED_RANGE.get(fmt) if fed and unit == TENSOR_CORE else None
    return PACKED_GEMM if any(cols >= c and first <= rows <= last for c, first, last in steps or PACKED_GEMM_RANGE.get((unit, fmt), ())) else DEQUANT_GEMM


# NVFP4 in int8 after a rotation of both operands (backends/rot8_gemm, approximate, default, KYOJIN_PF_INT8=0 = exact): (first output column count, first row count).
# A row gets the same bits at any row count; the weights cost the same too. sm_86, a whole prompt pass of a 52-layer model (6656 x 19968 MLP), exact / int8, ms:
#   512 rows 376/394   640 460/452   768 543/497   1024 727/624   1536 1040/847   2000 1354/1092
ROT8_RANGE = {(TENSOR_CORE, NVFP4_FMT): (1024, 768)}


_SCOPE = threading.local()


@contextlib.contextmanager
def mlp_scope():
    """the products launched inside belong to a gated MLP block: the only ones an approximate int8 route may take"""
    before = in_mlp()
    _SCOPE.mlp = True
    try:
        yield
    finally:
        _SCOPE.mlp = before


def in_mlp() -> bool:
    return getattr(_SCOPE, "mlp", False)


def rot8_wins(fmt: str, unit: str, rows: int, cols: int) -> bool:
    first = ROT8_RANGE.get((unit, fmt))
    return first is not None and cols >= first[0] and rows >= first[1]


def tile_ranges(n: int, tile: int = DEQUANT_TILE_N):
    """[(lo, hi)] row tiles covering 0..n, each at most `tile` rows (the last one may be shorter)."""
    return [(lo, min(n, lo + tile)) for lo in range(0, n, tile)]


# MLX reads the same table for its affine-quantized weights: the matrix kernel is the stock mx.quantized_matmul except the 4-bit decode GEMV
# (1..8 fp16 rows, K % 128 == 0, group 64), which has its own Metal kernel.
MLX_Q4MMA = "q4mma"
MLX_QMATMUL = "quantized_matmul"
MLX_Q4MMA_MAX_ROWS = 8


def route_mlx(fmt: str, rows: int, k: int, group_size: int, fp16_rows: bool) -> str:
    if fmt == "affine4" and rows <= MLX_Q4MMA_MAX_ROWS and k % 128 == 0 and group_size == 64 and fp16_rows:
        return MLX_Q4MMA
    return MLX_QMATMUL
