# SPDX-License-Identifier: MIT
"""Which kernel serves R rows of a matrix read as stored, and why not: the measured row thresholds and the rules over (format, shape, resident copies).
No array library; the backend's device pack inherits StoredRoute and provides the kernels named by route()."""
from __future__ import annotations

import functools

from kyojin_core.ext.mlx.foreign_pack import FORMATS8, FORMATSK
from kyojin_core.weights.formats import DENSE_FMT, FP8_FMT, FP8B_FMT, MXFP4_FMT, NVFP4_FMT, Q8_0_FMT
from kyojin_core.weights.stored_rows import _FP4_GROUP, _PARTIALK_FMTS

GEMV_ROWS = 4
MMA_MAX = 16     # also the rows of one product of a same-input group; no resident fp16 copy: above 16 rows one decode into a transient buffer + one MLX matmul beats the 16-row MMA chunks (Q4_K 17408x5120 R24-64 0.57-0.64 vs 0.76-0.88 ms)
GEMV8_ROWS = 8       # 8-bit formats (flag fp8stored): stored GEMV up to here (measured: GEMV8 wins to R7, mma8 from R8)
MMA8_SLICE = 32                                                           # rows of one mma8 launch (RB = 4 row blocks); more rows are sliced
DENSE8_ROWS = 32     # mma8 up to here (two 16-row slices cost one weight read each), above it MLX mxfp8 / decode + one fp16 matmul (27B R24: mma8 265-374 vs decode + matmul 175-199 GB/s of stored bytes)
MQ_MAX = 127             # ... up to here (above it the fp16 copy)
MQ_SMALL = 8 << 20                                                         # under this many weights the fp16 copy / stored kernels win (1024x5120 R33-64: 2.4 vs 1.0 ms per 64)
MQ_QMV_ROWS, MQ_QMV_N, MQ_QMV_K = 32, 10240, 5120                         # MLX's quantized matmul takes a slow path up to 32 rows: it wins there only for n >= 10240, k <= 5120 (17408x5120 R12-32 7 vs 8-12 ms per 64, 11008x4096 3.7 vs 4.3; 5120x17408 24 vs 8, 8192x5120 R12 10.7 vs 4.0, 5120x5120 7.3 vs 2.7); from 33 rows it wins everywhere above MQ_SMALL
ZQ_LOW = 4               # nvfp4 / mxfp4: rows 1..ZQ_LOW on MLX's qmv (27B 17408x5120 R2 676 vs fmma 502, R4 592 vs 494 GB/s of stored bytes), R5..16 on fmma (R8 503 vs 380)
ZQ_HIGH = 48            # MLX's quantized matmul serves the rows from here to MQ_MAX that the wide product leaves
ZQ8_PAD = 29            # fp8, k not a multiple of 128 (no wide product): from here padded to ZQ_HIGH rows; below it mma8 (up to 32 rows, DENSE8_ROWS): 5120x6144 R24 258 vs padded 263, R32 223 vs 265 GB/s of stored bytes
ZQ_GOOD = 17            # first row count of MLX's quantized matmul on the good shape class (fp8)
F16_ROWS = 16           # arm fp8stored=2: from here the resident fp16 copy runs one matmul (R16: 7270 vs mma8 6633 Gw/s)
GEMVK_ROWS = 8       # K formats (flag kstored): stored GEMV up to here (gate: GEMV ahead to R4, tie R5; real 27B solo with mmak from R5: 38-44 vs 47-57 tok/s, so GEMV keeps R5-8), then mmak
GEMVK_COPY_ROWS = 8   # with a resident fp16 copy: GEMV up to here on big matrices (real 27B Q4_K_M, rows 1 / 8: solo 40-48 / 47-54, N=4 same)
GEMVK_COPY_SMALL = 8 << 20                                                 # below it the copy serves every row (0.6B UD-IQ3_XXS solo 110 stored -> 280 copy)                                                 # under this many weights the fixed dispatch cost rules (0.6B IQ4_XS: GEMV R1 +8 %, at R4 N=4 cost 15-25 %): one row only
MMAK_ROWS = 32        # K formats: stored simdgroup-matrix kernel up to here (gate: +30..36 % over decode + matmul at R32, below it at R48), then the copy / decode + matmul; 0 = no mmak
NBRK = 2
NBR1_MAX_K = 5120      # dense K formats, 1..4 rows: up to this many inputs a simdgroup half takes one matrix row, not two (14 formats, 5120x17408, R1 / R4 us: q2_k 62 -> 56, q5_k 98 -> 92,
#                        iq3_s 72 -> 65 / 112 -> 95; 4096x4096 equal or -3); above it two rows stay ahead (17408x5120 q3_k 69 against 75)
NBR = 2
NBR_SMALL_MAX = 8 << 20
NTN = 1
# 11/11 retune after the K / IQ wrapper cache (a7341f4, the stored GEMV lost 25-46 us of host per call): the GEMV leads up to R4 on IQ3_XXS / IQ3_S /
# IQ2_XXS / IQ2_XS / IQ1_S (R4 GB/s fmma -> GEMV: 303 -> 341, 289 -> 355, 188 -> 255, 163 -> 263, 96 -> 207; IQ2_XS R2 162 -> 361) and drops from R5 (NBR 1)
FMMA_MIN_FMT = {"nvfp4": 2, "mxfp4": 2, "q4_k": 3, "q4_0": 3, "q5_k": 4, "q6_k": 4, "iq4_xs": 4, "q3_k": 4, "iq3_s": 5, "iq3_xxs": 5, "q2_k": 4, "iq2_xxs": 5, "iq2_xs": 5, "iq2_s": 3, "iq1_s": 5, "iq1_m": 3, "q4_1": 4, "q5_0": 4, "q5_1": 4}               # gate 17408x5120, GB/s GEMV vs fmma: K formats R3 GEMV vs fmma over 3 shapes: q5_k 670/706 728/689 568/547, q6_k 779/744 855/861 663/635, iq4_xs 618/632 678/622 514/482 (min 4); fp4 R2 608/692 R4 314/701; q4_k R2 752/687 R3 667/694; q4_0 R2 773/736 R3 705/745
FMMA_MAX = 16   # flag foreign_fmma: rows served by the few-row MMA
WIDE_MIN = 9                                                               # every format but WIDE_MIN_FMT's
# 12/11: the 8-bit formats take the wide product from R5 (gate 17408x5120, GB/s of stored bytes, stored GEMV -> wide: Q8_0 R5 725 -> 865, R8 521 -> 867;
# fp8 R5 629 -> 856, R8 456 -> 858; fp8b R5 650 -> 858, R8 458 -> 847; R4 equal), the others from R9
WIDE_MIN_FMT = {Q8_0_FMT: 5, FP8_FMT: 5, FP8B_FMT: 5}
# ... on the large dense linears only: served dense 27B FP8 N8 97.9 -> 149.4 (+53 %), N8d 86.8 -> 125.1; the small attention linears of the MoE models lost
# (Qwen3-30B-A3B FP8 N8 318 -> 301, GLM-4.7-Flash Q8_0 188 -> 172 with every 8-bit linear on it), so below WIDE8_MIN_SIZE weights the 8-bit route is unchanged
WIDE8_MIN_SIZE = 16 << 20                # flag foreign_wide: rows served by the register-fed NAX product (foreign_wide.wide_source_reg) on stored bytes
# fewer rows on the K-type blocks, long rows only: format -> ((least rows, least k, least weights), ...). us at 4 | 8 rows, few-row MMA -> wide: 17408x5120 q4_k 79 -> 67 | 80 -> 70,
# q3_k 81 -> 73 | 81 -> 72, q2_k 80 -> 61 | 63 -> 63; 2048x8192 q4_k 33 -> 30, q3_k 34 -> 29, q2_k 33 -> 27. 2048x4096 and 12288x2048 lose or tie (+1 to +38 %): stay
_MID = (5, 4096, 16 << 20), (4, 4096, 64 << 20)
WIDE_FEW = {**dict.fromkeys(("q4_k", "q4_0"), ((3, 3072, 16 << 20),)), "q6_k": ((3, 8192, 16 << 20),),
            **dict.fromkeys(("iq4_xs", "iq4_nl", "q3_k", "iq3_s", "iq3_xxs", "q2_k", "iq2_xxs", "iq2_xs", "iq2_s", "iq1_s", "iq1_m"), _MID)}
# one or two 48 / 64-row tiles of the wide product against the route it replaced (us): R64 q4_k 5120x17408 195 -> 167; nvfp4 (MLX quantized matmul) 17408x5120 R48 188 -> 148,
# R96 359 -> 279, 5120x5120 R48 68 -> 52; fp8 17408x5120 R33 207 -> 162, R96 370 -> 287; tile product 5120x5120 R96 129 -> 87, 17408x5120 q4_k R96 394 -> 278, q6_k R128 426 -> 384.
# Two tiles need TILE_MIN_SIZE weights; on wide outputs (TILE_WIDE_N) 128 rows stay on the tile product (5120x17408 338 against 350)
WIDE_MAX, WIDE_MAX_TWO, WIDE_MAX_TWO_WIDE_N = 64, 128, 96
# above MMA_MAX rows a matrix of fewer weights is decoded into a transient buffer, then multiplied (us, wide -> decode: 1024x1024 R64 20 -> 12, R24 15 -> 13; 512x256 18 -> 11;
# 4096x1024 R48 27 -> 28 stays wide)
DECODE_SMALL = 2 << 20
# 97 .. 128 rows of the short decodes on long inputs and mid outputs: the tile product with k split (us, wide -> tile: 5120x5120 R128 q4_k 116 -> 102, fp8 115 -> 100;
# 17408x5120 fp8 358 -> 305, q8_0 R112 356 -> 311; 5120x8192 151 -> 165, 2048x8192 70 -> 74 stay wide, q6_k 125 -> 131 too)
SHORT_DECODE = frozenset({"q4_k", "q4_0", "iq4_xs", "nvfp4", "mxfp4", Q8_0_FMT, FP8_FMT, FP8B_FMT})
SPLIT_MIN, SPLIT_MIN_K, SPLIT_N = 97, 4096, 8192
# rows of the tile product (ext/mlx/tile_gemm): from 65 (nvfp4 / mxfp4 after MLX's quantized matmul, MQ_MAX) to 256, to 512 on wide outputs, on matrices of TILE_MIN_SIZE weights.
# us of decode + matmul -> tile: 5120x17408 R128 586 -> 338, R512 1225 -> 1112; 17408x5120 R256 788 -> 575, R512 1250 -> 1327; 5120x5120 R256 258 -> 188, R384 273 -> 338;
# 2048x4096 R128 74 -> 64; 2048x2048 R128 60 -> 63
TILE_MIN, TILE_MAX, TILE_MAX_WIDE, TILE_WIDE_N, TILE_MIN_SIZE, TILE_MIN_N = 65, 256, 512, 16384, 8 << 20, 4096
FMMA_NT, FMMA_WS = 2, 4
# rows of a 4-bit block format whose codes are decoded into the operand registers of the matrix units (`fp4_rows` of the backend; its us are in ext/mlx/dense_rows.fp4_product):
# FP4_ROWS_MIN to FP4_ROWS_ANY rows at every size, up to FP4_ROWS_MAX rows under FP4_ROWS_MIN_SIZE weights of at most FP4_ROWS_SMALL_K columns of x (us, pair product ->
# this: 8 rows 6656x256 50 -> 43, 2048x2048 34 -> 26, 512x128 19 -> 14; 16 rows 2048x512 38 -> 34, 6656x256 47 -> 58; 3 rows win alone, 40 -> 32, and not in a whole pass).
# Above 8 rows the larger matrices go to the wide product (M5 Ultra, us at 16 rows, this -> wide: 4096x6656 45 -> 25, 6656x4096 55 -> 24, 8192x2048 42 -> 18; MXFP4 alike), and
# one limit at every such size keeps a same-input group and its members on one kernel: a 27 M member on this product beside its 58 M group on the wide one was computed twice.
# One kernel at every small size: a small member stays in the launch of its same-input group
FP4_ROWS_MIN, FP4_ROWS_ANY, FP4_ROWS_MAX, FP4_ROWS_MIN_SIZE, FP4_ROWS_SMALL_K = 3, 8, 16, 8 << 20, 4096
# the same kernel for Q4_K (M5 Ultra, us, matmul2d pair or wide product -> this, 2048 to 17408 rows of the matrix: 4 rows 29 -> 21, 30 -> 20, 94 -> 75; 8 rows 26 -> 19,
# 95 -> 74; 16 rows 28 -> 21, 104 -> 97; 2 rows tie, 24 rows lose on 17408x5120, 108 -> 155)
# and Q6_K (permuted x + few-row MMA, or wide product -> this): 4 rows 512x2048 21 -> 16, 2048x512 26 -> 20, 2048x12288 42 -> 31, 5120x17408 105 -> 96; 8 rows 21 -> 16,
# 23 -> 17, 41 -> 30, 107 -> 96; 16 rows 24 -> 17, 25 -> 20, 42 -> 41, 115 -> 106
BLOCK_ROWS_FMTS, BLOCK_ROWS_MIN, BLOCK_ROWS_MAX = ("q4_k", "q6_k"), 3, 16
G2A_NBR, G2A_SGN = 1, 16   # 1 row per simdgroup, 16 simdgroups: R1..R4 sweep, 512 threads


# one or two rows on the stored bytes, KS simdgroups to an output row (`_one` of the backend: ext/mlx/stored_one). Units in flight per lane: 7 at k = 6656 cost 15 to 20 %
ONE_AHEAD = 5
ONE_IDLE = {Q8_0_FMT: 2.0, "q6_k": 1.25, "q4_k": 1.05}     # work of the idle lanes a format affords, else 1.1 (5120x17408 q4_k: -6, +4 % in two reads: stays)
ONE_TABLE = frozenset({"iq4_xs", "iq4_nl"})       # a 16-value codebook read per weight: the stock kernel stays (us, 17408x5120 iq4_xs 56 -> 62, 3072x12288 32 -> 34)
# rows a 4-bit float matrix takes on the one-row kernel, one decode for all (us, MLX quantized matmul -> this at 2 rows: 6656x39936 166 -> 165, 6656x8704 60 -> 56,
# 4096x6656 41 -> 32; at 4 rows the matrix units win: 195 against 227). A gated MLP also keeps its activation in the launch
ONE_FP4_ROWS = 2
ONE_TWO_ROWS = frozenset({"q4_k", Q8_0_FMT})      # 2 rows too up to k = 5120 (us: 17408x5120 q4_k 70 -> 60, q8_0 103 -> 98; q6_k 85 -> 98, q2_k 53 -> 69 stay)


# up to this k 3 rows too, each with the bits it has alone: one decode for all, x read in place, where the pair product first permutes x in a launch of its own (us at 3 rows:
# 4096x2048 q4_k 33 -> 22, q6_k 29 -> 23, q8_0 27 -> 19, iq3_s 24 -> 20; 2048x12288 q4_k 42 -> 33, q6_k 41 -> 36; the IQ formats tie on 2048x8704). A pass of 40 layers: 3 rows -4.8 %;
# 4 rows win alone (4096x2048 q4_k 35 -> 23) and lose 1.5 % there
ONE_FEW_K = 4096


@functools.lru_cache(maxsize=None)
def one_row_shape(fmt: str, k: int) -> tuple:
    """(KS, PF, work) for rows of k weights: a function of the format and k alone, so the members of a same-input group keep the sums of the group's launch.
    work = lanes x steps over units: an idle lane decodes for nothing, which a format bound by its bytes affords (one byte a weight: always 4 simdgroups) and one bound
    by its decoder does not. KS = the most simdgroups (1, 2, 4) within ONE_IDLE, else the least work."""
    upr, best = max(1, k // 32), {}
    for ks in (1, 2, 4):
        nu = -(-(-(-upr // ks)) // 32)
        pf = nu if nu <= ONE_AHEAD else min((5, 4, 3), key=lambda p: -(-nu // p) * p)
        best[ks] = (ks, pf, ks * 32 * -(-nu // pf) * pf / upr)
    if k <= 2048:
        return best[1]
    fit = [ks for ks in best if best[ks][2] <= ONE_IDLE.get(fmt, 1.1)]
    return best[max(fit)] if fit else min(best.values(), key=lambda b: (b[2], -b[0]))


def one_rows(fmt: str, k: int) -> int:
    """most rows (0 to 3) of a k-wide matrix of fmt that `_one` serves. fp8 / fp8b: gemv8sk reads at the limit; no split without idle lanes: the stock kernel."""
    if k % 32 or fmt in ONE_TABLE or not (fmt in FORMATSK or fmt in ("q4_k", "q4_0", Q8_0_FMT)):
        return 0
    ks, pf, work = one_row_shape(fmt, k)
    if k > 2048 and work > ONE_IDLE.get(fmt, 1.1):
        return 0
    if k <= ONE_FEW_K:
        return 3
    return 2 if (ks == 4 and work == 1.0 and pf <= 2) or (fmt in ONE_TWO_ROWS and k <= 5120) else 1       # 2 rows with 3 units in flight on 4 simdgroups: 10 to 40 % slower


ONE_PAIR = frozenset({"q4_k", "q4_0", "q4_1", "q5_k", "q5_0", "q6_k", "q3_k", "q2_k", "iq3_s", "iq3_xxs", Q8_0_FMT})     # the 2-bit grids tie, iq4_xs loses (64 slots: +9 to +31 %)
ONE_PAIR_SLOTS = 16       # most slots once several simdgroups share a row: above, the threadgroups are plenty without the split (1536x4096, 64 slots: q6_k +6, q2_k +7 %)


def one_pair(fmt: str, k: int, slots: int) -> bool:
    """the gate and the up stacks of routed experts, one row a slot, take the launch of `_one` (ext/mlx/stored_one.gather_pair)"""
    if fmt not in ONE_PAIR or k % 32:
        return False
    ks, _, work = one_row_shape(fmt, k)
    return (ks == 1 or slots <= ONE_PAIR_SLOTS) and (k <= 2048 or work <= ONE_IDLE.get(fmt, 1.1))


def one_pair_glu(fmt: str, k: int, slots: int) -> bool:
    """that launch also writes the gated activation of its two rows: where a row is one simdgroup's (512x2048, 8 slots: the block -3 to -6 %, five formats;
    1536x4096, two and more a row: +1, +4 %) and up to ONE_PAIR_SLOTS slots (64: the block ties, the step of 8 rows +2 %)"""
    return slots <= ONE_PAIR_SLOTS and one_pair(fmt, k, slots) and one_row_shape(fmt, k)[0] == 1


class StoredRoute:
    """Route rules of one stored matrix or expert stack: fmt, n, k, E (experts, None = one matrix), meta, w16 (resident fp16 copy)."""
    tile_fmts: tuple = ()      # formats the backend decodes inside the product (tile_ok)
    pair_fmts: tuple = ()      # formats the backend has a few-row MMA pair kernel for
    reg_fmts: tuple = ()       # 4-bit block formats the backend decodes into the operand registers of a few-row product
    mma_fmts: tuple = ()       # K formats the backend has a stored simdgroup-matrix kernel for
    @property
    def is_nvfp4(self) -> bool:
        return self.fmt == NVFP4_FMT

    def gemv_ok(self, nbr=None):
        return (self.k % 512 == 0 or (self.fmt in FORMATS8 and self.k % 32 == 0)
                or (self.k % 32 == 0 and bool(getattr(self, "E", 0)) and self.fmt in _PARTIALK_FMTS)) and self.n % (8 * (nbr or NBR)) == 0

    def _part(self) -> bool:
        """The K-class kernel of this matrix is the partial-chunk text (k % 512 != 0): same source as ever for the widths that had a kernel."""
        return self.k % 512 != 0 and self.fmt in _PARTIALK_FMTS

    def route(self, R) -> str:
        """THE row-count routing of a stored matrix: the name of the method that serves R rows (the int8 prefill hook of apply() comes first). apply(), cf_ok(),
        glu_dense_ok() and weights/pack_descriptor.route_branch read it."""
        if self.fmt == DENSE_FMT:
            return "_dense"
        if self._small(R):
            return "_decode"
        if self.one_ok(R):
            return "_one"
        if self.fp4_rows_ok(R):
            return "_fp4_rows"
        if self.wide_ok(R):
            return "_wide"
        if self.tile_ok(R):
            return "_tile"
        cp = self.w16 is not None
        if self.fmt in FORMATSK:
            if self.fmma_ok(R):
                return "_fmma"
            if R <= ((GEMVK_COPY_ROWS if self.k * self.n >= GEMVK_COPY_SMALL else 0) if cp else GEMVK_ROWS) and self.gemv_ok(NBRK):    # gemv_ok(2): n % 16 also covers NBR 1
                return "_gemvk"
            if cp:                                       # real 27B, arm 2: mmak at rows 2..15 cost 10 % solo, N=4 equal; the copy's matmul serves them
                return "_copy"
            return "_mmak" if R <= MMAK_ROWS and self.fmt in self.mma_fmts else "_decode"
        if self.fmt in FORMATS8:
            if R <= GEMV8_ROWS and self.gemv_ok():
                return "_gemv8"
            if cp and R >= F16_ROWS:
                return "_copy"
            if self._zq8_ok(R):
                return "_zq8"
            return "_mma8" if R <= DENSE8_ROWS else "_decode"
        if R <= ONE_FP4_ROWS and self.fmt in _FP4_GROUP and not self.E and self.k % 32 == 0:       # every size: a group and its members agree
            return "_one"
        if self._zq_route(R):
            return "_zq"
        if self.fmma_ok(R):
            return "_fmma"
        if R <= GEMV_ROWS and self.gemv_ok():
            return "_gemv"
        return "_mma" if R <= MMA_MAX else "_decode"

    def one_ok(self, R) -> bool:
        """1 to 3 rows of a dense block format on the stored bytes; a small K-format matrix with a resident fp16 copy stays on the copy"""
        return R <= one_rows(self.fmt, self.k) and not self.E and (self.w16 is None or self.fmt in FORMATS8 or self.k * self.n >= GEMVK_COPY_SMALL)

    def _small(self, R):
        """rows of a small matrix that one decode + one matmul serves faster than any product on the stored bytes"""
        return R > MMA_MAX and self.n * self.k < DECODE_SMALL and not self.E and self.w16 is None and (self.fmt in self.pair_fmts or self.fmt in FORMATS8)

    def _split_tile(self, R):
        return (SPLIT_MIN <= R <= WIDE_MAX_TWO and self.fmt in SHORT_DECODE and self.k >= SPLIT_MIN_K and TILE_MIN_N <= self.n < SPLIT_N
                and self.fmt in self.tile_fmts and self.matrix_unit())

    def _good_class(self):
        """The shapes MLX's quantized matmul serves fast at 12..32 rows (wide output, short input); the others take its slow path there."""
        return self.n >= MQ_QMV_N and self.k <= MQ_QMV_K and self.n * self.k >= MQ_SMALL

    def _zq_route(self, R):
        """Rows -> path for the 4-bit block formats read in place by MLX (flag zq): "q" = quantized matmul, None = the usual path."""
        if self.fmt not in _FP4_GROUP or self.E or self.k % 128:
            return None
        if self.n * self.k < MQ_SMALL:
            return None
        if R <= ZQ_LOW:
            return "q"
        if R > MQ_MAX:                                   # prefill chunks: decode + one big MLX matmul
            return None
        return "q" if R >= ZQ_HIGH else None

    def wide_stored(self, R):
        """Above MMA_MAX: the rows the stored bytes still serve in one product (wide, tile, MLX quantized matmul)."""
        return not self._small(R) and bool(self.wide_ok(R) or self.tile_ok(R) or self._zq_route(R) or self._zq8_ok(R) or (self.fmt in FORMATS8 and R <= DENSE8_ROWS))

    def _zq8_ok(self, R):
        if self.fmt != FP8_FMT or self.meta is not None or self.k % 32 or self.n * self.k < MQ_SMALL:
            return False
        return R <= MQ_MAX and (R >= ZQ_HIGH or R >= ZQ8_PAD or (R >= ZQ_GOOD and self._good_class()))

    def wide_ok(self, R):
        if self._small(R) or self._split_tile(R):
            return False
        hi = WIDE_MAX
        if self.n >= TILE_MIN_N and self.n * self.k >= TILE_MIN_SIZE:
            hi = WIDE_MAX_TWO_WIDE_N if self.n >= TILE_WIDE_N else WIDE_MAX_TWO
        lo = WIDE_MIN_FMT.get(self.fmt, WIDE_MIN) if self.n * self.k >= WIDE8_MIN_SIZE else WIDE_MIN
        lo = min([lo] + [r for r, k, size in WIDE_FEW.get(self.fmt, ()) if self.k >= k and self.n * self.k >= size])
        return lo <= R <= hi and not self.E and self.k % 128 == 0 and (self.fmt in self.pair_fmts or self.fmt in FORMATS8) and self.w16 is None

    def tile_ok(self, R):
        """the rows the tile product serves: the weights decoded inside the product, no fp16 matrix in memory"""
        lo = MQ_MAX + 1 if (self.fmt in _FP4_GROUP or self._zq8_ok(MQ_MAX)) and not self._split_tile(R) else TILE_MIN
        return (lo <= R <= (TILE_MAX_WIDE if self.n >= TILE_WIDE_N else TILE_MAX) and not self.E and self.w16 is None and self.k % 128 == 0 and self.n >= TILE_MIN_N
                and self.n * self.k >= TILE_MIN_SIZE and self.fmt in self.tile_fmts and self.matrix_unit())

    @staticmethod
    def matrix_unit() -> bool:
        """the device multiplies cooperative tensors (the backend's probe)"""
        return False

    def fp4_rows_ok(self, R):
        if self.fmt in BLOCK_ROWS_FMTS:
            return (self.fmt in self.reg_fmts and not self.E and self.k % 256 == 0 and self.n % 4 == 0 and BLOCK_ROWS_MIN <= R <= BLOCK_ROWS_MAX
                    and self.matrix_unit())
        size = self.n * self.k
        most = FP4_ROWS_MAX if size < FP4_ROWS_MIN_SIZE and self.k <= FP4_ROWS_SMALL_K else FP4_ROWS_ANY
        return (self.fmt in _FP4_GROUP and self.fmt in self.reg_fmts and not self.E and self.k % 128 == 0 and self.n % 4 == 0
                and FP4_ROWS_MIN <= R <= most and self.matrix_unit())

    def fmma_ok(self, R):
        lo = FMMA_MIN_FMT.get(self.fmt, 5)
        return lo <= R <= FMMA_MAX and not self.E and self.k % 128 == 0 and self.fmt in self.pair_fmts

    def _nbr(self, R: int = 1) -> int:
        """Rows per simdgroup of the R-row GEMV of a 4-bit or K pack (8-bit: _nbr8)."""
        if self.fmt not in FORMATSK:
            return NBR
        return NBRK if R <= 4 and (self.E or self.k > NBR1_MAX_K) else 1

    def g2a_why(self) -> str:
        """why `g2a_ok` is false (the fired / fallback counters)"""
        if not self.is_nvfp4:
            return "fmt=" + str(self.fmt)
        if not self.E:
            return "not_experts"
        if self.k % 1024 != 0 or self.k > 12288:
            return "k"
        return "n%sgn"

    def g2a_ok(self) -> bool:
        return self.is_nvfp4 and bool(self.E) and self.n % (G2A_SGN * G2A_NBR) == 0 and self.k <= 12288 and self.k % 1024 == 0

    def pair_ok(self, o) -> bool:
        """gate | up of one expert block can share a launch: same format, shape, expert count and array dtypes."""
        f = lambda d: (d.fmt, d.k, d.n, d.E, d.qs.dtype, d.qs.shape, None if d.meta is None else (d.meta.dtype, d.meta.shape), getattr(d, "hi", None) is None, getattr(d, "gs", None) is None)
        return bool(self.E) and self.fmt != DENSE_FMT and self.gemv_ok() and f(self) == f(o)
