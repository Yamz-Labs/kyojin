# SPDX-License-Identifier: MIT
"""Which kernel one EXL3 linear takes, decided from shapes, row count and codebook only (no array library). `TorchLinearPlan` and `MlxLinearPlan`
are the planning half of the two linears (graph/exl3_linear.py runs them): thresholds and predicates live here, a backend gives the hooks."""
from __future__ import annotations

import contextlib
import threading
from typing import NamedTuple

from kyojin_core.engine.exl3_state import cached, switched_on
from kyojin_core.ref.exl3_k import HalfK

# kb2 16 (K = 8, mul1) runs the one-row decode GEMV and the row kernels (exl3_dec_gemv_r: 4-row chunks, bit-identical per row at any R)
DEC_KB2 = (3, 4, 5, 6, 7, 8, 10, 12, 14, 16)


def mr_max_rows(v: str | None) -> int:
    """EXL3_GEMV_MR_MAX_ROWS clamped to 8..16 (exl3_gemv_rdna_launch refuses more than 16 rows and the call would raise)"""
    return min(16, max(8, int(v or "16")))


class TorchKnobs(NamedTuple):
    """the thresholds / switches of the torch EXL3 linear, read once at import"""
    dec_scratch_floats: int
    gemv_3inst: bool          # 3inst trellis at integral K != 4, one row: the RDNA fdot2 dot kernel (EXL3_GEMV_3INST=0: K == 4 only, all row counts)
    gemv_3inst_mr: bool       # rows 2..16 of a 3inst linear: the RDNA split-K MR dot kernel reads the trellis once (=0: reconstruct)
    gemv_mr_max_rows: int     # widest row count of the HIP GEMV (the RDNA MR kernel has M = 16 on gfx11.5; other parts keep 8)
    auto_reconstruct: int     # more rows than this: decode + hgemm
    bszn_rows_max: int        # widest batch of the row kernel exl3_dec_gemv_r


def torch_knobs(hip: bool, env) -> TorchKnobs:
    return TorchKnobs((8 << 20) if hip else (2 << 20), switched_on("EXL3_GEMV_3INST"), switched_on("EXL3_GEMV_3INST_MR"),
                      mr_max_rows(env.get("EXL3_GEMV_MR_MAX_ROWS")), 144 if hip else 192,
                      min(32, max(1, int(env.get("EXL3_GEMV_R_MAX_ROWS", "32" if hip else "8")))))


def scratch_fits(launch) -> bool:
    """one row-kernel launch; False when its split-K partials do not fit the scratch / counters given"""
    try:
        launch()
    except RuntimeError as e:
        if "scratch too small" not in str(e) and "counters too small" not in str(e):
            raise
        return False
    return True


def rows_with_fallback(rows: int, fits, fits_wide, one) -> None:
    """all rows on the main scratch, else on the wide one, else (a 248k-row lm_head at 16 rows) halves on the wide one, then one row on the
    decode kernel; fits / fits_wide(a, b) run the row kernel on rows [a, b) and report if it fitted"""
    if not (fits(0, rows) or fits_wide(0, rows)):
        split_until_fit(0, rows, fits_wide, one)


def device_probe(cache: dict, ext, name: str, probing: bool, index) -> int:
    """ext.<name>(device index), asked once per device; 0 when not `probing` or the extension has no such probe"""
    if not probing or not hasattr(ext, name):
        return 0
    return cached(cache, index(), lambda: int(getattr(ext, name)(index())))


# ---- torch (CUDA / HIP) -------------------------------------------------------------------------------------------------------------------------
def dec_shape_ok(*, K, mul1: bool, mcg: bool, kin: int, nout: int, trellis_hw: tuple, books: int = 2) -> bool:
    """the fused decode GEMV (`exl3_dec_gemv`) takes this linear: a codebook of its `books` (3: 3inst too), 2K in the dense set, widths and trellis layout"""
    kb2 = int(round(float(K) * 2))
    return ((mul1 != mcg if books < 3 else not (mul1 and mcg)) and kb2 in DEC_KB2 and (kb2 != 16 or mul1) and float(K) * 2 == kb2
            and kin % 512 == 0 and nout % 128 == 0 and trellis_hw == (kin // 16, nout // 16))


def split_until_fit(lo: int, hi: int, fits, one) -> None:
    """rows [lo, hi) whose split-K partials overflow: halve until fits(a, b) (the row kernel ran) or one row is left (one(a, b)), instead of
    one launch per row (16 rows: 2 x 8-row passes, ~7x faster than 16 one-row passes). A row of the row kernel is bit-identical to its
    one-row launch (same split-K partition), so the chunking does not change the output."""
    if hi - lo == 1:
        one(lo, hi)
        return
    mid = lo + (hi - lo + 1) // 2
    for a, b in ((lo, mid), (mid, hi)):
        if not fits(a, b):
            split_until_fit(a, b, fits, one)


class TorchLinearPlan:
    """planning of the trellis linear served by the ext kernels. State: K, mcg, mul1, in_features, out_features, trellis, suh, svh, ext, knobs
    (TorchKnobs), dec_ok. Hooks: `_family(ext, device)` (RDNA WMMA family, 0 = none), `_dec_built()`, `_rows_ok(rows)`, `_few()`
    (the row counts of the few-row kernel), `_gemm_ok()`, `_gemv_ok(rows, device)`."""

    def dec_supported(self, books: int = 2) -> bool:
        """this linear can run `exl3_dec_gemv`: gfx11.5 (WMMA family 2) with the kernel built, a shape it takes, both sign vectors; EXL3_DEC=0 off"""
        return (switched_on("EXL3_DEC") and self._dec_built() and self._family(self.ext, self.trellis.device) == 2
                and dec_shape_ok(K=self.K, mul1=self.mul1, mcg=self.mcg, kin=self.in_features, nout=self.out_features,
                                 trellis_hw=tuple(self.trellis.shape[:2]), books=books)
                and self.suh is not None and self.svh is not None)

    def dec_group_supported(self) -> bool:
        """this linear can be a member of a one-row `exl3_dec_gemv_x` launch. A 3inst linear is one only there: alone it stays on exl3_gemv
        (gfx1151, 3 bits, 2048 x 4096: 18.5 us against 20.5; with its two 512-wide siblings 39.4 us in three launches against 25.4 in one)"""
        return self.dec_supported(getattr(self.ext, "dec_gemv_books", 2))

    def _rows_ok(self, rows: int) -> bool:
        return False

    def gemv_shape_ok(self) -> bool:
        """widths and K of the ROCm WMMA GEMV (mcg / 3inst / non-gfx11.5)"""
        return self.in_features % 128 == 0 and self.out_features % 128 == 0 and 2 <= self.K <= 6

    def _hip_gemv_rows_ok(self, ext, device, rows: int) -> bool:
        """rows the HIP exl3_gemv takes for this codebook: 1..8 everywhere, 9..16 on gfx11.5 (family 2, RDNA MR kernel M = 16); a 3inst linear
        at K != 4 only on the RDNA dot kernel (gfx11.5 / gfx12), whose MR form takes rows 2..16 of every codebook"""
        family = self._family(ext, device)
        if rows > (self.knobs.gemv_mr_max_rows if family == 2 else 8):
            return False
        if self.mcg or self.mul1 or self.K == 4:
            return True
        if not (self.knobs.gemv_3inst and isinstance(self.K, int) and family in (1, 2)):
            return False
        return rows == 1 or self.knobs.gemv_3inst_mr

    def route(self, rows: int, reconstruct, device) -> str:
        """'rows' (1..8 rows, one launch split over k) | 'few' (few-row product on the stored trellis) | 'dec' (fused one-row GEMV) | 'dec_rows' | 'gemm' (trellis GEMM) | 'gemv' (trellis GEMV) | 'recon' (decode + hgemm).
        The capabilities of this build are asked only when their route is reached."""
        if reconstruct or rows > self.knobs.auto_reconstruct:
            return "recon"
        if self._rows_ok(rows):
            return "rows"
        if rows in self._few():
            return "few"
        if self.dec_ok:
            if rows == 1:
                return "dec"
            if 1 < rows <= self.knobs.bszn_rows_max and hasattr(self.ext, "exl3_dec_gemv_r"):
                return "dec_rows"
        if self._gemm_ok():
            return "gemm"
        if self._gemv_ok(rows, device):
            return "gemv"
        return "recon"


class ReconPlan(NamedTuple):
    """chunks of the decode + hgemm path"""
    via_f16: bool             # HIP, fp32 result, 16+ rows: hgemm writes fp16, one copy widens it
    fused: bool               # the input Hadamard rides in the decode kernel (EXL3_FUSED_MIN_ROWS rows and up, widths multiple of 128)
    step: int                 # columns of the fp16 weight rebuilt at a time


def recon_plan(rows: int, *, kin: int, nout: int, hip: bool, out_f32: bool, max_slice: int, env) -> ReconPlan:
    fused = kin % 128 == 0 and nout % 128 == 0 and rows >= int(env.get("EXL3_FUSED_MIN_ROWS", "512" if hip else "1024"))
    return ReconPlan(hip and out_f32 and rows >= 16, fused, min(nout, max_slice))


# ---- mlx ----------------------------------------------------------------------------------------------------------------------------------------
_INVARIANT = threading.local()


@contextlib.contextmanager
def row_invariant():
    """plan the Mac linears so that a row's bits do not depend on how many rows share its launch (a batched pass == its parts run alone): every row
    count takes the NAX matmul route with the k-split of one reference row count. Read while the launches are planned (a traced program keeps them).
    Only linears with row_invariant_ok() can promise it."""
    was = getattr(_INVARIANT, "on", False)
    _INVARIANT.on = True
    try:
        yield
    finally:
        _INVARIANT.on = was


def is_row_invariant() -> bool:
    return getattr(_INVARIANT, "on", False)


class MlxLinearPlan:
    """planning of the trellis linear served by the Mac kernels. State: K, in_features, out_features, fused_max, _kt, _nt, _bias. Hooks: `kn`
    (MAX_ROWS, fuse_rows()), the kernel modules `tn_mod` (chip()), `mma_mod` (KS), `nax_mod` (site_on), `_can_fuse(rows)`. The thresholds are class attributes."""
    GEMV_MAX_ROWS = 4            # rows above this go through decode + matmul
    DENSE_FUSED_MAX = 1024       # rows up to here: the trellis decoded inside the NAX matmul; above: decode + matmul
    DECODE_ROWS, DECODE_WEIGHTS = 1024, 8 << 20      # from this many rows on this many weights decode + matmul wins already (1024 rows, tile / decode: 5120x5120 750 / 703 us, 1024x1024 59 / 71)
    DENSE_FIN_MIN = 6144         # rows from here: the output transform rides in the epilogue of the matmul (8192 rows: 17408x5120 19.9 -> 17.2 ms, 5120x17408 15.7 -> 15.4; 2048 rows: slower)
    ROWS_NAX = True              # ON by default (owner 24/10; rows.enable(nax=False) restores the solo bits): rows above the GEMV chunk run the fused NAX kernel, whose cost is flat in rows
    NAX_SMALL_WEIGHTS = 4_000_000       # a linear with fewer weights (kin * nout) needs two GEMV chunks before NAX pays (wkv 2.6 M ties at 8 rows, wq_a 6.6 M wins)
    MMA_ROWS = -1                # rows from here up to mma_max: partial GEMV on simdgroup_matrix; 0 = off; -1 = auto: the rows above the GEMV chunk when ROWS_NAX is on (the tolerance class), else off
    NAX_KS = -1                  # k-split of the fused NAX matmul: -1 = auto (`_ks_for`), 0/1 = off
    KS_ROWS, KS_MAX, KS_MIN_K = 32, 16, 128      # auto k-split: rows up to here (the tile product takes the rows above: 5120x17408 R33 207 -> 176 us, 2048x4096 58 -> 30), widest split, fewest inputs of one split (32 columns; twice that with 16)
    KS_ROWS_FIN = 64             # ... where k has no whole tile of 128
    KS_REF = 16                  # row count whose k-split every row count takes under row_invariant()
    ROW_SPLIT_MAX = 0            # multi-user decode (rows.enable sets it): GEMV_MAX_ROWS < rows <= ROW_SPLIT_MAX run as GEMV launches of <= MAX_ROWS rows (a row keeps its solo bits)

    def _fused_ok(self, rows: int) -> bool:
        """the NAX decode layout takes this linear at this row count (half-integer K has none: decode + matmul)"""
        return rows <= self.fused_max and not self._nt % 2 and not self._kt % 2 and not isinstance(self.K, HalfK) and self.nax_mod.site_on("auto")

    def row_invariant_ok(self) -> bool:
        """the NAX matmul serves this linear from the first row on"""
        return self.ROWS_NAX and self._fused_ok(self.KS_REF)

    def _nax_rows_ok(self, rows: int) -> bool:
        """Rows in the GEMV chunk band that go to the fused NAX kernel: the GEMV cost steps up by one launch per chunk while the NAX cost
        stays flat, so NAX pays from the first row of a second chunk (from the third chunk for the small linears). NAX rounds like fp16 matmul:
        a row differs from its solo (GEMV) bits at 1e-3 relative."""
        if not self.ROWS_NAX or not self._fused_ok(rows):
            return False
        return rows > self.kn.MAX_ROWS * (2 if self.in_features * self.out_features < self.NAX_SMALL_WEIGHTS else 1)

    def _mma_on(self, rows: int) -> bool:
        """rows that take the partial GEMV on simdgroup_matrix"""
        lo = (self.GEMV_MAX_ROWS + 1 if self.ROWS_NAX else 0) if self.MMA_ROWS < 0 else self.MMA_ROWS
        return bool(lo) and lo <= rows <= self.tn_mod.chip()["mma_max"] and self.K in self.mma_mod.KS

    def _ks_cols(self) -> int:
        """output columns of a k-split threadgroup: 16 (half the weight registers, twice the threadgroups) unless 32 already give every core 8 of them.
        us, 64 cores, 32 -> 16: 5120x5120 R32 58 -> 45, R16 47 -> 39; 17408x5120 R32 151 -> 122; 2048x4096 R32 35 -> 24; 5120x17408 R32 119 / 123."""
        return 16 if self._nt < 16 * self.tn_mod.chip()["cores"] else 32

    def _ks_for(self, rows: int) -> int:
        """k-split of the fused NAX matmul for this shape and row count: the simdgroups that share `_ks_cols` output columns (1 = none). Auto (NAX_KS < 0): up to
        KS_ROWS rows (KS_ROWS_FIN without the tile product), the smallest power of two that gives the cores `nax_ks_fill` x 4 simdgroups (x 8 up to 16 rows, where each one has half the
        work, and with 16 columns), a split keeping KS_MIN_K inputs in two steps or more."""
        ks, nout = self.NAX_KS, self.out_features
        if is_row_invariant():
            rows = self.KS_REF
        if ks < 0:
            ks, c = 1, self.tn_mod.chip()
            if self.ROWS_NAX and rows <= (self.KS_ROWS_FIN if self._kt % 8 else self.KS_ROWS) and self.in_features * nout >= c["nax_ks_weights"]:
                cols = self._ks_cols()
                fill = c["nax_ks_fill"] * (8 if rows <= 16 or cols == 16 else 4)
                ks = self.tn_mod.split_ways(self._nt * 16 // cols, fill, min(self.KS_MAX, self.in_features * cols // (self.KS_MIN_K * 32)))
        return ks if ks > 1 and nout % 128 == 0 else 1

    def route(self, rows: int) -> str | None:
        """'fused' (a verify block of 5 / 6 rows on the one-launch linear of a plain step, KYOJIN_FUSE_ROWS) | 'mma' | 'many' (one GEMV launch of row
        groups) | 'gemv' | a route of `dense_route`"""
        if is_row_invariant():
            return self.dense_route(rows)
        if self.kn.MAX_ROWS < rows <= self.kn.fuse_rows() and self._bias is None and self._can_fuse(rows):
            return "fused"
        if self._mma_on(rows):
            return "mma"
        if self.GEMV_MAX_ROWS < rows <= self.ROW_SPLIT_MAX and not self._nax_rows_ok(rows):
            return "many"
        if rows > self.GEMV_MAX_ROWS:
            return self.dense_route(rows)
        return "gemv" if rows <= self.kn.MAX_ROWS else None

    def fq8_in_kernel(self, rows: int, aligned: bool) -> bool:
        """the fp8 fake quant of the input runs inside the kernel of this row count (else the caller quantizes first): the one-launch GEMV, the
        fused verify block, or the prefill path; `aligned` = fp16 input with a width multiple of 128"""
        if not aligned:
            return False
        if is_row_invariant():
            return True
        chunk, bias = self.kn.MAX_ROWS, self._bias is not None
        if rows <= min(chunk, self.GEMV_MAX_ROWS) and not bias and not self._mma_on(rows):
            return True
        if chunk < rows <= self.kn.fuse_rows() and not bias and self._can_fuse(rows):
            return True
        return rows > max(self.GEMV_MAX_ROWS, self.ROW_SPLIT_MAX) and not self._mma_on(rows)

    def dense_route(self, rows: int) -> str:
        """the matmul path of many rows: 'decode' (fp16 weight + matmul) | 'ksplit' | 'tile' (decoded per 128 x 32 tile inside the matmul) |
        'fin' (finalize in the NAX epilogue) | 'nax'"""
        if not self._fused_ok(rows) or rows >= self.DECODE_ROWS and self.in_features * self.out_features >= self.DECODE_WEIGHTS:
            return "decode"
        if self._ks_for(rows) > 1:
            return "ksplit"
        if self._kt % 8 == 0:
            return "tile"
        return "fin" if self.out_features % 128 == 0 and self._nt % 8 == 0 else "nax"

    def dense_fin_ok(self, rows: int) -> bool:
        """decode + matmul of `rows` rows with the output transform inside the matmul launch"""
        return rows >= self.DENSE_FIN_MIN and self.out_features % 128 == 0 and self.in_features % 128 == 0 and self.nax_mod.site_on("auto")

    def prompt_decodes(self, rows: int) -> bool:
        """a prompt of `rows` rows runs decode + matmul, so a caller may fold its own work into the finalize"""
        return rows > self.DENSE_FUSED_MAX and self.route(rows) == "decode"
