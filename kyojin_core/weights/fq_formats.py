# SPDX-License-Identifier: MIT
"""The packed formats the native fq_* kernels read (GGUF K / IQ, Q8_0, NVFP4): block sizes, kernel names, the shapes and ext builds that serve them.
No array library."""
from __future__ import annotations

from kyojin_core.weights.formats import FP8_STORED_FORMATS, MXFP4_FMT
from kyojin_core.weights.gguf import TYPES as _GGUF_TYPES

_GGUF_BYTES = {n: bb for n, _be, bb in _GGUF_TYPES.values()}
_GGUF_GROUP = {n: be for n, be, _bb in _GGUF_TYPES.values()}
# the ids the grouped kernels take (position = id); ids below 5 are in every ext build
KQ_FMT_ID = {f: i for i, f in enumerate(("q4_k", "q5_k", "q6_k", "iq4_xs", "q3_k", "q2_k", "iq2_xs", "iq2_s", "iq3_xxs", "iq3_s", "iq1_m", "iq2_xxs", "iq4_nl"))}
KQ_BLOCK_BYTES = {f: _GGUF_BYTES[f] for f in KQ_FMT_ID}                # bytes per quant block (from the single GGUF type table)
KQ_BLOCK_GROUP = {f: _GGUF_GROUP[f] for f in KQ_FMT_ID}                # elements per quant block (32 for iq4_nl, 256 for super-blocks)
ROWS_ONLY_FMTS = frozenset({"q4_0", "q4_1", "q5_0", "q5_1", "iq1_s", MXFP4_FMT}) | FP8_STORED_FORMATS      # read by the few-row kernel alone (backends/fp4_rows): its products and its decode
ROWS_MIN_K, ROWS_K_ALIGN = 512, 128                                       # rows that kernel takes on every device
DENSE_FQ_FMTS = frozenset(KQ_FMT_ID) | frozenset({"q8_0", "nvfp4"}) | ROWS_ONLY_FMTS
MOE_KQ_FMTS = frozenset(KQ_FMT_ID)
JOINED_FMTS = frozenset({MXFP4_FMT}) | FP8_STORED_FORMATS                  # codes and scales apart in a pack; a routed stack keeps them in one row (joined_row)
ROUTED_ROWS_FMTS = frozenset({"q8_0"}) | (ROWS_ONLY_FMTS | JOINED_FMTS)    # routed stacks the matrix unit alone reads (backends/fp4_rows, prompt_rows)
# routed stacks behind address tables: format -> values the input width is a multiple of
MOE_BLOCK_GROUP = {**KQ_BLOCK_GROUP, **{f: max(ROWS_K_ALIGN, _GGUF_GROUP.get(f, 1)) for f in ROUTED_ROWS_FMTS}}
KQ_DEQUANT_FN = {f: f"fq_dequant_{f}" for f in KQ_FMT_ID}
KQ_GEMV_FN = {f: f"fq_gemv_{f}_q8" for f in KQ_FMT_ID if f != "iq2_xxs"}      # iq2_xxs: its own fused kernel
IQ_EXT_MARKER = "fq_gemv_iq2_xs_q8"
SLAB = {"q8_0": (32, 34), "iq2_xxs": (256, 66)}       # (K per block, bytes per block): the packed slab keeps its block axis
_PART_FMTS = {f: {"weight", "scale"} for f in ("nvfp4", MXFP4_FMT, *FP8_STORED_FORMATS)}      # formats stored as named parts; every other dense format is one byte view
_EXT_ALWAYS = frozenset({"q8_0", "nvfp4"})        # dense formats every ext build carries
_DENSE_K_ALIGN = {**KQ_BLOCK_GROUP, "nvfp4": 64, "q8_0": 32, **{f: max(ROWS_K_ALIGN, _GGUF_GROUP.get(f, 1)) for f in ROWS_ONLY_FMTS}}


def row_bytes(fmt: str, k: int) -> int:
    """stored bytes of one k-wide row: a ggml block format, or the codes of one whose scales are apart (FP8, MXFP4)"""
    if fmt in JOINED_FMTS:
        return k // 2 if fmt == MXFP4_FMT else k
    return (k // _GGUF_GROUP[fmt]) * _GGUF_BYTES[fmt]


def stored_row_bytes(fmt: str, k: int, joined: bool) -> int:
    """bytes from one row to the next of the code tensor; joined: FP8 rows with their scales behind them (weights/fp8_block.join_rows)"""
    return k // 2 if fmt == "nvfp4" else row_bytes(fmt, k) + (k // 16 if joined and fmt in FP8_STORED_FORMATS else 0)


def joined_row(fmt: str, k: int) -> tuple:
    """(bytes from one row of a routed stack to the next, bytes from a row's codes to its scales): rows of JOINED_FMTS are [codes | scales | zeros to 16 bytes],
    every other format holds its scales in its blocks"""
    if fmt not in JOINED_FMTS:
        return row_bytes(fmt, k), 0
    codes, scales = (k // 2, k // 32) if fmt == MXFP4_FMT else (k, k // 16)
    return (codes + scales + 15) // 16 * 16, codes


def one_scale_row_bytes(k: int) -> int:
    """bytes of one k-wide Q4_K row in the one-scale form (ext/csrc/q4_rows.cuh): 133 per 256 values, padded to 16; 0 where the form does not exist"""
    return (k // 2 + 5 * (k // 256) + 15) // 16 * 16 if k >= 512 and k % 256 == 0 else 0


def is_fq_weight(w) -> bool:
    """`w` (not an array of the backend) is a 2-D stored handle of a dense fq format"""
    fmt = getattr(w, "fmt", None)
    if fmt not in DENSE_FQ_FMTS or len(getattr(w, "shape", ())) != 2:
        return False
    need = _PART_FMTS.get(fmt)
    return (need <= set(getattr(w, "parts", None) or {})) if need else hasattr(w, "view")


def shape_ok(fmt: str, N: int, K: int) -> bool:
    align = _DENSE_K_ALIGN.get(fmt)
    return bool(align) and N > 0 and K > 0 and (K % align == 0) and (fmt not in ROWS_ONLY_FMTS or K >= ROWS_MIN_K)


def ext_supports_dense(ext, fmt: str, K: int) -> bool:
    if fmt in _EXT_ALWAYS or fmt in ROWS_ONLY_FMTS:
        return True
    if fmt == "iq2_xxs":
        return K <= 8192 or hasattr(ext, IQ_EXT_MARKER)
    if KQ_FMT_ID.get(fmt, -1) < 5:
        return True
    return hasattr(ext, KQ_GEMV_FN[fmt]) and hasattr(ext, KQ_DEQUANT_FN[fmt])


def ext_supports_moe(ext, *fmts: str) -> bool:
    return all(KQ_FMT_ID.get(f, -1) < 5 for f in fmts) or hasattr(ext, IQ_EXT_MARKER)
