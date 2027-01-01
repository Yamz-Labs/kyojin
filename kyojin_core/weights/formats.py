"""Generic weight-format readers: FP8 e4m3 block-scaled (DeepSeek / ERNIE dense linears) and MXFP4 (OCP e2m1 nibbles + e8m0 group scales).

Inputs are the stored bytes (numpy uint8 / int8 arrays as returned by weights.safetensors.raw), outputs float32.
numpy reference (`dequant_*`, no torch), checked on real ERNIE-5.5 shard tensors
against SGLang's own dequant (tests/weights/test_ernie55_formats.py).

FP8 block: w[r, c] = e4m3(q[r, c]) * s[r // bn, c // bk]  (scale tensor [ceil(R/bn), ceil(C/bk)], fp32 holding ue8m0 powers of two; any fp32 works)
MXFP4:     packed byte j of a row holds elements 2j (low nibble) and 2j+1 (high nibble); nibble = sign(bit 3) | e2m1 magnitude (bits 0-2) ->
           {0, .5, 1, 1.5, 2, 3, 4, 6}; every 32 elements share the scale 2**(e8m0 - 127).
"""
from __future__ import annotations

import numpy as np

from .ggml_dequant import F8_E4M3_TAB

E2M1 = np.array([0, 0.5, 1, 1.5, 2, 3, 4, 6], dtype=np.float32)          # the one FP4 (E2M1) magnitude table: code & 7 -> value
E2M1_SIGNED = np.concatenate([E2M1, -E2M1])                              # 4-bit code (bit 3 = sign) -> value; code 8 is -0.0

# ---- canonical single-format names --------------------------------------------------------------------------------------------
EXL3_FMT = "exl3"
NVFP4_FMT = "nvfp4"
MXFP4_FMT = "mxfp4"
MXFP8_FMT = "mxfp8"
Q8_0_FMT = "q8_0"
FP8_FMT = "fp8"
FP8B_FMT = "fp8b"
DENSE_FMT = "dense"
BF16_FMT = "bf16"
F16_FMT = "f16"
F32_FMT = "f32"
GGUF_FMT = "gguf"
NGRAM_FMT = "exl3_ngram"       # rows of an `exl3_ngram_trellis` n-gram table: one trellis ring per row + the bias of the row's hash head

NVFP4_FMTS = frozenset({NVFP4_FMT, MXFP8_FMT})  # ModelOpt block-scaled expert modes (e2m1 nibbles / e4m3 bytes); the one membership set the MoE backends test

BIG_TABLE_ROWS = 1 << 24          # a 2-D tensor with more rows than this is a lookup table, not a matrix (shared by the MLX and torch loaders)

# ---- stored block formats: names and lane order, the one table every backend reads (ext/mlx/foreign_pack + foreign_metal) ------
NIBBLE_FORMATS = ("q4_0", "iq4_nl", "q4_k", "nvfp4", "mxfp4")        # one 4-bit code per weight, 32-weight units, 0.5625 bytes / weight
K256_FORMATS = ("q5_k", "q6_k", "iq4_xs", "q3_k", "iq3_s", "iq3_xxs", "q2_k", "iq2_xxs", "iq2_xs", "iq2_s", "iq1_s", "iq1_m")  # 256-weight super-blocks
LEGACY_FORMATS = ("q4_1", "q5_0", "q5_1")                            # legacy 32-weight blocks with a min / 5th bit
K_FORMATS = K256_FORMATS + LEGACY_FORMATS               # GGUF K / IQ / legacy blocks read as stored (bit fields split per 32-unit)
FORMATSK_MMA = ("q5_k", "q6_k", "iq4_xs")         # the stored simdgroup-matrix kernel exists for these only (the 3-bit types are GEMV only; a resident fp16 copy serves the rows above)
BYTE_FORMATS = ("fp8", "q8_0", "fp8b")                               # one byte per weight, natural order
# order of the 4-bit codes inside a 32-weight unit:
#   H: byte j = element j | element j+16 << 4 (ggml half split)
#   Q: 256 super-block, 4 groups of 64, byte l of group g = element 64g+l | 64g+32+l << 4 (q4_k / q5_k)
#   N: byte b = element 2b | element 2b+1 << 4 (natural)
LANE_ORDER = {"q4_0": "H", "iq4_nl": "H", "q4_k": "Q", "nvfp4": "N", "mxfp4": "N",
              "q5_k": "Q", "q6_k": "H", "iq4_xs": "H", "q3_k": "H", "iq3_s": "H", "iq3_xxs": "H", "q2_k": "H", "iq2_xxs": "H", "iq2_xs": "H",
              "iq2_s": "H", "iq1_s": "H", "iq1_m": "H", "q4_1": "H", "q5_0": "H", "q5_1": "H"}
K_ALIGN = {"q4_0": 32, "iq4_nl": 32, "q4_k": 256, "nvfp4": 32, "mxfp4": 32}   # the input count k of a 4-bit tensor is a multiple of this


# Dense numeric formats directly representable as numpy / MLX / torch arrays (deliberately excludes raw unscaled fp8): fmt -> stored numpy dtype.
# The one table behind pack_bind's dense upload and gguf_common's int / float binds.
NP_DTYPE = {
    "f32": np.dtype("<f4"), "f16": np.dtype("<f2"), "bf16": np.dtype("<u2"),
    "i8": np.dtype("|i1"), "u8": np.dtype("|u1"), "i16": np.dtype("<i2"), "u16": np.dtype("<u2"),
    "i32": np.dtype("<i4"), "u32": np.dtype("<u4"), "i64": np.dtype("<i8"), "u64": np.dtype("<u8"),
    "f64": np.dtype("<f8"), "bool": np.dtype("?"),
}
RAW_FP8_FORMATS = ("f8_e4m3", "fp8", "f8e4m3")            # unscaled e4m3 bytes under any of their spellings (safetensors / GGUF / derive)
BYTE_PAIR_FORMATS = ("u8", "i8")                       # raw byte tensors: the packed-nibble weight of a ModelOpt NVFP4 linear
FLOAT_FORMATS = (F32_FMT, F16_FMT, BF16_FMT)           # dense float tensors a backend binds as is
INT_FORMATS = ("i64", "i32", "i16", "i8", "u8")        # integer tensors a backend binds as is
BF16_F16_FORMATS = frozenset({BF16_FMT, F16_FMT})              # dense 16-bit float weights (bf16 / f16)
FP8_STORED_FORMATS = frozenset({FP8_FMT, FP8B_FMT})            # one-byte stored dense formats (fp8 / fp8b)
BF16_FP16_FORMATS = frozenset({BF16_FMT, "fp16"})              # KV store identity formats (bf16 / fp16)
Q8_BF16_FORMATS = frozenset({Q8_0_FMT, BF16_FMT})              # ROCm fused attention in_proj raw formats
RAW_EXPERT_DECODE_FORMATS = frozenset({NVFP4_FMT, Q8_0_FMT})   # raw GGUF/pack expert decode formats
CUDA_KQUANT_FORMATS = frozenset({"q4_k", "q5_k", "q6_k", "iq4_xs"})
FLOAT_OR_FP8_FORMATS = frozenset((*FLOAT_FORMATS, "f8_e4m3"))  # RowTable-eligible float / unscaled e4m3 formats
EXL3_OR_STACK_FORMATS = frozenset({EXL3_FMT, "stack"})


def is_exl3_fmt(fmt) -> bool:
    """Case-insensitive check whether a weight format tag is EXL3."""
    return fmt is not None and str(fmt).lower() == EXL3_FMT


def is_materialized(t) -> bool:
    """a tensor that has bytes to read: stored in the pack, or derived / synthesised from metadata (kv, concat)"""
    return getattr(t, "loc", 1) is not None or "derived" in t.meta or "from_kv" in t.meta or "concat" in t.meta


def quant_tag(mode: str, bits: int, group_size: int) -> str:
    """name of a group-quantized (MLX-q) weight format: affine carries its bit width (affine4-g64), the fixed-width modes do not (nvfp4-g16, mxfp4-g32)"""
    return f"{mode}{bits if mode == 'affine' else ''}-g{group_size}"


def e4m3_lut() -> np.ndarray:
    """256-entry float32 table of float8_e4m3fn (bias 7, no inf, 0x7f / 0xff = NaN, subnormals below 2**-6): a copy of ggml_dequant.F8_E4M3_TAB."""
    return F8_E4M3_TAB.copy()


_E4M3 = F8_E4M3_TAB


def _check_fp8_block(sshape, qshape, block) -> None:
    bn, bk = block
    R, C = qshape
    if tuple(sshape) != (-(-R // bn), -(-C // bk)):
        raise ValueError(f"fp8 block scale {tuple(sshape)} does not match weight {tuple(qshape)} / block {block}")


def dequant_fp8_block(q: np.ndarray, s: np.ndarray, block=(128, 128)) -> np.ndarray:
    """q uint8 [R, C] (raw e4m3 bytes), s float32 [ceil(R/bn), ceil(C/bk)] -> float32 [R, C]"""
    bn, bk = block
    R, C = q.shape
    _check_fp8_block(s.shape, q.shape, block)
    full = np.repeat(np.repeat(np.asarray(s, np.float32), bn, 0), bk, 1)[:R, :C]
    return _E4M3[np.asarray(q, np.uint8)] * full


FP8_B128 = "fp8_b128"            # Tensor fmt: e4m3 bytes [R, C] (view) + parts["scale_inv"] (float grid [ceil(R/128), ceil(C/128)]); meta["dense"] = the
                                 # float type a binder materialises when it does not read the bytes in place (bf16 | f16 | f32)


def fp8_b128_f32(t) -> np.ndarray:
    """a fmt "fp8_b128" Tensor -> its exact float32 value [R, C]"""
    from .derive import _f32
    if str(t.fmt) != FP8_B128:
        raise ValueError(f"{t.name}: not an {FP8_B128} tensor ({t.fmt})")
    q = np.ascontiguousarray(t.view()).reshape(-1).view(np.uint8).reshape(tuple(int(x) for x in t.shape))
    return dequant_fp8_block(q, _f32(t.parts["scale_inv"]))


def fp8_b128_dense_bytes(t) -> np.ndarray:
    """the value a dequantising binder stores: meta["dense"] encoding (bf16 round to nearest even by default), uint8 rows"""
    from .derive import _encode
    return _encode(fp8_b128_f32(t), t.meta.get("dense", "bf16"))


def unpack_nibbles(p: np.ndarray) -> np.ndarray:
    """uint8 [..., K/2] -> uint8 [..., K] 4-bit codes: byte j holds element 2j (low nibble) and 2j+1 (high nibble)"""
    nib = np.empty(p.shape[:-1] + (p.shape[-1] * 2,), np.uint8)
    nib[..., 0::2] = p & 0x0F
    nib[..., 1::2] = p >> 4
    return nib


def dequant_mxfp4(packed: np.ndarray, e8m0: np.ndarray) -> np.ndarray:
    """packed uint8/int8 [..., K/2], e8m0 uint8 [..., K/32] -> float32 [..., K]. Scale code 255 (OCP NaN) gives inf like SGLang's exp2(255 - 127)."""
    p = np.asarray(packed).view(np.uint8)
    K = p.shape[-1] * 2
    if np.asarray(e8m0).shape != p.shape[:-1] + (K // 32,):
        raise ValueError(f"mxfp4 scale {np.asarray(e8m0).shape} does not match packed {p.shape}")
    nib = unpack_nibbles(p)
    val = E2M1[nib & 7] * np.where(nib & 8, -1.0, 1.0).astype(np.float32)
    sc = np.exp2(np.asarray(e8m0, np.uint8).astype(np.float32) - 127.0)
    return (val.reshape(val.shape[:-1] + (K // 32, 32)) * sc[..., None]).reshape(val.shape)
