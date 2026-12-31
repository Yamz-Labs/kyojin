# SPDX-License-Identifier: MIT
"""GGUF reader (numpy + mmap, no llama.cpp) of the MLX backend and the Metal repack of the types its kernels read as stored.
The container (type table, header, type-43 layout) is weights/ggml.py and the block decoders weights/ggml_dequant.py, shared with every backend.

Layouts are those of ggml/src/ggml-common.h + ggml-quants.c (llama.cpp, MIT; read from the reference text, see NOTICE).
`GgufFile` maps the file once; `tensor_raw` is a zero-copy view of a tensor's bytes. A tensor of ggml shape ne = [k, n, ...] (k fastest)
is `n` rows of `k` inputs, each row `k / block_elems` consecutive blocks: the [out, in] matrix of a linear.

`dequant(type, raw_blocks)` decodes every type listed in DEQUANT to float32 (vectorised, checked in tests against a literal transcription of the
reference C loops). `to_pack(...)` re-lays the 4-bit types the Metal kernels read into foreign_pack.Pack (a lossless re-ordering of the same bits).
A type outside DEQUANT raises GgufTypeError naming it: nothing is guessed."""
from __future__ import annotations

import os

import numpy as np


from kyojin_core.weights import formats as _formats
from kyojin_core.weights import ggml
from kyojin_core.weights import gguf as _gguf
from kyojin_core.weights.gguf import TensorInfo  # noqa: F401  (the one GGUF container: tensor record + GgufFile)
from kyojin_core.weights.ggml import MAGIC, TYPES, UPSTREAM_ONLY, F8_E4M3_B32, GgufError, GgufTypeError  # noqa: F401  (the one GGUF container table)
from kyojin_core.weights.ggml_dequant import DEQUANT, KVALUES_FP4, ROW_ONLY, TYPES_BY_NAME, _blocks, codes2_k, codes6_k, dequant, halves, iq1m_d, mask_rows, scales6_q3k  # noqa: F401  (the one GGUF block decoder)

NAME_TO_ID = {v[0]: k for k, v in TYPES.items()}


def _gguf_names(formats) -> tuple:
    """GGUF type names of stored formats (weights/formats.py): the same name upper-cased; formats GGUF has no type for are left out"""
    return tuple(f.upper() for f in formats if f.upper() in NAME_TO_ID)


KERNEL_TYPES8 = _gguf_names(_formats.BYTE_FORMATS)                      # Q8_0: read as stored only with flag fp8stored (foreign_linear.fp8stored)
KERNEL_TYPESK = _gguf_names(_formats.K256_FORMATS)                      # read as stored only with flag kstored (foreign_linear.kstored)
_K32_TYPES = KERNEL_TYPES8 + ("Q4_0", "IQ4_NL", "MXFP4")                 # stored kernel types whose k is a multiple of 32 (the others, NVFP4 included: 256)


def stored_k_align(tname: str) -> int:
    """the multiple of the input count k a KERNEL_TYPES / KERNEL_TYPES8 / KERNEL_TYPESK matrix needs to stay as stored"""
    return 32 if tname in _K32_TYPES else 256




KERNEL_TYPES5 = _gguf_names(_formats.LEGACY_FORMATS)                                # legacy 32-blocks with a stored kernel (routed-expert stacks, flag moe_partialk)
KERNEL_TYPES = _gguf_names(_formats.NIBBLE_FORMATS)         # types the Metal kernels read as stored (after a bit re-ordering)


def kv_counts(v):
    """An expert count key (expert_count / expert_used_count) is a scalar or, in a per-layer file, an array. -> (min, max, per_layer list or None); None -> (0, 0, None)."""
    if v is None:
        return 0, 0, None
    if isinstance(v, (list, tuple)) or (isinstance(v, np.ndarray) and v.ndim >= 1):         # a 1-D array (before: int() raised TypeError on it)
        vals = [int(x or 0) for x in (v.tolist() if isinstance(v, np.ndarray) else v)]
        return (min(vals), max(vals), vals) if vals else (0, 0, None)
    return int(v or 0), int(v or 0), None


def kv_count_uniform(v, key="expert count"):
    """Scalar form of an expert count key for the engine tables that map ONE value per model: a scalar, or an array whose values are all equal. Differing per-layer values are
    refused with a clear error (never an int() crash, never one layer's value taken for all)."""
    lo, hi, vals = kv_counts(v)
    if vals is not None and lo != hi:
        raise GgufError(f"GGUF {key} is per-layer ({lo}..{hi} over {len(vals)} layers): the mapped classes take one value for every layer")
    return hi


_SHARD_RE = ggml.SHARD_RE


# ---------------------------------------------------------------------------------------------------------------- container
class GgufFile(_gguf.GgufFile):
    """weights/gguf.GgufFile (one file or a split shard set, zero-copy `raw`) + `tensor_f32` through the one decoder."""

    def tensor_f32(self, name) -> np.ndarray:
        ti = self.tensors[name]
        if ti.tname in ROW_ONLY:
            raise GgufTypeError(f"tensor {name}: GGUF type {ti.tname} is read by row only (foreign_gguf.ROW_ONLY), not as a whole tensor")
        return dequant(ti.tname, self.raw(name), ti.ne[0]).reshape(ti.shape)


def _nextn_only(path) -> bool:
    """weights/gguf.nextn_only: a .gguf holding only the MTP draft layer(s) stored next to a model, not a model to serve"""
    return _gguf.nextn_only(path)


def find_gguf(path):
    """The .gguf to open: the file itself, the single .gguf of a directory, or the FIRST shard of a complete split set (GgufFile validates and joins the rest).
    Sidecars never compete: mmproj-* (the vision projector) and single files that hold only the MTP draft layers (_nextn_only)."""
    p = str(path)
    if os.path.isfile(p) and p.endswith(".gguf"):
        return p
    fs = sorted(f for f in os.listdir(p) if f.endswith(".gguf")) if os.path.isdir(p) else []
    fs = [f for f in fs if not f.startswith("mmproj")]
    if len(fs) > 1:
        fs = [f for f in fs if _SHARD_RE.match(f) or not _nextn_only(os.path.join(p, f))]
    if len(fs) > 1:
        ms = [_SHARD_RE.match(f) for f in fs]
        if all(ms) and len({m.group(1) for m in ms}) == 1:
            first = [f for f, m in zip(fs, ms) if int(m.group(2)) == 1]
            if not first:
                raise GgufError(f"{p}: split shards {fs[:3]}... but the first shard (-00001-of-...) is missing")
            return os.path.join(p, first[0])
        raise GgufError(f"{p}: {len(fs)} .gguf files ({fs[:3]}...) that are not one split shard set; point at one file")
    return os.path.join(p, fs[0]) if fs else ""


# ---------------------------------------------------------------------------------------------------------------- repack for the Metal kernels
PACK_SLAB_ELEMS = 1 << 22                                                          # weights per to_pack slab: the bit-field repack makes uint32 temporaries of 4 bytes per weight


def to_pack(tname: str, raw, k: int):
    """raw blocks of a KERNEL_TYPES tensor [n, row_bytes] -> foreign_pack.Pack (the same bits, in the order the kernels read). Rows are independent in every
    GGUF type, so a tensor of more than PACK_SLAB_ELEMS weights (the 248K x 5120 output head) is repacked in row slabs written into one preallocated pack: the
    uint32 temporaries of the K-quant bit splits (4-12 bytes per weight, 8 GiB on a 150K-vocab head) never exist whole. Same bytes as the whole-tensor call."""
    from . import foreign_pack as FP
    raw = np.asarray(raw)
    n = raw.shape[0]
    rows = max(1, PACK_SLAB_ELEMS // k)
    if raw.ndim != 2 or n <= rows:
        return _to_pack_whole(tname, raw, k)
    first = _to_pack_whole(tname, raw[:rows], k)
    alloc = lambda a: None if a is None else np.empty((n,) + a.shape[1:], a.dtype)           # noqa: E731
    qs, meta, extra = alloc(first.qs), alloc(first.meta), {key: alloc(v) for key, v in first.extra.items()}
    for i in range(0, n, rows):
        pk = first if i == 0 else _to_pack_whole(tname, raw[i:i + rows], k)
        j = i + pk.qs.shape[0]
        qs[i:j] = pk.qs
        if meta is not None:
            meta[i:j] = pk.meta
        for key in extra:
            extra[key][i:j] = pk.extra[key]
        del pk
    return FP.Pack(first.fmt, n, k, qs, meta, first.gscale, extra)


def _to_pack_whole(tname: str, raw, k: int):
    from . import foreign_pack as FP
    if tname not in KERNEL_TYPES + KERNEL_TYPES8 + KERNEL_TYPESK + KERNEL_TYPES5:
        raise GgufTypeError(f"GGUF type {tname} has no Metal kernel (kernel types: {', '.join(KERNEL_TYPES)})")
    _, be, bb = TYPES_BY_NAME[tname]
    n = np.asarray(raw).shape[0]
    B = _blocks(raw, be, bb, k)                                                       # [n, nb, bb]
    if tname == "Q8_0":                                                                # d (fp16) + 32 int8 in element order: the bytes as stored
        d = np.ascontiguousarray(B[..., 0:2]).view("<f2")[..., 0]
        return FP.Pack("q8_0", n, k, np.ascontiguousarray(B[..., 2:34]).reshape(n, k), d.astype(np.float16))
    if tname in ("Q4_0", "IQ4_NL"):
        d = np.ascontiguousarray(B[..., 0:2]).view("<f2")[..., 0]                      # [n, nb] (one block = one 32-unit)
        qs = np.ascontiguousarray(B[..., 2:18]).reshape(n, k // 2)
        return FP.Pack(tname.lower(), n, k, qs, d.astype(np.float16))
    if tname == "Q4_K":
        sc12 = np.ascontiguousarray(B[..., 4:16]).view("<u4").reshape(n, -1, 3)
        dd = np.ascontiguousarray(B[..., 0:4]).view("<u4").reshape(n, -1, 1)
        meta = np.concatenate([sc12, dd], -1).reshape(n, -1).astype(np.uint32)
        return FP.Pack("q4_k", n, k, np.ascontiguousarray(B[..., 16:144]).reshape(n, k // 2), meta)
    if tname in KERNEL_TYPESK:
        return _to_pack_k(tname, B, n, k)
    if tname in KERNEL_TYPES5:
        return _to_pack_l5(tname, B, n, k)
    if tname == "MXFP4":
        codes = halves(B[..., 1:17]).reshape(n, k)
        return FP.Pack("mxfp4", n, k, FP.pack_native(codes), np.ascontiguousarray(B[..., 0]).reshape(n, k // 32))
    if tname == "NVFP4":
        codes = halves(B[..., 4:36].reshape(n, -1, 4, 8)).reshape(n, k)                # byte j of sub-block: element j (low) and j + 8 (high)
        sc = np.ascontiguousarray(B[..., 0:4]).reshape(n, k // 16)                      # UE4M3 per 16 (ggml halves it and doubles kvalues: net a plain E4M3)
        return FP.Pack("nvfp4", n, k, FP.pack_native(codes), np.ascontiguousarray(sc).view("<u2").reshape(n, k // 32), 1.0)
    raise AssertionError(tname)


def _bit_words(c, bits: int):
    """codes [.., e] of `bits` bits -> one uint32 word [..]: element e at bit `bits` * e"""
    return (c.astype(np.uint32) << (bits * np.arange(c.shape[-1], dtype=np.uint32))).sum(-1, dtype=np.uint32)


def _to_pack_l5(tname, B, n, k):
    """Q4_1 / Q5_0 / Q5_1 blocks [n, k/32, bb] -> Pack of the same bytes, no re-quantisation. qs = the 16 nibble bytes of each block (byte j = element j | element j + 16 << 4,
    as stored), hi = the stored 32-bit high-bit word of a Q5 block (bit e = high bit of element e), meta = the block scales as uint32 words: Q4_1 / Q5_1 one word
    per block (fp16 d | fp16 m << 16, the first 4 bytes of the block), Q5_0 one word per two blocks (fp16 d of block 2i | fp16 d of block 2i + 1 << 16, a last odd block padded with 0; any k % 32 == 0, no super-block)."""
    from . import foreign_pack as FP
    u4 = lambda a: np.ascontiguousarray(a).view("<u4")[..., 0]
    nb = k // 32
    if tname == "Q5_0":
        d16 = np.ascontiguousarray(B[..., 0:2]).view("<u2").reshape(n, nb)
        meta = np.concatenate([d16, np.zeros((n, nb % 2), np.uint16)], 1).view("<u4").reshape(n, (nb + 1) // 2)
        hi, qs = u4(B[..., 2:6]), B[..., 6:22]
    elif tname == "Q5_1":
        meta, hi, qs = u4(B[..., 0:4]), u4(B[..., 4:8]), B[..., 8:24]
    else:
        meta, hi, qs = u4(B[..., 0:4]), None, B[..., 4:20]
    return FP.Pack(tname.lower(), n, k, np.ascontiguousarray(qs).reshape(n, k // 2), np.ascontiguousarray(meta).astype(np.uint32),
                   extra={} if hi is None else {"hi": np.ascontiguousarray(hi).astype(np.uint32)})


def _to_pack_k(tname, B, n, k):
    """Q5_K / Q6_K / IQ4_XS blocks [n, nb, bb] -> Pack of the same bytes (plus 2 padding bytes per Q6_K block) laid out for the stored kernels: the low nibbles
    of a 32-unit are 16 contiguous bytes (Q5_K keeps Q4_K's order, the others byte j = element j | element j + 16 << 4), the extra bits of a unit sit in their own
    32-bit words (hi), the block scales in uint32 words (meta)."""
    from . import foreign_pack as FP
    nb = k // 256
    if tname in ("Q3_K", "IQ3_S", "IQ3_XXS"):
        return _to_pack_k3(tname, B, n, k)
    if tname in ("Q2_K", "IQ2_XXS", "IQ2_XS", "IQ2_S", "IQ1_S", "IQ1_M"):
        return _to_pack_k2(tname, B, n, k)
    if tname == "IQ4_XS":                                                               # nibbles already in unit order; d + scales_h and scales_l are 2 words
        meta = np.ascontiguousarray(B[..., 0:8]).view("<u4").reshape(n, nb * 2)
        return FP.Pack("iq4_xs", n, k, np.ascontiguousarray(B[..., 8:136]).reshape(n, k // 2), meta.astype(np.uint32))
    if tname == "Q5_K":
        sc12 = np.ascontiguousarray(B[..., 4:16]).view("<u4").reshape(n, nb, 3)
        dd = np.ascontiguousarray(B[..., 0:4]).view("<u4").reshape(n, nb, 1)
        meta = np.concatenate([sc12, dd], -1).reshape(n, nb * 4).astype(np.uint32)
        b = _bit_words(mask_rows(B[..., 16:48]).reshape(n, nb * 8, 2, 16), 1).reshape(n, nb, 4, 2, 2)      # [.., g, low / high nibble, hf]
        hw = b[..., 0, :] | (b[..., 1, :] << 16)
        return FP.Pack("q5_k", n, k, np.ascontiguousarray(B[..., 48:176]).reshape(n, k // 2), meta, extra={"hi": np.ascontiguousarray(hw.reshape(n, nb * 8)).astype(np.uint32)})
    q = codes6_k(B).reshape(n, k // 32, 2, 16)                                          # Q6_K: the 6-bit value of each element in natural order, then re-split
    lo4 = ((q[:, :, 0] & 15) | ((q[:, :, 1] & 15) << 4)).astype(np.uint8)                # [n, nu, 16]: byte j = element j | element j + 16 << 4
    hw = _bit_words(q >> 4, 2)                                                          # [n, nu, 2]
    meta = np.concatenate([np.ascontiguousarray(B[..., 192:208]).view("<u4").reshape(n, nb, 4),
                           np.ascontiguousarray(B[..., 208:210]).view("<u2").astype(np.uint32).reshape(n, nb, 1)], -1).reshape(n, nb * 5).astype(np.uint32)
    return FP.Pack("q6_k", n, k, np.ascontiguousarray(lo4).reshape(n, k // 2), meta, extra={"hi": np.ascontiguousarray(hw.reshape(n, k // 32 * 2)).astype(np.uint32)})


def _to_pack_k3(tname, B, n, k):
    """Q3_K / IQ3_S / IQ3_XXS blocks [n, nb, bb] -> Pack of 3-bit-class stored arrays: qs = 8 bytes per 32-unit (2-bit codes, or the 8 grid indices), hi = one uint32
    per unit (Q3_K high bits, IQ3_S signs, IQ3_XXS signs + scale word), meta per 256 (Q3_K 16 int8 scales + d, IQ3_S d + qh + scales, IQ3_XXS d)."""
    from . import foreign_pack as FP
    nb, nu = k // 256, k // 32
    u32 = lambda a: np.ascontiguousarray(a).view("<u4")
    d = np.ascontiguousarray(B[..., 0:2]).view("<u2").astype(np.uint32)[..., 0]                        # IQ3_*: d at the front
    if tname == "IQ3_XXS":
        return FP.Pack("iq3_xxs", n, k, np.ascontiguousarray(B[..., 2:66]).reshape(n, k // 4), d.reshape(n, nb).astype(np.uint32),
                       extra={"hi": u32(B[..., 66:98]).reshape(n, nu).astype(np.uint32)})
    if tname == "IQ3_S":
        meta = np.concatenate([d[..., None], u32(B[..., 66:74]).reshape(n, nb, 2), u32(B[..., 106:110]).reshape(n, nb, 1)], -1).reshape(n, nb * 4)
        return FP.Pack("iq3_s", n, k, np.ascontiguousarray(B[..., 2:66]).reshape(n, k // 4), meta.astype(np.uint32),
                       extra={"hi": u32(B[..., 74:106]).reshape(n, nu).astype(np.uint32)})
    qw = _bit_words(codes2_k(B[..., 32:96]).reshape(n, nu, 2, 16), 2)                                   # Q3_K: [n, nu, 2]
    hw = _bit_words(mask_rows(B[..., 0:32]).reshape(n, nu, 32), 1)
    sc = scales6_q3k(B[..., 96:108])
    sc8 = np.ascontiguousarray((sc.astype(np.int16) - 32).astype(np.int8)).view("<u4")                  # [n, nb, 4]
    dd = np.ascontiguousarray(B[..., 108:110]).view("<u2").astype(np.uint32).reshape(n, nb, 1)
    meta = np.concatenate([sc8, dd], -1).reshape(n, nb * 5).astype(np.uint32)
    return FP.Pack("q3_k", n, k, np.ascontiguousarray(qw.astype("<u4")).view(np.uint8).reshape(n, k // 4), meta, extra={"hi": hw.reshape(n, nu).astype(np.uint32)})


def _to_pack_k2(tname, B, n, k):
    """Q2_K / IQ2_* / IQ1_* blocks [n, nb, bb] -> Pack of the 2-bit-class stored arrays (see foreign_pack.K_*): qs = the grid indices (or the 2-bit codes) per 32-unit,
    hi = one uint32 per unit (IQ2_XXS signs + scale word, IQ2_S sign bytes), meta per 256 (d first as an fp16 word, then the scale / high-bit bytes as words)."""
    from . import foreign_pack as FP
    nb, nu = k // 256, k // 32
    u32 = lambda a: np.ascontiguousarray(a).view("<u4")
    h16 = lambda a: np.ascontiguousarray(a).view("<u2").astype(np.uint32)
    if tname == "Q2_K":                                                                 # unit u = 4 * half + j: element e = bits 2j of q[half][e]; 16 scale|min bytes as 4 words, d | dmin << 16
        qw = _bit_words(codes2_k(B[..., 16:80]).reshape(n, nu, 2, 16), 2)
        meta = np.concatenate([u32(B[..., 0:16]).reshape(n, nb, 4), h16(B[..., 80:82]).reshape(n, nb, 1) | (h16(B[..., 82:84]).reshape(n, nb, 1) << 16)], -1)
        return FP.Pack("q2_k", n, k, np.ascontiguousarray(qw.astype("<u4")).view(np.uint8).reshape(n, k // 4), meta.reshape(n, nb * 5).astype(np.uint32))
    if tname == "IQ1_M":                                                                # d is spread over the top nibbles of the four scale words
        dh = iq1m_d(h16(B[..., 48:56]))
        meta = np.concatenate([dh[..., None], u32(B[..., 48:56]).reshape(n, nb, 2), u32(B[..., 32:48]).reshape(n, nb, 4)], -1)
        return FP.Pack("iq1_m", n, k, np.ascontiguousarray(B[..., 0:32]).reshape(n, k // 8), meta.reshape(n, nb * 7).astype(np.uint32))
    d = h16(B[..., 0:2])[..., 0]
    if tname == "IQ1_S":
        meta = np.concatenate([d[..., None], u32(B[..., 34:50]).reshape(n, nb, 4)], -1)
        return FP.Pack("iq1_s", n, k, np.ascontiguousarray(B[..., 2:34]).reshape(n, k // 8), meta.reshape(n, nb * 5).astype(np.uint32))
    if tname == "IQ2_XXS":
        q = B[..., 2:66].reshape(n, nb, 8, 8)
        return FP.Pack("iq2_xxs", n, k, np.ascontiguousarray(q[..., 0:4]).reshape(n, k // 8), d.reshape(n, nb).astype(np.uint32),
                       extra={"hi": u32(q[..., 4:8]).reshape(n, nu).astype(np.uint32)})
    if tname == "IQ2_XS":
        meta = np.concatenate([d[..., None], u32(B[..., 66:74]).reshape(n, nb, 2)], -1)
        return FP.Pack("iq2_xs", n, k, np.ascontiguousarray(B[..., 2:66]).reshape(n, k // 4), meta.reshape(n, nb * 3).astype(np.uint32))
    meta = np.concatenate([d[..., None], u32(B[..., 66:74]).reshape(n, nb, 2), u32(B[..., 74:82]).reshape(n, nb, 2)], -1)         # IQ2_S: qh (8 bytes) then scales (8 bytes)
    return FP.Pack("iq2_s", n, k, np.ascontiguousarray(B[..., 2:34]).reshape(n, k // 8),
                   meta.reshape(n, nb * 5).astype(np.uint32), extra={"hi": u32(B[..., 34:66]).reshape(n, nu).astype(np.uint32)})
