"""Vendor checkpoint INPUT formats for the EXL3 converters (numpy only, no torch).

Reads the quantized checkpoints vendors ship and dequantizes them to float32 exactly per the
vendor spec, so a converter (CUDA/ROCm tools/bigconv + Linear loader, Mac conv_mlx) can requantize
to EXL3 from them. The safetensors reader is weights/safetensors.py.

Formats (value = decoded payload x scale, all in float32):

  dense   BF16 / F16 / F32 `P.weight`.
  fp8     `P.weight` F8_E4M3 (E5M2 too) with a scale tensor, multiplied (never divided):
            `P.weight_scale_inv`  DeepSeek / Qwen3-FP8 / GLM / MiniMax: 2D grid, block 128x128, ceil-div
            `P.weight_scale`      per-tensor ([] or [1]), per-channel ([out] / [out,1]) or 2D grid
            `P.scale`             DeepSeek-V4: F8_E8M0 grid (32x32 in that checkpoint)
          a U8 / F8_E8M0 scale on FP8 weights is MXFP8 (MiniMax-M3): E8M0 exponent per 32 inputs, [out, in/32]
          no scale tensor -> scale 1 (plain cast).
  mxfp4   OCP microscaling E2M1 + E8M0 per 32 inputs, two nibbles per byte, LOW nibble first:
            linear:  `P.weight` I8/U8 [out,in/2] + `P.scale` F8_E8M0 or `P.weight_scale` U8/E8M0 [out,in/32]
                     (DeepSeek-V4, MiMo-V2), or compressed-tensors `P.weight_packed` + `P.weight_scale`
            blocks:  gpt-oss `P_blocks` U8 [...,G,16] + `P_scales` U8 [...,G] (fused expert tensors)
  nvfp4   E2M1 + E4M3 scale per 16 inputs + one fp32 global scale:
            ModelOpt:           `P.weight` U8 [out,in/2], `P.weight_scale` F8_E4M3 [out,in/16],
                                `P.weight_scale_2` F32 [] ; w = (e2m1 * scale) * weight_scale_2
            compressed-tensors: `P.weight_packed`, `P.weight_scale`, `P.weight_global_scale` F32 [1];
                                w = (e2m1 * scale) / weight_global_scale
          `input_scale` / `input_global_scale` (activation scales) are ignored.

Codebooks are built from the format definitions (OCP MX v1.0 / OCP FP8) and checked against
ml_dtypes and torch in the tests. E2M1 x E4M3 / E8M0 products are exact in fp32, so every format
rounds at most once (the global scale of NVFP4, or an fp32 block scale of FP8).
"""
from __future__ import annotations

import json
import math
import os

import numpy as np

# ----------------------------------------------------------------------------------------------
# codebooks
# ----------------------------------------------------------------------------------------------

from . import safetensors as ST
from .formats import E2M1_SIGNED as E2M1_LUT, NP_DTYPE, e4m3_lut      # the one E2M1 / E4M3 / dtype table
from .ggml_dequant import bf16_to_f32


def _e5m2_lut() -> np.ndarray:
    """IEEE-like E5M2: top exponent = inf / nan."""
    b = np.arange(256)
    e, m = (b >> 2) & 31, b & 3
    v = np.where(e == 0, m * 2.0 ** -16, (1.0 + m / 4) * 2.0 ** (e - 15.0))
    v = np.where(e == 31, np.where(m == 0, np.inf, np.nan), v)    # size-ok: fp16 exponent
    return np.where(np.isnan(v), v, np.where(b & 128, -v, v)).astype(np.float32)


E4M3FN_LUT = e4m3_lut()                          # OCP FP8 E4M3 (finite, NaN only at 0x7F / 0xFF), max 448
E5M2_LUT = _e5m2_lut()
E8M0_LUT = np.array([np.float32(2.0 ** (b - 127)) if b < 255 else np.float32("nan") for b in range(256)],
                    dtype=np.float32)            # b = 0 -> 2^-127 is a float32 subnormal, exact


def e4m3_to_f32(u8):
    return E4M3FN_LUT[np.asarray(u8, dtype=np.uint8)]


def e5m2_to_f32(u8):
    return E5M2_LUT[np.asarray(u8, dtype=np.uint8)]


def e8m0_to_f32(u8):
    return E8M0_LUT[np.asarray(u8, dtype=np.uint8)]


def unpack_e2m1(packed):
    """uint8/int8 [..., n/2] -> float32 [..., n], LOW nibble first."""
    p = np.ascontiguousarray(packed).view(np.uint8)
    out = np.empty(p.shape + (2,), dtype=np.float32)
    out[..., 0] = E2M1_LUT[p & 0xF]
    out[..., 1] = E2M1_LUT[p >> 4]
    return out.reshape(p.shape[:-1] + (p.shape[-1] * 2,))


# ----------------------------------------------------------------------------------------------
# decode (safetensors dtype tags; F8_* and BF16 are not numpy dtypes: their storage views are uint8 / uint16)
# ----------------------------------------------------------------------------------------------

# storage view of each tag: the F8_* and BOOL bytes as uint8, BF16 as uint16 (NP_DTYPE is the one dtype table)
_NP = {tag: NP_DTYPE.get(fmt, np.uint8) for tag, (fmt, _) in ST.DTYPES.items()} | {"BOOL": np.uint8}

def scale_to_f32(tag, a):
    """Decode a scale tensor: U8 scales (MXFP8 `weight_scale_inv`, MXFP4 `weight_scale`) are E8M0 exponent bytes."""
    return e8m0_to_f32(a) if tag == "U8" else to_f32(tag, a)


def to_f32(tag, a):
    """Decode a raw storage array of safetensors dtype `tag` to float32."""
    if tag == "F32":
        return np.asarray(a, dtype=np.float32)
    if tag == "BF16":
        return bf16_to_f32(a)
    if tag == "F8_E4M3":
        return e4m3_to_f32(a)
    if tag == "F8_E5M2":
        return e5m2_to_f32(a)
    if tag == "F8_E8M0":
        return e8m0_to_f32(a)
    if tag in ("F16", "F64"):
        return a.astype(np.float32)
    raise ValueError(f"cannot decode {tag} as a float")


class Checkpoint:
    """A directory of *.safetensors (+ config.json). Header-only until a tensor is read."""

    def __init__(self, path):
        self.dir = path
        cfg = os.path.join(path, "config.json")
        self.config = json.load(open(cfg)) if os.path.exists(cfg) else {}
        self.where, self.files = ST.open_set(path)
        self._info = {k: (i.fmt.upper(), i.shape) for k, i in self.where.items()}

    def info(self):
        return self._info

    def has(self, name):
        return name in self.where

    def raw(self, name):
        """(dtype tag, shape, numpy view in the storage dtype: uint8 for F8_*, uint16 for BF16). Zero-copy."""
        tag, shape = self._info[name]
        return tag, shape, ST.raw(self.where[name]).reshape(-1).view(_NP[tag]).reshape(shape)

    def f32(self, name):
        tag, _, a = self.raw(name)
        return to_f32(tag, a)

    def scale_f32(self, name):
        tag, _, a = self.raw(name)
        return scale_to_f32(tag, a)

    def close(self):
        for st in self.files:
            st.close()


# ----------------------------------------------------------------------------------------------
# dequant kernels (float32 in, float32 out)
# ----------------------------------------------------------------------------------------------

def _axis_block(n, s, block):
    """Block length along an axis of n elements covered by s scales."""
    if block and -(-n // block) == s:
        return block
    if n % s == 0:
        return n // s
    raise ValueError(f"scale grid {s} does not cover {n} elements (block {block})")


def apply_scales(w, s, block=None):
    """w float32 [out,in] x scale float32 (scalar / [out] / [out,1] / [sr,sc] grid, ceil-div blocks) -> float32.

    `block` = (bo, bi) from the config (`weight_block_size`) when the grid is not exactly divisible."""
    w = np.asarray(w, dtype=np.float32)
    s = np.asarray(s, dtype=np.float32)
    out, in_ = w.shape
    if s.size == 1:
        return w * s.reshape(())
    if s.ndim == 1:
        if s.shape[0] == out:
            return w * s[:, None]
        if s.shape[0] == in_:
            return w * s[None, :]
        raise ValueError(f"1D scale {s.shape} fits neither out={out} nor in={in_}")
    if s.ndim != 2:
        raise ValueError(f"scale rank {s.ndim}")
    sr, sc = s.shape
    bo = _axis_block(out, sr, block[0] if block else None)
    bi = _axis_block(in_, sc, block[1] if block else None)
    if out % bo == 0 and in_ % bi == 0:
        r = w.reshape(sr, bo, sc, bi) * s[:, None, :, None]
        return r.reshape(out, in_)
    full = np.repeat(np.repeat(s, bo, axis=0), bi, axis=1)[:out, :in_]
    return w * full


def dequant_fp8(w_u8, w_tag, scale_f32, block=None):
    wf = to_f32(w_tag, w_u8)
    return wf if scale_f32 is None else apply_scales(wf, scale_f32, block)


def dequant_mxfp4_linear(packed, scale_f32):
    """packed uint8/int8 [out,in/2], scale float32 [out,in/32] (decoded E8M0) -> float32 [out,in]."""
    return apply_scales(unpack_e2m1(packed), scale_f32)


def dequant_affine(words, scales, biases, bits: int, group: int):
    """little-endian uint32 words [..., out, in*bits/32], scales / biases float32 [..., out, in/group] -> float32 [..., out, in]: q * scale + bias"""
    by = np.ascontiguousarray(words, "<u4").view(np.uint8)
    if bits == 8:
        q = by
    else:                                                       # any width: the low bit of a value first
        b = np.unpackbits(by, axis=-1, bitorder="little").reshape(*by.shape[:-1], -1, bits)
        q = (b * (1 << np.arange(bits, dtype=np.uint16))).sum(-1)
    q = q.astype(np.float32).reshape(*scales.shape, group)
    return (q * scales[..., None] + biases[..., None]).reshape(*scales.shape[:-1], -1)


def dequant_mxfp4_blocks(blocks, scales_u8):
    """gpt-oss: blocks uint8 [...,G,16], scales uint8 [...,G] (E8M0 bytes) -> float32 [..., G*32]."""
    lead = blocks.shape[:-2]
    g = blocks.shape[-2]
    w = unpack_e2m1(blocks).reshape(lead + (g, 32))
    w = w * e8m0_to_f32(scales_u8)[..., None]
    return w.reshape(lead + (g * 32,))


def dequant_nvfp4(packed, scale_e4m3_u8, global_scale, inverse_global=False):
    """packed uint8 [out,in/2], scale E4M3 bytes [out,in/16], global scale (scalar)
    ModelOpt (inverse_global=False): (e2m1 * scale) * g;  compressed-tensors (True): (e2m1 * scale) / g.
    e2m1 * scale is exact in fp32, so the result is the exact product correctly rounded once (same order as
    foreign_quant.nvfp4.dequant_nvfp4)."""
    from .nvfp4 import global_scale as checked
    g = np.float32(checked(global_scale, "NVFP4 linear", inverse_global))
    w = apply_scales(unpack_e2m1(packed), e4m3_to_f32(scale_e4m3_u8))
    return w / g if inverse_global else w * g


# ----------------------------------------------------------------------------------------------
# detection (names + dtypes + shapes only; works on a header map without any weights)
# ----------------------------------------------------------------------------------------------

FP8_TAGS = ("F8_E4M3", "F8_E5M2")
DENSE_TAGS = {"BF16": "bf16", "F16": "f16", "F32": "f32"}


def _grid_kind(wshape, sshape):
    if int(np.prod(sshape)) == 1:
        return "tensor"
    if len(sshape) == 1 or (len(sshape) == 2 and sshape[1] == 1 and sshape[0] == wshape[0]):
        return "channel"
    return "block"


def classify_linear(info, prefix):
    """info: {name: (dtype tag, shape)}. Returns a dict describing how linear `prefix` is stored, or None.
    keys: fmt (dense_bf16|dense_f16|dense_f32|fp8_tensor|fp8_channel|fp8_block|fp8_noscale|mxfp4|mxfp4_blocks|nvfp4),
          weight, scale, scale2, inverse_global, detail."""
    def get(k):
        return info.get(prefix + k)

    if prefix + "_blocks" in info and prefix + "_scales" in info:
        return dict(fmt="mxfp4_blocks", weight=prefix + "_blocks", scale=prefix + "_scales", detail="gpt-oss blocks/scales")
    wname = ".weight" if get(".weight") else (".weight_packed" if get(".weight_packed") else None)
    if wname is None:
        return None
    tag, shape = get(wname)
    if tag in DENSE_TAGS:
        if len(shape) < 2:
            return None
        return dict(fmt="dense_" + DENSE_TAGS[tag], weight=prefix + wname, detail=tag)
    if tag in FP8_TAGS:
        for sfx in (".weight_scale_inv", ".weight_scale", ".scale"):
            sc = get(sfx)
            if sc:
                kind = _grid_kind(shape, sc[1])
                return dict(fmt="fp8_" + kind, weight=prefix + wname, scale=prefix + sfx,
                            detail=f"{tag} x {sc[0]}{list(sc[1])} ({sfx[1:]})")
        return dict(fmt="fp8_noscale", weight=prefix + wname, detail=tag)
    if tag in ("U8", "I8") and len(shape) == 2:
        ws, sc2 = get(".weight_scale"), get(".scale")
        if ws and ws[0] == "F8_E4M3":
            for g in (".weight_scale_2", ".weight_global_scale"):
                if get(g):
                    return dict(fmt="nvfp4", weight=prefix + wname, scale=prefix + ".weight_scale", scale2=prefix + g,
                                inverse_global=(g == ".weight_global_scale"),
                                detail=f"group {2 * shape[1] // max(1, ws[1][-1])}, global {g[1:]}")
            return dict(fmt="nvfp4", weight=prefix + wname, scale=prefix + ".weight_scale", scale2=None,
                        detail="no global scale tensor")
        for sfx, s in ((".scale", sc2), (".weight_scale", ws)):
            if s and s[0] in ("F8_E8M0", "U8") and len(s[1]) == 2:
                return dict(fmt="mxfp4", weight=prefix + wname, scale=prefix + sfx,
                            detail=f"group {2 * shape[1] // max(1, s[1][-1])}, {sfx[1:]} {s[0]}")
    return None


def linear_prefixes(info):
    """Candidate linear prefixes of a header map (2D+ weights, fused *_blocks)."""
    out = set()
    for n, (tag, shape) in info.items():
        if n.endswith("_blocks") and n[:-7] + "_scales" in info:
            out.add(n[:-7])
        elif n.endswith((".weight", ".weight_packed")) and len(shape) >= 2:
            out.add(n.rsplit(".", 1)[0])
    return sorted(out)


def _config_block(config):
    q = (config or {}).get("quantization_config") or (config or {}).get("text_config", {}).get("quantization_config") or {}
    b = q.get("weight_block_size")
    if b is None:
        cg = q.get("config_groups") or {}
        for g in cg.values():
            b = (g.get("weights") or {}).get("block_structure")
            if b:
                break
    if isinstance(b, str):
        b = [int(x) for x in b.split("x")]
    return tuple(b) if b and len(b) == 2 else None


# ----------------------------------------------------------------------------------------------
# one-call loader
# ----------------------------------------------------------------------------------------------

def load_linear(ck, prefix, block=None):
    """float32 [out,in] (or [E,out,in] for gpt-oss blocks) of linear `prefix` of Checkpoint `ck`: one linear at a
    time, so a converter streams layer by layer and its peak is a few fp32 copies of the largest linear."""
    c = classify_linear(ck.info(), prefix)
    if c is None:
        raise KeyError(f"{prefix}: not a recognised linear")
    block = block or _config_block(ck.config)
    fmt = c["fmt"]
    tag, shape, w = ck.raw(c["weight"])
    if fmt.startswith("dense_"):
        return to_f32(tag, w)
    if fmt == "mxfp4_blocks":
        return dequant_mxfp4_blocks(w, ck.raw(c["scale"])[2])
    if fmt.startswith("fp8_"):
        s = None if fmt == "fp8_noscale" else ck.scale_f32(c["scale"])
        return dequant_fp8(w, tag, s, block)
    if fmt == "mxfp4":
        return dequant_mxfp4_linear(w, ck.scale_f32(c["scale"]))
    if fmt == "nvfp4":
        if c["scale2"] is None:
            raise ValueError(f"{prefix}: NVFP4 without a global scale tensor")
        return dequant_nvfp4(w, ck.raw(c["scale"])[2], ck.f32(c["scale2"]), c["inverse_global"])
    raise AssertionError(fmt)
