#!/usr/bin/env python3
"""Build a DF2P DFlash2 draft pack from the source safetensors checkpoint.

The DFlash2 format is a 12-byte `DF2P` / little-endian version 1 / header-size
prefix followed by a text header (`cfg ...`, `t name quant d0 d1 offset nbytes`,
`end`) and tensor data. Matrices (2-D tensors) are quantized to Q8_0 g32
(GGML 32-value blocks: little-endian f16 scale + 32 signed int8 values);
norms (1-D) and convolution bases (3-D) stay F32 (BF16 values widened exactly).
This is the Q8_0 sibling of the upstream Q4_0 pack and is written directly from
the source checkpoint, never by requantizing a Q4_0 pack.

Example:
  python tools/dflash2_pack_build.py /path/to/Qwen4-35B-A3B-Dflash2 \\
      dflash2-q8_0-sel4.pack --source RadixArk/Qwen4-35B-A3B-Dflash2
"""
from __future__ import annotations

import argparse
import json
import math
import os
import struct
import sys
from pathlib import Path
from typing import Dict, Iterable, List, Optional, Sequence, Tuple

import numpy as np

Magic = b"DF2P"
Version = 1
HeaderBytes = 12
HeaderAlign = 8192
BlockValues = 32
Q8BlockBytes = 34

CFG_KEYS = (
    "hidden", "layers", "heads", "kv_heads", "head_dim", "inter", "window",
    "rope_theta", "eps", "block", "conv_group", "conv_kernel", "mask_token",
    "rank", "top_k", "taps", "vocab", "source",
)

LAYER_TENSORS = (
    "self_attn.q_proj.weight",
    "self_attn.k_proj.weight",
    "self_attn.v_proj.weight",
    "self_attn.o_proj.weight",
    "mlp.gate_proj.weight",
    "mlp.up_proj.weight",
    "mlp.down_proj.weight",
    "attention_conv.kernel_projection.weight",
    "mlp_conv.kernel_projection.weight",
    "input_layernorm.weight",
    "post_attention_layernorm.weight",
    "self_attn.q_norm.weight",
    "self_attn.k_norm.weight",
    "attention_conv.base_kernel",
    "mlp_conv.base_kernel",
)
TOP_TENSORS = ("fc.weight", "hidden_norm.weight", "norm.weight")
TAIL_TENSORS = (
    "candidate_selector.hidden_projection.weight",
    "candidate_selector.predecessor_codebook",
    "candidate_selector.successor_codebook",
)


class PackBuildError(ValueError):
    """Malformed source checkpoint or unsupported pack configuration."""


def _real(value: object) -> str:
    x = float(value)  # type: ignore[arg-type]
    if not math.isfinite(x):
        raise PackBuildError("non-finite config value")
    return format(x, ".12g")


def _integer(cfg: dict, key: str) -> int:
    try:
        return int(cfg[key])
    except (KeyError, TypeError, ValueError) as exc:
        raise PackBuildError(f"missing or bad config key {key}") from exc


def pack_config(cfg: dict, source: Optional[str] = None) -> Dict[str, str]:
    """Map the source config.json to the DF2P `cfg` header values."""
    try:
        dc = cfg["dflash_config"]
    except (KeyError, TypeError) as exc:
        raise PackBuildError("config has no dflash_config") from exc
    if not isinstance(dc, dict):
        raise PackBuildError("config dflash_config is not an object")
    taps = [int(t) for t in dc.get("target_layer_ids", [])]
    if not taps:
        raise PackBuildError("config dflash_config.target_layer_ids is empty")
    out = {
        "hidden": str(_integer(cfg, "hidden_size")),
        "layers": str(_integer(cfg, "num_hidden_layers")),
        "heads": str(_integer(cfg, "num_attention_heads")),
        "kv_heads": str(_integer(cfg, "num_key_value_heads")),
        "head_dim": str(_integer(cfg, "head_dim")),
        "inter": str(_integer(cfg, "intermediate_size")),
        "window": str(_integer(cfg, "sliding_window")),
        "rope_theta": _real(cfg.get("rope_theta", 10000000)),
        "eps": _real(cfg.get("rms_norm_eps", 1e-6)),
        "block": str(int(dc["block_size"])),
        "conv_group": str(int(dc["conv_group_size"])),
        "conv_kernel": str(int(dc["conv_kernel_size"])),
        "mask_token": str(int(dc["mask_token_id"])),
        "rank": str(int(dc["selector_rank"])),
        "top_k": str(int(dc["selector_top_k"])),
        "taps": ",".join(str(t) for t in taps),
        "vocab": str(_integer(cfg, "vocab_size")),
    }
    if source:
        out["source"] = str(source)
    elif isinstance(cfg.get("_name_or_path"), str) and cfg["_name_or_path"]:
        out["source"] = cfg["_name_or_path"]
    return out


def bf16_to_f32(raw: np.ndarray, shape: Sequence[int]) -> np.ndarray:
    """Widen little-endian BF16 bytes to float32 (exact)."""
    u = np.asarray(raw, dtype=np.uint8).view("<u2")
    return (u.astype(np.uint32) << 16).view(np.float32).reshape(tuple(shape))


def quantize_q8_0(values: np.ndarray) -> bytes:
    """GGML Q8_0 g32 quantization: f16 scale + 32 signed int8 per 32 values."""
    x = np.ascontiguousarray(values, dtype=np.float32).reshape(-1)
    if x.size % BlockValues != 0:
        raise PackBuildError(f"q8_0 needs a multiple of {BlockValues} values, got {x.size}")
    if not np.isfinite(x).all():
        raise PackBuildError("non-finite source weight")
    blocks = x.reshape(-1, BlockValues)
    amax = np.max(np.abs(blocks), axis=1).astype(np.float32)
    d = amax / np.float32(127.0)
    if np.any(d > 65504.0):
        raise PackBuildError("q8_0 scale exceeds fp16 range")
    inv = np.zeros_like(d)
    np.divide(np.float32(1.0), d, out=inv, where=(d != 0))
    y = blocks * inv[:, None]
    q = np.floor(np.abs(y) + np.float32(0.5)).astype(np.int16)
    q = np.where(y < 0, -q, q)
    np.clip(q, -127, 127, out=q)
    d16 = d.astype("<f2")
    out = np.empty((blocks.shape[0], Q8BlockBytes), dtype=np.uint8)
    out[:, :2] = d16.view(np.uint8).reshape(-1, 2)
    out[:, 2:] = q.astype(np.int8).view(np.uint8)
    return out.tobytes()


def _load_safetensors(path: Path):
    try:
        with open(path, "rb") as f:
            head = f.read(8)
            if len(head) != 8:
                raise PackBuildError(f"truncated safetensors header: {path}")
            n = struct.unpack("<Q", head)[0]
            if n > 1 << 30:
                raise PackBuildError(f"safetensors header too large: {path}")
            raw_header = f.read(n)
            if len(raw_header) != n:
                raise PackBuildError(f"truncated safetensors header: {path}")
        header = json.loads(raw_header)
    except (OSError, UnicodeDecodeError, json.JSONDecodeError) as exc:
        raise PackBuildError(f"cannot read safetensors {path}: {exc}") from exc
    if not isinstance(header, dict):
        raise PackBuildError("safetensors header is not an object")
    tensors = {}
    for name, info in header.items():
        if name == "__metadata__":
            continue
        try:
            dtype = str(info["dtype"])
            shape = tuple(int(v) for v in info["shape"])
            start, end = (int(v) for v in info["data_offsets"])
        except (KeyError, TypeError, ValueError) as exc:
            raise PackBuildError(f"bad safetensors tensor record {name}") from exc
        if any(v <= 0 for v in shape) or start < 0 or end < start:
            raise PackBuildError(f"bad safetensors tensor record {name}")
        widths = {"BF16": 2, "F16": 2, "F32": 4}
        if dtype not in widths:
            raise PackBuildError(f"{name}: unsupported source dtype {dtype}")
        if end - start != math.prod(shape) * widths[dtype]:
            raise PackBuildError(f"{name}: safetensors byte size mismatch")
        tensors[name] = (dtype, shape, start, end)
    return tensors, 8 + n


def _tensor_order(layers: int) -> List[str]:
    order: List[str] = list(TOP_TENSORS)
    for layer in range(layers):
        prefix = f"layers.{layer}."
        order.extend(prefix + suffix for suffix in LAYER_TENSORS)
    order.extend(str(name) for name in TAIL_TENSORS)
    return order


def _pack_shape(shape: Sequence[int]) -> Tuple[int, int]:
    if len(shape) == 1:
        return (int(shape[0]), 1)
    if len(shape) >= 2:
        return (int(math.prod(shape[:-1])), int(shape[-1]))
    raise PackBuildError("scalar tensor in DFlash2 source")


def _read_tensor(f, base: int, dtype: str, shape: Sequence[int], start: int, end: int) -> np.ndarray:
    f.seek(base + start)
    raw = f.read(end - start)
    if len(raw) != end - start:
        raise PackBuildError("truncated safetensors data")
    if dtype == "BF16":
        return bf16_to_f32(np.frombuffer(raw, dtype=np.uint8), shape)
    if dtype == "F16":
        return np.frombuffer(raw, dtype="<f2").astype(np.float32).reshape(tuple(shape))
    return np.frombuffer(raw, dtype="<f4").astype(np.float32, copy=True).reshape(tuple(shape))


def _header_bytes(cfg: Dict[str, str], records: List[Tuple[str, str, Tuple[int, int], int, int]]) -> bytes:
    lines = []
    for key in CFG_KEYS:
        if key in cfg:
            lines.append(f"cfg {key} {cfg[key]}")
    for name, quant, (d0, d1), offset, nbytes in records:
        lines.append(f"t {name} {quant} {d0} {d1} {offset} {nbytes}")
    lines.append("end")
    text = ("\n".join(lines) + "\n").encode("utf-8")
    data_offset = ((HeaderBytes + len(text) + HeaderAlign - 1) // HeaderAlign) * HeaderAlign
    header_size = data_offset - HeaderBytes
    if header_size >= 1 << 32:
        raise PackBuildError("DF2P header too large")
    return Magic + struct.pack("<II", Version, header_size) + text + b" " * (header_size - len(text))


def build_pack(source: Path, output: Path, *, config: Optional[Path] = None,
               source_name: Optional[str] = None, force: bool = False) -> dict:
    """Write a Q8_0 DF2P pack from `source` (checkpoint dir or safetensors file)."""
    source = Path(source)
    output = Path(output)
    if source.is_dir():
        weights_path = source / "model.safetensors"
        config_path = Path(config) if config is not None else source / "config.json"
    else:
        weights_path = source
        config_path = Path(config) if config is not None else source.with_name("config.json")
    if not weights_path.is_file():
        raise PackBuildError(f"missing source weights: {weights_path}")
    if not config_path.is_file():
        raise PackBuildError(f"missing source config: {config_path}")
    if output.exists() and not force:
        raise PackBuildError(f"output exists (use --force): {output}")
    try:
        cfg = json.loads(config_path.read_text())
    except (OSError, UnicodeDecodeError, json.JSONDecodeError) as exc:
        raise PackBuildError(f"cannot read config {config_path}: {exc}") from exc
    if not isinstance(cfg, dict):
        raise PackBuildError("source config is not an object")
    out_cfg = pack_config(cfg, source_name)
    layers = int(out_cfg["layers"])
    order = _tensor_order(layers)
    tensors, data_base = _load_safetensors(weights_path)
    missing = [name for name in order if name not in tensors]
    extra = sorted(set(tensors) - set(order))
    if missing:
        raise PackBuildError(f"missing source tensors: {missing[:8]}")
    if extra:
        raise PackBuildError(f"unexpected source tensors: {extra[:8]}")

    records: List[Tuple[str, str, Tuple[int, int], int, int]] = []
    offset = 0
    for name in order:
        dtype, shape, start, end = tensors[name]
        pshape = _pack_shape(shape)
        elements = pshape[0] * pshape[1]
        if len(shape) == 2:
            if elements % BlockValues != 0:
                raise PackBuildError(f"{name}: {elements} values is not a whole number of {BlockValues}-value Q8_0 blocks")
            quant = "q8_0"
            nbytes = (elements // BlockValues) * Q8BlockBytes
        else:
            quant = "f32"
            nbytes = elements * 4
        records.append((name, quant, pshape, offset, nbytes))
        offset += nbytes

    header = _header_bytes(out_cfg, records)
    data_offset = len(header)
    tmp = output.with_name(output.name + f".tmp.{os.getpid()}")
    try:
        with open(weights_path, "rb") as src, open(tmp, "wb") as dst:
            dst.write(header)
            written = 0
            for name, quant, pshape, rec_offset, nbytes in records:
                if rec_offset != written:
                    raise PackBuildError(f"internal offset mismatch at {name}")
                dtype, shape, start, end = tensors[name]
                values = _read_tensor(src, data_base, dtype, shape, start, end)
                if quant == "q8_0":
                    raw = quantize_q8_0(values)
                else:
                    raw = np.ascontiguousarray(values, dtype="<f4").tobytes()
                if len(raw) != nbytes:
                    raise PackBuildError(f"internal byte count mismatch at {name}")
                dst.write(raw)
                written += nbytes
            if dst.tell() != data_offset + offset:
                raise PackBuildError("internal pack size mismatch")
            dst.flush()
            os.fsync(dst.fileno())
        os.replace(tmp, output)
    except Exception:
        try:
            tmp.unlink()
        except OSError:
            pass
        raise
    info = {
        "output": str(output),
        "bytes": data_offset + offset,
        "tensors": len(records),
        "q8_0": sum(1 for r in records if r[1] == "q8_0"),
        "f32": sum(1 for r in records if r[1] == "f32"),
        "data_offset": data_offset,
        "config": out_cfg,
    }
    return info


def main(argv: Optional[Sequence[str]] = None) -> int:
    ap = argparse.ArgumentParser(description=(__doc__ or "").splitlines()[0])
    ap.add_argument("source", type=Path, help="source dir (config.json + model.safetensors) or model.safetensors")
    ap.add_argument("output", type=Path, help="output .pack path")
    ap.add_argument("--config", type=Path, default=None, help="source config.json (default next to the weights)")
    ap.add_argument("--source", dest="source_name", default=None, help="cfg source label written to the pack header")
    ap.add_argument("--force", action="store_true", help="overwrite an existing output")
    args = ap.parse_args(argv)
    try:
        info = build_pack(args.source, args.output, config=args.config,
                          source_name=args.source_name, force=args.force)
    except (PackBuildError, OSError) as exc:
        print(f"dflash2_pack_build: {exc}", file=sys.stderr)
        return 2
    print(json.dumps(info, sort_keys=True))
    return 0


if __name__ == "__main__":
    sys.exit(main())
