"""Derived tensors = data. A name table may declare tensors that a graph reads in another layout than the file stores them
(tables/<family>.json, key "derive"):

  {"name": "layers.{L}.hc.attn.fn", "from": ["model.layers.{L}.x.mapping_proj.weight"], "ops": [["transpose"]], "dtype": "f32"}

`from` = native names (the table's {L} / {E} patterns; the first one drives the match, the others are formatted with its indices);
`ops` = a pipeline over float32 numpy values (exact for bf16 / f16 / f32 / fp8 sources):
  ["fp8_block"]                  2 sources (e4m3 bytes, float scale-inverse grid) -> float32 (block 128 x 128, formats.dequant_fp8_block).
                                 ALONE in a rule it is a FORMAT, not a computation: the tensor stays fp8 (fmt "fp8_b128", formats.FP8_B128:
                                 the bytes + parts["scale_inv"], meta["dense"] = the rule's dtype) and each binder resolves it: MLX
                                 dequantises to `dtype`, a torch backend that lists the consuming block in `fp8_native_blocks` reads the
                                 bytes in place (fp8 tensor + .fp8_scale), the others dequantise to `dtype`.
  ["concat", axis]               every value -> one, along `axis`
  ["stack"]                      every value -> one, new leading axis (scalars -> a vector)
  ["transpose"]                  2-D swap
  ["split_heads", n]             [n*r, c] -> [n, r, c]
  ["split_rows", r]              [n*r, c] -> [n, r, c], the head count n read from the tensor (it may change from layer to layer)
  ["mul"]                        2k values -> k: value i times value k+i, element by element
  ["slice", axis, start, stop]   keep [start:stop) along axis
  ["permute", a, b, ...]         numpy transpose(axes)
Any integer argument may be a config key ("hybrid_mla_num_attention_heads") or a sum of keys ("a+b"); a pipeline that leaves several values
is an error. `dtype` (bf16 | f16 | f32, default: the first source's float type, bf16 for fp8) = the stored type of the result; bf16 rounds to
nearest even (the rounding of mx / torch casts). A derived tensor takes the place of any plain rename of its sources: the sources become unmapped.
The result is computed on first read (Tensor.view), never at open."""
from __future__ import annotations

from typing import Dict, List, Tuple

import numpy as np

from .formats import BYTE_PAIR_FORMATS, RAW_FP8_FORMATS
from .ggml_dequant import bf16_to_f32
from .names import rx as name_rx
from .tensor import Tensor

FLOAT_FMTS = {"bf16": 2, "f16": 2, "f32": 4}
_OPS = ("fp8_block", "concat", "stack", "transpose", "split_heads", "split_rows", "mul", "slice", "permute")


def _f32(t: Tensor) -> np.ndarray:
    """stored value as float32 (exact for bf16 / f16 / f32), raw bytes as uint8 for 1-byte formats (fp8 payloads)"""
    b = np.ascontiguousarray(t.view()).reshape(-1).view(np.uint8)
    shp = tuple(int(s) for s in t.shape)
    f = str(t.fmt).lower()
    if f == "bf16":
        return bf16_to_f32(b.view("<u2")).reshape(shp)
    if f == "f16":
        return b.view("<f2").astype(np.float32).reshape(shp)
    if f == "f32":
        return b.view("<f4").reshape(shp).copy()
    if f in BYTE_PAIR_FORMATS + RAW_FP8_FORMATS:
        return b.reshape(shp)
    raise ValueError(f"{t.native}: derive cannot read stored format {t.fmt!r}")


def to_bf16_bits(a: np.ndarray) -> np.ndarray:
    """float32 -> bf16 bit patterns (uint16), round to nearest even; NaN stays NaN"""
    u = np.ascontiguousarray(a, np.float32).view(np.uint32)
    r = ((u + np.uint32(0x7FFF) + ((u >> np.uint32(16)) & np.uint32(1))) >> np.uint32(16)).astype(np.uint16)
    nan = np.isnan(a)
    if nan.any():
        r[nan] = ((u[nan] >> np.uint32(16)) | np.uint32(0x40)).astype(np.uint16)
    return r


def _encode(a: np.ndarray, dtype: str) -> np.ndarray:
    if dtype == "f32":
        out = np.ascontiguousarray(a, np.float32)
    elif dtype == "f16":
        out = np.ascontiguousarray(a, np.float32).astype(np.float16)
    elif dtype == "bf16":
        out = to_bf16_bits(a)
    else:
        raise ValueError(f"derive: unknown dtype {dtype!r}")
    row = out.shape[-1] * FLOAT_FMTS[dtype] if out.ndim else FLOAT_FMTS[dtype]
    return out.reshape(-1).view(np.uint8).reshape(out.shape[:-1] + (row,) if out.ndim else (row,))


def _int(v, cfg: dict) -> int:
    if isinstance(v, (int, np.integer)):
        return int(v)
    tot = 0
    for k in str(v).split("+"):
        k = k.strip()
        if k.lstrip("-").isdigit():
            tot += int(k)
        elif k in cfg:
            tot += int(cfg[k])
        else:
            raise KeyError(f"derive: config has no {k!r} (argument {v!r})")
    return tot


def run_ops(vals: List[np.ndarray], ops: list, cfg: dict) -> np.ndarray:
    for op in ops:
        name, args = op[0], list(op[1:])
        if name == "fp8_block":
            from .formats import dequant_fp8_block
            if len(vals) != 2:
                raise ValueError(f"fp8_block takes (weight, scale_inv), got {len(vals)} values")
            vals = [dequant_fp8_block(vals[0].view(np.uint8).reshape(vals[0].shape), np.asarray(vals[1], np.float32))]
        elif name == "concat":
            vals = [np.concatenate([np.asarray(v, np.float32) for v in vals], _int(args[0] if args else 0, cfg))]
        elif name == "stack":
            vals = [np.stack([np.asarray(v, np.float32).reshape(()) if np.asarray(v).size == 1 else np.asarray(v, np.float32) for v in vals])]
        elif name == "transpose":
            (v,) = vals
            if v.ndim != 2:
                raise ValueError(f"transpose wants 2-D, got {v.shape}")
            vals = [np.ascontiguousarray(v.T)]
        elif name == "split_heads":
            (v,) = vals
            n = _int(args[0], cfg)
            if v.shape[0] % n:
                raise ValueError(f"split_heads: {v.shape[0]} rows not divisible by {n}")
            vals = [v.reshape(n, v.shape[0] // n, *v.shape[1:])]
        elif name == "split_rows":
            (v,) = vals
            r = _int(args[0], cfg)
            if v.shape[0] % r:
                raise ValueError(f"split_rows: {v.shape[0]} rows not divisible by {r}")
            vals = [v.reshape(v.shape[0] // r, r, *v.shape[1:])]
        elif name == "mul":
            k = len(vals) // 2
            if not k or len(vals) % 2:
                raise ValueError(f"mul takes an even number of values, got {len(vals)}")
            vals = [np.asarray(a, np.float32) * np.asarray(b, np.float32) for a, b in zip(vals[:k], vals[k:])]
        elif name == "slice":
            (v,) = vals
            ax, a, b = _int(args[0], cfg), _int(args[1], cfg), _int(args[2], cfg)
            if not 0 <= a < b <= v.shape[ax]:
                raise ValueError(f"slice [{a}:{b}) out of axis {ax} of {v.shape}")
            vals = [np.take(v, np.arange(a, b), axis=ax)]
        elif name == "permute":
            (v,) = vals
            vals = [np.ascontiguousarray(v.transpose([_int(x, cfg) for x in args]))]
        else:
            raise ValueError(f"derive: unknown op {name!r} (one of {_OPS})")
    if len(vals) != 1:
        raise ValueError(f"derive: the pipeline leaves {len(vals)} values, wants 1")
    return vals[0]


def _out_shape(rule: dict, srcs: List[Tensor], cfg: dict) -> Tuple[int, ...]:
    """the result shape without reading a byte (a zero-filled run of the same pipeline on tiny stand-ins would cost the full size: shapes only)"""
    shapes = [tuple(int(s) for s in t.shape) for t in srcs]
    for op in rule.get("ops", []):
        name, args = op[0], list(op[1:])
        if name == "fp8_block":
            shapes = [shapes[0]]
        elif name == "concat":
            ax = _int(args[0] if args else 0, cfg)
            s0 = list(shapes[0])
            s0[ax] = sum(s[ax] for s in shapes)
            shapes = [tuple(s0)]
        elif name == "stack":
            s = () if all(int(np.prod(x)) == 1 for x in shapes) else shapes[0]
            shapes = [(len(shapes),) + tuple(s)]
        elif name == "transpose":
            shapes = [shapes[0][::-1]]
        elif name == "split_heads":
            n = _int(args[0], cfg)
            s = shapes[0]
            shapes = [(n, s[0] // n) + s[1:]]
        elif name == "split_rows":
            r = _int(args[0], cfg)
            s = shapes[0]
            shapes = [(s[0] // r, r) + s[1:]]
        elif name == "mul":
            shapes = shapes[:len(shapes) // 2]
        elif name == "slice":
            ax, a, b = _int(args[0], cfg), _int(args[1], cfg), _int(args[2], cfg)
            s = list(shapes[0])
            s[ax] = b - a
            shapes = [tuple(s)]
        elif name == "permute":
            s = shapes[0]
            shapes = [tuple(s[_int(x, cfg)] for x in args)]
    return shapes[0]


def _default_dtype(srcs: List[Tensor]) -> str:
    f = str(srcs[0].fmt).lower()
    return f if f in FLOAT_FMTS else "bf16"


def derived(rules: list, natives: Dict[str, Tensor], cfg: dict) -> List[Tuple[str, Tensor, List[str]]]:
    """(canonical name, Tensor, source natives) for every rule instance whose sources are all present. A partial set raises by name."""
    out = []
    for rule in rules:
        frm = rule["from"]
        rx = name_rx(frm[0])
        tail = frm[0].rsplit("}", 1)[-1]                                       # literal suffix: a cheap filter before the regex (packs hold 10^5+ names)
        for nat in natives:
            if not nat.endswith(tail):
                continue
            m = rx.match(nat)
            if not m:
                continue
            gd = m.groupdict()
            names = [f.format(**gd) for f in frm]
            missing = [n for n in names if n not in natives]
            if missing:
                if rule.get("optional_sources"):
                    continue
                raise ValueError(f"derive {rule['name']}: {nat} is present but {missing} are not")
            srcs = [natives[n] for n in names]
            dt = rule.get("dtype") or _default_dtype(srcs)
            canon = rule["name"].format(**gd)
            if [list(o) for o in rule.get("ops", [])] == [["fp8_block"]]:           # the block-128 fp8 FORMAT (see the module doc)
                from .formats import FP8_B128
                q, s = srcs
                if len(q.shape) != 2 or tuple(int(x) for x in s.shape) != (-(-int(q.shape[0]) // 128), -(-int(q.shape[1]) // 128)):
                    raise ValueError(f"derive {canon}: fp8 weight {q.shape} / scale grid {s.shape} is not block 128")
                out.append((canon, Tensor(canon, "+".join(names), FP8_B128, tuple(int(x) for x in q.shape), int(q.nbytes), q.view, parts={"scale_inv": s},
                                          meta={"derived": rule["ops"], "dense": dt}), names))
                continue
            shape = _out_shape(rule, srcs, cfg)
            nbytes = int(np.prod(shape)) * FLOAT_FMTS[dt] if shape else FLOAT_FMTS[dt]

            def value(srcs=srcs, rule=rule, canon=canon, shape=shape):
                a = run_ops([_f32(t) for t in srcs], rule.get("ops", []), cfg)
                if tuple(a.shape) != tuple(shape):
                    raise ValueError(f"derive {canon}: pipeline gave {a.shape}, shape rule said {shape}")
                return np.ascontiguousarray(a, np.float32)

            def view(value=value, dt=dt):
                return _encode(value(), dt)
            out.append((canon, Tensor(canon, "+".join(names), dt, shape, nbytes, view, meta={"derived": rule.get("ops", []), "f32": value}), names))
    return out
