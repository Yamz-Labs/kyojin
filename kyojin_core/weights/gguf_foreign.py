# SPDX-License-Identifier: MIT
"""GGUF files whose weight table opts in with `"gguf_via": "foreign"`: names, config and converter transforms come from the vendored V1 kyojin-mac
maps (weights/ids/gguf_arch.py, foreign_xform.py: llama.cpp conversion/qwen.py replayed backwards), called as they are, no math rewritten here.

  hf_config(path)                  -> HF-shaped config.json dict of the GGUF (gguf_arch.gguf_config), for the HF graph builders
  canon_name(tab, name, arch, kv)  -> canonical name: GGUF -> HF (gguf_arch.gguf_name, nextn blocks -> mtp.*) -> the table's own `hf` rules
  transform(tensor, arch, kv)      -> the Tensor with the converter undone: rows permuted on the stored blocks (rows are independent in every GGUF
                                      type), `post` (norm - 1, A_log, conv layout) on the small float tensors, and `meta["in_perm"]` for a column
                                      permutation that crosses the quant blocks (out_proj of a V-tiled GDN): the binder gathers the activation,
                                      x_stored = x[..., in_perm] (V1 ForeignLinear in_perm).
  derived(tab, arch, kv, ws)       -> tensors the class reads that the file stores in another form (Arch.concat parts, a PLE table + its metadata arrays)
Used by weights/source._open (GGUF) and add/wire.builder_config; numpy only (no mlx, no torch)."""
from __future__ import annotations

import re
from dataclasses import replace
from typing import Optional

import numpy as np

from kyojin_core.weights.ggml_dequant import bf16_to_f32
from kyojin_core.weights.tensor import Tensor

_FLOAT = {"f32": np.float32, "f16": np.float16, "bf16": np.float32}      # bf16 is widened to f32 (exact) before a transform


def _decode(raw, fmt: str, shape):
    """stored bytes of a float tensor -> array (bf16: top half of the f32 bits)"""
    b = memoryview(raw).cast("B")
    if fmt == "bf16":
        return bf16_to_f32(np.frombuffer(b, dtype=np.uint16)).reshape(shape)
    return np.frombuffer(b, dtype=_FLOAT[fmt]).reshape(shape)


def _fn():
    from kyojin_core.weights.ids import gguf_arch as FN
    return FN


def opted_in(tab) -> bool:
    return tab is not None and getattr(tab, "spec", {}).get("gguf_via") == "foreign"


def hf_config(path: str) -> dict:
    from kyojin_core.ext.mlx import foreign_gguf as GF
    g = GF.GgufFile(GF.find_gguf(path))
    try:
        return _fn().gguf_config(g)
    finally:
        close = getattr(g, "close", None)
        if close:
            close()


def hf_name(name: str, arch: str, kv: dict) -> Optional[str]:
    FN = _fn()
    return FN.gguf_name(name, arch, FN.n_trunk_of(kv, arch))


def canon_name(tab, name: str, arch: str, kv: dict) -> Optional[str]:
    """GGUF name -> canonical name through the table's hf rules. V1 names the trunk `model.layers.N.` / `model.embed_tokens` (the text class);
    a table written for the VL wrapper (`model.language_model.`) gets the same tensor under that prefix."""
    hf = hf_name(name, arch, kv)
    if hf is None:
        return None
    c = tab.map("hf", hf)
    if c is None and hf.startswith("model."):
        c = tab.map("hf", "model.language_model." + hf[len("model."):])
    return c


def unfuse(arch: str, kv: dict, name: str, t: Tensor) -> list:
    """[(native name, Tensor)] of a file tensor: itself, or the unfused parts of an Arch.unfuse kind (rows or columns cut in order, sizes from the kv, the rest to the last
    part). Rows are independent in every GGUF type, so a row cut is a byte cut; a column cut is a cut of every row at a quant-block boundary (multiple of 256 elements)."""
    A = _fn().ARCHS.get(arch)
    m = re.fullmatch(r"(blk\.\d+\.)(.+)\.(weight|bias)", name)
    if A is None or not A.unfuse or m is None or m[2] not in A.unfuse:
        return [(name, t)]
    axis, parts = A.unfuse[m[2]]
    total = int(t.shape[axis])
    sizes = [int(kv[f"{arch}.{k}"]) if k else None for _, k in parts]
    if None in sizes:
        sizes[sizes.index(None)] = total - sum(s for s in sizes if s is not None)
    if sum(sizes) != total or min(sizes) <= 0:
        raise ValueError(f"{name}: unfuse sizes {sizes} do not make {total}")
    rows = int(t.shape[0])
    out, at = [], 0
    for (pk, _), n in zip(parts, sizes):
        pname = f"{m[1]}{pk}.{m[3]}"
        view = t._view
        if axis == 0:
            shape, nb = (n,) + tuple(t.shape[1:]), t.nbytes // rows * n
            loc = (t.loc[0], t.loc[1] + t.nbytes // rows * at) if t.loc is not None else None
            sl = lambda v=view, a=at, b=at + n: np.ascontiguousarray(v()[a:b])
        else:
            if len(t.shape) != 2 or at % 256 or n % 256 or (t.nbytes // rows) * n % total or (t.nbytes // rows) * at % total:
                raise ValueError(f"{name}: column cut {at}+{n} of {total} is not on a quant-block boundary")
            rb = t.nbytes // rows
            c0, c1 = rb * at // total, rb * (at + n) // total
            shape, nb, loc = (rows, n), rows * (c1 - c0), None
            sl = lambda v=view, a=c0, b=c1: np.ascontiguousarray(v()[:, a:b])
        out.append((pname, Tensor(pname, pname, t.fmt, shape, nb, sl, loc=loc, meta=dict(t.meta))))
        at += n
    return out


def _rows_view(view, rows):
    return lambda: np.ascontiguousarray(view()[rows])


def transform(t: Tensor, arch: str, kv: dict) -> Tensor:
    from kyojin_core.ext.mlx import foreign_xform as XF
    A = _fn().ARCHS[arch]
    xf = XF.plan(t.native, A.xform, kv, int(t.shape[0]) if t.shape else None) if A.xform else None
    if xf is None and A.post:                                        # a row whose only converter fix is elementwise: Arch.post (block tensor suffix -> POST name)
        m = re.fullmatch(r"blk\.\d+\.(.+)", t.native)
        if m and m[1] in A.post:
            xf = XF.Xf(post=A.post[m[1]])
    if xf is None:
        return t
    view, shape, fmt, nbytes = t._view, tuple(t.shape), t.fmt, t.nbytes
    if xf.rows is not None:
        rows = np.asarray(xf.rows)
        if len(shape) == 1:
            if fmt not in ("f32", "f16"):
                raise ValueError(f"{t.native}: row permutation of a 1-D {fmt} tensor")
            dt = _FLOAT[fmt]
            base = view
            view = lambda b=base, r=rows, d=dt: np.ascontiguousarray(np.frombuffer(memoryview(b()).cast("B"), dtype=d)[r]).view(np.uint8)
        else:
            view = _rows_view(view, rows)
    if xf.post is not None:
        if fmt not in _FLOAT:
            raise ValueError(f"{t.native}: transform {xf.post!r} needs a float tensor, stored {fmt}")
        dt, base, post, f0 = _FLOAT[fmt], view, XF.POST[xf.post], fmt
        sample = post(-np.ones(shape, dt))                         # output shape / dtype of the fix (-1: a valid input of every POST, a_log included)
        shape, fmt = tuple(sample.shape), {np.dtype(np.float32): "f32", np.dtype(np.float16): "f16"}[sample.dtype]
        view = lambda b=base, s=tuple(t.shape), f0=f0, p=post, o=shape: np.ascontiguousarray(
            p(_decode(b(), f0, s))).view(np.uint8).reshape(o[:-1] + (-1,))
        nbytes = int(np.prod(shape)) * sample.dtype.itemsize
    meta = dict(t.meta)
    if xf.cols is not None:
        meta["in_perm"] = np.asarray(xf.cols)
    return Tensor(t.name, t.native, fmt, shape, nbytes, view, parts=t.parts, loc=None if (xf.rows is not None or xf.post is not None) else t.loc, meta=meta)


def _canon_hf(tab, hf: str) -> Optional[str]:
    c = tab.map("hf", hf)
    if c is None and hf.startswith("model."):
        c = tab.map("hf", "model.language_model." + hf[len("model."):])
    return c


def _kv_array(name: str, native: str, vals) -> Tensor:
    a = np.asarray([int(v) for v in vals], np.int64)
    return Tensor(name, native, "i64", (int(a.shape[0]),), int(a.nbytes), lambda a=a: a.view(np.uint8), meta={"from_kv": native})


def derived(tab, arch: str, kv: dict, ws) -> list:
    """(canonical name, Tensor) the class reads that the file stores in another form, once every file tensor is in `ws`:
    - Arch.concat: a tensor the class holds fused, from the file's parts (rows concatenated in order, same stored type and row bytes: rows are independent in every
      GGUF type), for every block that has all the parts;
    - a PLE n-gram table (`per_layer_token_embd.weight` with kv `<arch>.ple.layers`): the table as stored on each PLE layer (bytes untouched, read by row id) and its hash
      arrays from the metadata (ple.head_offsets / head_vocab_sizes / layer_multipliers, int64). Names map through the table's hf rules."""
    FN = _fn()
    A = FN.ARCHS.get(arch)
    if A is None:                                                    # an arch the vendored map does not know: nothing derived (names went through as stored)
        return []
    out = []
    inv = {v: k for k, v in A.blk.items()}
    nl = int(kv.get(f"{arch}.block_count", 0))
    for fused, parts in A.concat.items():
        for i in range(nl):
            natives = []
            for part in parts:
                kind, _, sfx = part.rpartition(".")
                natives.append(f"blk.{i}.{inv[kind]}.{sfx}")
            if not all(n in ws for n in natives):
                if any(n in ws for n in natives):
                    raise ValueError(f"block {i}: {fused} needs all of {natives}")
                continue
            ts = [ws.get(n) for n in natives]
            if len({t.fmt for t in ts}) != 1 or len({tuple(t.shape[1:]) for t in ts}) != 1:
                raise ValueError(f"block {i}: parts of {fused} differ in stored type or row shape: {[(t.native, t.fmt, t.shape) for t in ts]}")
            shape = (sum(int(t.shape[0]) for t in ts),) + tuple(ts[0].shape[1:])
            view = lambda ts=ts: np.ascontiguousarray(np.concatenate([np.asarray(t.view()).reshape(int(t.shape[0]), -1) for t in ts], 0))
            nt = _fn().n_trunk_of(kv, arch)
            c = _canon_hf(tab, f"mtp.layers.{i - nt}.{fused}" if nt is not None and i >= nt else f"{A.layer_prefix}{i}.{fused}")     # a draft block is mtp.layers.N
            if c is not None:
                out.append((c, Tensor(c, "+".join(natives), ts[0].fmt, shape, sum(t.nbytes for t in ts), view)))
    ple = kv.get(f"{arch}.ple.layers")
    if ple is not None and "per_layer_token_embd.weight" in ws:
        t = ws.get("per_layer_token_embd.weight")
        P = f"{A.layer_prefix}{{}}.ple.ple_embedding.ngram_embedding."
        for l in ple:
            pre = P.format(int(l))
            c = _canon_hf(tab, pre + "weight")
            if c is None:
                raise ValueError(f"{arch}: no table rule for the PLE table of layer {l} ({pre}weight)")
            out.append((c, replace(t, name=c, meta=dict(t.meta))))
            for k in ("head_offsets", "head_vocab_sizes", "layer_multipliers"):
                ck = _canon_hf(tab, pre + k)
                if ck is not None:
                    out.append((ck, _kv_array(ck, f"{arch}.ple.{k}", kv[f"{arch}.ple.{k}"])))
    return out
