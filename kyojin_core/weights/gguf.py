# SPDX-License-Identifier: MIT
"""GGUF reader (v2/v3, split shard sets): the ONE GgufFile of the engine. Tensors are mmap views of the stored bytes; never requantised.

The container rules (type table, header, type-43 layout, shard names) are weights/ggml.py. Every backend opens GGUF files through this
class: the torch weight source (weights/source.py) and the MLX reader (ext/mlx/foreign_gguf.GgufFile adds the float32 decode on top).
A tensor of an unknown type id is not an error of the file: the header and the other tensors stay readable, reading THAT tensor raises
GgufTypeError naming the type (`TensorInfo.known`). numpy + mmap only (no torch, no MLX)."""
from __future__ import annotations

import mmap
import os

import numpy as np

from . import ggml
from .ggml import MAGIC, UPSTREAM_ONLY, F8_E4M3_B32, GgufError, GgufTypeError, parse_header  # noqa: F401  (add.source reads parse_header here)

# ggml_type id: (lower-case name, block elements, block bytes): the one table of weights/ggml.py
TYPES = {i: (n.lower(), be, bb) for i, (n, be, bb) in ggml.TYPES.items()}


class TensorInfo:
    """one tensor of the header. tname: upper-case ggml type name ("ID<n>" when unknown); fmt: its lower-case name (the Tensor layer's
    format); blk: (block elements, block bytes); nbytes: stored size (0 when the type and its size are unknown); file: the GgufFile
    (shard) holding the bytes; shape: numpy order (slowest first)."""
    __slots__ = ("name", "ne", "type", "offset", "nbytes", "tname", "blk", "known", "file")

    def __init__(self, name, ne, type_, offset, file=None):
        self.name, self.ne, self.type, self.offset, self.file = name, tuple(ne), type_, offset, file
        self.known = type_ in ggml.TYPES
        if not self.known:
            self.tname, self.blk = f"ID{type_}", (1, 0)
            up = UPSTREAM_ONLY.get(type_)
            if up is None:
                self.nbytes = 0                  # size unknown
                return
            _, be, bb = up
            n = ggml.numel(self.ne)
            if n % be or self.ne[0] % be:
                raise GgufError(f"tensor {name}: row length {self.ne[0]} is not a multiple of the block of {be} of type id {type_} ({up[0]} upstream)")
            self.nbytes = n // be * bb
            return
        self.tname, be, bb = ggml.TYPES[type_]
        self.blk = (be, bb)
        n = ggml.numel(self.ne)
        if n % be:
            raise GgufError(f"tensor {name}: {n} elements is not a multiple of the {self.tname} block of {be}")
        if self.ne[0] % be:
            raise GgufError(f"tensor {name}: row length {self.ne[0]} is not a multiple of the {self.tname} block of {be}")
        self.nbytes = n // be * bb

    @property
    def fmt(self) -> str:
        return self.tname.lower()

    @property
    def type_id(self) -> int:
        return self.type

    @property
    def shape(self):
        """numpy order (slowest first): [.., n, k]."""
        return tuple(reversed(self.ne))

    def type_error(self) -> GgufTypeError:
        up = UPSTREAM_ONLY.get(self.type)
        return GgufTypeError(f"tensor {self.name}: ggml type id {self.type} is not in the type table of this reader" + (
            f" (upstream ggml names it {up[0]}: {up[1]} weights in {up[2]} bytes; no decoder and no kernel here)" if up else " (not in upstream ggml.h either as far as this reader knows)"))




class GgufFile:
    """One GGUF file, or a complete split shard set (llama.cpp gguf-split) seen as ONE logical file: kv from shard 1, `tensors` (alias
    `infos`) of every shard, `raw()` maps the bytes from the shard that holds the tensor. header_only=True skips the data-bound check
    (a head copy of a file). `_shard=True` is internal (a member of a set)."""

    def __init__(self, path, header_only: bool = False, _shard: bool = False):
        self.path = str(path)
        self._f = open(self.path, "rb")
        size = os.fstat(self._f.fileno()).st_size
        self._mm = mmap.mmap(self._f.fileno(), 0, access=mmap.ACCESS_READ) if size else None
        if size < 24 or self._mm[:4] != MAGIC:
            self._f.close()
            raise GgufError(f"{path}: not a GGUF file")
        self.version, self.kv, raw, end = parse_header(self._mm)
        self.tensors = {name: TensorInfo(name, ne, t, off, self) for name, ne, t, off in raw}
        self.infos = self.tensors
        al = ggml.alignment(self.kv)
        self.data_start = ggml.data_start(end, self.kv)
        self._f8_layout(size, al)
        if not header_only:
            for ti in self.tensors.values():
                if self.data_start + ti.offset + ti.nbytes > size:
                    raise GgufError(f"tensor {ti.name}: data past the end of the file")
        self._members = []
        if not _shard and int(self.kv.get("split.count", 1) or 1) > 1:
            self._attach_shards(header_only)

    def _f8_layout(self, size, al):
        """type id 43: plain F8_E4M3 or F8_E4M3_B32, picked from each tensor's byte span (ggml.f8_b32_names); a span that fits neither keeps the plain size (the end check reports it)"""
        known = ((ti.name, ti.type, ti.ne, ti.offset) for ti in self.tensors.values() if ti.known)
        for name in ggml.f8_b32_names(known, size, self.data_start, al):
            ti = self.tensors[name]
            ti.tname, ti.blk, ti.nbytes = F8_E4M3_B32[0], F8_E4M3_B32[1:], ggml.numel(ti.ne) // 32 * 33

    def _attach_shards(self, header_only):
        """This file is shard 1 of a split set: open and validate the others (count, numbering, no duplicate tensor, tensor total); any gap is an error, never a partial load."""
        n = int(self.kv["split.count"])
        no = int(self.kv.get("split.no", 0))
        m = ggml.SHARD_RE.match(os.path.basename(self.path))
        if no != 0:
            raise GgufError(f"{self.path}: shard split.no={no} of {n}: open the FIRST shard (-00001-of-{n:05d}.gguf)")
        if not m or int(m.group(2)) != 1 or int(m.group(3)) != n:
            raise GgufError(f"{self.path}: split.count={n} but the file name is not <name>-00001-of-{n:05d}.gguf")
        d = os.path.dirname(os.path.realpath(self.path))        # realpath: the serve cache links only the first shard
        base = m.group(1)
        extra = sorted(f for f in os.listdir(d) if (mm := ggml.SHARD_RE.match(f)) and mm.group(1) == base and (int(mm.group(3)) != n or not 1 <= int(mm.group(2)) <= n))
        if extra:
            raise GgufError(f"{self.path}: extra shard file(s) of the same name outside the {n}-shard set: {extra[:3]}")
        members = []
        try:
            for i in range(2, n + 1):
                f = os.path.join(d, f"{base}-{i:05d}-of-{n:05d}.gguf")
                if not os.path.isfile(f):
                    raise GgufError(f"{self.path}: shard {i} of {n} is missing ({os.path.basename(f)})")
                s = type(self)(f, header_only, _shard=True)
                members.append(s)
                if int(s.kv.get("split.count", 0) or 0) != n or int(s.kv.get("split.no", -1)) != i - 1:
                    raise GgufError(f"{f}: split.no={s.kv.get('split.no')} split.count={s.kv.get('split.count')}, expected {i - 1} / {n}")
            for s in members:
                for name, ti in s.tensors.items():
                    if name in self.tensors:
                        raise GgufError(f"duplicate tensor {name} across shards ({os.path.basename(s.path)})")
                    self.tensors[name] = ti
            want = self.kv.get("split.tensors.count")
            if want is not None and int(want) != len(self.tensors):
                raise GgufError(f"{self.path}: shard set holds {len(self.tensors)} tensors, split.tensors.count says {want}")
        except BaseException:
            for s in members:
                s.close()
            raise
        self._members = members

    def close(self):
        for s in self._members:
            s.close()
        self._members = []
        self._mm = None
        self._f.close()

    def raw(self, name) -> np.ndarray:
        """uint8 view of the tensor's bytes, shape [rows.., row_bytes] (zero copy)."""
        ti = self.tensors[name]
        if not ti.known:
            raise ti.type_error()
        be, bb = ti.blk
        src = ti.file
        a = np.frombuffer(src._mm, dtype=np.uint8, count=ti.nbytes, offset=src.data_start + ti.offset)
        return a.reshape(ti.shape[:-1] + (ti.ne[0] // be * bb,))


def _head(path):
    """(arch, block_count, nextn_predict_layers, block indices of the blk.* tensors) from a .gguf header (one file of a set), or None"""
    try:
        g = GgufFile(path, header_only=True, _shard=True)
    except (GgufError, OSError, ValueError):
        return None
    try:
        arch = str(g.kv.get("general.architecture") or "")
        blocks = {int(t.split(".")[1]) for t in g.tensors if t.startswith("blk.") and t.split(".")[1].isdigit()}
        return arch, int(g.kv.get(f"{arch}.block_count") or 0), int(g.kv.get(f"{arch}.nextn_predict_layers") or 0), blocks
    finally:
        g.close()


def nextn_only(path) -> bool:
    """a .gguf whose blk.* tensors all sit in the last `{arch}.nextn_predict_layers` blocks: the MTP draft layer(s) stored next to a model
    (it repeats token_embd / output for the draft head, but holds no trunk block), not a model to serve"""
    h = _head(path)
    if h is None:
        return False
    _arch, bc, n, blocks = h
    return bool(n and bc and blocks) and min(blocks) >= bc - n


def mtp_sibling(path):
    """the draft-head file published next to a .gguf model that carries none (llama.cpp converters ship it apart, e.g. mtp-<model>.gguf): a sibling
    .gguf that is nextn_only, of the same architecture, whose trunk depth (block_count - nextn_predict_layers) is the model's block count.
    Several: the one whose name holds the model's file stem, else the smallest. None for a model with its own nextn blocks or without a sibling."""
    p = os.path.realpath(str(path))
    if not (os.path.isfile(p) and p.endswith(".gguf")):
        return None
    body = _head(p)
    if body is None or body[2] > 0:
        return None
    arch, bc = body[0], body[1]
    d, name = os.path.split(p)
    m = ggml.SHARD_RE.match(name)
    stem = m.group(1) if m else name[:-len(".gguf")]
    found = []
    for f in sorted(os.listdir(d)):
        q = os.path.join(d, f)
        if not f.endswith(".gguf") or f.startswith("mmproj") or os.path.realpath(q) == p or (m and f.startswith(stem + "-")):
            continue
        h = _head(q)
        if h and h[0] == arch and h[2] and h[1] - h[2] == bc and h[3] and min(h[3]) >= h[1] - h[2]:
            found.append(q)
    if not found:
        return None
    named = [q for q in found if stem in os.path.basename(q)]
    return min(named or found, key=lambda q: (os.path.getsize(q), q))
