"""safetensors reader (single file or model-*.safetensors set / index.json). mmap views, no dtype conversion."""
from __future__ import annotations

import glob
import json
import mmap
import os
import struct
from typing import Dict

import numpy as np

# safetensors dtype -> (our format name, itemsize)
DTYPES = {
    "F64": ("f64", 8), "F32": ("f32", 4), "F16": ("f16", 2), "BF16": ("bf16", 2), "I64": ("i64", 8), "I32": ("i32", 4),
    "I16": ("i16", 2), "I8": ("i8", 1), "U8": ("u8", 1), "BOOL": ("bool", 1), "F8_E4M3": ("f8_e4m3", 1),
    "F8_E5M2": ("f8_e5m2", 1), "F8_E8M0": ("f8_e8m0", 1), "U16": ("u16", 2), "U32": ("u32", 4), "U64": ("u64", 8),
}


class SafetensorsError(ValueError):
    pass


class StInfo:
    __slots__ = ("name", "fmt", "itemsize", "shape", "start", "end", "file")


def read_header(f) -> tuple:
    """(data base offset, {name: entry} with `__metadata__`) of an open safetensors file, positioned at its start"""
    n = struct.unpack("<Q", f.read(8))[0]
    return 8 + n, json.loads(f.read(n))


class SafetensorsFile:
    def __init__(self, path):
        self.path = str(path)
        self._f = open(self.path, "rb")
        size = os.fstat(self._f.fileno()).st_size
        if size < 8:
            raise SafetensorsError(f"{path}: too small")
        n = struct.unpack("<Q", self._f.read(8))[0]
        if n > size - 8 or n > 1 << 30:
            raise SafetensorsError(f"{path}: bad header length {n}")
        self._f.seek(0)
        self.base, hdr = read_header(self._f)
        self.metadata = hdr.pop("__metadata__", {})
        self._mm = mmap.mmap(self._f.fileno(), 0, access=mmap.ACCESS_READ)
        self.infos: Dict[str, StInfo] = {}
        for name, d in hdr.items():
            if d["dtype"] not in DTYPES:
                raise SafetensorsError(f"{name}: dtype {d['dtype']}")
            i = StInfo()
            i.name, i.file = name, self
            i.fmt, i.itemsize = DTYPES[d["dtype"]]
            i.shape = tuple(d["shape"])
            i.start, i.end = d["data_offsets"]
            cnt = 1
            for s in i.shape:
                cnt *= s
            if i.end - i.start != cnt * i.itemsize or self.base + i.end > size:
                raise SafetensorsError(f"{path}: tensor {name} size / offsets inconsistent")
            self.infos[name] = i

    def close(self):
        self._mm = None
        self._f.close()


# a vision tower shipped next to a (text-only) pack: read by the vision towers only, never part of the pack's own weight set
VISION_SIDECAR = "model-vision.safetensors"


def _check_complete(path) -> None:
    """every file the index of the folder names is there (the vision sidecar may be left out: a text-only copy). Another format's index
    (consolidated.safetensors.index.json ..) counts once one of its files is here: a repo download may hold one of the two formats only."""
    main = "model.safetensors.index.json"
    for idx in sorted(glob.glob(os.path.join(glob.escape(str(path)), "*.safetensors.index.json"))):
        with open(idx) as f:
            named = set((json.load(f).get("weight_map") or {}).values()) - {VISION_SIDECAR}
        gone = sorted(rel for rel in named if not os.path.isfile(os.path.join(path, rel)))
        if gone and (os.path.basename(idx) == main or len(gone) < len(named)):
            raise SafetensorsError(f"{path}: incomplete pack, {len(gone)} of the {len(named)} files {os.path.basename(idx)} names are not on disk "
                                   f"({', '.join(gone[:3])}{' ..' if len(gone) > 3 else ''}): an interrupted download or copy, or a broken link")


def _set_files(path) -> list:
    """the shards of a directory: every top-level *.safetensors, plus the files model.safetensors.index.json names in subdirectories
    (a pack may keep part of its tensors in e.g. `tensors/native-QB.safetensors`; HF loaders follow the index). A file an index names and the
    disk lacks is an error (_check_complete)"""
    _check_complete(path)
    files = sorted(glob.glob(os.path.join(path, "*.safetensors")))
    idx = os.path.join(path, "model.safetensors.index.json")
    wm = {}
    if os.path.exists(idx):
        with open(idx) as f:
            wm = json.load(f).get("weight_map", {}) or {}
    if VISION_SIDECAR not in wm.values():
        files = [p for p in files if os.path.basename(p) != VISION_SIDECAR]
    if wm:
        have = {os.path.realpath(p) for p in files}
        for rel in sorted(set(wm.values())):
            p = os.path.normpath(os.path.join(path, rel))
            if os.path.isfile(p) and os.path.realpath(p) not in have:       # absent: the sidecar only (_check_complete)
                files.append(p)
                have.add(os.path.realpath(p))
    return files


def open_set(path) -> Dict[str, StInfo]:
    """path: a .safetensors file, or a directory (all *.safetensors in it + the index's subdirectory shards). -> {name: StInfo}; keeps the files open on the infos."""
    files = [path] if os.path.isfile(path) else _set_files(path)
    if not files:
        raise SafetensorsError(f"{path}: no safetensors file")
    out, opened = {}, []
    # the shard that model.safetensors.index.json names for a tensor wins over any other copy of it
    # (e.g. an EXL3 pack that ships a re-quantized 1-D/2-D engram tensor while the external FP8
    # Engram shards still carry the original one, or an engram shard that adds its own .scale)
    pref: Dict[str, str] = {}
    base = path if os.path.isdir(path) else os.path.dirname(path)
    idx = os.path.join(base, "model.safetensors.index.json")
    if os.path.exists(idx):
        with open(idx) as fh:
            wm = json.load(fh).get("weight_map", {}) or {}
        real = {rel: os.path.realpath(os.path.join(base, rel)) for rel in set(wm.values())}      # once per shard, not per tensor (56000 of them: 1 s)
        pref = {k: real[rel] for k, rel in wm.items()}
    for p in files:
        sf = SafetensorsFile(p)
        opened.append(sf)
        for k, v in sf.infos.items():
            if k in out:
                o = out[k]
                po, pv = os.path.realpath(o.file.path), os.path.realpath(v.file.path)
                if k in pref:
                    if pref[k] == pv and pref[k] != po:
                        out[k] = v
                        continue
                    if pref[k] == po and pref[k] != pv:
                        continue
                if (o.shape, o.fmt) == (v.shape, v.fmt) and sorted(glob.glob(os.path.join(os.path.dirname(p), "model-*.safetensors"))).count(p):
                    continue            # the DS4.1 pack keeps stale model-000NN copies next to layers.N.safetensors: the first (layers.N) wins, same shape and dtype
                raise SafetensorsError(f"duplicate tensor {k}")
            out[k] = v
    return out, opened


def read_small(path, names: Dict[str, str]) -> Dict[str, np.ndarray]:
    """{key: integer array} of a few named tensors, opening only the shard that holds each; a tensor the pack lacks is left out"""
    base = path if os.path.isdir(path) else os.path.dirname(path)
    idx, wm = os.path.join(base, "model.safetensors.index.json"), {}
    if os.path.exists(idx):
        with open(idx) as fh:
            wm = json.load(fh).get("weight_map", {}) or {}
    files = [path] if os.path.isfile(path) else _set_files(path)
    out = {}
    for key, name in names.items():
        for p in ([os.path.join(base, wm[name])] if name in wm else files):
            if not os.path.isfile(p):
                continue
            with open(p, "rb") as f:
                off, hdr = read_header(f)
                d = hdr.get(name)
                if d is None:
                    continue
                if d["dtype"] not in ("I32", "I64"):
                    raise SafetensorsError(f"{name}: dtype {d['dtype']}, expected an integer table")
                f.seek(off + d["data_offsets"][0])
                buf = f.read(d["data_offsets"][1] - d["data_offsets"][0])
            out[key] = np.frombuffer(buf, dtype="<i4" if d["dtype"] == "I32" else "<i8").reshape(d["shape"])
            break
    return out


def raw(info: StInfo) -> np.ndarray:
    f = info.file
    a = np.frombuffer(f._mm, dtype=np.uint8, count=info.end - info.start, offset=f.base + info.start)
    if not info.shape:
        return a.reshape(info.itemsize)
    return a.reshape(info.shape[:-1] + (info.shape[-1] * info.itemsize,))
