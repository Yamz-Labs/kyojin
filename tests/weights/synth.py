"""Tiny synthetic GGUF / safetensors writers for tests."""
import json
import struct

import numpy as np


def _s(x):
    b = x.encode()
    return struct.pack("<Q", len(b)) + b


def _val(v):
    """GGUF value type id + bytes: str, bool, int (uint32), float (f32), list of one of those (array)"""
    if isinstance(v, str):
        return 8, _s(v)
    if isinstance(v, bool):
        return 7, struct.pack("<?", v)
    if isinstance(v, int):
        return 4, struct.pack("<I", v)
    if isinstance(v, float):
        return 6, struct.pack("<f", v)
    vals = [_val(x) for x in v]
    et = vals[0][0] if vals else 8
    return 9, struct.pack("<IQ", et, len(vals)) + b"".join(b for _, b in vals)


def write_gguf(path, kv, tensors, align=32):
    """kv: {key: str | bool | int | float | list}; tensors: [(name, ne list, type id, bytes)]"""
    h = b"GGUF" + struct.pack("<I", 3) + struct.pack("<QQ", len(tensors), len(kv))
    for k, v in kv.items():
        t, b = _val(v)
        h += _s(k) + struct.pack("<I", t) + b
    off, blobs = 0, []
    for name, ne, t, data in tensors:
        h += _s(name) + struct.pack("<I", len(ne)) + b"".join(struct.pack("<Q", d) for d in ne)
        h += struct.pack("<I", t) + struct.pack("<Q", off)
        pad = (-len(data)) % align
        blobs.append(data + b"\0" * pad)
        off += len(data) + pad
    h += b"\0" * ((-len(h)) % align)
    with open(path, "wb") as f:
        f.write(h + b"".join(blobs))


def write_st(path, tensors, metadata=None):
    """tensors: {name: (dtype str, shape, bytes)}"""
    hdr, off = {}, 0
    if metadata:
        hdr["__metadata__"] = metadata
    for n, (dt, shape, data) in tensors.items():
        hdr[n] = {"dtype": dt, "shape": list(shape), "data_offsets": [off, off + len(data)]}
        off += len(data)
    j = json.dumps(hdr).encode()
    j += b" " * ((-len(j)) % 8)
    with open(path, "wb") as f:
        f.write(struct.pack("<Q", len(j)) + j + b"".join(d for _, _, d in tensors.values()))


def rnd(n, seed=0):
    return np.random.RandomState(seed).randint(0, 256, n).astype(np.uint8).tobytes()
