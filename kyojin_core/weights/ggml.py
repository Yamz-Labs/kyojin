# SPDX-License-Identifier: MIT
"""GGUF container primitives: the one ggml type table, metadata cursor, header parser and type-43 layout rule of the engine.

Every GGUF reader builds on this module (weights.gguf for the torch backends, ext.mlx.foreign_gguf for MLX); none keeps its own copy.
Type names are the upper-case ggml names (ggml.h enum; block sizes from ggml-common.h structs); `fmt_name(id)` is the lower-case
name the Tensor layer uses. numpy-free."""
from __future__ import annotations

import re
import struct

MAGIC = b"GGUF"
ALIGN_DEFAULT = 32
MAX_STR = 1 << 24
MAX_ARR = 1 << 26
MAX_TENSORS = 1 << 22

# ggml_type id: (name, block elements, block bytes)
TYPES = {
    0: ("F32", 1, 4), 1: ("F16", 1, 2), 2: ("Q4_0", 32, 18), 3: ("Q4_1", 32, 20), 6: ("Q5_0", 32, 22), 7: ("Q5_1", 32, 24),
    8: ("Q8_0", 32, 34), 9: ("Q8_1", 32, 36), 10: ("Q2_K", 256, 84), 11: ("Q3_K", 256, 110), 12: ("Q4_K", 256, 144), 13: ("Q5_K", 256, 176),
    14: ("Q6_K", 256, 210), 15: ("Q8_K", 256, 292), 16: ("IQ2_XXS", 256, 66), 17: ("IQ2_XS", 256, 74), 18: ("IQ3_XXS", 256, 98),
    19: ("IQ1_S", 256, 50), 20: ("IQ4_NL", 32, 18), 21: ("IQ3_S", 256, 110), 22: ("IQ2_S", 256, 82), 23: ("IQ4_XS", 256, 136),
    24: ("I8", 1, 1), 25: ("I16", 1, 2), 26: ("I32", 1, 4), 27: ("I64", 1, 8), 28: ("F64", 1, 8), 29: ("IQ1_M", 256, 56), 30: ("BF16", 1, 2),
    34: ("TQ1_0", 256, 54), 35: ("TQ2_0", 256, 66), 39: ("MXFP4", 32, 17), 40: ("NVFP4", 64, 36),
    43: ("F8_E4M3", 1, 1),          # one e4m3fn byte per element, no block scale (gguf-py GGML_QUANT_SIZES (1, 1)); see F8_E4M3_B32
}
# ids upstream ggml names that no reader here decodes
UPSTREAM_ONLY = {41: ("Q1_0", 128, 18), 42: ("Q2_0", 64, 18)}
# The second layout written under id 43 (unsloth DS4.1 UD GGUFs): blocks of 32 values, each one e8m0 scale byte then 32 e4m3fn bytes
# (value = e4m3 * 2^(s - 127)). Which layout a file uses is read from the tensor's byte span (f8_b32_names), never from a name.
F8_E4M3_B32 = ("F8_E4M3_B32", 32, 33)
F8_ID = 43

SHARD_RE = re.compile(r"^(.*)-(\d{5})-of-(\d{5})\.gguf$")


def fmt_name(type_id: int) -> str:
    """lower-case name of a known ggml type id (the Tensor.fmt spelling)"""
    return TYPES[type_id][0].lower()


class GgufError(ValueError):
    pass


class GgufTypeError(GgufError):
    """a tensor of a type this engine has no decoder for (raised when THAT tensor is read; the rest of the file stays readable)"""


_SCALAR = {0: "<B", 1: "<b", 2: "<H", 3: "<h", 4: "<I", 5: "<i", 6: "<f", 7: "<?", 10: "<Q", 11: "<q", 12: "<d"}


class Cursor:
    """little-endian reader over a bytes-like header"""

    def __init__(self, buf, pos=0):
        self.b, self.p = buf, pos

    def take(self, n):
        if n < 0 or self.p + n > len(self.b):
            raise GgufError("truncated GGUF header")
        v = self.b[self.p:self.p + n]
        self.p += n
        return v

    def u32(self):
        return struct.unpack("<I", self.take(4))[0]

    def u64(self):
        return struct.unpack("<Q", self.take(8))[0]

    def string(self):
        n = self.u64()
        if n > MAX_STR:
            raise GgufError(f"string of {n} bytes")
        return bytes(self.take(n)).decode("utf-8", "replace")

    def value(self, t):
        if t in _SCALAR:
            f = _SCALAR[t]
            return struct.unpack(f, self.take(struct.calcsize(f)))[0]
        if t == 8:
            return self.string()
        if t == 9:
            et, n = self.u32(), self.u64()
            if n > MAX_ARR:
                raise GgufError(f"array of {n} elements")
            if et in _SCALAR:
                f = _SCALAR[et]
                return list(struct.unpack("<" + f[1:] * n, self.take(struct.calcsize(f) * n))) if n else []
            return [self.value(et) for _ in range(n)]
        raise GgufError(f"unknown GGUF metadata value type {t}")


def parse_header(buf, max_tensors: int = MAX_TENSORS):
    """buf: bytes-like holding at least the header -> (version, kv, [(name, ne, type_id, offset)], end_of_header).
    Duplicate tensor names are an error; type ids are returned as stored (the reader decides what an unknown id means)."""
    b = memoryview(buf)
    if len(b) < 24 or bytes(b[:4]) != MAGIC:
        raise GgufError("not a GGUF file")
    c = Cursor(b, 4)
    ver = c.u32()
    if ver not in (2, 3):
        raise GgufError(f"GGUF version {ver} (2 and 3 supported, little endian)")
    nt, nkv = c.u64(), c.u64()
    if nt > max_tensors or nkv > max_tensors:
        raise GgufError("implausible tensor / key count")
    kv = {}
    for _ in range(nkv):
        k = c.string()
        kv[k] = c.value(c.u32())
    infos, seen = [], set()
    for _ in range(nt):
        name = c.string()
        nd = c.u32()
        if nd > 8:
            raise GgufError(f"tensor {name}: {nd} dimensions")
        ne = [c.u64() for _ in range(nd)]
        if nd == 4 and ne[2:] == [1, 1]:                 # a writer that pads every tensor to four dimensions (Unsloth): ggml_n_dims drops the trailing ones, so do we
            while len(ne) > 1 and ne[-1] == 1:
                ne.pop()
        t = c.u32()
        off = c.u64()
        if name in seen:
            raise GgufError(f"duplicate tensor {name}")
        seen.add(name)
        infos.append((name, ne, t, off))
    return ver, kv, infos, c.p


def alignment(kv) -> int:
    al = int(kv.get("general.alignment", ALIGN_DEFAULT))
    if al <= 0 or al & (al - 1):
        raise GgufError(f"general.alignment {al}")
    return al


def data_start(end_of_header: int, kv) -> int:
    al = alignment(kv)
    return (end_of_header + al - 1) // al * al


def numel(ne) -> int:
    n = 1
    for d in ne:
        n *= int(d)
    return n


def f8_b32_names(tensors, size: int, start: int, al: int) -> set:
    """tensors: iterable of (name, type_id, ne, offset). Type id 43 has two layouts in the wild (F8_E4M3: 1 byte / element; F8_E4M3_B32:
    33 bytes / 32 elements). The span a tensor owns (to the next tensor or the end of the file, less alignment) picks one; a span that
    fits neither keeps the plain size. A head copy cut right after the last tensor cannot tell: it stays plain. -> names that are B32."""
    tensors = list(tensors)
    ends = sorted(t[3] for t in tensors) + [size - start]
    out = set()
    for name, tid, ne, off in tensors:
        if tid != F8_ID or int(ne[0]) % 32:
            continue
        nxt = [e for e in ends if e > off]
        if not nxt:
            continue
        span = min(nxt) - off
        n = numel(ne)
        b32 = n // 32 * 33
        if b32 <= span < b32 + al and not (n <= span < n + al):
            out.add(name)
    return out
