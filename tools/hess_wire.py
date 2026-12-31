"""Lossless wire format of the Cholesky-ready LDLQ factor L (lower triangle, f32) shipped to the split workers.

  encode(Ltri) -> bytes ; decode(bytes) -> np array BIT-IDENTICAL to the input (1-D tri vector or 2-D square, f32).
  - byte-plane shuffle (all byte 3 of every float, then byte 2, ...): sign/exponent planes become highly compressible,
  - then a codec: zstd (module `zstandard`, if importable), zlib level 1 (stdlib, always there) or none,
  - an f32 factor whose every value is exactly an f16 value goes as f16 (checked, so still lossless),
  - the blob is content addressed (digest()), so units / K groups with the same factor upload it once.
Nothing here recomputes L: H -> L stays on the Mac (a worker-side Cholesky is not bit-identical to the MLX one, so it is NOT used).
"""
import hashlib, struct, zlib
import numpy as np

try:
    import zstandard as _zs
except Exception:                                                            # worker / Mac without the module: zlib only
    _zs = None

MAGIC = b"HZ1"
CODECS = {0: "none", 1: "zlib", 2: "zstd"}


def have_zstd():
    return _zs is not None


def digest(arr):
    a = np.ascontiguousarray(arr, dtype=np.float32)
    return hashlib.blake2b(a.tobytes(), digest_size=12).hexdigest() + ("t" if a.ndim == 1 else "s")


def _shuffle(a):
    return np.ascontiguousarray(a.view(np.uint8).reshape(-1, a.itemsize).T).tobytes()


def _unshuffle(b, dt, n):
    sz = np.dtype(dt).itemsize
    return np.ascontiguousarray(np.frombuffer(b, np.uint8).reshape(sz, n).T).view(dt).reshape(n)


def pick_codec(name="auto"):
    if name == "auto":
        return 2 if _zs is not None else 1
    return {"none": 0, "zlib": 1, "zstd": 2}[name]


def encode(L, codec="auto", level=None):
    L = np.ascontiguousarray(L, dtype=np.float32)
    shape = L.shape; flat = L.reshape(-1)
    h = flat.astype(np.float16)
    half = bool(np.array_equal(h.astype(np.float32).view(np.uint32), flat.view(np.uint32)))   # bit-exact (NaN payloads / -0 included)
    src = h if half else flat
    c = pick_codec(codec)
    raw = _shuffle(src)
    if c == 2:
        body = _zs.ZstdCompressor(level=level or 3).compress(raw)
    elif c == 1:
        body = zlib.compress(raw, level or 1)
    else:
        body = raw
    return MAGIC + struct.pack("<BBBI", c, int(half), len(shape), 0) + struct.pack(f"<{len(shape)}Q", *shape) + body


def decode(buf):
    buf = bytes(buf)
    assert buf[:3] == MAGIC, "not an HZ1 blob"
    c, half, nd, _ = struct.unpack("<BBBI", buf[3:10])
    shape = struct.unpack(f"<{nd}Q", buf[10:10 + 8 * nd]); body = buf[10 + 8 * nd:]
    n = int(np.prod(shape, dtype=np.int64))
    if c == 2:
        if _zs is None:
            raise RuntimeError("blob is zstd but the `zstandard` module is missing here (pip install zstandard, or encode with codec=zlib)")
        raw = _zs.ZstdDecompressor().decompress(body, max_output_size=n * 4)
    elif c == 1:
        raw = zlib.decompress(body)
    else:
        raw = body
    a = _unshuffle(raw, np.float16 if half else np.float32, n)
    return (a.astype(np.float32) if half else a).reshape(shape)


def write_blob(path, L, codec="auto"):
    """Atomic write; returns bytes written."""
    import os
    b = encode(L, codec); tmp = os.path.join(os.path.dirname(path), "." + os.path.basename(path) + ".tmp")
    with open(tmp, "wb") as f:
        f.write(b)
    os.replace(tmp, path)
    return len(b)


def read_blob(path):
    with open(path, "rb") as f:
        return decode(f.read())
