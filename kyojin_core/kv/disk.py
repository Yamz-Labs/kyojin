"""Backend-agnostic on-disk helpers for the KV disk cache: safetensors-layout file I/O and small filesystem primitives."""
from __future__ import annotations

import json
import os
import struct
import time
import uuid
import zlib

import numpy as np
from kyojin_core.engine.kv_budget import GIB

TMP = ".partial"


def _mtime(p: str) -> float:
    try:
        return os.stat(p).st_mtime
    except OSError:
        return 0.0


def _fsync_dir(d: str) -> None:
    try:
        fd = os.open(d, os.O_RDONLY)
    except OSError:
        return
    try:
        os.fsync(fd)
    except OSError:
        pass
    finally:
        os.close(fd)


def _unlink(p: str) -> None:
    try:
        os.unlink(p)
    except OSError:
        pass


def _touch(p: str) -> None:
    try:
        now = time.time()
        os.utime(p, (now, now))
    except OSError:
        pass


def write_file(path: str, blobs: list, head: dict) -> int:
    """safetensors layout (8-byte header length, JSON header, data); written to a temporary name, fsynced, renamed. Returns the file size."""
    hdr, off, crc = {}, 0, 0
    for name, raw in blobs:
        hdr[name] = {"dtype": "U8", "shape": [int(raw.size)], "data_offsets": [off, off + int(raw.size)]}
        off += int(raw.size)
        crc = zlib.crc32(memoryview(raw), crc)
    head = {**head, "crc": crc, "data_bytes": off}
    hdr["__metadata__"] = {"kyojin_kv": json.dumps(head, separators=(",", ":"))}
    hb = json.dumps(hdr, separators=(",", ":")).encode()
    hb += b" " * (-len(hb) % 8)
    d = os.path.dirname(path) or "."
    tmp = os.path.join(d, f".{uuid.uuid4().hex}{TMP}")
    try:
        with os.fdopen(os.open(tmp, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600), "wb") as f:      # a conversation: for its owner only
            f.write(struct.pack("<Q", len(hb)))
            f.write(hb)
            for _, raw in blobs:
                f.write(memoryview(raw))
            f.flush()
            os.fsync(f.fileno())                                       # data on the device before the rename: a power cut never leaves a named torn file
        os.replace(tmp, path)
        _fsync_dir(d)                                                  # the rename itself is durable
    except BaseException:
        try:
            os.unlink(tmp)
        except OSError:
            pass
        raise
    return 8 + len(hb) + off


def read_header(path: str):
    """(kyojin head, {tensor name: header entry}, data start offset) without reading the data"""
    with open(path, "rb") as f:
        raw = f.read(8)
        if len(raw) < 8:
            raise ValueError("truncated file")
        n = struct.unpack("<Q", raw)[0]
        if n > GIB:
            raise ValueError("header too large")
        hb = f.read(n)
    if len(hb) != n:
        raise ValueError("truncated header")
    h = json.loads(hb)
    head = json.loads(h.pop("__metadata__")["kyojin_kv"])
    return head, h, 8 + n


def read_file(path: str, check_crc: bool = True):
    """(head, {name: flat uint8 array}); ValueError on a torn / corrupt file"""
    with open(path, "rb") as f:
        buf = f.read()
    if len(buf) < 8:
        raise ValueError("truncated file")
    n = struct.unpack("<Q", buf[:8])[0]
    if n > len(buf) - 8:
        raise ValueError("truncated header")
    hdr = json.loads(buf[8:8 + n])
    head = json.loads(hdr.pop("__metadata__")["kyojin_kv"])
    base = 8 + n
    if base + int(head.get("data_bytes", -1)) != len(buf):
        raise ValueError(f"size {len(buf)} != header {base + int(head.get('data_bytes', -1))} (truncated?)")
    arr = np.frombuffer(buf, dtype=np.uint8)
    blobs, crc = {}, 0
    for name, ent in sorted(hdr.items(), key=lambda kv: kv[1]["data_offsets"][0]):
        a, b = ent["data_offsets"]
        blobs[name] = arr[base + a:base + b]
        if check_crc:
            crc = zlib.crc32(memoryview(blobs[name]), crc)
    if check_crc and crc != head.get("crc"):
        raise ValueError("crc mismatch")
    return head, blobs
