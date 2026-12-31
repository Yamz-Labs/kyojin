"""Weights must exist ONCE in host memory: a mapped shard that is copied to anonymous memory (Mac / unified memory) keeps its file pages in the page cache next to the copy.

  read_nocache(path, off, n)   owned bytes read with no page-cache residency on macOS (F_NOCACHE pread) and, on Linux, dropped right after (POSIX_FADV_DONTNEED)
  file_resident_bytes(paths)   how much of the files sits in the page cache now (mincore on a read-only mapping; touches nothing)
  rss_bytes()                  resident set size of this process
  check_load(paths)            after a load: (rss + file cache) / pack size must be <= 1.1. Logs a line.
Switch: KYOJIN_LOAD_NOCACHE=1 forces the pread path, =0 keeps the zero-copy mmap view; default = on for macOS (no way to drop mapped pages there) and for builds whose caps say load_nocache (unified-memory
ROCm iGPU), off elsewhere."""
from __future__ import annotations

import ctypes
import ctypes.util
import mmap
import os
import sys

import numpy as np

_CHUNK = 64 << 20


PACK_BYTES = 0                                                     # bytes of the pack files of the last load check (0 = unknown)
PACK_DEVICE_BYTES = 0                                              # ... minus the SSD-resident row tables

def nocache_default() -> bool:
    v = os.environ.get("KYOJIN_LOAD_NOCACHE")
    if v is not None:
        return v == "1"
    if sys.platform == "darwin":
        return True
    try:                                                               # unified-memory accelerators (caps.load_nocache): no mapped shard next to the device copy
        from kyojin_core.backends import caps
        return caps.current().load_nocache
    except Exception:                                                  # noqa: BLE001 - no torch: plain mmap view
        return False


def open_nocache(path: str, nocache: bool = True) -> int:
    """read-only fd of `path`; with `nocache` its reads bypass the page cache where the OS has F_NOCACHE (macOS). The one opener of every weight reader."""
    fd = os.open(path, os.O_RDONLY)
    if nocache and sys.platform == "darwin":
        try:
            import fcntl
            fcntl.fcntl(fd, getattr(fcntl, "F_NOCACHE", 48), 1)
        except (ImportError, OSError):
            pass
    return fd


def read_nocache(path: str, off: int, out: np.ndarray) -> np.ndarray:
    """fill `out` (a C-contiguous uint8 array) from path[off:off+out.nbytes]; the file pages are not left in the cache"""
    fd = open_nocache(path)
    try:
        mv = memoryview(out.reshape(-1))
        got, n = 0, out.nbytes
        while got < n:
            k = os.preadv(fd, [mv[got:got + _CHUNK]], off + got)
            if k <= 0:
                raise OSError(f"{path}: short read at {off + got} (wanted {n - got} more bytes)")
            got += k
        if hasattr(os, "posix_fadvise"):
            os.posix_fadvise(fd, off, n, os.POSIX_FADV_DONTNEED)
    finally:
        os.close(fd)
    return out


def file_resident_bytes(paths) -> int:
    libc = ctypes.CDLL(ctypes.util.find_library("c"), use_errno=True)
    libc.mincore.argtypes = [ctypes.c_void_p, ctypes.c_size_t, ctypes.c_void_p]
    tot, pg = 0, mmap.PAGESIZE
    for p in paths:
        sz = os.path.getsize(p)
        if not sz:
            continue
        fd = os.open(p, os.O_RDONLY)
        try:
            m = mmap.mmap(fd, 0, access=mmap.ACCESS_READ)
            a = np.frombuffer(m, dtype=np.uint8)
            vec = (ctypes.c_char * ((sz + pg - 1) // pg))()
            if libc.mincore(ctypes.c_void_p(a.ctypes.data), ctypes.c_size_t(sz), vec) == 0:
                tot += int(np.count_nonzero(np.frombuffer(vec, np.uint8) & 1)) * pg
            del a
            m.close()
        finally:
            os.close(fd)
    return min(tot, sum(os.path.getsize(p) for p in paths))


def rss_bytes() -> int:
    try:
        with open("/proc/self/statm") as f:
            return int(f.read().split()[1]) * mmap.PAGESIZE
    except OSError:
        import subprocess
        out = subprocess.run(["ps", "-o", "rss=", "-p", str(os.getpid())], capture_output=True, text=True).stdout.strip()
        return int(out) * 1024 if out else 0


def shard_paths(paths) -> list:
    """a split GGUF is opened through its first shard: the other shards of the set count in the pack size too"""
    import re
    out = []
    for p in paths:
        out.append(p)
        m = re.match(r"^(.*)-00001-of-(\d{5})\.gguf$", p)
        if m:
            out += [f"{m.group(1)}-{i:05d}-of-{m.group(2)}.gguf" for i in range(2, int(m.group(2)) + 1) if os.path.isfile(f"{m.group(1)}-{i:05d}-of-{m.group(2)}.gguf")]
    return list(dict.fromkeys(out))


def set_pack(paths, ws=None) -> int:
    """record the pack size and its device-bound part (minus SSD row tables: the ones the source `ws` flags, and the GGUF ones by name); the expert-host
    planner and the KV fit read PACK_DEVICE_BYTES"""
    global PACK_BYTES, PACK_DEVICE_BYTES
    paths = shard_paths([p for p in paths if os.path.isfile(p)])
    size = sum(os.path.getsize(p) for p in paths)
    PACK_BYTES = PACK_DEVICE_BYTES = int(size)
    try:                                                               # SSD row tables (per-layer / n-gram embeddings) never reach the device
        from kyojin_core.weights import ggml
        from kyojin_core.weights.gguf import GgufFile
        rows = {}
        for p_ in paths:
            m_ = ggml.SHARD_RE.match(os.path.basename(p_))
            if not p_.endswith(".gguf") or (m_ and int(m_.group(2)) != 1):
                continue                                               # a later shard: the first one opens it and lists its tensors
            g_ = GgufFile(p_, header_only=True)
            rows.update({n_: t_.nbytes for n_, t_ in g_.tensors.items() if n_ in ("per_layer_token_embd.weight", "engram.table.weight")})
        flagged = {}                                                   # one entry per place in the files: two names of a table count once
        for t_ in (ws.get(n_) for n_ in getattr(ws, "ssd_tables", list)()):
            if t_.native not in rows:
                flagged[t_.loc] = int(t_.nbytes)
        PACK_DEVICE_BYTES = max(0, int(size) - sum(rows.values()) - sum(flagged.values()))
    except Exception as e:                                             # noqa: BLE001  the planner then sees the whole pack: say so
        print(f"[residency] row tables not subtracted from the device pack ({type(e).__name__}: {e})", flush=True)
    return int(size)


def device_bytes(ws, names, on_disk=()) -> int:
    """stored bytes of the tensors `names` of a weight source, each file range once (two names of one tensor), without the row tables read by row: `on_disk` and
    the ones the source flags"""
    key = lambda t: t.loc or getattr(t, "native", None)                 # two names of one tensor share its place in the file, or its name there
    skip, seen, tot = {key(ws.get(n)) for n in on_disk if n in ws} - {None}, set(), 0
    for n in on_disk:                                                    # a table made of several stored tensors: each part's place in the files
        skip |= {(path, off) for _, path, off in (getattr(ws.get(n), "meta", None) or {}).get("row_shards", ())} if n in ws else set()
    for n in names:
        if n not in ws:                                                  # a derived name: its bytes are counted under the stored ones
            continue
        t = ws.get(n)
        k = key(t)
        if n in on_disk or getattr(t, "ssd", False) or (k is not None and (k in skip or k in seen)):
            continue
        seen.add(k)
        tot += int(t.nbytes)
    return tot


def check_load(paths, log=print, ws=None) -> dict:
    """after the weights are loaded: host RSS + page-cache residency of the pack files vs the pack size"""
    paths = [p for p in paths if os.path.isfile(p)]
    if not paths:
        return {}
    size = set_pack(paths, ws)
    paths = shard_paths(paths)
    rss, cache = rss_bytes(), file_resident_bytes(paths)
    ratio = (rss + cache) / max(size, 1)
    lim = 1.1
    res = {"pack_gb": size / 1e9, "rss_gb": rss / 1e9, "file_cache_gb": cache / 1e9, "ratio": ratio, "limit": lim, "ok": ratio <= lim}
    log(f"load residency: pack {size / 1e9:.1f} GB, rss {rss / 1e9:.1f} GB + page cache {cache / 1e9:.1f} GB = {ratio:.2f} x pack (limit {lim}) {'ok' if res['ok'] else 'OVER: weights are held twice'}")
    return res
