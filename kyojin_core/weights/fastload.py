"""Fast weight load, shared by every model family (the loaders only CALL these helpers).

  * threaded multi-tensor reads (KYOJIN_LOAD_THREADS, default 8), mmap -> device copy with no host clone, device-side dtype widening (stored bf16 / f16 / f32
    goes up in its stored width and is widened THERE, exact). Array leaves come from an OpTable `o` (graph/ops.py)
  * persistent Triton cache dir (`ensure_triton_cache`): one per-user dir, set once at kernel import / server start
"""
from __future__ import annotations

from kyojin_core import settings
from kyojin_core._meminfo import read_meminfo
import os
import threading
import warnings

import numpy as np


def load_workers() -> int:
    return max(1, settings.get("KYOJIN_LOAD_THREADS"))


def ensure_triton_cache() -> str | None:
    """Triton keys its cache by kernel source + compiler, not by tree path: one stable per-user dir survives tree swaps and job workdirs.
    An explicit TRITON_CACHE_DIR wins. Idempotent."""
    d = os.environ.setdefault("TRITON_CACHE_DIR", os.path.join(os.environ.get("XDG_CACHE_HOME") or os.path.expanduser("~/.cache"), "kyojin", "triton"))
    try:
        os.makedirs(d, exist_ok=True)
    except OSError:
        pass
    return d


def is_cpu(device) -> bool:
    return str(device) == "cpu"


def _mem_pressure() -> bool:
    """host RAM nearly used up (MemFree < 10 % of total + 4 GB; Linux). Page cache counts as used, so a big pack that fits stays cached while there is room."""
    m = read_meminfo()
    if "MemFree" not in m or "MemTotal" not in m:
        return True                                     # unknown (macOS ...): keep the old behaviour, drop
    return m["MemFree"] < 0.10 * m["MemTotal"] + (4 << 30)


def drop_cache(path):
    """tell the kernel the page cache of a shard is no longer needed (a 100 GB pack must not sit in host RAM next to its device copy) - ONLY under memory pressure:
    dropping it while RAM is free made the Strix ERNIE load read every byte 2.7x from disk (read_bytes 280 GB for a 102 GB pack, 176 s first forward).
    Drops only when _mem_pressure()."""
    if not _mem_pressure():
        return
    try:
        fd = os.open(path, os.O_RDONLY)
        try:
            os.posix_fadvise(fd, 0, 0, os.POSIX_FADV_DONTNEED)
        finally:
            os.close(fd)
    except (AttributeError, OSError):
        pass


_HDRS = {}
_HDR_LOCK = threading.Lock()


def _st_header(path):
    """safetensors header of a shard, parsed once: ({key: (dtype, shape, start, end)}, data base offset)"""
    h = _HDRS.get(path)
    if h is None:
        import json
        import struct
        with open(path, "rb") as f:
            n = struct.unpack("<Q", f.read(8))[0]
            hdr = json.loads(f.read(n))
        h = ({k: (v["dtype"], v["shape"], v["data_offsets"][0], v["data_offsets"][1]) for k, v in hdr.items() if k != "__metadata__"}, 8 + n)
        with _HDR_LOCK:
            _HDRS[path] = h
    return h


# threads reading the EXL3 expert parts of one layer on the MLX load path. The ERNIE loader issues ~12K preads of ~0.4 MB per layer; at queue
# depth 1 an external SSD gives 1.3 GB/s, 8 threads 2.9 GB/s. Mac gate (served ERNIE pack, A/B/A): ready 172.3 / 88.7 / 172.3 s, 1K greedy md5
# identical, peak 108.48 GB in all three
MLX_READ_THREADS = 8


def pread_exact(path, offset: int, mv: memoryview, what: str = "") -> None:
    """fill `mv` from `path` at `offset` with large sequential preads (1 GiB per call)"""
    fd = os.open(path, os.O_RDONLY)
    try:
        got = 0
        while got < len(mv):
            r = os.preadv(fd, [mv[got:got + (1 << 30)]], offset + got)
            if r <= 0:
                raise OSError(f"{path}: short read of {what} at {got} / {len(mv)}")
            got += r
    finally:
        os.close(fd)


def read_groups(root, key_to_shard, groups, one, workers=None) -> list:
    """groups: list of lists of tensor keys (e.g. the parts of one linear) -> [{key: one(shard path, key, handles)}], same order.
    Threaded when there are several groups; `handles` is a per-thread dict for open shard handles. The shards' page cache is dropped after."""
    from concurrent.futures import ThreadPoolExecutor
    used, lock, tl = set(), threading.Lock(), threading.local()

    def job(keys):
        hs, out = tl.__dict__.setdefault("h", {}), {}
        for k in keys:
            path = os.path.join(root, key_to_shard[k])
            with lock:
                used.add(path)
            out[k] = one(path, k, hs)
        return out

    if len(groups) > 1:
        with ThreadPoolExecutor(max_workers=workers or load_workers()) as ex:
            res = list(ex.map(job, groups))
    else:
        res = [job(g) for g in groups]
    for path in used:
        drop_cache(path)
    return res


def map_ordered(fn, items, workers, window=None):
    """fn(x) for x in items on `workers` threads, yielded in input order (a generator). At most `window` (default 4 x workers) results
    are in flight or waiting for the consumer, so the host buffers of a read stay bounded (ThreadPoolExecutor.map would submit every
    item at once: a whole ERNIE layer, ~2 GB, before the first one is consumed)"""
    from collections import deque
    from concurrent.futures import ThreadPoolExecutor
    workers = max(1, int(workers))
    window = max(1, int(window or 4 * workers))
    with ThreadPoolExecutor(max_workers=workers, thread_name_prefix="kyojin-read") as ex:
        q = deque()
        for x in items:
            q.append(ex.submit(fn, x))
            if len(q) >= window:
                yield q.popleft().result()
        while q:
            yield q.popleft().result()


# ---- host -> device over an OpTable -----------------------------------------------------------------------------------------------

_FMT_DTYPE = {"f32": "float32", "f16": "float16", "bf16": "bfloat16", "f64": "float64", "i64": "int64", "i32": "int32",
              "i16": "int16", "i8": "int8", "u8": "uint8"}
_ST_DTYPE = {**{k.upper(): v for k, v in _FMT_DTYPE.items()}, "F8_E4M3": "float8_e4m3fn", "BOOL": "bool"}
_TL = threading.local()


def to_device(o, t, device):
    """array (possibly an mmap view) -> `device`. CPU target: an owned copy (never a view of a mapped shard). Other devices: the copy to the device
    is the only copy."""
    return o.own_copy(t) if is_cpu(device) else o.to(t, device)


def widen(o, t, dtype):
    """stored-width array -> f32 -> `dtype`, contiguous. On the device `t` already lives on (upload first, widen there); f32 is exact for bf16 / f16 / f32."""
    return o.contiguous(o.cast(o.cast(t, "float32"), dtype))


def _pinned(o, nbytes):
    """this thread's reusable pinned host buffer (grown on demand): H2D from pinned memory is a DMA that runs in parallel across threads, a copy from pageable memory is staged and serialised by the runtime"""
    b = getattr(_TL, "pin", None)
    if b is None or len(b) < nbytes:
        _TL.pin = b = o.host_bytes(max(nbytes, 1 << 20) * 5 // 4, pin=True)
    return b


def read_tensor(o, path, key, pin=False):
    """one safetensors tensor read with a single large sequential pread into an owned host buffer (no mmap page faults: on the Strix APU the faulting copy read the pack 2.4x
    from disk at 1.2 cores). pin=True: into this thread's pinned buffer (a VIEW, valid until this thread reads again: copy it to the device first). None when the dtype is not plain."""
    header, base = _st_header(path)
    name, shape, a, b = header[key]
    dt = _ST_DTYPE.get(name)
    if dt is None:
        return None
    n = b - a
    buf = _pinned(o, n)[:n] if pin and n else o.host_bytes(n)
    pread_exact(path, base + a, memoryview(o.host(buf)), key)
    return o.view(buf, dt).reshape(shape)


def read_tensor_groups(o, root, key_to_shard, groups, device="cpu", workers=None) -> list:
    """`read_groups` into arrays: one pread per tensor (one safe_open handle per thread and shard for other dtypes) -> device"""
    from safetensors import safe_open

    def one(path, key, hs):
        pin = not is_cpu(device) and o.can_pin()
        t = read_tensor(o, path, key, pin=pin)
        if t is None:
            if path not in hs:
                hs[path] = safe_open(path, "pt")
            return to_device(o, hs[path].get_tensor(key), device)
        return o.to(t, device) if pin else to_device(o, t, device)   # pinned view: copied to the device before this thread reads again

    return read_groups(root, key_to_shard, groups, one, workers)


def read_weight(o, t, device="cpu"):
    """weights.Tensor (stored bytes, mmap view) -> array of its stored dtype and shape on `device`"""
    dt = _FMT_DTYPE.get(t.fmt)
    if dt is None:
        raise NotImplementedError(f"tensor_torch: format {t.fmt}")
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")                              # read-only mmap: torch warns about non-writable buffers; we never write
        raw = o.put(np.ascontiguousarray(t.view()).reshape(-1))
    return o.view(to_device(o, raw, device), dt).reshape(tuple(t.shape))


def read_many(o, tensors, device="cpu", workers=None) -> list:
    """list of weights.Tensor -> list of arrays (stored dtype) on device, same order; threaded (mmap pages fault in parallel)"""
    from concurrent.futures import ThreadPoolExecutor
    if len(tensors) > 1:
        with ThreadPoolExecutor(max_workers=workers or load_workers()) as ex:
            return list(ex.map(lambda t: read_weight(o, t, device), tensors))
    return [read_weight(o, t, device) for t in tensors]
