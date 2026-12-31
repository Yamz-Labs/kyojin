"""C helpers built once with the host compiler and loaded with ctypes, torch-free (MLX hosts without torch included): `host_lib` builds and caches any of
them under ~/.cache/kyojin/<name>; `native_io` is the row reader (rowtable_io.c) of gguf_common.RowTable and rowtable.SsdRowTable, and the
index of its row cache."""
from __future__ import annotations

import ctypes
import hashlib
import os
import shutil
import subprocess
import threading

_BUILD = threading.RLock()
_NIO = [None, False]          # [ctypes lib or None, tried]


def host_lib(cache: list, src: str, flags: tuple, bind):
    """the library of the C file `src` (rebuilt when its text changes) with its signatures set by bind(lib), tried once per `cache` = [lib | None, tried];
    None when it cannot be built or loaded here: every caller has a path without it (speed only). A caller that comes while another loads it waits for it:
    told "none", a read-ahead thread stayed unmarked for its whole life and its reads went before the ones a pass waited for"""
    if not cache[1]:
        with _BUILD:
            if not cache[1]:
                _load(cache, src, flags, bind)
    return cache[0]


def _load(cache: list, src: str, flags: tuple, bind) -> None:
    name = os.path.splitext(os.path.basename(src))[0]
    try:
        with open(src, "rb") as f:
            tag = hashlib.sha1(f.read()).hexdigest()[:10]
        d = os.path.join(os.environ.get("XDG_CACHE_HOME") or os.path.join(os.path.expanduser("~"), ".cache"), "kyojin", name)
        so = os.path.join(d, f"lib{name}_{tag}.so")
        if not os.path.exists(so):
            os.makedirs(d, exist_ok=True)
            tmp = so + f".{os.getpid()}.tmp"
            subprocess.run([shutil.which("gcc") or "gcc", *flags, "-shared", "-fPIC", src, "-o", tmp, "-lm"], check=True, capture_output=True)
            os.replace(tmp, so)
        lib = ctypes.CDLL(so)
        bind(lib)
        cache[0] = lib
    except Exception:          # noqa: BLE001 - speed only
        cache[0] = None
    finally:
        cache[1] = True


def _bind(lib):
    I, L, P = ctypes.c_int, ctypes.c_int64, ctypes.c_void_p
    lib.rowtable_read.argtypes, lib.rowtable_read.restype = [I, L, P, L, L, P, I], I
    lib.rowtable_ahead.argtypes, lib.rowtable_ahead.restype = [I], None
    lib.rowtable_piece.argtypes, lib.rowtable_piece.restype = [L, I, I], L
    lib.rowtable_touch.argtypes, lib.rowtable_touch.restype = [I, P, L, L, I], I
    lib.rowtable_step_first.argtypes, lib.rowtable_step_first.restype = [I, L, P, L, L, P, P], L
    lib.rowtable_step_rest.argtypes, lib.rowtable_step_rest.restype = [I, L, P, L, L, P, P], I
    lib.rowcache_get.argtypes, lib.rowcache_get.restype = [P, P, P, P, P, P, L, P, L, P], None
    lib.rowcache_put.argtypes, lib.rowcache_put.restype = [P, P, P, P, P, P, L, L, P, L, P], None
    try:                                     # bulk_read (weight loading); an older cached .so without it still serves rowtable_read
        lib.bulk_read.argtypes, lib.bulk_read.restype = [I, I, L, P, P, P, P, I, L], I
    except AttributeError:
        pass


def native_io():
    """RowTable row reads in C threads (rowtable_io.c: one pread per distinct row, no GIL). None = the Python reader (also when gcc is missing)."""
    return host_lib(_NIO, os.path.join(os.path.dirname(os.path.abspath(__file__)), "rowtable_io.c"), ("-O2", "-pthread"), _bind)
