# SPDX-License-Identifier: MIT
"""Native in-tree ROCm (gfx1151 / RDNA3.5) Triton + HIP kernels for Kyojin V2."""
from __future__ import annotations

import ctypes

import torch

def so_path(lib_name: str, env_override: str = "", *, auto_build: bool = True) -> str:
    """Resolve a compiled native ROCm .so (one resolver for both vendors: kyojin_core.ext.build.lib_so_path)."""
    from kyojin_core.ext.build import lib_so_path
    return lib_so_path("rocm", lib_name, env_override, auto_build=auto_build)


_CTYPE = {"P": ctypes.c_void_p, "I": ctypes.c_int, "L": ctypes.c_longlong, "F": ctypes.c_float}


def bind(lib, **entries: str):
    """argtypes of each entry from one letter per argument (P pointer / handle, I int, L int64, F float); every entry returns int -> lib"""
    for name, sig in entries.items():
        fn = getattr(lib, name)
        fn.argtypes, fn.restype = [_CTYPE[c] for c in sig], ctypes.c_int
    return lib


def launch(fn, *args, soft=()) -> int:
    """fn(*args, current stream), tensors passed by data_ptr; a nonzero return raises unless listed in `soft` -> the return code.
    Never `assert lib.launch(...) == 0`: python -O would drop the launch."""
    rc = fn(*[a.data_ptr() if torch.is_tensor(a) else a for a in args], torch.cuda.current_stream().cuda_stream)
    if rc and rc not in soft:
        raise RuntimeError(f"{getattr(fn, '__name__', 'launch')}: {rc}")
    return rc


def sized_lib(lib_name: str, env: str, size_fn: str, sizes: dict, order, so=None):
    """the library of ext/build.SIZED_LIBS compiled for `sizes`, loaded; `size_fn(i)` of it = the size order[i] it was built for (an explicit .so, or the one
    `env` names, may be another build: ValueError)"""
    from kyojin_core.ext.build import LIB_TARGETS, lib_so_path
    lib = ctypes.CDLL(so or lib_so_path(LIB_TARGETS[lib_name][0], lib_name, env, sizes=sizes))
    built = {k: getattr(lib, size_fn)(i) for i, k in enumerate(order)}
    if built != dict(sizes):
        raise ValueError(f"{lib_name}: built for {built}, asked for {dict(sizes)}")
    return lib


def cached_lib(cache: list, name: str, bind, env: str = "", label: str = ""):
    """an in-tree HIP .so with its ctypes signatures (`bind(lib)`), built on demand, cached in `cache`; None off ROCm, or when it cannot be
    built / loaded / bound here (not gfx11, no hipcc; bind raises on a stale library); `label` = say why once"""
    if not cache:
        lib, why = None, "no ROCm device"
        if getattr(torch.version, "hip", None):
            try:
                lib = ctypes.CDLL(so_path(name, env))
                bind(lib)
            except (OSError, ValueError, RuntimeError, ImportError, AttributeError) as e:     # AttributeError: an older library without an entry point
                lib, why = None, f"library unavailable ({type(e).__name__}: {str(e)[:160]})"
        if lib is None and label:
            print(f"[kyojin] {label}: Triton path ({why})", flush=True)
        cache.append(lib)
    return cache[0]
