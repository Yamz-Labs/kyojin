"""Kernel-module loader: the in-tree native package first, else the external one (refused under --native-only, recorded as external)."""
import importlib
import os
import sys

from kyojin_core import identity


def load_kernel(mod: str, *, native: str, external: str, path: str | None = None):
    try:
        return importlib.import_module(native + "." + mod)
    except ModuleNotFoundError as exc:
        parts = native.split(".") + [mod]
        if exc.name not in {".".join(parts[:i]) for i in range(2, len(parts) + 1)}:
            raise
    src = path or external
    identity.check_native_only(external, src)
    if path and path not in sys.path:
        sys.path.insert(0, path)
    m = importlib.import_module(external + "." + mod)
    identity.record_external(external, getattr(m, "__file__", src) or src)
    return m


def built(cache: dict, key, make):
    """make() once per key, kept in cache"""
    k = cache.get(key)
    if k is None:
        k = cache[key] = make()
    return k


def load_mlx_kernel(mod: str):
    """Metal kernel module `mod`: the in-tree ext.mlx package first, else the external kyojin_mlx (from $KYOJIN_MLX_PATH)."""
    return load_kernel(mod, native="kyojin_core.ext.mlx", external="kyojin_mlx", path=os.environ.get("KYOJIN_MLX_PATH"))
