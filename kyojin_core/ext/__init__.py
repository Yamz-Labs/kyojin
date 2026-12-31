# SPDX-License-Identifier: MIT
"""Unified native extension loader for `kyojin_core` (ROCm HIP & NVIDIA CUDA).

Loads the in-tree built `kyojin_ext` binary from `kyojin_core/ext/_build/{rocm|cuda}/`
(native=true, passes `--native-only`). Only falls back to an external `KYOJIN_SERVED_TREE`
`exllamav3_ext` when no in-tree build is present AND `KYOJIN_NATIVE_ONLY` is not set
(and records the external dependency in `kyojin_core.identity`).
"""
from __future__ import annotations

import glob
import importlib.machinery
import importlib.util
import os
import sys
import threading
from pathlib import Path

_LOCK = threading.Lock()
_EXT = None
_EXT_NATIVE = False
_EXT_DIR = Path(__file__).resolve().parent


def runtime_tag() -> str:
    try:
        import torch
        if getattr(torch.version, "hip", None):
            return "rocm"
    except ImportError:
        pass
    return "cuda"


def _find_native_so() -> str | None:
    env_so = os.environ.get("KYOJIN_EXT_SO")
    if env_so and os.path.isfile(env_so):
        return env_so
    tag = runtime_tag()
    suffixes = tuple(importlib.machinery.EXTENSION_SUFFIXES)
    for base in (_EXT_DIR / "_build" / tag, _EXT_DIR):
        for suf in suffixes:
            exact = base / f"kyojin_ext{suf}"
            if exact.is_file():
                return str(exact)
        cands = sorted(glob.glob(str(base / "kyojin_ext*.so")))
        if cands:
            return cands[0]
    return None


def has_native_ext() -> bool:
    return _find_native_so() is not None


def is_native() -> bool:
    return _EXT_NATIVE


def _load_so(path: str, mod_name: str = "kyojin_ext"):
    spec = importlib.util.spec_from_file_location(mod_name, path)
    if spec is None or spec.loader is None:
        raise ImportError(f"cannot load extension spec from {path}")
    mod = importlib.util.module_from_spec(spec)
    prev = sys.modules.get(mod_name)
    sys.modules[mod_name] = mod
    try:
        spec.loader.exec_module(mod)
    except BaseException:
        if prev is None:
            sys.modules.pop(mod_name, None)
        else:
            sys.modules[mod_name] = prev
        raise
    return mod


def served_tree() -> str:
    t = os.environ.get("KYOJIN_SERVED_TREE")
    if t:
        return t
    raise RuntimeError("no native kyojin_core.ext build and KYOJIN_SERVED_TREE is not set: build the extension (python -m kyojin_core.ext.build) or "
                       "point KYOJIN_SERVED_TREE at an external exllamav3 tree")


def load_served(cache: dict, label: str, native, external):
    """one served kernel namespace: `native()` over the in-tree build (kept in `cache`), else `external()` imported from KYOJIN_SERVED_TREE, which
    --native-only refuses (fail closed, before any CPU dequant fallback) and /health records under `label`"""
    if cache.get("native"):
        return cache["obj"]
    if has_native_ext():
        load_ext()
        cache.update(obj=native(), native=True)
        return cache["obj"]
    from kyojin_core import identity
    identity.check_native_only(label, "no in-tree kyojin_ext build: python -m kyojin_core.ext.build")
    tree = served_tree()
    if "obj" not in cache:
        if tree not in sys.path:
            sys.path.insert(0, tree)
        cache["obj"] = external()
    identity.record_external(label, tree)
    return cache["obj"]


def dec_moe_supported(need_beta: bool = False, device=None) -> bool:
    """True when the native extension provides `exl3_dec_moe` (and `act_beta` when SiTU is requested) on supported hardware."""
    from kyojin_core import identity
    if not has_native_ext():
        return False
    try:
        ext = load_ext()
        if runtime_tag() == "rocm":
            import torch
            from kyojin_core.graph.exl3_linear import wmma_family
            if wmma_family(ext, device or torch.device("cuda")) != 2:
                return False
        return hasattr(ext, "exl3_dec_moe") and (not need_beta or "act_beta" in (ext.exl3_dec_moe.__doc__ or ""))
    except identity.NativeOnlyError:
        raise
    except Exception:
        return False


def load_ext():
    """Return the compiled GPU kernel extension module (native in-tree `kyojin_ext` preferred)."""
    global _EXT, _EXT_NATIVE
    if _EXT is not None:
        return _EXT
    with _LOCK:
        if _EXT is not None:
            return _EXT
        so = _find_native_so()
        if so is not None:
            _EXT = _load_so(so, "kyojin_ext")
            _EXT_NATIVE = True
            apply_served_env()
            return _EXT
        # Fallback: legacy external KYOJIN_SERVED_TREE (blocked under KYOJIN_NATIVE_ONLY=1)
        from kyojin_core import identity

        env_tree = os.environ.get("KYOJIN_SERVED_TREE", "")
        identity.check_native_only("exllamav3_ext", env_tree)
        tree = served_tree()
        identity.check_native_only("exllamav3_ext", tree)
        if tree not in sys.path:
            sys.path.insert(0, tree)
        try:
            from exllamav3.ext import exllamav3_ext as ext  # type: ignore[import-not-found]
        except ImportError:
            import exllamav3_ext as ext  # type: ignore[import-not-found]
        identity.record_external("exllamav3_ext", tree)
        _EXT = ext
        _EXT_NATIVE = False
        return _EXT


# Launch-time knobs of the native ext (getenv per launch in exl3_moe_prefill.cu) that V1 served on ROCm and whose outputs are
# bitwise equal to the plain kernels; set on the first native load when the caller did not set them (=0 turns either off).
#   EXL3_MPW_GLUE=1: grouped MoE prefill gather / reduce with the top-k index chain fetched once per wave and the picks unrolled,
#     same per-element arithmetic and output bytes (V1 Flash-Next serve env).
#   EXL3_MPW2X=66: K 2 mul1 grouped MoE GEMM without register spill (224 vs 256 VGPR) + paired-lane decode (OPT 64 + 2, bit-exact,
#     guarded on size_n % 256 == 0 so tail-wave shapes keep mpw2's OPT 258 tail-wave skip). Other K / tile shapes keep mpw2.
SERVED_ENV = {"EXL3_MPW_GLUE": "1", "EXL3_MPW2X": "66"}


def apply_served_env(env=None, hip=None) -> dict:
    """set SERVED_ENV entries the caller did not set (ROCm builds only); returns what it set"""
    env = os.environ if env is None else env
    if hip is None:
        import torch
        hip = bool(getattr(torch.version, "hip", None))
    if not hip:
        return {}
    applied = {k: v for k, v in SERVED_ENV.items() if k not in env}
    env.update(applied)
    return applied


def reset_cache() -> None:
    """Clear cached extension reference (used in tests)."""
    global _EXT, _EXT_NATIVE
    with _LOCK:
        _EXT = None
        _EXT_NATIVE = False


_SERVED_LINEAR: dict = {}


def served_device(dev) -> bool:
    """tensors on `dev` have served kernels (CUDA and HIP both present as "cuda"); CPU tensors take the dense oracle"""
    return str(dev).startswith("cuda")


def strided_view_device(dev) -> bool:
    """`dev` can read a reduced draft head as a strided view of the full head's tiles (CUDA only)"""
    return served_device(dev) and runtime_tag() != "rocm"


def served_linear():
    """EXL3 linear class: native in-tree `kyojin_core.ext` first (`native=true`), else legacy `KYOJIN_SERVED_TREE`."""
    def native():
        from kyojin_core.ext.exl3_linear import LinearEXL3
        return LinearEXL3

    def external():
        from exllamav3.modules.quant.exl3 import LinearEXL3
        return LinearEXL3
    return load_served(_SERVED_LINEAR, "exllamav3_ext", native, external)
