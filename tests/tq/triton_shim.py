"""Minimal numpy emulation of the Triton subset the kernels of kyojin_core/backends use, so the REAL kernel source (masks, index math, loops, partial layout) runs on a CPU box.
Not a Triton interpreter: it checks the kernel logic, not compilation, layouts or tl.dot hardware paths."""
from __future__ import annotations

import inspect
import sys
import types

import numpy as np
import torch


class TA(np.ndarray):
    def to(self, dt, bitcast=False):
        a = np.asarray(self)
        if bitcast:                                               # reinterpret the bits (same width), as tl's bitcast
            return a.view(dt).view(TA)
        return a.astype(dt).view(TA)


def _ta(x):
    return np.asarray(x).view(TA)


class Ptr:
    def __init__(self, t):
        t = t.float() if t.dtype == torch.bfloat16 else t          # bf16 is read-only here: loaded as its exact fp32 value
        self.t = t.contiguous()
        self.flat = (self.t.view(torch.int32) if t.dtype == torch.uint32 else self.t).reshape(-1).numpy()
        self.dtype = types.SimpleNamespace(element_ty=self.flat.dtype)

    def __add__(self, off):
        return PtrA(self.flat, _ta(off))
    __radd__ = __add__


class PtrA:
    def __init__(self, flat, off):
        self.flat, self.off = flat, off

    def __add__(self, o):
        return PtrA(self.flat, self.off + o)
    __radd__ = __add__


class _tl(types.ModuleType):
    int32, int64, float32, float16, int16, uint32, uint16 = np.int32, np.int64, np.float32, np.float16, np.int16, np.uint32, np.uint16
    constexpr = int

    def __init__(self):
        super().__init__("triton.language")
        self.pid = (0, 0, 0)

    def program_id(self, a):
        return _ta(np.int32(self.pid[a]))

    def arange(self, a, b):
        return _ta(np.arange(a, b, dtype=np.int32))

    def load(self, p, mask=None, other=0):
        off = np.asarray(getattr(p, "off", 0))                  # a bare pointer argument: offset 0
        if mask is None:
            return _ta(p.flat[off])
        mask = np.broadcast_to(mask, off.shape)
        safe = np.where(mask, off, 0)
        assert (off[mask] >= 0).all() and (off[mask] < p.flat.size).all(), "out of bounds load"
        v = p.flat[safe]
        return _ta(np.where(mask, v, np.asarray(other).astype(v.dtype)))

    def store(self, p, v, mask=None):
        off = np.asarray(getattr(p, "off", 0))                  # a bare pointer argument: offset 0
        v = np.broadcast_to(np.asarray(v), off.shape)
        mask = np.ones(off.shape, bool) if mask is None else np.broadcast_to(mask, off.shape)
        assert (off[mask] >= 0).all() and (off[mask] < p.flat.size).all(), "out of bounds store"
        p.flat[off[mask]] = v[mask].astype(p.flat.dtype)

    def full(self, shape, v, dt):
        return _ta(np.full(shape, v, dt))

    def zeros(self, shape, dtype):
        return _ta(np.zeros(shape, dtype))

    def where(self, c, a, b):
        return _ta(np.where(c, a, b))

    def dot(self, a, b, acc=None, input_precision=None):
        r = np.asarray(a).astype(np.float32) @ np.asarray(b).astype(np.float32)
        return _ta(r if acc is None else np.asarray(acc) + r)

    static_range = staticmethod(range)

    def range(self, a, b=None, c=1, num_stages=None):                # tl.range: a runtime-bound loop (bounds may be loaded scalars)
        import builtins
        return builtins.range(int(a), int(b), int(c)) if b is not None else builtins.range(int(a))

    def cdiv(self, a, b):
        return -(-int(a) // int(b))

    def minimum(self, a, b):
        return _ta(np.minimum(a, b))

    def min(self, a, ax):
        return _ta(np.min(a, ax))

    def reshape(self, a, shape):
        return _ta(np.asarray(a).reshape(shape))

    def trans(self, a):
        return _ta(np.asarray(a).T)

    def exp2(self, a):
        return _ta(np.exp2(np.asarray(a, dtype=np.float32)))

    def maximum(self, a, b):
        return _ta(np.maximum(a, b))

    def max(self, a, ax=None, axis=None):
        return _ta(np.max(a, axis if axis is not None else ax))

    def exp(self, a):
        return _ta(np.exp(np.asarray(a, dtype=np.float32)))

    def abs(self, a):
        return _ta(np.abs(a))

    def sum(self, a, ax=None, axis=None):
        ax = axis if axis is not None else ax
        return _ta(np.sum(a, ax, dtype=np.float32))


tl = _tl()


class _Jit:
    def __init__(self, fn):
        self.fn, self.sig = fn, inspect.signature(fn)

    def __call__(self, *a, **k):
        return self.fn(*a, **k)

    def __getitem__(self, grid):
        grid = tuple(grid) + (1,) * (3 - len(grid))

        def launch(*a, num_warps=4, num_stages=None, enable_fp_fusion=True, **k):
            bound = self.sig.bind(*a, **k).arguments
            args = {n: Ptr(v) if torch.is_tensor(v) else v for n, v in bound.items()}
            for x in range(grid[0]):
                for y in range(grid[1]):
                    for z in range(grid[2]):
                        tl.pid = (x, y, z)
                        self.fn(**args)
        return launch


def load_module(name):
    """import kyojin_core.backends.<name> (a Triton-only module) with the shim as `triton`, fresh, then restore sys.modules"""
    import importlib
    tr = types.ModuleType("triton")
    tr.jit = _Jit
    tr.language = tl
    tr.next_power_of_2 = lambda n: 1 << (int(n) - 1).bit_length()
    tr.cdiv = lambda a, b: -(-int(a) // int(b))
    full = "kyojin_core.backends." + name
    keys = ("triton", "triton.language", full, "kyojin_core.backends.triton_attn_rows",     # loaded by name or imported by the module under test
            "kyojin_core.backends.triton_seg_prefill",                                     # imported by triton_attn_rows
            "kyojin_core.backends.triton_row_ops",                                         # the jit row library both use
            "kyojin_core.backends.moe_common")                                             # shared jit helpers of the moe modules
    old = {k: sys.modules.get(k) for k in keys}
    pkg = importlib.import_module("kyojin_core.backends")
    pkg_attrs = {k.rsplit(".", 1)[1]: getattr(pkg, k.rsplit(".", 1)[1], None) for k in keys if k.startswith("kyojin_core.backends.")}
    sys.modules["triton"], sys.modules["triton.language"] = tr, tl
    sys.modules.pop(full, None)
    sys.modules.pop("kyojin_core.backends.triton_attn_rows", None)
    sys.modules.pop("kyojin_core.backends.triton_seg_prefill", None)
    sys.modules.pop("kyojin_core.backends.moe_common", None)
    sys.modules.pop("kyojin_core.backends.triton_row_ops", None)
    try:
        return importlib.import_module(full)
    finally:
        for a, v in pkg_attrs.items():                       # the import also bound the shimmed module as a package attribute: put the real one back
            if v is None:
                if hasattr(pkg, a):
                    delattr(pkg, a)
            else:
                setattr(pkg, a, v)
        for k, v in old.items():
            if v is None:
                sys.modules.pop(k, None)
            else:
                sys.modules[k] = v


# ---------------------------------------------------------------- shim binding on real-Triton hosts (shared by core + ernie55 tests)
import contextlib  # noqa: E402

SHIMMED_ROWS = ("triton_attn_rows", "triton_seg_prefill")


def is_shim(mod) -> bool:
    return getattr(getattr(mod, "triton", None), "__file__", None) is None     # the numpy shim's `triton` is a bare module without a file


@contextlib.contextmanager
def shim_rows():
    """triton_attn_rows + triton_seg_prefill over the numpy Triton shim WHATEVER triton is importable. On a host with real Triton the real
    modules are usually loaded already (attn_kernels imports them) and `from kyojin_core.backends import triton_seg_prefill` returns the
    package ATTRIBUTE before sys.modules: the shim triton_attn_rows then bound the real seg_prefill and handed CPU tensors to real Triton
    (rocm-apu ROCm: "Pointer argument cannot be accessed from Triton"). So the package attributes are removed for the load, the binding is
    checked, and both the attributes and sys.modules entries are restored afterwards."""
    import kyojin_core.backends as pkg
    full = {n: "kyojin_core.backends." + n for n in SHIMMED_ROWS}
    old_attr = {n: pkg.__dict__.get(n) for n in SHIMMED_ROWS}
    old_mod = {n: sys.modules.get(f) for n, f in full.items()}
    for n in SHIMMED_ROWS:
        pkg.__dict__.pop(n, None)
    try:
        m = load_module("triton_attn_rows")
        assert is_shim(m) and is_shim(m._seg_pf), "the shim triton_attn_rows must bind the shim triton_seg_prefill"
        yield m
    finally:
        for n in SHIMMED_ROWS:
            if old_attr[n] is None:
                pkg.__dict__.pop(n, None)
            else:
                setattr(pkg, n, old_attr[n])
            if old_mod[n] is None:
                sys.modules.pop(full[n], None)
            else:
                sys.modules[full[n]] = old_mod[n]
