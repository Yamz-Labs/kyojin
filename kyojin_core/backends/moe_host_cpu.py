"""Routed experts in pinned host memory computed on the CPU for decode / verify rows (CUDA): moe_host_cpu.c.

A layer whose experts did not all fit on the device keeps some in pinned host memory (foreign_quant_kernels._host_split / _spill_entry). The
device kernels read those over the PCIe link per token (zero-copy): the host share of the experts then sets the decode speed (~0.26 ms per
MiB on a gen4 x4 link). Here the device kernel runs the device experts only (host slots get weight 0 and a device pointer), and the host
ones run on the CPU, reading their bytes where they live: the rows, ids and weights are copied to pinned buffers, a host node
(cuLaunchHostFunc, recorded by a CUDA graph capture like any other node) runs the C kernel, and the result is copied back and added.
Same stream, so every step is ordered; nothing to synchronise from Python. None (the zero-copy path stays) when no host experts, no C
compiler, no libcuda, or a format the C kernel does not decode."""
from __future__ import annotations

import ctypes
import os

import torch

from kyojin_core.weights.native_io import host_lib

FMTS = {"q4_k": 0, "q5_k": 1, "q6_k": 2}
MAX_R, MAX_TOPK = 16, 32

_LIB = [None, False]
_CU = [None, False]


class Ctx(ctypes.Structure):
    _fields_ = [("R", ctypes.c_int32), ("topk", ctypes.c_int32), ("H", ctypes.c_int32), ("I", ctypes.c_int32), ("E", ctypes.c_int32),
                ("nthreads", ctypes.c_int32), ("clamp", ctypes.c_float),
                ("fmt_g", ctypes.c_int32), ("fmt_u", ctypes.c_int32), ("fmt_d", ctypes.c_int32),
                ("exb_g", ctypes.c_int64), ("exb_u", ctypes.c_int64), ("exb_d", ctypes.c_int64),
                ("row_g", ctypes.c_int64), ("row_u", ctypes.c_int64), ("row_d", ctypes.c_int64),
                ("x", ctypes.c_void_p), ("sel", ctypes.c_void_p), ("w", ctypes.c_void_p), ("y", ctypes.c_void_p), ("h", ctypes.c_void_p),
                ("slot", ctypes.c_void_p), ("g", ctypes.c_void_p), ("u", ctypes.c_void_p), ("d", ctypes.c_void_p)]


def _bind(L):
    L.moe_host_run.argtypes, L.moe_host_run.restype = [ctypes.c_void_p], None
    L.moe_host_dequant_row.argtypes, L.moe_host_dequant_row.restype = [ctypes.c_int, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_int], None


def lib():
    """the C kernel, or None (the zero-copy device path computes the same experts)"""
    return host_lib(_LIB, os.path.join(os.path.dirname(os.path.abspath(__file__)), "moe_host_cpu.c"), ("-O3", "-march=native", "-ffast-math", "-fopenmp"), _bind)


def _driver():
    """libcuda's cuLaunchHostFunc (driver API: takes torch's stream handle as is), or None"""
    if _CU[0] is not None or _CU[1]:
        return _CU[0]
    _CU[1] = True
    try:
        cu = ctypes.CDLL("libcuda.so.1")
        cu.cuLaunchHostFunc.argtypes = [ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p]
        cu.cuLaunchHostFunc.restype = ctypes.c_int
        _CU[0] = cu
    except OSError:
        _CU[0] = None
    return _CU[0]


def threads() -> int:
    """CPU threads of the host kernel: half the logical CPUs (the physical cores), at most 16 (the memory bus saturates well before)"""
    return max(1, min(16, (os.cpu_count() or 2) // 2))


class HostExperts:
    """the CPU side of one MoE layer's host experts: pinned I/O buffers, one C context per row count, the device pointer tables with the host
    slots redirected to a device expert (their weight is zeroed, so the device kernel adds nothing for them)."""

    def __init__(self, m, clamp: float, dev):
        self.m, self.dev, self.clamp = m, dev, float(clamp)
        E, I, H = m["E"], m["I"], m["H"]
        pin = dict(dtype=torch.float32, pin_memory=True)
        self.x = torch.empty((MAX_R, H), **pin)
        self.w = torch.empty((MAX_R * MAX_TOPK,), **pin)
        self.y = torch.empty((MAX_R, H), **pin)
        self.h = torch.empty((MAX_R * MAX_TOPK, I), dtype=torch.float32)
        self.sel = torch.empty((MAX_R * MAX_TOPK,), dtype=torch.int64, pin_memory=True)
        self.stream = torch.cuda.Stream(dev)                            # the host part runs beside the device experts' kernel
        self.slot = torch.full((E,), -1, dtype=torch.int32)
        self.ctx = {}
        self.refresh()

    def refresh(self):
        """host ids / slabs changed (a spill): slot map, device tables and every context rewritten in place (captured graphs keep their pointers)"""
        m, E = self.m, self.m["E"]
        host = list(m.get("host_ids") or [])
        self.slot.fill_(-1)
        for j, e in enumerate(host):
            self.slot[e] = j
        keep = torch.ones(E, dtype=torch.float32)
        keep[host] = 0.0
        on_dev = [e for e in range(E) if e not in set(host)]
        if not hasattr(self, "keep"):
            self.keep = keep.to(self.dev)
            self.ptrs = {p: m[p + "_ptrs"].clone() for p in ("g", "u", "d")}
        else:
            self.keep.copy_(keep)
        for p in ("g", "u", "d"):
            t = m[p + "_ptrs"].clone()
            if host and on_dev:
                t[torch.tensor(host, device=t.device)] = t[on_dev[0]].clone()
            self.ptrs[p].copy_(t)
        self.hosted = tuple(host)
        for c in self.ctx.values():
            self._fill(c, c.R)

    def _fill(self, c, R):
        m = self.m
        c.R, c.topk, c.H, c.I, c.E, c.nthreads, c.clamp = R, c.topk, m["H"], m["I"], m["E"], threads(), self.clamp
        c.fmt_g, c.fmt_u, c.fmt_d = FMTS[m["g_fmt"]], FMTS[m["u_fmt"]], FMTS[m["d_fmt"]]
        for p in ("g", "u", "d"):
            hb = m[p + "_buf"][1]
            setattr(c, "exb_" + p, int(hb.shape[1]))
            setattr(c, "row_" + p, int(m[p + "_stride"]))
            setattr(c, p, hb.data_ptr())
        c.x, c.sel, c.w, c.y, c.h, c.slot = (self.x.data_ptr(), self.sel.data_ptr(), self.w.data_ptr(), self.y.data_ptr(),
                                             self.h.data_ptr(), self.slot.data_ptr())

    def run(self, x2, sel2, w2):
        """[R, H] fp32 device tensor: the host experts' weighted sum for the rows x2, queued on the current stream (R <= MAX_R, topk <= MAX_TOPK)"""
        R, topk = int(x2.shape[0]), int(sel2.shape[1])
        c = self.ctx.get((R, topk))
        if c is None:
            c = Ctx()
            c.topk = topk
            self._fill(c, R)
            self.ctx[(R, topk)] = c
        self.x[:R].copy_(x2.float(), non_blocking=True)
        self.sel[:R * topk].view(R, topk).copy_(sel2, non_blocking=True)
        self.w[:R * topk].view(R, topk).copy_(w2.float(), non_blocking=True)
        rc = _driver().cuLaunchHostFunc(ctypes.c_void_p(torch.cuda.current_stream(self.dev).cuda_stream),
                                      ctypes.cast(lib().moe_host_run, ctypes.c_void_p), ctypes.addressof(c))
        if rc != 0:
            raise RuntimeError(f"cuLaunchHostFunc failed ({rc})")
        return self.y[:R].to(self.dev, non_blocking=True)


def for_entry(m, clamp: float, dev):
    """the HostExperts of an upload entry (made once, refreshed when its host set changed), or None (no host experts / unsupported)"""
    from . import caps
    host = m.get("host_ids") or []
    if not host or not caps.of(dev).host_stream_fn or _unsupported(m) or lib() is None or _driver() is None:
        return None
    he = m.get("host_cpu")
    if he is None:
        he = m["host_cpu"] = HostExperts(m, clamp, dev)
    elif he.hosted != tuple(host):
        he.refresh()
    return he


def _unsupported(m) -> bool:
    return any(m[p + "_fmt"] not in FMTS for p in ("g", "u", "d")) or any(not isinstance(m[p + "_buf"], tuple) for p in ("g", "u", "d"))


def launch(he, x2, sel2, w2):
    """fork: the host part on he.stream (after the rows exist), returns its [R, H] result; the caller joins (join(he, y)) before adding it"""
    main = torch.cuda.current_stream(he.dev)
    he.stream.wait_stream(main)
    with torch.cuda.stream(he.stream):
        y = he.run(x2, sel2, w2)
    for t in (x2, sel2, w2):
        t.record_stream(he.stream)
    return y


def join(he, y):
    main = torch.cuda.current_stream(he.dev)
    main.wait_stream(he.stream)
    y.record_stream(main)
    return y
