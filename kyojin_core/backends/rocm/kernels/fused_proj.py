"""ctypes wrapper of fused_proj.hip (fused attention projections, T = 1..8).

  ap = FusedProj(dict(K=..))                # compiled for the row width of the rows
  segs = [Seg(w, sc, rows, K, xi, fmt, gs, out=None), ...]
  ap.run(segs, xs, T)                          # xs = [xq, xk, xv] [T, K] fp32 / fp16 / bf16 tensors (device, contiguous); fills seg.out [T, rows] fp32
Formats: 0 = Q8 (w int8 [N,K], sc fp16 [N,K/32]), 1 = NV (w u8 [N,K/2], sc u8 [N,K/16], gs), 2 = BF (w bf16 [N,K], sc None), 3 = B8 (block_exp 8.25-bit: w int8 [N,K], sc u8 [N,K/32], base int)."""
import ctypes

import torch

from . import bind, launch, sized_lib

F_Q8, F_NV, F_BF, F_B8 = 0, 1, 2, 3
MAXSEG = 12
G_OF = {F_Q8: 16, F_NV: 8, F_BF: 32, F_B8: 16}
LDS = 64 * 1024                  # the fp16 rows of a launch are all the LDS it uses


def f_b8_planes(planes) -> bool:
    """True when `planes` are row-major 8.25-bit block_exp planes (q int8 [N,K], steps u8 [N,K/32], base int) eligible for F_B8.
    Column-major by_input planes (len == 4) and 12.25-bit planes (non-int planes[2]) return False."""
    if not (isinstance(planes, tuple) and len(planes) == 3 and isinstance(planes[2], int) and not isinstance(planes[2], bool)):
        return False
    q, sc = planes[0], planes[1]
    return (torch.is_tensor(q) and torch.is_tensor(sc) and q.dim() == 2 and sc.dim() == 2
            and q.dtype == torch.int8 and sc.dtype == torch.uint8 and q.is_contiguous() and sc.is_contiguous()
            and sc.shape[0] == q.shape[0] and sc.shape[1] * 32 == q.shape[1] and q.data_ptr() % 16 == 0)


def takes(K: int, T: int = 1) -> bool:
    """8 (BF16) / 16 (Q8) / 32 (NVFP4) values per unit x 32 / 16 / 8 lanes = 256 columns per pass of a wave"""
    return K % 256 == 0 and 1 <= T <= 8 and T * K * 2 <= LDS


class CSeg(ctypes.Structure):
    _fields_ = [("w", ctypes.c_void_p), ("sc", ctypes.c_void_p), ("out", ctypes.c_void_p), ("rows", ctypes.c_int), ("K", ctypes.c_int), ("ldo", ctypes.c_int),
                ("xi", ctypes.c_int), ("fmt", ctypes.c_int), ("blk0", ctypes.c_int), ("nblk", ctypes.c_int), ("gs", ctypes.c_float), ("base", ctypes.c_int)]


class CParams(ctypes.Structure):
    _fields_ = [("s", CSeg * MAXSEG), ("x", ctypes.c_void_p * 3), ("nseg", ctypes.c_int), ("T", ctypes.c_int), ("total_blocks", ctypes.c_int), ("xdt", ctypes.c_int),
                ("odt", ctypes.c_int)]


ODT = {torch.float32: 0, torch.float16: 1}
XDT = {torch.float32: 0, torch.float16: 1, torch.bfloat16: 2}
XROUND = {(torch.float32, torch.bfloat16): 3, (torch.float16, torch.bfloat16): 4, (torch.bfloat16, torch.bfloat16): 2}   # (x, target): 3 = fp32 rounded to bf16 in the stage, 4 = fp16 rounded to bf16


class Seg:
    def __init__(self, w, sc, rows, K, xi, fmt, gs=1.0, name="", base=0):
        self.w, self.sc, self.rows, self.K, self.xi, self.fmt, self.gs, self.name, self.base = w, sc, rows, K, xi, fmt, gs, name, int(base)
        self.out = None
        self.buf = None

    def rows_out(self, T):
        """fp32 [T, rows]: the first T rows of one [8, rows] buffer (graphs of every T share its address), unless the caller set `out`"""
        if self.out is None or self.out.shape != (T, self.rows):
            if self.buf is None:
                self.buf = torch.empty(8, self.rows, dtype=torch.float32, device=self.w.device)
            self.out = self.buf[:T]
        return self.out


class FusedProj:
    def __init__(self, sizes: dict, so=None):
        self.K = sizes["K"]
        self.lib = sized_lib("libfused_proj_w8_s1.so", "INK2_AP_SO", "fproj_size", sizes, "K", so)
        self.wpb = self.lib.fproj_wpb()
        assert self.lib.fproj_sizeof_params() == ctypes.sizeof(CParams), (self.lib.fproj_sizeof_params(), ctypes.sizeof(CParams))
        bind(self.lib, fproj_launch="PIP")

    def rows_per_block(self, fmt):
        return self.wpb * (32 // G_OF[fmt])

    def params(self, segs, xs, T, round_to=None):
        """round_to (float dtype, e.g. torch.bfloat16): the stage rounds x to that dtype first (x.to(round_to) before the widening, no separate cast launch)."""
        assert 1 <= T <= 8 and len(segs) <= MAXSEG
        P = CParams()
        blk = 0
        for i, s in enumerate(segs):
            assert s.K == self.K, (s.K, self.K)
            assert s.w.data_ptr() % 16 == 0 and (s.sc is None or s.fmt == F_B8 or s.sc.data_ptr() % 2 == 0)
            nb = -(-s.rows // self.rows_per_block(s.fmt))
            c = P.s[i]
            c.w, c.sc, c.out = s.w.data_ptr(), (s.sc.data_ptr() if s.sc is not None else 0), s.rows_out(T).data_ptr()
            c.rows, c.K, c.ldo, c.xi, c.fmt, c.blk0, c.nblk, c.gs, c.base = s.rows, s.K, s.rows, s.xi, s.fmt, blk, nb, s.gs, int(s.base)
            blk += nb
        xdt, first = 0, True
        for i, x in enumerate(xs):
            if x is not None:
                d = (XDT.get(x.dtype, -1) if round_to is None else XROUND.get((x.dtype, round_to), -1))
                assert d >= 0 and (first or d == xdt), f"fused_proj x[{i}]: fp32 / fp16 / bf16 (round_to {round_to}), all the same"
                assert x.is_contiguous(), f"fused_proj x[{i}] must be contiguous"
                P.x[i] = x.data_ptr()
                xdt, first = d, False
        P.xdt, P.odt = xdt, ODT[segs[0].out.dtype]
        assert all(s.out.dtype == segs[0].out.dtype for s in segs) and (not P.odt or all(s.fmt == F_BF and s.gs == 1.0 for s in segs))      # a scale would round once where the cast rounds twice
        P.nseg, P.T, P.total_blocks = len(segs), T, blk
        return P

    def smem(self, segs, T):
        return T * self.K * 2

    def run(self, segs, xs, T, P=None, round_to=None):
        P = P or self.params(segs, xs, T, round_to)
        launch(self.lib.fproj_launch, ctypes.byref(P), self.smem(segs, T))
        return P
