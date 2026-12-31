# SPDX-License-Identifier: MIT
"""ForeignLinear: a linear on foreign 4-bit weights (NVFP4 / MXFP4 safetensors, GGUF Q4_0 / Q4_K / IQ4_NL / MXFP4 / NVFP4) read as stored, with the call
shape of Exl3Linear (x (..., in) -> (..., out), fp16 out). ForeignSwitchGLU: the routed experts of an MoE block, a drop-in for mlx-lm's `switch_mlp`.
weights/pack_bind.py binds a pack to these. Nothing here runs for an EXL3 pack.

Kernels (foreign_metal.py, launched through kernels._kern like the rest of the repo):
  rows <= GEMV_ROWS (4)      float-FMA GEMV of the gate (k % 512 == 0, n % (8 NBR) == 0), else the MMA kernel
  rows <= MMA_MAX (16)       simdgroup_matrix kernel: the matrix is read once for all rows
  65 .. 256 / 512            the weight is decoded tile by tile inside the product (tile_gemm)
  more                       the weight is decoded to fp16 once per call and one MLX matmul runs
Thresholds are unmeasured defaults: tools/fmt_gate_mac.py --native prints the numbers to set them from."""
from __future__ import annotations

import functools
import math

import numpy as np
import mlx.core as mx
import mlx.nn as nn

from .metal_src import glu_text
from . import foreign_gguf as GF, foreign_kqgmm as KQ, foreign_kqnax as KNX, foreign_metal as FM, foreign_pack as FP, foreign_wide as FW
from kyojin_core.graph import block_math
from kyojin_core.graph.expert_pass import ExpertKernels, ExpertPass, run_switch
from kyojin_core.graph.grouped_experts import RowKernels, Shape
from kyojin_core.graph.linear_merge_run import OutputsGroup, SameObject
from kyojin_core.graph.ops import get_ops
from kyojin_core.graph.stored_linear import SharedInput, StoredLinear, decoded_product
from kyojin_core.graph.stored_matrix import StoredMatrix
from kyojin_core.weights.formats import DENSE_FMT, FP8_STORED_FORMATS, MXFP8_FMT, NVFP4_FMT, Q8_0_FMT
from . import dense_mm as DMM, dense_rows as DR
from . import fired as FD
from . import kernels as KN
from . import gemv8sk as SK8
from . import gemv_one as G1, stored_one as S1
from . import foreign_pfi8 as PI8
from . import moe_tile as MT, tile_gemm as TG
from .metal_nax import nax_available
from kyojin_core.graph.stored_route import (StoredRoute, one_pair, one_pair_glu, G2A_SGN, DENSE8_ROWS, F16_ROWS, FMMA_MAX, FMMA_MIN_FMT, FMMA_NT, FMMA_WS, G2A_NBR, GEMV8_ROWS, GEMVK_COPY_ROWS, GEMVK_COPY_SMALL, GEMVK_ROWS, GEMV_ROWS, MMA8_SLICE, MMAK_ROWS, MMA_MAX, MQ_MAX, MQ_QMV_ROWS, MQ_SMALL, NBR, NBRK, NBR_SMALL_MAX, NTN, WIDE8_MIN_SIZE, WIDE_MIN, WIDE_MIN_FMT, ZQ8_PAD, ZQ_GOOD, ZQ_HIGH, ZQ_LOW)  # noqa: F401
from kyojin_core.graph.lazy_fold import _LAZY, _carry, _lazy_drop, _lazy_get, _lazy_put  # noqa: F401
from kyojin_core.graph.same_input import group_ok  # noqa: F401  (FL.group_ok: weights/pack_bind.py)
from kyojin_core.weights.stored_rows import (  # noqa: F401
    Split, _FP4_GROUP, _FP8B_CACHE, _PARTIALK_FMTS, _concat_rows_exact, _fp8b_pack, _stack_par, fp8_f16copy, fp8stored, k_f16copy, kstored, load_threads, pmap, st_linear_pack, stored_rows_ok)

NBR_SMALL = 1       # flag foreign_nbr_small: output rows per simdgroup of the 8-bit stored GEMV on matrices under NBR_SMALL_MAX weights (0 = NBR; 1 doubles the threadgroups)
GMM_MAX_BYTES = 3 << 30   # largest transient fp16 stack
GATHER_MAX = 128       # routed-expert slots up to here: one gather launch (R = 1 per slot)
# formats with a scale and a minimum per block: a slot's own decode costs more, the grouped kernel wins from this many slots on (256 experts of 2048 -> 512 -> 2048, k 8,
# 16 rows, us: q4_k 570 -> 507, q5_k 715 -> 575, q2_k 490 -> 446). A scale alone (q3_k, q6_k) ties up to GATHER_MAX
MIN_FORMATS, MIN_GROUPED = frozenset({"q2_k", "q4_k", "q5_k"}), 112
CASTFREE = True     # flag foreign_castfree (default on, read per call): one-byte stored linears (fp8 / q8_0 / fp8b) on the
# gemv8 route read a float32 / bfloat16 x and write a float32 y in the GEMV itself (ForeignLinear.__call__): no AsType launch before / after, bit-identical


PAD_ROWS, PAD_MIN = 16, 8 << 20                                           # flag fp16pad: 8 x 8192^2 fp16 matmul ms plain / padded: R2 2.52/1.50, R8 2.05/1.18, R12 2.82/1.17, R16 1.18
_PAD = True


def _zeros(rows, k, dtype):
    return KN.const(("zeros", rows, k, dtype), lambda: KN.evaled(mx.zeros((rows, k), dtype)))


def _matmul(x2, w):
    """x2 [R, k] @ w.T as fp16. MLX's NAX path starts at 16 rows: below it, a big matrix takes the 16-row product over zero rows and keeps its own rows.
    R > 64 rows: the NT operand order of dense_mm (bit-identical, MLX's transposed-weight matmul falls off a cliff there)."""
    R, k = x2.shape[0], x2.shape[1]
    if R > DMM.ROWS and DMM.nt_ok(x2, w):
        return DMM.nt(x2, w).astype(mx.float16)
    if not _PAD or R >= PAD_ROWS or w.shape[0] * k < PAD_MIN:
        return (x2 @ w.T).astype(mx.float16)
    z = _zeros(PAD_ROWS - R, k, x2.dtype)
    return (mx.concatenate([x2, z], axis=0) @ w.T)[:R].astype(mx.float16)


def _mm16(x2, w):
    """x2 [R, k] @ w.T as fp16 on a decoded fp16 weight: the shared dense orientation (R > 64: NT operand order, bit-identical)."""
    return DMM.mm(x2, w).astype(mx.float16)


_scale_out = mx.compile(lambda y, s: (y.astype(mx.float32) * s).astype(mx.float16), shapeless=True)   # one fused kernel; fp32 scale: separate and grouped linears give the same bits

def cast16(x2):
    """x2.astype(fp16) for a linear's input, registered so a quantized matmul that scales its input folds the cast into its scale kernel"""
    return _lazy_put(x2.astype(mx.float16), "raw", (x2,))


_k_cast_scale = {}


def _cast_scale(x, c):
    f = _k_cast_scale.get(c)
    if f is None:
        f = _k_cast_scale[c] = mx.compile(lambda v: v.astype(mx.float16) * c, shapeless=True)
    return f(x)


def _col_scale(s, a, b, n):
    return s if s.size == 1 or s.shape[-1] != n else s[..., a:b]


def _split_lazy(y, cuts):
    """column slices of a group output; a "scaled" output gives its slices their own (y, s) slices"""
    info = _lazy_get(y, "scaled")
    parts = [y[:, a:b] for a, b in zip(cuts[:-1], cuts[1:])]
    if info is not None:
        yr, s = info
        n = yr.shape[-1]
        for p, a, b in zip(parts, cuts[:-1], cuts[1:]):
            _lazy_put(p, "scaled", (yr[:, a:b], _col_scale(s, a, b, n)))
    return parts


_k_silu_mul = {}


def _silu_mul_fn(sg, su, c):
    key = (sg, su, c)
    f = _k_silu_mul.get(key)
    if f is None:
        def body(g, u, *ss):
            i = 0
            if sg:
                g, i = (g.astype(mx.float32) * ss[i]).astype(mx.float16), i + 1
            if su:
                u = (u.astype(mx.float32) * ss[i]).astype(mx.float16)
            h = nn.silu(g) * u
            return h * c if c != 1.0 else h
        f = _k_silu_mul[key] = mx.compile(body, shapeless=True)
    return f


def silu_mul(g, u, nxt=None):
    """nn.silu(g) * u for a gated MLP whose gate / up come from linears of this module: the output scale of a quantized-matmul gate / up and the input scale
    of the next linear (nxt, when its rows run a scaled quantized matmul) run in the same kernel. Same bits as nn.silu(g) * u then the linears' own steps."""
    ig, iu = _lazy_get(g, "scaled"), _lazy_get(u, "scaled")
    if ig is None and iu is None and nxt is None:
        return nn.silu(g) * u
    a = ig[0] if ig is not None else g
    b = iu[0] if iu is not None else u
    ss = ([ig[1]] if ig is not None else []) + ([iu[1]] if iu is not None else [])
    h = _silu_mul_fn(ig is not None, iu is not None, 1.0)(a, b, *ss)
    dev = getattr(nxt, "dev", None)
    c = getattr(dev, "_mqc", None) if dev is not None else None       # the next linear's input scale, once its first scaled matmul has fixed it
    if c is not None and c != 1.0 and h.dtype == mx.float16 and getattr(nxt, "_in_perm", None) is None:
        _lazy_put(h, "pre", (_silu_mul_fn(ig is not None, iu is not None, c)(a, b, *ss), c))
    return h


def _f16copy_fits(nbytes: int) -> bool:
    """The fp16 copy is speed at N sessions, not needed to serve: a model that fills the machine keeps its stored bytes only (mma8 serves those rows)."""
    return mx.get_active_memory() + nbytes <= 0.6 * mx.device_info().get("max_recommended_working_set_size", 0)


# ------------------------------------------------------------------------------------------------------------------------------ kernel launches
# rowgs: gs is one float per output row (a same-input group). False = the kernels of 3d5fd49 (same names, text).
@functools.lru_cache(maxsize=None)     # the K / IQ headers rebuild their grid tables as source text (IQ3_S ~40 us of host time per call)
def _gemv_build(fmt, nbr, gather, glu, partial, act, xin, yout, rowgs, fast):
    """The row-product kernel of any stored format (dense, routed-expert gather, gated down projection, cast-free x / y): the format class only picks the
    name, the header, the buffer names and the source."""
    xio = xin != "h" or yout != "h"                                  # flag foreign_castfree: own name, the stock kernels are untouched
    plain_gather = gather and not (glu or partial or xio)            # x read from device memory, no per-chunk staging (FM.x_direct)
    helpers = (FM.glu_helper(act) if glu else "") + (FM.GEMV8_XIO_HELPER if xio else "")
    c = FM.fclass(fmt)
    tag = ("g" if gather else "s" if c is FM.NIB else "") + ("r" if rowgs else "") + ("u" if glu else "")
    if c is FM.NIB:
        tag += ("p" if partial else "") + ("s" if act else "")
    elif c is FM.KQ:
        tag += ("_situ" if act else "") + ("_p" if partial else "") + ("_qf" if fast else "")
    source = FM.gemv_source(fmt, nbr, gather, glu, partial, rowgs, xin, yout)
    if plain_gather and c.gather_glu:
        source = FM.x_direct(source)
    names, header = FM.inputs(fmt, gather, glu), FM.header(fmt, "gemv", False)
    kw = {"ensure_row_contiguous": False} if c is FM.KQ and gather and not glu else {}      # the plain K gather reads the row stride of x
    return KN._kern(("fgemv", fmt, nbr, gather, glu, partial, act, xin, yout, rowgs, fast), name=f"kyojin_fg_{c.fam}_{fmt}_n{nbr}{tag}" + (f"_x{xin}y{yout}" if xio else ""),
                    input_names=names, output_names=["y"], header=header + helpers, source=source, **kw)


def _gemv_kern(fmt, nbr, gather=False, glu=False, partial=False, act=None, xin="h", yout="h", rowgs=False):
    """_gemv_build with qdec_fast (K formats) resolved; it is part of the cache key."""
    c = FM.fclass(fmt)
    fast = FM.qdec_fast(fmt) if c.fast else False
    if fast:
        FM.PATHS["qdec_fast"] += 1
    rowgs, partial = rowgs and c.rowgs, partial and c.units is not None
    return _gemv_build(fmt, nbr, gather, glu, partial, act, xin, yout, rowgs, fast)


DENSE_GLU = True   # dense gated MLP (dense layers, shared experts): silu(gate) * up inside the down projection's launch




@functools.lru_cache(maxsize=None)
def _g2a_kern(partial: bool = False):
    if partial:
        return KN._kern(("fg2a", "pk"), name="kyojin_fg_g2a_nvfp4_pk", input_names=FM.inputs(NVFP4_FMT, True), output_names=["y"], header=FM.header(NVFP4_FMT, "gemv", False), source=FM.gemv_g2_source(True))
    return KN._kern(("fg2a",), name="kyojin_fg_g2a_nvfp4", input_names=FM.inputs(NVFP4_FMT, True), output_names=["y"], header=FM.header(NVFP4_FMT, "gemv", False), source=FM.gemv_g2_source())


def _pair_kern(tag, fmt, nbr, names, mk):
    hdr, src = mk()
    src, pnames = FM.pair_gather(src, names)
    return KN._kern(("fpair", tag, fmt, nbr), name=f"kyojin_fg_pair{tag}_{fmt}_n{nbr}", input_names=["x", "xrows", "eids"] + pnames, output_names=["y"], header=hdr, source=src)




@functools.lru_cache(maxsize=None)   # wide_header(fmt) formats the IQ grid tables as source text (28-115 us of host per R16 call)
def _wide_kern(fmt, rowgs):
    from . import foreign_wide as FW
    return KN._kern(("fwide", fmt, rowgs), name=f"kyojin_fg_wide_{fmt}" + ("r" if rowgs else ""), input_names=FW.wide_inputs(fmt), output_names=["y"],
                    header=FW.wide_header(fmt), source=FW.wide_source_reg(fmt, rowgs))


@functools.lru_cache(maxsize=None)   # fmma_header(fmt) formats the IQ grid tables as source text (28-115 us of host per R5-R16 call)
def _fmma_kern(fmt, rowgs=False):
    return KN._kern(("ffmma", fmt, rowgs), name=f"kyojin_fg_fmma_{fmt}" + ("r" if rowgs else ""), input_names=FM.fmma_inputs(fmt), output_names=["y"],
                    header=FM.fmma_header(fmt), source=FM.fmma_source(fmt, rowgs))


@functools.lru_cache(maxsize=None)
def _fmma_prep_kern():
    return KN._kern(("ffmma_prep",), name="kyojin_fg_fmma_prep", input_names=["x", "idx"], output_names=["xt"], source=FM.fmma_prep_source())


@functools.lru_cache(maxsize=None)     # cached: the K / IQ headers rebuild their grid tables as source text (IQ3_S ~40 us of host time per call)
def _weight_build(op, fmt, ntn=0, rowgs=False):
    """The whole-matrix kernels of a stored format: op "mma" (simdgroup-matrix product of the permuted x) or "deq" (decode to fp16)."""
    mma = op == "mma"
    fam = "k" if fmt in FM.FORMATSK else "8" if fmt in FM.FORMATS8 else ""
    header, names = FM.header(fmt, "mma", False), (["xp"] if mma else []) + FM.inputs(fmt)[1:] + ([] if mma else ["n_"])      # deq: the row count is data, a template would build one pipeline per prompt length
    source = FM.mma_source(fmt, ntn, rowgs) if mma else "    const uint N = n_[0];\n" + FM.dequant_source(fmt, rowgs)
    tag = (f"_t{ntn}" if mma else "") + ("r" if rowgs else "")
    return KN._kern(("fweight", op, fmt, ntn, rowgs), name=f"kyojin_fg_{op}{fam}_{fmt}{tag}", input_names=names, output_names=["y" if mma else "w"], header=header, source=source)


@functools.lru_cache(maxsize=None)
def _xperm_kern():
    return KN._kern(("fxperm",), name="kyojin_fg_xperm", input_names=["x", "idx"], output_names=["y"], source="""
    const uint K = uint(x_shape[1]);
    const ulong row = ulong(thread_position_in_grid.y) * K;
    y[row + thread_position_in_grid.x] = x[row + uint(idx[thread_position_in_grid.x])];
""")


def xperm_cols(x, idx):
    """x[:, idx] of x [R, K] in one launch, row contiguous. mx.take(x, idx, axis=1) gathers [K, R] and hands the next kernel a transposed view, which MLX copies
    into a second launch. Compiled decode step on stored 4-bit weights, M5 Ultra, ABBA, take -> this: 32 rows 49.87 -> 48.71 ms (209 fewer dispatches).
    BACKEND-ONLY: works around the layout of MLX's gather."""
    return _xperm_kern()(inputs=[x, idx], grid=(x.shape[1], x.shape[0], 1), threadgroup=(256, 1, 1), output_shapes=[x.shape], output_dtypes=[x.dtype])[0]


# Prepped x ({(perm key, R[, XW]): xt}) of the input object ForeignLinear.__call__ is serving. The slot holds x, so its id cannot be reused while it is
# current; a different input object starts empty. Only apply() calls made inside ForeignLinear.__call__ use it (GroupMember, direct apply do not).
_PREP = SharedInput()


def _prepped(key, share, make):
    return _PREP.get(key, make) if _PREP.on and share else make()


def sat16(x):
    """x as fp16, saturating: fp32 rows would run an fp32 kernel and leak fp32 downstream."""
    return x if x.dtype == mx.float16 else mx.clip(x.astype(mx.float32), -65504.0, 65504.0).astype(mx.float16)      # bf16 rounds the bound to 65536 = inf in fp16


class DevPack(StoredMatrix, StoredRoute):
    """The arrays of one weight matrix (or a stack of E expert matrices, leading axis) on the device."""
    _zv = None                                             # cached MLX-layout views of the stored 4-bit arrays
    _mqs = None
    _mqc = None                                            # power-of-two input scale of the nvfp4 quantized copy (set at first use)

    OPS = "mlx"
    pair_fmts = FM._FMMA_PAIR
    tile_fmts = TG.FORMATS
    mma_fmts = FM.FORMATSK_MMA
    reg_fmts = DR.ROWS_FORMATS
    matrix_unit = staticmethod(nax_available)

    def __init__(self, packs):
        ps = packs if isinstance(packs, list) else [packs]
        p0 = ps[0]
        self.fmt, self.n, self.k, self.E = p0.fmt, p0.n, p0.k, (len(ps) if isinstance(packs, list) else None)
        self._views = {}
        assert all((p.fmt, p.n, p.k) == (self.fmt, self.n, self.k) for p in ps), "experts differ in format / shape"
        if self.fmt == DENSE_FMT:
            self.w = mx.array(np.stack([p.qs for p in ps]) if self.E else p0.qs)
            return
        byte = self.fmt in FM.FORMATS8
        if byte or self.fmt in FM.FORMATSK:                  # one byte per weight, or GGUF K / IQ blocks as stored (nibbles qs, scale words meta, high bits hi)
            cat = np.concatenate if self.E else (lambda a: a[0])    # experts: the E matrices stacked as E * n rows, as stored (no fp16 / mq copy)
            col = lambda f: mx.array(cat([np.ascontiguousarray(f(p)) for p in ps]))
            self.qs = col(lambda p: np.ascontiguousarray(p.qs).view(np.uint32).reshape(p.n, -1))
            self.meta = None if p0.meta is None else col(lambda p: p.meta)
            self.hi = col(lambda p: p.extra["hi"]) if not byte and "hi" in p0.extra else None
            # 8-bit: gs = one float per output row (scale of the tensor / channel, ones for q8_0)
            self.gs = col(lambda p: np.broadcast_to(np.asarray(p.gscale, np.float32).reshape(-1), (p.n,))) if byte else None
            self.rowgs = byte
            if not self.E and (fp8_f16copy() if byte else k_f16copy()) and _f16copy_fits(p0.n * p0.k * 2):  # arm 2: resident fp16 copy (3x the bytes), the matmul serves the rows above
                self.w16 = self.dequant()
                mx.eval(self.w16)
            return
        st = _stack_par if self.E else (lambda a: a[0])
        self.qs = mx.array(np.ascontiguousarray(st([np.ascontiguousarray(p.qs).view(np.uint32).reshape(p.n, p.k // 8) for p in ps])))
        self.meta = mx.array(np.ascontiguousarray(st([np.ascontiguousarray(p.meta) for p in ps])))
        self.gs = mx.array(np.array([float(p.gscale) for p in ps], np.float32))

    def rows(self, n):
        """A DevPack over output rows (no expert stack): n = an int (the first n rows) or an int array of row ids (gathered in that order). Every per-row array
        is cut on its leading axis and made resident; the global scale stays."""
        assert not self.E, "rows: one matrix"
        if isinstance(n, int):
            assert 0 < n <= self.n, "rows: 0 < n <= N"
            cut = lambda a: a[:n] + 0
        else:
            idx = mx.array(n, dtype=mx.int32)
            assert idx.ndim == 1 and 0 < idx.size <= self.n, "rows: 1-D index, 0 < len <= N"
            cut = lambda a: mx.take(a, idx, axis=0)
            n = idx.size
        d = self.like(n, cut)
        mx.eval(d.arrays())
        return d

    def expert(self, e):
        """expert e of the stack, as a view"""
        if self.w is not None:
            return self.like(self.n, lambda a: a[e])
        v = self._views.get(e)
        if v is None:
            # a row range of the stack read as E * n rows stays a view of the one resident copy; qs[e] on [E, n, ...] is a slice + squeeze that MLX materialises
            # (0.5 MB per expert and projection, 8.6 GB for a 40-layer MoE after one prefill)
            per_expert = self.gs is not None and not self.rowgs                  # the 4-bit classes: [E, n, ...] and one scale per expert
            r = slice(e * self.n, (e + 1) * self.n)
            v = self._views[e] = self.like(self.n, (lambda a: a.reshape(-1, a.shape[-1])[r]) if per_expert else (lambda a: a[r]))
            if per_expert:
                v.gs = self.gs[e:e + 1]
        return v

    # ---- one matrix, x2 [R, k] fp16 -> [R, n] fp16
    def apply(self, x2):
        R = x2.shape[0]
        if R >= PI8.HOOK_ROWS and not self.E:                           # int8 x int8 -> int32 prefill GEMM on an int8 copy of the weight
            y = PI8.linear(self, x2)
            if y is not None:
                return y
        r = self.route(R)
        if r == "_gemv8" and SK8.use(self, R):                                          # split-K one-row GEMV for the long-K matrices (measured rule in gemv8sk.use)
            return SK8.gemv(self, x2, *SK8.SHAPE[self.fmt][:2])
        if r == "_mma8" and R > MMA8_SLICE:
            return mx.concatenate([self._mma8(x2[i:i + MMA8_SLICE]) for i in range(0, R, MMA8_SLICE)], axis=0)
        return getattr(self, r)(x2)

    def _dense(self, x2):
        return _matmul(x2, self.w)

    def _copy(self, x2):
        return _matmul(x2, self.w16)

    def _decode(self, x2):
        return decoded_product(self, x2, [(0, self.n)])[0]

    def decoder(self, x2):
        """product(lo, hi) on one transient fp16 decode of the whole matrix (the resident copy where there is one)"""
        w = self.w16 if self.w16 is not None else self.dequant()
        return lambda lo, hi: _mm16(x2, w if hi - lo == self.n else w[lo:hi])

    def collect(self, ys, x2, ranges):
        return list(ys)

    def apply_split(self, x2, cuts):
        """apply() for a same-input group: the columns [cuts[i], cuts[i+1]) of the result are member i's output. Up to MMA_MAX the group is one product (rows are
        independent). Above, the group is decoded once and each member runs the matmul it ran alone, on its own rows of the decoded matrix: the same shapes, the
        same MLX kernel. Returns the list of per-member outputs."""
        R = x2.shape[0]
        if R >= PI8.HOOK_ROWS and not self.E and not PI8.why_not(self, R):
            y = PI8.linear(self, x2)
            return [y[:, a:b] for a, b in zip(cuts[:-1], cuts[1:])]
        if R <= MMA_MAX or self.wide_stored(R):
            return _split_lazy(self.apply(x2), cuts)
        return decoded_product(self, x2, list(zip(cuts[:-1], cuts[1:])))

    def _zq_view(self):
        """(codes, scales) in MLX's own layout, views of the stored arrays (the byte order is the same: element 2b in the low nibble, one UE4M3 / E8M0 byte per block)."""
        v = self._zv
        if v is None:
            g = _FP4_GROUP[self.fmt]
            v = self._zv = (self.qs, mx.view(self.meta, mx.uint8).reshape(self.n, self.k // g))
        return v

    def _in_scale(self):
        """(c, s): power-of-two input scale c and output scale s = gscale / c (fp32, exact: c is a power of two; one per row or one). The block scales carry 1/gscale (nvfp4 ~1e4, fp8 ~1e2), so the raw
        fp16 product is ~1/gscale x the result and overflows (the "!!!!" output of the nvfp4 copy). Scaling the input by ~sqrt(gscale) keeps it ~1/sqrt(gscale) x; exact in fp16."""
        if self._mqc is None:
            c = float(min(1.0, 2.0 ** math.floor(math.log2(max(float(mx.max(self.gs)), 1e-30)) / 2)))
            self._mqs = self.gs / c
            mx.eval(self._mqs)
            self._mqc = c
        return self._mqc, self._mqs

    def _qmm_gs(self, x2, wq, sc, g, bits, mode, bi=None):
        R = x2.shape[0]
        c, s = self._in_scale()
        pre, raw = _lazy_get(x2, "pre"), _lazy_get(x2, "raw")
        if pre is not None and pre[1] == c:                # the producer already built x2 * c in its own kernel
            x2 = mx.contiguous(pre[0])
        elif raw is not None and c != 1.0:                 # x2 = raw.astype(fp16) of the caller: cast and scale in one kernel
            x2 = mx.contiguous(_cast_scale(raw[0], c))
        else:
            x2 = sat16(x2)
            x2 = mx.contiguous(x2)
            if c != 1.0:
                x2 = x2 * c
        pad = 16 < R <= MQ_QMV_ROWS and not self._good_class()
        if pad:
            x2 = mx.concatenate([x2, _zeros(ZQ_HIGH - R, self.k, mx.float16)], axis=0)
        y = mx.quantized_matmul(x2, wq, sc, bi, transpose=True, group_size=g, bits=bits, mode=mode)
        y = y[:R] if pad else y
        return _lazy_put(_scale_out(y, s), "scaled", (y, s))

    def _one(self, x2, glu=False):
        """one row (two on some block formats), KS simdgroups to an output row; glu: this matrix = the gate then the up rows of a gated MLP"""
        return (G1 if self.fmt in _FP4_GROUP else S1).gemv(self, sat16(x2), glu=glu)

    def _zq(self, x2):
        wq, sc = self._zq_view()
        return self._qmm_gs(x2, wq, sc, _FP4_GROUP[self.fmt], 4, self.fmt)

    def _zq8(self, x2):
        sc = KN.const(("ones8", self.n, self.k), lambda: KN.evaled(mx.full((self.n, self.k // 32), 127, mx.uint8)))     # E8M0 127 = 1.0, one per shape
        return self._qmm_gs(x2, self.qs, sc, 32, 8, MXFP8_FMT)

    def cf_ok(self, R) -> bool:
        """Flag foreign_castfree: apply() of R rows would end in _gemv8 / _gemvk / _gemv . Only called with the flag on."""
        if self.E or not 1 <= R <= GEMV8_ROWS or R >= PI8.HOOK_ROWS:
            return False
        r = self.route(R)
        if r == "_one":
            return self.fmt not in _FP4_GROUP
        if self.fmt in FM.FORMATS8:      # fp8 / fp8b: the split-K launch with both casts is ahead of the cast-free stock one (bf16 x, 12288 x 3072: 125 -> 81 us at 1 row)
            return r == "_gemv8" and not (self.fmt in FP8_STORED_FORMATS and SK8.use(self, R))
        return r in ("_gemv", "_gemvk") and not self._part() 

    # ---- the one row-product launch: every stored format, dense / gather / gated down projection / cast-free
    def mats(self):
        """The stored arrays of this matrix in the buffer order of its kernels."""
        if self.fmt in FM.FORMATSK:
            return [self.qs, self.meta] + ([self.hi] if self.hi is not None else [])
        return [self.qs, self.gs] if self.meta is None else [self.qs, self.meta, self.gs]

    def _nbr8(self):
        """Output rows per simdgroup of the 8-bit stored GEMV: NBR, or NBR_SMALL on a matrix under NBR_SMALL_MAX weights (flag foreign_nbr_small: more threadgroups on the small projections)."""
        return NBR_SMALL if NBR_SMALL and self.n * self.k < NBR_SMALL_MAX and self.n % (8 * NBR_SMALL) == 0 else NBR

    def _launch(self, kern, inputs, R, nbr, extra=(), S=1, dtype=mx.float16):
        return kern(inputs=inputs, template=[("R", R), ("KIN", self.k), ("N", self.n), *extra, ("NBR", nbr)], grid=(self.n // (8 * nbr) * 128, S, 1),
                    threadgroup=(128, 1, 1), output_shapes=[(S * R, self.n)], output_dtypes=[dtype])[0]

    def _rows(self, x2, nbr=None, xin="h", yout="h"):
        """x2 [R, k] -> [R, n] on the stored bytes."""
        R, k_cls = x2.shape[0], self.fmt in FM.FORMATSK
        nbr = nbr or (self._nbr8() if self.fmt in FM.FORMATS8 else self._nbr(R))
        kern = _gemv_kern(self.fmt, nbr, partial=k_cls and self._part(), xin=xin, yout=yout, rowgs=self.rowgs)
        return self._launch(kern, [x2] + self.mats(), R, nbr, dtype=mx.float32 if yout == "f" else mx.float16)

    _gemv = _gemvk = _gemv8 = _rows       # route names (tools/mlx_linear_routes.py)

    def cf_run(self, x2, out_dtype):
        """_rows with x2 half / float32 / bfloat16 read as stored and y in out_dtype (float16 / float32): the values of x2.astype(float16) -> _rows ->
        .astype(out_dtype), bit for bit, in one launch (flag foreign_castfree)."""
        if self.route(x2.shape[0]) == "_one":
            return S1.gemv(self, x2, out_dtype=out_dtype)
        if self.fmt in FM.FORMATS8:
            return self.gemv8_cf(x2, out_dtype)
        return self._rows(x2, xin=_CF_X[x2.dtype], yout=_CF_Y[out_dtype])

    def gemv8_cf(self, x2, out_dtype):                              # route label of tools/mlx_linear_routes.py
        return self._rows(x2, xin=_CF_X[x2.dtype], yout=_CF_Y[out_dtype])

    def glu_dense_ok(self, R) -> bool:
        """apply(gate|up) -> silu * mul -> apply(self) can run as ONE launch for self: the one-row GEMV class of this format takes R rows (same kernel family as apply())."""
        r = self.route(R)
        return DENSE_GLU and not self.E and (r in ("_gemv", "_gemvk", "_gemv8") or (r == "_one" and self.fmt not in _FP4_GROUP and self.gemv_ok(self._nbr(R))))

    def apply_glu(self, a, b, boff=0, stride=None):
        """apply() of the down projection of a gated MLP with the input silu(a) * b (half) computed while the input is staged. Rows of a and b are `stride` halves
        apart (default k); b starts boff halves after b's base (a = b = the [R, 2 k] gate | up product: stride 2 k, boff k)."""
        R, k_cls = a.shape[0], self.fmt in FM.FORMATSK
        st = stride or self.k
        nbr = self._nbr(R)
        kern = _gemv_kern(self.fmt, nbr, glu=True, partial=k_cls and self._part(), rowgs=self.rowgs)
        return self._launch(kern, [a, b] + self.mats(), R, nbr, (("AST", st), ("BST", st), ("BOFF", boff)))

    def _wide(self, x2, share=True):
        """x2 [R, k] -> [R, n] fp16 on the stored bytes: foreign_wide.wide_source_reg (one weight read for all rows, NAX matmul, fp32 accumulation)."""
        R = x2.shape[0]
        x2 = sat16(x2)
        key = ("w", FW.wide_layout(self.fmt), self.k)
        idx = KN.const(key, lambda: mx.array(FW.wide_xperm_index_reg(self.fmt, self.k)))
        xp = _prepped((key, R), share, lambda: xperm_cols(x2, idx))        # siblings of one input share one permuted copy
        MT, nc, ws = FW.tiling(self.fmt, R, self.n, self.k)
        rc = min(MT, 7168 // (ws * nc))                    # rows per reduction pass: 28 KB of threadgroup memory at most
        names = FW.wide_inputs(self.fmt)
        arrs = {"x": xp, "qs": self.qs, "mt": self.meta, "gs": self.gs, "hi": self.hi}
        kern = _wide_kern(self.fmt, self.rowgs)
        return kern(inputs=[arrs[a] for a in names], template=[("MT", MT), ("NC", nc), ("KIN", self.k), ("N", self.n), ("WS", ws), ("RC", rc)],
                    grid=(-(-self.n // nc) * 32 * ws, -(-R // MT), 1), threadgroup=(32 * ws, 1, 1), output_shapes=[(R, self.n)], output_dtypes=[mx.float16])[0]

    def _fp4_rows(self, x2, glu=False):
        """x2 [R, k] -> [R, n]: x in natural order, the codes decoded into the operand registers (dense_rows.fp4_product). glu: this matrix is gate | up,
        y [R, n / 2] = silu(gate) up"""
        return DR.fp4_product(sat16(x2), self.qs, self.meta, self.gs, self.fmt, self.n, self.k, self.rowgs, gated=glu, hi=self.hi)

    def _tile(self, x2):
        """x2 [R, k] -> [R, n] fp16 on the stored bytes, decoded tile by tile inside the product (tile_gemm)"""
        x2 = sat16(x2)
        key, idx = TG.block_perm(self.fmt, self.k)
        xp = _prepped((key, x2.shape[0]), True, lambda: xperm_cols(x2, idx))
        return TG.block_product(self.fmt, self.rowgs, xp, {"qs": self.qs, "mt": self.meta, "gs": self.gs, "hi": self.hi}, self.n)

    def _fmma(self, x2, nt=None, ws=None, share=True):
        R, NT, WS = x2.shape[0], nt or FMMA_NT, ws or FMMA_WS
        XW = 8 if R <= 8 else 16
        key = ("f", FM._FMMA_LAYOUT[self.fmt], self.k)                # the permutation depends on the layout letter only
        idx = KN.const(key, lambda: mx.array(FM.fmma_xperm_index(self.fmt, self.k)))
        xt = _prepped((key, R, XW), share, lambda: _fmma_prep_kern()(          # siblings of one input (q/k/v, gate/up) share one prep
            inputs=[x2, idx], template=[("R", R), ("KIN", self.k), ("XW", XW)], grid=(self.k, 1, 1), threadgroup=(256, 1, 1),
            output_shapes=[(self.k, XW)], output_dtypes=[mx.float16])[0])
        ntg = -(-self.n // (8 * NT))
        ins = [xt, self.qs, self.meta] + ([self.hi] if "hi" in FM.fmma_inputs(self.fmt) else []) + ([] if self.fmt in FM._FMMA_K else [self.gs])
        return _fmma_kern(self.fmt, self.rowgs)(inputs=ins, template=[("R", R), ("KIN", self.k), ("N", self.n), ("NT", NT), ("WS", WS), ("XW", XW)],
                                                grid=(ntg * 32 * WS, 1, 1), threadgroup=(32 * WS, 1, 1), output_shapes=[(R, self.n)], output_dtypes=[mx.float16])[0]

    def _weight_kern(self, op, ntn=0):
        four = self.fmt not in FM.FORMATSK and self.fmt not in FM.FORMATS8
        return _weight_build(op, self.fmt, ntn, four and self.rowgs)

    def _mma(self, x2, ntn=None):
        """x2 [R, k] -> [R, n] fp16: the simdgroup-matrix product on the stored bytes, x permuted into the format's lane order."""
        R = x2.shape[0]
        ntn = ntn or (NTN if FM.fclass(self.fmt) is FM.NIB else 2)
        idx = KN.const(("s", FP.mma_layout(self.fmt), self.k), lambda: mx.array(FP.xperm_index(self.fmt, self.k)))
        return self._weight_kern("mma", ntn)(inputs=[xperm_cols(x2, idx)] + self.mats(), template=[("R", R), ("KIN", self.k), ("N", self.n), ("NTN", ntn)],
                                             grid=(-(-self.n // (32 * ntn)) * 128, 1, 1), threadgroup=(128, 1, 1), output_shapes=[(R, self.n)], output_dtypes=[mx.float16])[0]

    def _mmak(self, x2, ntn=None):
        return self._mma(x2, ntn or (1 if x2.shape[0] <= 8 else 2))

    _mma8 = _mma       # route names (tools/mlx_linear_routes.py)

    def dequant(self):
        if self.fmt == DENSE_FMT:
            return self.w
        items, tg = FM.fclass(self.fmt).deq_grid(self.n, self.k)
        return self._weight_kern("deq")(inputs=[*self.mats(), mx.array([self.n], dtype=mx.uint32)], template=[("KIN", self.k)], grid=(items, 1, 1), threadgroup=(tg, 1, 1),
                                        output_shapes=[(self.n, self.k)], output_dtypes=[mx.float16])[0]

    # ---- routed-expert slots: slot s uses expert eids[s] and row xrows[s] of x (half [T, k]) -> [S, n]
    def gather(self, x, xrows, eids):
        S = int(eids.shape[0])
        assert self.E and self.fmt != DENSE_FMT and self.gemv_ok()
        nbr = self._nbr()
        if self.g2a_ok():
            pk = self.k % 1024 != 0
            FD.fire("g2a_gather_pk" if pk else "g2a_gather")
            return _g2a_kern(pk)(inputs=[x, xrows, eids] + self.mats(), template=[("KIN", self.k), ("N", self.n), ("NBR", G2A_NBR), ("SGN", G2A_SGN)],
                               grid=(self.n // (G2A_SGN * G2A_NBR) * 32 * G2A_SGN, S, 1), threadgroup=(32 * G2A_SGN, 1, 1), output_shapes=[(S, self.n)], output_dtypes=[mx.float16])[0]
        FD.fb("g2a_gather", self.g2a_why())
        k_cls = self.fmt in FM.FORMATSK
        part = self._part() if k_cls else self.k % 512 != 0 and self.fmt == "iq4_nl"
        if part:
            FD.fire("moe_partialk_gather_" + (self.fmt if k_cls else "iq4nl"))
        kern = _gemv_kern(self.fmt, nbr, gather=True, partial=part)
        return self._launch(kern, [x, xrows, eids] + self.mats(), 1, nbr, S=S)

    def gather_pair(self, o, x, xrows, eids):
        """(self.gather(...), o.gather(...)) in ONE launch (the two matrices are bound as stored; rows [0, S) of the output are self's, [S, 2 S) are o's)."""
        S = int(eids.shape[0])
        y = self.gather_pair_raw(o, x, xrows, eids)
        return y[:S], y[S:]

    def gather_pair_raw(self, o, x, xrows, eids):
        S = int(eids.shape[0])
        if one_pair(self.fmt, self.k, S):
            return S1.gather_pair(self, o, x, xrows, eids)
        nbr = self._nbr()
        tpl = [("R", 1), ("KIN", self.k), ("N", self.n), ("NBR", nbr), ("SP", S)]
        grid, tg = (self.n // (8 * nbr) * 128, 2 * S, 1), (128, 1, 1)
        if self.g2a_ok():
            pk = self.k % 1024 != 0
            FD.fire("g2a_pair_pk" if pk else "g2a_pair")
            names, mk = FM.inputs(NVFP4_FMT, True)[3:], (lambda: (FM.header(NVFP4_FMT, "gemv", False), FM.gemv_g2_source(pk)))
            tag, nbr = "gk" if pk else "g", G2A_NBR
            tpl = [("KIN", self.k), ("N", self.n), ("NBR", G2A_NBR), ("SGN", G2A_SGN), ("SP", S)]
            grid, tg = (self.n // (G2A_SGN * G2A_NBR) * 32 * G2A_SGN, 2 * S, 1), (32 * G2A_SGN, 1, 1)
        else:
            fmt, byte = self.fmt, self.fmt in FM.FORMATS8
            part = not byte and self._part()
            if fmt in FM.FORMATSK:
                tag = ("kp" if part else "k") + ("q" if FM.qdec_fast(fmt) else "")         # flag qdec_fast: its own kernel
            else:
                tag = "8" if byte else "pp" if part else "p"
            names, mk = FM.inputs(fmt, True)[3:], (lambda: (FM.header(fmt, "gemv", False), FM.gemv_source(fmt, nbr, True, partial=part)))
        kern = _pair_kern(tag, self.fmt, nbr, names, mk)
        return kern(inputs=[x, xrows, eids] + self.mats() + o.mats(), template=tpl, grid=grid, threadgroup=tg, output_shapes=[(2 * S, self.n)], output_dtypes=[mx.float16])[0]

    def gather_glu(self, a, b, xrows, eids, act=None):
        """gather() of the down projection with the gated-MLP input silu(a) * b (a, b half [S, k], slot s reads row xrows[s]) computed while the input is staged.
        act: None = silu; ("situ", scale_gate, scale_lin) = the SiTU form (ForeignSwitchGLU.act_kind)."""
        S = int(eids.shape[0])
        assert self.glu_ok()
        nbr = self._nbr()
        kern = _gemv_kern(self.fmt, nbr, gather=True, glu=True, partial=self._part(), act=act, rowgs=False)
        return self._launch(kern, [a, b, xrows, eids] + self.mats(), 1, nbr, S=S)

    def glu_ok(self):
        return bool(self.E) and (self.fmt in FM.FORMATSK or self.fmt in FM.FORMATS) and self.gemv_ok()


class StoredEmbedding(nn.Module):
    """Token embedding kept in its GGUF blocks (one resident copy): the rows of the ids are gathered from the stored arrays and decoded on the fly.
    `weight` is a shape-only stand-in for code that reads the table's size."""

    def __init__(self, pack: FP.Pack):
        super().__init__()
        self.dev = DevPack(pack)
        self.num_embeddings, self.dims = pack.n, pack.k
        self.weight = _Shape((pack.n, pack.k))

    def __call__(self, ids: mx.array) -> mx.array:
        d = self.dev
        flat = ids.reshape(-1).astype(mx.int32)
        sub = d.like(int(flat.shape[0]), lambda a: mx.take(a, flat, axis=0))     # lazy (DevPack.rows evals)
        return sub.dequant().reshape(*ids.shape, self.dims)


_CF_X = {mx.float16: "h", mx.float32: "f", mx.bfloat16: "b"}       # flag foreign_castfree: x dtypes the gemv8 staging reads as stored
_CF_Y = {mx.float16: "h", mx.float32: "f"}                          # and y dtypes it writes


class _Shape:
    def __init__(self, shape):
        self.shape, self.dtype = tuple(shape), mx.float16


class _MlxLinear(StoredLinear, nn.Module):
    """graph/stored_linear on MLX arrays: a module with `out_dtype` and `_bias`"""

    def cast(self, y, dtype):
        return y.astype(dtype)

    def view_as(self, y, shape):
        return _carry(y, y.reshape(shape))


class ForeignLinear(_MlxLinear):
    """y = layer(x) for x (..., in_features); out dtype fp16 (bias added when present). Arrays are private (not module parameters)."""
    groupable = True      # graph/same_input: this class itself (not a subclass) may run as a member of a grouped product


    def __init__(self, pack: FP.Pack, bias: mx.array | None = None, out_dtype: mx.Dtype = mx.float16, in_perm=None):
        super().__init__()
        if isinstance(pack, Split):
            raise TypeError("a Split (mixed GGUF types) is served by SplitLinear: build it with make_linear")
        self.dev = DevPack(pack)
        self._in_perm = None if in_perm is None else mx.array(np.asarray(in_perm).astype(np.int32))      # x_stored = x[..., in_perm] (foreign_xform: out_proj of a V-tiled GDN)
        self._in_inv = None if in_perm is None else mx.array(np.argsort(np.asarray(in_perm)).astype(np.uint32))      # x_stored[inv[c]] = x[c]: lets the producer write the permuted row
        self.in_features, self.out_features, self.fmt = pack.k, pack.n, pack.fmt
        self.out_dtype = out_dtype
        self._bias = bias.astype(out_dtype) if bias is not None else None

    @classmethod
    def over(cls, dev, out_dtype, bias=None):
        """the linear of a matrix already on the device"""
        lin = cls.__new__(cls)
        nn.Module.__init__(lin)
        lin.dev, lin._in_perm, lin._in_inv, lin._bias = dev, None, None, bias
        lin.in_features, lin.out_features, lin.fmt, lin.out_dtype = dev.k, dev.n, dev.fmt, out_dtype
        return lin

    def __call__(self, x: mx.array, permuted: bool = False) -> mx.array:
        """permuted=True: x is already in the stored column order (the producer applied _in_inv)."""
        if self._in_perm is None:
            _PREP.open(x)
        elif not permuted:                                             # a permuted input is not the shared one; take = one Gather (x[..., idx] adds an Arange and two casts)
            x = mx.take(x if x.dtype == mx.float16 else x.astype(mx.float16), self._in_perm, axis=-1)
        return self.forward(x, self.out_dtype, self._bias)

    def own(self, x):
        x2 = _carry(x, x.reshape(-1, x.shape[-1]))
        cf = CASTFREE and self._in_perm is None and x2.dtype in _CF_X and self.out_dtype in _CF_Y and self.dev.cf_ok(x2.shape[0])   # flag foreign_castfree
        if x2.dtype != mx.float16 and not cf:
            x2 = cast16(x2)
        _PREP.on = self._in_perm is None
        try:
            return self.dev.cf_run(x2, self.out_dtype) if cf else self.dev.apply(x2)
        finally:
            _PREP.on = False


class SplitLinear(nn.Module):
    """A sanitize-fused linear whose members have different GGUF types: one stored ForeignLinear per member, outputs concatenated on the last axis
    (the rows of the fused matrix, in sanitize's order). Same values as one fused matrix: each output row is the same dot product."""

    def __init__(self, split: Split, bias: mx.array | None = None, out_dtype: mx.Dtype = mx.float16, in_perm=None):
        super().__init__()
        if in_perm is not None:
            raise ValueError("SplitLinear: a column permutation over mixed-type members is not supported")
        cuts = [0]
        for p in split.packs:
            cuts.append(cuts[-1] + p.n)
        self.members = [ForeignLinear(p, None if bias is None else bias[a:b], out_dtype) for p, a, b in zip(split.packs, cuts[:-1], cuts[1:])]
        self.in_features, self.out_features, self.fmt, self.out_dtype = split.k, split.n, "split", out_dtype

    def __call__(self, x: mx.array, permuted: bool = False) -> mx.array:
        if permuted:
            raise ValueError("SplitLinear: no permuted input")
        return mx.concatenate([m(x) for m in self.members], axis=-1)


def tensor_pack(t) -> FP.Pack:
    """the Pack of a stored matrix handle (weights/tensor.Tensor), its bytes as they are: an nvfp4 composite or a GGUF block format"""
    n, k = (int(v) for v in t.shape)
    if t.fmt != NVFP4_FMT:
        return GF.to_pack(t.fmt.upper(), np.asarray(t.view()).reshape(n, -1), k)
    q, m, g = (np.ascontiguousarray(t.parts[p].view()).reshape(-1).view(np.uint8) for p in ("weight", "scale", "weight_scale_2"))
    return FP.Pack(NVFP4_FMT, n, k, q.reshape(n, k // 2), m.view("<u2").reshape(n, k // 32), float(g[:4].view("<f4")[0]))


def make_linear(pack, bias: mx.array | None = None, out_dtype: mx.Dtype = mx.float16, in_perm=None):
    """ForeignLinear for a Pack, SplitLinear for a Split (_concat_rows_exact of mixed GGUF types)."""
    return (SplitLinear if isinstance(pack, Split) else ForeignLinear)(pack, bias, out_dtype, in_perm)

_GLU_SRC = r"""
    const uint i = thread_position_in_grid.x;
    float4 a = float4(((device const half4*)y2)[i]);
    float4 b = float4(((device const half4*)y2)[i + uint(NQ)]);
    @GLU@
    ((device half4*)h)[i] = h_;
"""


def glu_element(limit, act=None, w: str = "") -> str:
    """the gated activation h_ (half) of the f32 values a (gate) and b (up); w: "4" on vectors of 4"""
    clamp, glu = glu_text("a", "b", act, limit, "sg")
    # sigmoid: 1 / (1 + exp(-|x|)), exp(-|x|) times that for x < 0 (1 - that cancels: 4 % off at -14)
    return f"""{clamp}
    const float{w} e_ = exp(-abs(a));
    const float{w} y_ = 1.0f / (1.0f + e_);
    const float{w} sg = select(y_, e_ * y_, a < 0.0f);
    const half{w} h_ = half{w}({glu});"""


def act_kind(kind: str, mod):
    """ArchSpec.moe.act kind name + the attributes of the model's own switch module `mod` -> the kernel kind of ForeignSwitchGLU.act_kind (None for silu)."""
    if kind in (None, "", "silu", "swiglu"):
        return None
    if kind == "situ":
        return ("situ", float(mod.beta), float(mod.lbeta))
    raise ValueError(f"expert activation {kind!r} has no fused kernel kind (have: silu, situ)")


@functools.lru_cache(maxsize=None)
def _glu_kern(limit, act=None):
    return KN._kern(("fg2a_glu", limit) + ((act,) if act else ()), name="kyojin_fg_glu" + ("_situ" if act else ""), input_names=["y2"], output_names=["h"], header="",
                    source=_GLU_SRC.replace("@GLU@", glu_element(limit, act, "4")))


def glu_rows(y2, S, n, limit, act=None):
    """h half [S, n] = fp16(silu(min(a, limit)) * clip(b, -limit, limit)) in f32 (ForeignSwitchGLU._glu), a = rows [0, S) of y2 (gate), b = rows [S, 2 S) (up): one launch.
    act = ("situ", scale_gate, scale_lin): the SiTU form instead (limit unused)."""
    return _glu_kern(limit, act)(inputs=[y2], template=[("NQ", S * n // 4)], grid=(S * n // 4, 1, 1), threadgroup=(256, 1, 1), output_shapes=[(S, n)], output_dtypes=[mx.float16])[0]


class SwitchRows(RowKernels):
    """the gathered GEMVs on DevPack stacks, as the fewest launches; y half [S, H], the caller weighs the slots. fold (the step compiler's MoE tail): gate | up in
    one launch for every format and the activation inside the down launch's input staging. The two orders round differently in the last bit."""

    def __init__(self, glu, S: int, fold: bool = False):
        self.o, self.glu, self.S, self.fold = get_ops("mlx"), glu, S, fold

    def gate_up(self, c, ids):
        sw, (tok, _) = self.glu, KN.slot_rows(self.S, c.k)
        g, u, d = sw.g, sw.u, sw.d
        pair = g.pair_ok(u)
        if not self.fold and pair and g.n % 4 == 0:      # gate | up in one launch, the gated activation in it or in one launch, the same bits
            if one_pair_glu(g.fmt, g.k, self.S):
                return S1.gather_pair(g, u, c.x, tok, ids, glu_element(sw.limit, sw.act_kind))
            return glu_rows(g.gather_pair_raw(u, c.x, tok, ids), self.S, g.n, sw.limit, sw.act_kind)
        a, b = g.gather_pair(u, c.x, tok, ids) if self.fold and pair else (g.gather(c.x, tok, ids), u.gather(c.x, tok, ids))
        if not self.fold:
            return sw._glu(a, b)
        return (a, b) if d.glu_ok() else KQ.glu_rows(a, b, act=sw.act_kind)

    def down(self, c, ids, h):
        d, (_, pairs) = self.glu.d, KN.slot_rows(self.S, c.k)
        return d.gather_glu(*h, pairs, ids, self.glu.act_kind) if isinstance(h, tuple) else d.gather(h, pairs, ids)


class _SwitchPass(ExpertPass):
    """graph/expert_pass on DevPack stacks. whole: each projection decoded as one stack + one gathered matmul (no host readback) when the three stacks fit;
    else one expert at a time through DevPack.apply. The result is y [S, H] in slot order: the caller weighs the slots."""

    def __init__(self, glu, whole):
        self.o, self.glu, self.packs = get_ops("mlx"), glu, {"gate": glu.g, "up": glu.u, "down": glu.d}
        fits = all(p.E is not None and p.fmt != DENSE_FMT and p.E * p.n * p.k * 2 <= GMM_MAX_BYTES for p in self.packs.values())
        self.E, self.cap = glu.g.E, None if whole and fits else 1

    def decode(self, role, s, c):
        return self.glu._stack16(self.packs[role]) if c.ids is None else self.packs[role].expert(c.ids[0])

    def mm(self, role, weight, s, c, rows):
        if c.ids is not None:
            return weight.apply(rows)
        return mx.gather_mm(rows[:, None, :], weight.swapaxes(-1, -2), rhs_indices=s.ids, sorted_indices=True)[:, 0]

    def act(self, s, c, gate, up):
        return self.glu._glu(gate, up)


class ForeignSwitchGLU(nn.Module, ExpertKernels):
    """mlx-lm SwitchGLU drop-in: (x [.., H], inds [.., K]) -> [.., K, H]; silu(gate x) * (up x) -> down. Slots <= GATHER_MAX: one launch per projection
    (expert id read in the kernel). More slots (prefill): the slots are sorted by expert and each expert's rows go through DevPack.apply."""

    limit = None                                       # clamped SwiGLU (GLM-5.3 / DS4.1 swiglu_limit): gate <= limit, |up| <= limit; None = plain silu(gate) * up
    @property
    def act_kind(self):
        """Activation kind of the fused kernels: None = silu-gated (limit above), ("situ", scale_gate, scale_lin) = SiTU (act_kind() builds it from ArchSpec.moe.act).
        Stored outside the module's parameter tree (nn.Module would take a tuple for one); set with set_act_kind."""
        return self.__dict__.get("_act_kind")

    def set_act_kind(self, kind):
        self.__dict__["_act_kind"] = kind

    def __init__(self, gate: DevPack, up: DevPack, down: DevPack, limit: float | None = None, act_kind=None):
        super().__init__()
        self.g, self.u, self.d = gate, up, down
        self.limit = limit
        self.set_act_kind(act_kind)

    def _glu(self, a, b):
        """silu(a) * b in f32, rounded to fp16 (a = gate rows, b = up rows)."""
        a, b = a.astype(mx.float32), b.astype(mx.float32)
        act, sg, sl = self.act_kind or ("silu", 0.0, 0.0)
        return block_math.glu_act(get_ops("mlx"), a, b, act, sg, sl, self.limit or 0.0).astype(mx.float16)

    @staticmethod
    def _stack16(dp):
        """[E, n, k] fp16 decode of a stacked expert pack in one launch (decoded as E * n rows)"""
        v = object.__new__(DevPack)
        v.__dict__.update(dp.__dict__)
        v.n, v.E = dp.E * dp.n, None
        if dp.fmt not in FM.FORMATSK and dp.fmt not in FM.FORMATS8:       # 4-bit classes: [E, n, ...] words and one scale per expert -> E * n rows with one scale per row
            v.qs, v.meta = dp.qs.reshape(v.n, -1), dp.meta.reshape(v.n, -1)
            v.gs, v.rowgs = mx.repeat(dp.gs, dp.n), True
        return v.dequant().reshape(dp.E, dp.n, dp.k)

    def __call__(self, x, inds):
        return run_switch(self, x.astype(mx.float16), inds.astype(mx.uint32))

    @property
    def slots_max(self) -> int:
        """(row, slot) pairs up to which every pair reads its own expert; past it the rows go grouped by expert"""
        g, u, d = self.g, self.u, self.d
        few = g.E and {g.fmt, u.fmt} <= MIN_FORMATS and d.fmt in KQ.FORMATS and not (g.k % 128 or d.k % 128)
        return MIN_GROUPED - 1 if few else GATHER_MAX

    def by_row(self, c):
        S = c.T * c.k
        if 1 < c.T <= 16 and not (S <= GATHER_MAX and self.g.fmt in FM.FORMATSK and self.u.fmt in FM.FORMATSK):
            c.x = mx.contiguous(c.x)        # a strided view (a column slice of a merged sibling output) would be re-copied by every launch that reads it; the plain K-class gather reads the row stride
        if S > self.slots_max or not all(p.fmt != DENSE_FMT and p.gemv_ok() for p in (self.g, self.u, self.d)):
            return None
        return SwitchRows(self, S)

    def grouped(self, c):
        """grouped NAX GEMMs on the stored rows (no fp16 expert stack at all)"""
        S, g, u, d = c.T * c.k, self.g, self.u, self.d
        if S <= self.slots_max:
            return None, ()
        fmt = lambda p: None if not p.E else f"{p.fmt}/rowgs" if p.rowgs else p.fmt
        return Shape(fmt(g), fmt(u), fmt(d), g.E or 0, g.k, d.k, d.n, c.T, c.k), (KNX.NaxGrouped(self, S), KQ.KqGrouped(self, S), *((MT.TileGrouped(self, S),) if nax_available() else ()))

    def routed(self, why):
        FD.fb("kq_gmm", why) if why else FD.fire("kq_gmm")

    def per_expert(self, c):
        return _SwitchPass(self, whole=c.T * c.k > self.slots_max)


# ------------------------------------------------------------------------------------------------------------------------------ same-input groups
class _Group(OutputsGroup):
    """The concatenated matrix of the linears that read one input (entry = its DevPack): the first member called runs the whole group, the others take their
    columns, each once, when called with the same input object."""
    sig_of = SameObject

    def __init__(self, dev: DevPack, cuts):
        super().__init__(range(len(cuts) - 1), dev)
        self.dev, self.cuts, self.stats = dev, cuts, {"launches": 0, "saved": 0, "miss": 0}

    def held(self, x):
        return None


class GroupMember(_MlxLinear):
    """Stand-in for one ForeignLinear of a group: same call, same output (fp16 products of its own rows, bias, out dtype)."""

    def __init__(self, grp: _Group, i: int, src: "ForeignLinear"):
        super().__init__()
        self._g, self._i = grp, i
        self.in_features, self.out_features, self.fmt = src.in_features, src.out_features, src.fmt
        self.out_dtype, self._bias = src.out_dtype, src._bias
        self._ab = (0, src.out_features)                           # this member's output rows in the group matrix

    def _alone(self, x):
        """The member's own rows as a ForeignLinear of their own (built once, views of the group's bytes: a gather kept a second copy of the weights for good;
        weights/pack_objects.ExactMember)."""
        lin = self.__dict__.get("_lin")
        if lin is None:
            dev = self._g.dev.span(*self._ab)
            mx.eval(dev.arrays())
            lin = self.__dict__["_lin"] = ForeignLinear.over(dev, self.out_dtype, self._bias)
        return lin(x)

    def group_of(self, x):
        return self._g, self._i

    def stack(self, dev, x):
        x2 = x.reshape(-1, x.shape[-1])
        return dev.apply_split(x2 if x2.dtype == mx.float16 else cast16(x2), self._g.cuts)

    def __call__(self, x: mx.array) -> mx.array:
        return self.forward(x, self.out_dtype, self._bias)


# ------------------------------------------------------------------------------------------------------------------------------ dense gated MLP
def dense_glu(x, g, u, dn):
    """down(silu(gate(x)) * up(x)) of few rows: the silu * mul is done while the down projection stages its input, so the MLP is gate | up + one launch (no
    separate activation launch). None = these rows or linears are not served."""
    dev, R = getattr(dn, "dev", None), x.size // x.shape[-1]
    if dev is None or not hasattr(dn, "in_features") or R > GEMV8_ROWS:
        return None
    K = dn.in_features
    if isinstance(g, GroupMember) and isinstance(u, GroupMember) and u._g is g._g and (g._i, u._i) == (0, 1) and g._g.cuts == [0, K, 2 * K] and g._g.dev.route(R) in ("_one", "_fp4_rows"):
        h = getattr(g._g.dev, g._g.dev.route(R))(x.reshape(R, -1), glu=True)          # gate | up | activation in one launch, whatever takes the down product
        return dn(h.reshape(*x.shape[:-1], K))
    if not dev.glu_dense_ok(R):
        return None
    if isinstance(g, GroupMember) and isinstance(u, GroupMember):
        grp = g._g
        if u._g is not grp or (g._i, u._i) != (0, 1) or grp.cuts != [0, K, 2 * K]:
            return None
        x2 = x.reshape(-1, x.shape[-1])
        y = grp.dev.apply(x2 if x2.dtype == mx.float16 else x2.astype(mx.float16))
        out = dev.apply_glu(y, y, K, 2 * K)
    elif type(g) is ForeignLinear and type(u) is ForeignLinear and g.dev is not None and u.dev is not None:
        out = dev.apply_glu(g(x).reshape(R, K), u(x).reshape(R, K))
    else:
        return None
    return out.reshape(*x.shape[:-1], dn.out_features)


def stored_rows_on_device(fmt: str, k: int) -> bool:
    """rows of a stored table (format name `fmt`, row length k) can be gathered on the device: Metal is the default device and stored_rows_ok"""
    if not (mx.metal.is_available() and mx.default_device().type == mx.DeviceType.gpu):
        return False
    return stored_rows_ok(fmt.upper(), k)
