# SPDX-License-Identifier: MIT
"""MLX wrappers (mx.fast.metal_kernel) around the generated mul1 Metal sources. Needs mlx on Apple Silicon."""
from __future__ import annotations

import threading
import functools
import copy
import re
from pathlib import Path

from . import flags as _flags

import numpy as np
import mlx.core as mx

from ...graph.lazy_fold import _lazy_get, _lazy_put
from ...ref.exl3_k import exl3_k_from_width, tbits
from . import metal_src as S
from . import tuning as TN

MAX_ROWS = 4
FUSE_ROWS = int(_flags.value("fuse_rows"))      # rows of the one-launch fused dense linears: 0 = MAX_ROWS (today), 5 .. 8 = a verify block takes the plain step's fused launch (fuse_rows(), read per call)
FUSE_ROWS_CAP = 8
RG_ROWS = 8          # rows per row group of the many-rows GEMV (a group shares one trellis decode; 8 measured 5-8 % faster than 4 at 16-24 rows, 16 not faster): any of 4, 8, 16 gives the same bits
_cache: dict = {}


def fuse_rows() -> int:
    """Most rows a fused dense launch (Mul1Gemv.fused, same-input groups, grouped wo_a) takes: MAX_ROWS, or KYOJIN_FUSE_ROWS (5 .. FUSE_ROWS_CAP) when set."""
    return max(MAX_ROWS, min(FUSE_ROWS, FUSE_ROWS_CAP))


def to_words(trellis: np.ndarray) -> mx.array:
    """int16 [ti, tj, 16K] -> flat uint32 mx.array (little-endian view; tile (kt, nt) at (kt*tj + nt) * 8K)."""
    return mx.array(np.ascontiguousarray(trellis.astype("<i2")).view("<u4").reshape(-1))


def _kern(key, name, input_names, output_names, source, header=None, **kw):
    """The one kernel cache of ext/mlx. key None: the content (name, source, header) is the key; else (name, key).
    name: text, or a callable (names with a per-build counter): then key alone is the entry. input_names / output_names: a list or "a b c". source / header: text, or a
    callable that builds it on the first use only; header None = metal_src.HEADER."""
    k = (name, source, header) if key is None else key if callable(name) else (name, key)
    kern = _cache.get(k)
    if kern is None:
        head = S.HEADER if header is None else header() if callable(header) else header
        kern = _cache[k] = mx.fast.metal_kernel(name=name() if callable(name) else name, input_names=input_names.split() if isinstance(input_names, str) else input_names,
                                                output_names=output_names.split() if isinstance(output_names, str) else output_names,
                                                source=source() if callable(source) else source, header=head, **kw)
    return kern


_const: dict = {}


def mlx_headers(*names: str, skip: tuple = ()) -> str:
    """the installed mlx kernel headers `names` with their mlx includes inlined, each file once (the metal_kernel JIT has no include path to them);
    `skip`: headers left out with what they include"""
    base = "mlx/backend/metal/kernels/"
    root, seen = Path(mx.__file__).parent / "include", {base + n for n in skip}

    def inline(rel: str) -> str:
        if rel in seen:
            return ""
        seen.add(rel)
        out = []
        for line in (root / rel).read_text().splitlines():
            m = re.match(r'\s*#include\s+"(mlx/[^"]+)"', line)
            if m:
                out.append(inline(m.group(1)))
            elif not line.strip().startswith("#pragma once"):
                out.append(line)
        return "\n".join(out)
    return "\n".join(inline(base + n) for n in names)


def u32(values) -> mx.array:
    """a kernel parameter array"""
    return mx.array(values, dtype=mx.uint32)


def const(key, make):
    """The one cache of constant device arrays (permutations, slot ids, zeros): make() on the first use of key."""
    v = _const.get(key)
    if v is None:
        v = _const[key] = make()
    return v


def slot_rows(S: int, K: int):
    """For S slots of K per token: (row of x of each slot, slot ids), uint32. Kept for decode sizes only: prompt chunks come in any number of rows."""
    def make():
        return mx.array((np.arange(S) // K).astype(np.uint32)), mx.array(np.arange(S).astype(np.uint32))
    return const(("slot_rows", S, K), make) if S <= 1024 else make()


def evaled(a):
    """a, evaluated: a cached constant that a compiled program takes as an input."""
    mx.eval(a)
    return a


def decode_wr(words: mx.array, K: int, kt: int, nt: int, cb: str = "mul1") -> mx.array:
    """Wr^T fp16 [n, k] (bit-exact against ref_numpy.decode_tiles(...).T)."""
    kern = _kern(("dec", K, cb), name=f"kyojin_{cb}_decode_k{K}", input_names=["trellis", "params"],
                 output_names=["w"], source=S.decode_source(K, cb))
    params = mx.array([kt, nt], dtype=mx.uint32)
    return kern(inputs=[words, params], template=[("BITS", tbits(K))], grid=(kt * nt * 8, 1, 1), threadgroup=(256, 1, 1),
                output_shapes=[(nt * 16, kt * 16)], output_dtypes=[mx.float16])[0]


_rot_cache: dict = {}


def rot(x: mx.array, suh: mx.array, out_dtype: mx.Dtype = mx.float32, fq8: bool = False, perm: bool = False) -> mx.array:
    """xh = H128(x * suh) / sqrt(128). x: (rows, k) fp16/fp32, k % 128 == 0; out fp32 (default) or fp16.
    suh must already be fp16. Everything but the launch is cached: python overhead is on the decode critical path.
    fq8 (fp16 x): x is first rounded through the fp8 e4m3 / ue8m0 fake quant (blocks of 32), as `fake_quant_fp8_ue8m0(x)` would give, in the same launch.
    perm: k permuted inside 16-blocks (input layout of the fused EXL3 + NAX GEMM, metal_nax)."""
    rows, k = x.shape
    key = (x.dtype, out_dtype, k, fq8, perm)
    ent = _rot_cache.get(key)
    if ent is None:
        ih, oh = x.dtype == mx.float16, out_dtype == mx.float16
        assert x.dtype in (mx.float16, mx.float32) and out_dtype in (mx.float16, mx.float32)
        kern = _kern(("rot", ih, oh, fq8, perm), name=f"kyojin_rot_{'h' if ih else 'f'}{'h' if oh else 'f'}{'_fq' if fq8 else ''}{'_p' if perm else ''}",
                     input_names=["x", "suh", "params"], output_names=["xh"], source=S.rot_source(ih, oh, fq8, perm))
        ent = _rot_cache[key] = (kern, mx.array([k], dtype=mx.uint32))
    kern, params = ent
    grid, tg = S.had_grid(k // 128, rows)
    return kern(inputs=[x, suh if suh.dtype == mx.float16 else suh.astype(mx.float16), params], grid=grid, threadgroup=tg,
                output_shapes=[(rows, k)], output_dtypes=[out_dtype])[0]


def fin_kernel(out_dtype: mx.Dtype, part_dtype: mx.Dtype = mx.float32):
    """Finalize kernel: y = H128(sum of partials) / sqrt(128) * svh. Partials fp32 (GEMV) or fp16 (dense prefill matmul)."""
    ph = part_dtype == mx.float16
    return _kern(("fin", ph), f"kyojin_final_{str(out_dtype).split('.')[-1]}_{'h' if ph else 'f'}", "part svh params", "y", lambda: S.final_source(ph))


def launch_fin(kern, part: mx.array, svh: mx.array, params: mx.array, out_dtype: mx.Dtype, rows: int, n: int, dims: tuple) -> mx.array:
    """The one launch of a `fin_kernel`: partials + svh -> [rows, n]; dims = (grid, threadgroup)."""
    return kern(inputs=[part, svh, params], template=[("OT", out_dtype)], grid=dims[0], threadgroup=dims[1], output_shapes=[(rows, n)], output_dtypes=[out_dtype])[0]


FILL_IDLE_SLACK = 8     # a k-split may leave up to 1 / this of the slices without tiles (12.5 % at 8)


def pick_tgk(kt: int, blocks: int, ws: int = 4, target_tgs: int | None = None, min_slices: int | None = None,
             slack: int | None = FILL_IDLE_SLACK) -> int:
    """k-splits across threadgroups until ~target_tgs threadgroups exist (powers of two), each warp keeping at least `min_slices` 16-element k tiles.
    target_tgs / min_slices default to the device fill (tuning.fill_tgs / fill_min_tiles: 8 threadgroups per GPU core, and the tiles per warp fall with
    the core count), so the small linears of a decode step fill a wide GPU; on the 10-core Air both are the 512 / 8 the constants were measured with,
    A split whose k slices do not tile `kt` exactly is allowed up to `slack` (None: always; the empty slices skip
    the weight loop and only run the prologue and the zero partial store). Only the number of k-splits changes: the partials are still summed in k order,
    a rounding at 1e-7 relative."""
    if target_tgs is None:
        target_tgs = TN.fill_tgs()
    if min_slices is None:
        min_slices = TN.fill_min_tiles()
    tgk = 1
    while blocks * tgk < target_tgs:
        s = ws * tgk * 2                                            # k slices of the next split
        chunk = -(-kt // s)                                         # 16-element tiles per slice
        if kt // s < min_slices or (slack and s * chunk * slack > kt * (slack + 1)):
            break
        tgk *= 2
    return tgk


ROWS_TGK_MIN = 5         # rows from which a multi-row GEMV launch re-picks its k-split
ROWS_TGK_DIV = 4   # the T=1 fill target / this = the threadgroup target of a multi-row launch


def rows_tgk(kt: int, blocks: int, rows: int, base: int) -> int:
    """k-split of a `rows`-row GEMV launch. The 1-row split fills the GPU (tuning.fill_tgs threadgroups) because one row is bandwidth-starved; with 5..8 rows each
    threadgroup already carries `rows` FMA chains per decoded weight, so the same split only adds partial-sum traffic and finalize work: measured on a 64-core M5 Ultra
    (dependent chains, all Mac EXL3 shapes) 6..8 rows run 10-28 % faster at ~1/4 of the 1-row threadgroup count. Only the number of k-splits changes (partials are summed in
    k order, ~1e-7 relative); rows < ROWS_TGK_MIN keep `base`."""
    if rows < ROWS_TGK_MIN:
        return base
    return max(1, min(base, pick_tgk(kt, blocks, target_tgs=max(1, TN.fill_tgs() // ROWS_TGK_DIV))))


def param_sets(head: list, stride: int, n: int) -> list:
    """n parameter vectors head + [i * stride] (the counter offset of set i) as evaluated rows of ONE uint32 array: one buffer, not n."""
    allp = mx.array([list(head) + [i * stride] for i in range(n)], dtype=mx.uint32)
    rows = [allp[i] for i in range(n)]
    mx.eval(*rows)
    return rows


_TRACE = threading.local()


def traced(fn):
    """fn as the body mx.compile traces. Python runs a traced body once, so a counter set picked in it would be the program's for good and two runs of
    the program in flight would count in one buffer (wrong sums): every launch made under this takes counters of its own (fresh_counters)."""
    @functools.wraps(fn)
    def body(*args, **kwargs):
        _TRACE.depth = getattr(_TRACE, "depth", 0) + 1
        try:
            return fn(*args, **kwargs)
        finally:
            _TRACE.depth -= 1
    return body


def tracing() -> bool:
    return getattr(_TRACE, "depth", 0) > 0


def fresh_counters(after: mx.array, n: int) -> mx.array:
    """n zeroed uint32 arrival counters, new at every run of the program that holds them. after: an array of the pass (the launch's input): the fill
    hangs on it, so a compiled program cannot keep it as a constant. At least 16: MLX binds a smaller input in the constant address space."""
    n = max(16, n)
    kern = _kern(("counters",), name="kyojin_counters", input_names=["after"], output_names=["ctr"], header="",
                 source="(void)after; ctr[thread_position_in_grid.x] = 0u;")
    return kern(inputs=[after], grid=(n, 1, 1), threadgroup=(min(n, 256), 1, 1), output_shapes=[(n,)], output_dtypes=[mx.uint32])[0]


def fold_key(eps: float | None, add: bool = False, stored: bool = True) -> tuple[tuple, str]:
    """(cache key, name suffix) of a fused kernel that computes the norm of its input row and / or adds a residual row to its output"""
    key = () if eps is None and not add else ((eps, add) if stored else (eps, add, stored),)
    return key, ("" if eps is None else "_n%x" % int(np.float32(eps).view(np.uint32))) + ("" if stored else "_sum") + ("_add" if add else "")


class Mul1Gemv:
    """y = layer(x) for one mul1 linear: rot -> partial GEMV (trellis decode + dot) -> finalize (sum, H128, svh)."""

    def __init__(self, trellis: np.ndarray, suh: np.ndarray, svh: np.ndarray, rows: int = 1,
                 out_dtype: mx.Dtype = mx.float32, prefetch: bool = False, tgk: int | None = None, cb: str = "mul1"):
        kt, nt, w = trellis.shape
        self.K, self.kt, self.nt, self.rows = exl3_k_from_width(w, "trellis"), kt, nt, rows
        assert rows <= MAX_ROWS and (nt * 16) % 128 == 0 and (kt * 16) % 128 == 0
        self.k, self.n, self.blocks = kt * 16, nt * 16, nt // 8
        self.out_dtype, self.prefetch, self.cb = out_dtype, prefetch, cb
        self.dcb = S.dense_cb(cb, rows)                                  # dense decode cut, read when the kernel is built
        self.tgk = tgk or pick_tgk(kt, self.blocks)
        self.words = trellis.view(mx.uint32).reshape(-1) if isinstance(trellis, mx.array) else to_words(trellis)
        self.suh, self.svh = mx.array(suh), mx.array(svh)
        self.params = mx.array([kt, nt, self.tgk], dtype=mx.uint32)
        self.fparams = mx.array([self.tgk, self.n, rows], dtype=mx.uint32)
        self._kerns: dict = {}
        self.kern = self._gemv_kern(self.dcb)
        self.fin = fin_kernel(out_dtype)
        self._fsuh = self.suh if self.suh.dtype == mx.float16 else self.suh.astype(mx.float16)
        self._fsvh = self.svh if self.svh.dtype == mx.float16 else self.svh.astype(mx.float16)
        self.fused_init()
        mx.eval(self.words, self.suh, self.svh, self.params, self.fparams, self._fsuh, self._fsvh, self._fctr, *self._fparams)

    def _gemv_kern(self, dcb: str):
        """The partial GEMV of this module's row count under decode cut `dcb`."""
        k = self._kerns.get((dcb, self.rows))
        if k is None:
            k = self._kerns[(dcb, self.rows)] = _kern(("gemv", self.K, self.rows, self.prefetch, dcb), name=f"kyojin_{dcb}_gemv_k{self.K}_m{self.rows}_p{int(self.prefetch)}",
                                                      input_names=["xh", "trellis", "params"], output_names=["part"], header=S.dense_header(dcb),
                                                      source=S.gemv_source(self.K, self.rows, self.prefetch, dcb))
        return k

    def with_rows(self, rows: int, tgk: int | None = None) -> "Mul1Gemv":
        """This GEMV (shared weights) set to finalize `rows` rows; with `tgk` also to run them: its own k-splits, parameters, kernel and
        fused counters (the copy must not share the base's)."""
        g = copy.copy(self)
        g.rows = rows
        if tgk:
            g.tgk, g.params, g.dcb = tgk, u32([g.kt, g.nt, tgk]), S.dense_cb(g.cb, rows)      # the codebook may differ since load
            g.fused_init()
        g.fparams = u32([g.tgk, g.n, rows])
        if tgk:
            g.kern = g._gemv_kern(g.dcb)
        return g

    def partial(self, xh: mx.array) -> mx.array:
        dcb = self.dcb = S.dense_cb(self.cb, self.rows)
        self.kern = self._gemv_kern(dcb)
        return self.kern(inputs=[xh, self.words, self.params], template=[("BITS", tbits(self.K)), ("MR", self.rows)],
                         grid=(self.blocks * 256, self.tgk, 1), threadgroup=(256, 1, 1),
                         output_shapes=[(self.tgk, self.rows, self.n)], output_dtypes=[mx.float32])[0]

    def partial_rows(self, xh: mx.array, rows: int, params: mx.array, mr: int = MAX_ROWS) -> mx.array:
        """All `rows` rows (any number) in ONE launch: row groups of `mr` rows on grid z, the trellis decode shared by the rows of a group
        (metal_src.gemv_rg_source). params [kt, nt, tgk, rows, 1]."""
        dcb = self.dcb = S.dense_cb(self.cb, rows)
        kern = _kern(("gemvrg", self.K, dcb, mr), name=f"kyojin_{dcb}_gemvrg_k{self.K}_m{mr}",
                     input_names=["xh", "trellis", "params"], output_names=["part"], header=S.dense_header(dcb),
                     source=S.gemv_rg_source(self.K, dcb, mr))
        return kern(inputs=[xh, self.words, params], template=[("BITS", tbits(self.K)), ("MR", mr)],
                    grid=(self.blocks * 256, self.tgk, (rows + mr - 1) // mr), threadgroup=(256, 1, 1),
                    output_shapes=[(self.tgk, rows, self.n)], output_dtypes=[mx.float32])[0]

    def finalize(self, part: mx.array) -> mx.array:
        return launch_fin(self.fin, part, self.svh, self.fparams, self.out_dtype, self.rows, self.n, S.had_grid(self.blocks, self.rows))

    FUSED_SETS = 64                     # counter sets, handed out round robin: calls of one module that may run concurrently must not share one. MLX runs independent launches
                                            # concurrently: 16 row chunks of a 64-row multi-user call, or 40 solo rows in one graph, overran 8 sets (two launches on one counter = wrong sums)
    FUSED_SMEM_FLOATS = 7000            # threadgroup memory budget of the fused kernel (32 KB)

    def can_fuse(self, rows: int) -> bool:
        half = S.half_on(rows) and not S.af_fold(S.dense_cb(self.cb, rows))
        ok = self._cf.get((rows, half))
        if ok is None:
            x_elem = rows * S.fused_dims(self.kt, self.tgk)
            x_floats = (x_elem + 1) // 2 if half else x_elem            # half-staged x uses 2 B/elem; reduction reuses sm as 512 * rows floats
            ok = self._cf[(rows, half)] = not (self.tgk & (self.tgk - 1)) and \
                max(x_floats, 512 * rows) <= self.FUSED_SMEM_FLOATS
        return ok and rows <= fuse_rows()

    def fused_init(self) -> None:
        """Counters (zeros, never reset: the kernel counts modulo TGK) and parameter sets of the fused kernel. Plain constants: safe to call while tracing."""
        stride = self.blocks + S.pair_slots(self.blocks)
        self._fctr = mx.array(np.zeros(self.FUSED_SETS * stride, dtype=np.uint32))
        self._fparams = param_sets([self.kt, self.nt, self.tgk], stride, self.FUSED_SETS)
        self._fnext = 0
        self._cf: dict = {}                                 # rows -> can_fuse (static per module)
        self._fc: dict = {}                                 # (rows, fp16 input, fq8) -> everything fused() needs but the input arrays (host cost: the graph build is on the decode critical path)

    def _half_on(self, rows: int) -> bool:
        """Packed-fp16 row FMAs: S.half_on, but never with an affine-folded decode (mul1fd returns the bare byte sum, the affine is applied per output).
        The class follows the row count, not the path: a fused block of up to fuse_rows() rows keeps the FMA class its rows have in an <= MAX_ROWS
        launch (HALF_ROWS 4: rows 4..8 packed fp16), so a verify row's bits do not change with the depth the planner picked."""
        return rows <= fuse_rows() and S.half_on(rows) and not S.af_fold(self.dcb)

    def _fused_entry(self, rows: int, ih: bool, fq8: bool, half: bool, dcb: str, eps: float | None = None, add: bool = False, stored: bool = True) -> tuple:
        xsr = S.fused_dims(self.kt, self.tgk)
        grid, tg = (self.blocks * 256, self.tgk, 1), (256, 1, 1)
        shapes, dts = [(self.tgk, rows, self.n), (rows, self.n)], [mx.float32, self.out_dtype]
        tmpl = [("BITS", tbits(self.K)), ("MR", rows), ("OT", self.out_dtype)]
        hk = (S.HALF_FLUSH,) if half else ()
        fold, tag = fold_key(eps, add, stored)
        if add:                                                     # + the squares of the row per 128 columns (metal_src.with_add)
            shapes, dts = shapes + [(self.blocks,)], dts + [mx.float32]

        def source():
            s = S.fused_source(self.K, rows, dcb, ih, fq8, xsr, True, half=half)
            s = s if eps is None else S.with_norm(s, eps, stored)
            return S.with_add(s) if add else s
        kern = _kern(("fused", self.K, rows, dcb, ih, fq8, xsr) + hk + fold,
                     name=f"kyojin_{dcb}_fused_k{self.K}_m{rows}_{'h' if ih else 'f'}{'_fq' if fq8 else ''}_x{xsr}_p1{'_hf%d' % S.HALF_FLUSH if hk else ''}{tag}",
                     input_names=["x", "suh", "svh", "trellis", "params", "ctr"] + (["nw"] + ["hsq"] * stored) * (eps is not None) + ["rs"] * add, output_names=["part", "y"] + ["sqo"] * add,
                     header=S.dense_header(dcb), source=source)
        return (kern, tmpl, grid, tg, shapes, dts)

    def fused(self, x: mx.array, fq8: bool = False) -> mx.array:
        """rot + GEMV + finalize in one launch (see metal_src.fused_source); bit-identical to __call__. x: (rows, k) fp16 / fp32, rows == self.rows.
        One fp16 row: a pending norm of x is computed here, and the output carries the launch that adds a residual row to it (graph/lazy_fold)."""
        if x.shape[0] != 1 or x.dtype != mx.float16 or self.out_dtype != mx.float16:
            return self._fused(x, fq8)
        x, *norm = _lazy_get(x, "norm") or (x,)
        return _lazy_put(self._fused(x, fq8, *norm), "plus", (lambda r: self._fused(x, fq8, *norm, add=r),))

    def _fused(self, x: mx.array, fq8: bool, nw=None, eps: float | None = None, hsq=None, add=None) -> mx.array | list:
        rows = x.shape[0]
        dcb = self.dcb = S.dense_cb(self.cb, rows)
        key = (rows, x.dtype == mx.float16, fq8, self._half_on(rows), dcb, eps, add is not None, eps is None or hsq is not None)
        ent = self._fc.get(key)
        if ent is None:
            ent = self._fc[key] = self._fused_entry(*key)
        kern, tmpl, grid, tg, shapes, dts = ent
        if tracing():
            params, ctr = self._fparams[0], fresh_counters(x, self._fctr.size // self.FUSED_SETS)
        else:
            n, ctr = self._fnext, self._fctr
            params = self._fparams[n]
            self._fnext = n + 1 if n + 1 < self.FUSED_SETS else 0
        y = kern(inputs=[x, self._fsuh, self._fsvh, self.words, params, ctr] + [a for a in (nw, hsq, add) if a is not None], template=tmpl, grid=grid,
                    threadgroup=tg, output_shapes=shapes, output_dtypes=dts)[1:]
        return y[0] if add is None else y

    def __call__(self, x: mx.array, fq8: bool = False) -> mx.array:
        return self.finalize(self.partial(rot(x, self.suh, fq8=fq8)))
