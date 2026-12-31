# SPDX-License-Identifier: MIT
"""One EXL3 linear run, written once (`Exl3Run`): rows, route (engine/exl3_route), launch, decode + matmul by column slices, bias and shapes. No array
library here and no kernel source: `TorchExl3Linear` and `MlxExl3Linear` name the launch of each route and give the array steps of the decode body."""
from __future__ import annotations

import os
from functools import cache, cached_property, partial

from kyojin_core import ext as kext
from kyojin_core.engine import exl3_route as R
from kyojin_core.engine.exl3_route import is_row_invariant
from kyojin_core.engine.exl3_state import AHadScratch, SideFlag, cached, switched_on
from kyojin_core.graph.ops import get_ops
from kyojin_core.ref.exl3_k import exl3_k_from_width, exl3_k_value
from kyojin_core.weights.exl3_stack import CB_CODE

DEC_COUNTERS = 16384
WIDE_SCRATCH_FLOATS = 16 << 20
MAX_RECONSTRUCT_SLICE_N = 16384
_torch_ops = cache(partial(get_ops, "torch"))
_dec_workspaces, _wide_scratches, _gemv_probes, _wmma_probes = {}, {}, {}, {}
_a_had = AHadScratch()
side_workspace = SideFlag()      # `with side_workspace:` -> dec_workspace() returns the SIDE pair (forked capture stream)


def is_hip() -> bool:
    return _torch_ops().hip_build()


@cache
def torch_knobs():
    return R.torch_knobs(is_hip(), os.environ)


def workspace(pool: dict, key: str, floats: int, device) -> tuple:
    """stream-ordered fp32 scratch + int32 arrival counters of the decode kernels, one pair per key of `pool`"""
    o = _torch_ops()
    return cached(pool, key, lambda: (o.zeros(floats, "float32", device), o.zeros(DEC_COUNTERS, "int32", device)))


def side_workspace_ready(device) -> None:
    """create the side-stream workspace now (eagerly: never inside a graph capture) -- see side_workspace"""
    workspace(_dec_workspaces, str(device) + "#side", torch_knobs().dec_scratch_floats, device)


def dec_workspace(device) -> tuple:
    """Stream-ordered fp32 scratch + int32 arrival counters shared across launches on `device`."""
    return workspace(_dec_workspaces, str(device) + ("#side" if side_workspace.on else ""), torch_knobs().dec_scratch_floats, device)


def wide_scratch(device):
    return cached(_wide_scratches, str(device), lambda: _torch_ops().zeros(WIDE_SCRATCH_FLOATS, "float32", device))


def a_had_scratch(device, rows: int, kin: int):
    o = _torch_ops()
    return _a_had.get(str(device), rows, kin, o.stream_capturing(), lambda *shape: o.empty(shape, "float16", device), lambda b: b.numel())


def a_had_capture_bytes() -> tuple:
    return _a_had.capture_bytes()


def _probe(pool: dict, ext, name: str, device) -> int:
    return R.device_probe(pool, ext, name, is_hip(), lambda: _torch_ops().resolved_device(device).index)


def wmma_family(ext, device) -> int:
    """RDNA WMMA family of `device` (gfx11.5 = 2), 0 = none"""
    return _probe(_wmma_probes, ext, "exl3_gemv_wmma_family", device)


class Exl3Run:
    """One call of an EXL3 linear, whatever launches it. The plan gives `route(rows, *at)`; RUN names the launch of each route, called as
    launch(x2 [rows, in], rows, *how), `how` = what the backend's caller chooses (output dtype | fp8 input). `_fp(x)`: the rows in a dtype and layout
    the kernels take. `decoded` is the launch every backend has: `recon` (ReconPlan), `_rotate`, `_weight`, `_product`, `_finish`, and `_sink` where
    the products land in buffers."""
    RUN: dict = {}

    def serve(self, x, at: tuple, *how):
        shape = x.shape
        x2 = self._fp(x if len(shape) == 2 else x.reshape(-1, shape[-1]))        # rows already: no reshape node in a lazy graph
        rows = x2.shape[0]
        y = getattr(self, self.RUN[self.route(rows, *at)])(x2, rows, *how)
        if self._bias is not None:
            y += self._bias                                                  # torch: in place, the output keeps the caller's dtype
        return y if len(shape) == 2 else y.reshape(*shape[:-1], self.out_features)

    def _sink(self, x2, rows: int, p, *how):
        """the buffers of one decode + matmul, None where a product is a value"""
        return None

    def products(self, xh, p, sink=None) -> list:
        """rotated rows times the fp16 weight, decoded `step` output columns at a time: one product per slice"""
        N = self.out_features
        return [self._product(xh, self._weight(n0, min(n0 + p.step, N), p, sink), n0, sink) for n0 in range(0, N, p.step)]

    def decoded(self, x2, rows: int, *how):
        """decode + matmul: the rows rotated (unless the rotation rides in the weight), the products, the output transform"""
        p = self.recon(rows, *how)
        sink = self._sink(x2, rows, p, *how)
        return self._finish(self.products(x2 if p.fused else self._rotate(x2, *how), p, sink), rows, p, sink)


class TorchExl3Linear(Exl3Run, R.TorchLinearPlan):
    """y = x @ W.T on the ext trellis kernels (CUDA / ROCm). Hooks over the planner's: `_workspace(device)` / `_wide(device)` (scratch),
    `_a_had(device, rows)`, `_few()`, the launches `_split_rows`, `_few_rows`, `_one_launch`, `_rows_launch`, `_gemm_launch`, `_gemv_launch`, and `hip_build()`."""

    RUN = {"rows": "_split_rows", "few": "_few_rows", "dec": "dec_gemv", "dec_rows": "dec_gemv_r", "gemm": "_gemm", "gemv": "_gemv", "recon": "decoded"}
    _bias = None
    max_slice = MAX_RECONSTRUCT_SLICE_N
    hip_build = staticmethod(is_hip)

    def __init__(self, config, in_features: int, out_features: int, *, suh, svh, trellis, mcg=None, mul1=None, bias=None, key: str | None = None):
        """`config` is unused: the positional signature of the external served LinearEXL3, which the same call sites construct"""
        o = _torch_ops()
        self.ext = kext.load_ext()
        self.key = key
        self.in_features, self.out_features = int(in_features), int(out_features)
        self.trellis, self.suh, self.svh = o.contiguous(trellis), o.contiguous(suh), o.contiguous(svh)
        self.K = exl3_k_value(self.trellis.shape[-1])
        self.mcg, self.mul1 = mcg is not None, mul1 is not None
        self.cbk = CB_CODE[self._book]
        self._bias = None if bias is None else o.contiguous(o.cast(bias, "float16") if o.is_dtype(bias, "float32") else bias)
        self.dec_ok = self.dec_supported()
        self.dec_group = self.dec_ok or self.dec_group_supported()

    def _family(self, ext, device) -> int:
        return wmma_family(ext, device)

    def _dec_built(self) -> bool:
        return is_hip() and hasattr(self.ext, "exl3_dec_gemv")

    @cached_property
    def _book(self) -> str:
        return "mcg" if self.mcg else "mul1" if self.mul1 else "3inst"

    def _gemm_ok(self) -> bool:                                 # CUDA: batch 1..192, integral K
        return not is_hip() and isinstance(self.K, int) and hasattr(self.ext, "exl3_gemm")

    def _gemv_ok(self, rows: int, device) -> bool:
        return (is_hip() and switched_on("EXL3_GEMV") and hasattr(self.ext, "exl3_gemv") and bool(_probe(_gemv_probes, self.ext, "exl3_gemv_supported", device))
                and self.gemv_shape_ok() and self._hip_gemv_rows_ok(self.ext, device, rows))

    def _workspace(self, device):
        return dec_workspace(device)

    def _wide(self, device):
        return wide_scratch(device)

    def _a_had(self, device, rows: int):
        return a_had_scratch(device, rows, self.in_features)

    def _out(self, x2, out_dtype):
        return _torch_ops().empty((x2.shape[0], self.out_features), out_dtype or self.default_out_dtype, x2.device)

    def _fp(self, x):
        o = _torch_ops()
        x = o.contiguous(x)
        return x if o.is_dtype(x, "float16") else o.cast(x, "float16")

    def forward(self, x, params: dict | None = None, out_dtype=None):
        return self.serve(x, ((params or {}).get("reconstruct"), x.device), out_dtype)

    def dec_gemv(self, x2, rows: int, out_dtype, *, epi_gate=None, epi_add=None):
        """one row, 1 launch with both Hadamards inside (gfx11.5). epi_gate (fp16 [1] gate LOGIT) / epi_add (fp16 contiguous [N], never y itself): the
        epilogue of the launch, bitwise the unfused ops y = half(down(x)); t = half(y * sigmoid(g)); out = half(t + r) (needs ext.dec_gemv_epi); both
        None = the plain kernel"""
        y = self._out(x2, out_dtype)
        epi = {} if epi_gate is None and epi_add is None else dict(epi_gate=epi_gate, epi_add=epi_add)
        self._one_launch(x2, y, *self._workspace(x2.device), **epi)
        return y

    def dec_gemv_r(self, x2, rows: int, out_dtype):
        y = self._out(x2, out_dtype)
        scratch, counters = self._workspace(x2.device)
        R.rows_with_fallback(rows, lambda a, b: self._try_rows(x2[a:b], y[a:b], scratch, counters),
                             lambda a, b: self._try_rows(x2[a:b], y[a:b], self._wide(x2.device), counters),
                             lambda a, b: self._one_launch(x2[a:b], y[a:b], scratch, counters))
        return y

    def _try_rows(self, x2, y2, scratch, counters) -> bool:
        """one row-kernel launch; False when its split-K partials do not fit `scratch` / `counters`"""
        return R.scratch_fits(lambda: self._rows_launch(x2, y2, scratch, counters))

    def _had_launch(self, launch, x2, rows: int, out_dtype):
        """a kernel that rotates into the shared A_had scratch: launch(x2, y2, a_had)"""
        y = self._out(x2, out_dtype)
        launch(x2, y, self._a_had(x2.device, rows))
        return y

    def _gemm(self, *a):
        return self._had_launch(self._gemm_launch, *a)

    def _gemv(self, *a):
        return self._had_launch(self._gemv_launch, *a)

    # ---- decode + matmul: the products are written into one output buffer, the weight slices share one scratch
    def recon(self, rows: int, out_dtype):
        return R.recon_plan(rows, kin=self.in_features, nout=self.out_features, hip=self.hip_build(),
                            out_f32=(out_dtype or self.default_out_dtype) == _torch_ops().dtype("float32"), max_slice=self.max_slice, env=os.environ)

    def _sink(self, x2, rows: int, p, out_dtype):
        """(result, fp16 or result-typed product rows, weight scratch)"""
        o, y = _torch_ops(), self._out(x2, out_dtype)
        return y, o.empty(y.shape, "float16", x2.device) if p.via_f16 else y, o.empty((self.in_features * p.step,), "float16", self.trellis.device)

    def _rotate(self, x2, out_dtype):
        xh = _torch_ops().empty(x2.shape, "float16", x2)
        self.ext.had_r_128(x2, xh, self.suh, None, 1.0)
        return xh

    def _weight(self, n0: int, n1: int, p, sink):
        ext, book = self.ext, (float(self.K), self.mcg, self.mul1)
        w = sink[2][:self.in_features * (n1 - n0)].view(self.in_features, n1 - n0)
        if p.fused:
            ext.reconstruct_had_slice(w, self.trellis, self.suh, self.svh[n0:], *book, n0)
        elif p.step == self.out_features:
            ext.reconstruct(w, self.trellis, *book)
        else:
            ext.reconstruct_slice(w, self.trellis, *book, n0)
        return w

    def _product(self, xh, w, n0: int, sink):
        self.ext.hgemm_recon(xh, w, sink[1][:, n0:n0 + w.shape[1]])

    def _finish(self, parts, rows: int, p, sink):
        y, y2, _ = sink
        if not p.fused:
            self.ext.had_r_128(y2, y2, None, self.svh, 1.0)
        return y.copy_(y2) if p.via_f16 else y


class MlxExl3Linear(Exl3Run, R.MlxLinearPlan):
    """y = layer(x) for x (..., in_features) on the Mac kernels; out dtype fp16. The launch sequences of every route are here; the kernel modules
    are the hooks: `kn` (GEMV, rot, decode, finalize), `nax_mod` (fused NAX matmul), `tile_mod` (tile product, fused output transform), `mma_mod` (simdgroup_matrix
    GEMV), `tn_mod` (chip tuning), `_floats` (fp16, fp32 dtypes). Arrays are private attributes (not module parameters)."""

    RUN = {"fused": "_solo", "gemv": "_solo", "mma": "_mma", "many": "_many", "ksplit": "_ksplit", "tile": "_tile", "fin": "_nax_fin", "nax": "_nax_mm",
           "decode": "decoded"}

    def __init__(self, trellis, suh, svh, bias=None, cb: str = "mcg", out_dtype=None):
        super().__init__()
        out_dtype = self._floats[0] if out_dtype is None else out_dtype
        kt, nt, w = trellis.shape
        self.in_features, self.out_features, self.K, self.cb = kt * 16, nt * 16, exl3_k_from_width(w, "trellis"), cb
        self.fused_max = self.tn_mod.chip().get("dense_fused_max", self.DENSE_FUSED_MAX)
        self.out_dtype = out_dtype
        self._kt, self._nt = kt, nt
        base = self.kn.Mul1Gemv(trellis, suh, svh, rows=1, out_dtype=out_dtype, cb=cb)
        self._g, self._words, self._suh, self._svh = {1: base}, base.words, base.suh, base.svh
        self._bias = bias.astype(out_dtype) if bias is not None else None
        self._nax = None                                    # (SingleStack, eids) on first use
        self._nax_rows: dict = {}                           # rows -> (rowoff, cfg)
        self._rg = {}

    def _gemv(self, rows: int):
        base = self._g[1]                                   # 5..8 rows: fewer k-splits than the 1-row fill (kernels.rows_tgk)
        return cached(self._g, rows, lambda: base.with_rows(rows, self.kn.rows_tgk(base.kt, base.blocks, rows, base.tgk)))

    def _fin_args(self, ks: int, rows: int) -> tuple:
        """(finalize params, finalize grid) of `rows` rows summed over `ks` partials"""
        return self.kn.u32([ks, self.out_features, rows]), self.kn.S.had_grid(self.out_features // 128, rows)

    def _fin(self, inner, params, dims: tuple, rows: int, part=None):
        kern = self.kn.fin_kernel(self.out_dtype, self._floats[0] if part is None else part)
        return self.kn.launch_fin(kern, inner, self._svh, params, self.out_dtype, rows, self.out_features, dims)

    def _entry(self, rows: int) -> tuple:
        """(row offsets, NAX tile, finalize params, finalize grid) of `rows` rows; builds the trellis stack on first use."""
        if self._nax is None:
            self._nax = (self.nax_mod.SingleStack(self._words, self.K, self._kt, self._nt, self.cb), get_ops("mlx").array([0]))
        return cached(self._nax_rows, rows, lambda: (self.kn.u32([0, rows]), self.nax_mod.pick_cfg([rows]), *self._fin_args(1, rows)))

    def _rotate(self, x2, fq8: bool, perm: bool = False):
        return self.kn.rot(x2, self._suh, self._floats[0], fq8=fq8, perm=perm)

    def _nax_gemm(self, x2, rows: int, fq8: bool, cfg=None, **kw) -> tuple:
        """(cache entry, partials): rotated input with the k permutation, then the trellis decoded in registers inside the NAX matmul (no fp16
        weight in memory)."""
        ent = self._entry(rows)
        st, eids = self._nax
        return ent, self.nax_mod.expert_gemm((st,), eids, ent[0], self._rotate(x2, fq8, True), rows, rows, cfg or ent[1], **kw)

    def _nax_fin(self, x2, rows: int, fq8: bool):
        """finalize inside the NAX epilogue: one launch fewer, same bits"""
        return self._nax_gemm(x2, rows, fq8, fin=(self._svh, self.out_dtype))[1]

    def _nax_mm(self, x2, rows: int, fq8: bool):
        ent, part = self._nax_gemm(x2, rows, fq8)
        return self._fin(part.reshape(1, rows, self.out_features), *ent[2:4], rows)

    def _tile(self, x2, rows: int, fq8: bool):
        part = self.tile_mod.trellis_product(self._words, self.K, self.cb, self._rotate(x2, fq8, True), self.out_features)
        return self._finish([part], rows, None, None)

    def _ksplit(self, x2, rows: int, fq8: bool):
        """Fused NAX matmul whose threadgroups own 16 or 32 columns and split k between their simdgroups: few output columns (down: 20 blocks of 128) still
        feed every core, and the split shortens the serial decode chain of each simdgroup."""
        ent, part = self._nax_gemm(x2, rows, fq8, self.nax_mod.split_cfg(rows, self._ks_cols()), ws=self._ks_for(rows))
        return self._fin(part.reshape(1, rows, self.out_features), *ent[2:4], rows)

    def _many(self, x2, rows: int, fq8: bool):
        """More than MAX_ROWS rows of a multi-user decode step (a row keeps its solo bits): rot, ONE GEMV launch (row groups of MAX_ROWS on the
        grid), finalize. Three launches whatever the number of rows."""
        def make():
            g = self._g[1].with_rows(rows)
            return g, self.kn.u32([g.kt, g.nt, g.tgk, rows, 1])
        g, params = cached(self._rg, rows, make)
        mr = -(-rows // -(-rows // self.kn.RG_ROWS))        # equal row groups (12 rows: 2 x 6, not 8 + 4 padded): no dummy rows in the FMA chain, same bits per row
        return g.finalize(g.partial_rows(self.kn.rot(x2, g.suh, self._floats[1]), rows, params, mr))

    def _mma(self, x2, rows: int, fq8: bool):
        """4..16 rows: rot, partial GEMV on simdgroup_matrix fragments (the trellis is decoded straight into them), finalize. Rounds like the GEMV
        up to fp32 summation order."""
        g = self._g[1]
        return self.mma_mod.finalize_rows(g, self.mma_mod.partial_mma(g, self.kn.rot(x2, g.suh), rows), rows)

    def _solo(self, x2, rows: int, fq8: bool):
        g = self._gemv(rows)
        return g.fused(x2, fq8=fq8) if g.can_fuse(rows) else g(x2, fq8=fq8)

    def _can_fuse(self, rows: int) -> bool:
        return self._gemv(rows).can_fuse(rows)

    # ---- decode + matmul: one lazy product over the whole weight
    def decoded(self, x2, rows: int, fq8: bool):
        if self.dense_fin_ok(rows):
            return self.tile_mod.dense_fin(self._rotate(x2, fq8), self.kn.decode_wr(self._words, self.K, self._kt, self._nt, self.cb), self._svh, self.out_dtype)
        return super().decoded(x2, rows, fq8)

    def recon(self, rows: int, fq8: bool):
        return R.ReconPlan(False, False, self.out_features)

    def _weight(self, n0: int, n1: int, p, sink):
        return self.kn.decode_wr(self._words, self.K, self._kt, self._nt, self.cb).T

    def _product(self, xh, w, n0: int, sink):
        return xh @ w

    def _finish(self, parts, rows: int, p, sink):
        return self._fin(parts[0].reshape(1, rows, self.out_features), *self._fin_args(1, rows), rows)

    def _fp(self, x):
        return x if x.dtype in self._floats else x.astype(self._floats[0])

    def __call__(self, x, fq8: bool = False):
        """fq8: x is the INPUT of an fp8 fake quant (DS4.1); fused directly into GEMV/rot on fp16 aligned shapes, else the quant runs first."""
        shape = x.shape
        if fq8 and not self.fq8_in_kernel(x.size // shape[-1], x.dtype == self._floats[0] and shape[-1] % 128 == 0):
            x, fq8 = get_ops("mlx").fq8(x), False
        if len(shape) == 2 and self._bias is None and self.MMA_ROWS != 1 and not is_row_invariant() and shape[0] <= self.GEMV_MAX_ROWS \
                and shape[0] <= self.kn.MAX_ROWS and x.dtype in self._floats:
            # decode fast path (plain rows <= the GEMV chunk): the launch `serve` would take, with the host checks done once
            g = self._g.get(shape[0]) or self._gemv(shape[0])
            if g.can_fuse(shape[0]):
                return g.fused(x, fq8=fq8)
        return self.serve(x, (), fq8)
