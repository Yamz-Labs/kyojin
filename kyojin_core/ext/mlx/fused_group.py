# SPDX-License-Identifier: MIT
"""S5 dispatch cut: linears that read the SAME input (MLP gate/up, GDN in_proj_qkv/in_proj_z, attention q/k/v) run as ONE group of three kernel
launches instead of three launches per member (rot + GEMV + finalize):

  rot       xh[m] = H128(x * suh_m) / sqrt(128)         grid z = member, suh stacked [M, in], xh [M * rows, in]
  gemv      the per-member GEMV with member m's own NT / tgk, one launch: the flat grid x enumerates (member, k-split, 128-column block);
            every member keeps ITS OWN k-split count (its own tgk), so the summation order of each output element is exactly the one of the
            separate launch. The member trellis buffers are separate kernel inputs (no concatenated weight copy); partials [max tgk, rows, N_total]
  finalize  y_m = H128(sum of partials) / sqrt(128) * svh_m, one launch, M separate contiguous outputs (no slice / copy node after it)

The group kernels are the single-linear kernels with asserted text substitutions (like grouped.py), so every output is BIT-IDENTICAL to the separate
Exl3Linear path, for equal-size members (gate/up, qkv/z) and for ragged ones (q/k/v).

Wiring: graph/linear_merge_run.LaunchGroup (siblings of the graph), weights/pack_bind._Exl3MultiLinearBase (distinct inputs)."""
from __future__ import annotations

import functools

import numpy as np
import mlx.core as mx

from ...graph.linear_merge_plan import Members
from ...ref.exl3_k import tbits
from . import kernels as KN
from . import metal_src as S
from kyojin_core.graph.lazy_fold import _lazy_get
from . import msl as MSL
from .msl import derive

MAX_MEMBERS = 4


@functools.lru_cache(maxsize=None)
def rot_multi_source(in_half: bool, fq8: bool = False) -> str:
    """rot_source with grid z = member: suh [M, in] stacked, output xh [M, rows, in]. params u32 [in, rows]. fq8: the fp8 round trip of x folded in."""
    return derive(S.rot_source(in_half, False, fq8),
               ("const uint KD = params[0];", "const uint KD = params[0], RR = params[1];\n    const uint zm = threadgroup_position_in_grid.z;"),
               ("(suh + blk * 128 + lane * 4)", "(suh + ulong(zm) * KD + blk * 128 + lane * 4)"),
               ("*((device float4*)(xh + o))", "*((device float4*)(xh + ulong(zm) * RR * KD + o))"))


@functools.lru_cache(maxsize=None)
def gemv_multi_source(K: int, rows: int, cb: str, M: int, prefetch: bool = False) -> str:
    """gemv_source over M members in one launch. params u32 [KT, N_total, M, (NT_j, TGK_j, count_j, col0_j) * M], count_j = (NT_j / 8) * TGK_j
    threadgroups; grid x = sum of counts. Output part [max tgk, rows, N_total]: member j writes columns col0_j .. col0_j + 16 NT_j for k-splits < TGK_j."""
    decode = ("const uint KT = params[0], NTOT = params[1], M = params[2];\n"
              "    const uint f = threadgroup_position_in_grid.x;\n"
              "    uint mm = 0, base = 0;\n"
              "    while (mm + 1 < M && f >= base + params[3 + 4 * mm + 2]) { base += params[3 + 4 * mm + 2]; ++mm; }\n"
              "    const uint NT = params[3 + 4 * mm], TGK = params[3 + 4 * mm + 1], COFF = params[3 + 4 * mm + 3];\n"
              "    const uint loc = f - base, nblk = NT >> 3;\n"
              "    const uint blk = loc % nblk, kblock = loc / nblk;")
    return derive(S.gemv_source(K, rows, prefetch, cb),
               ("const uint blk = threadgroup_position_in_grid.x;        // 128-column output block", decode),
               ("const uint kblock = threadgroup_position_in_grid.y;", ""),
               ("const uint KT = params[0], NT = params[1], TGK = params[2];", ""),
               ("const uint KD = KT * 16, N = NT * 16;", "const uint KD = KT * 16;"),
               ("const device uint* tp = trellis + (ulong(ks0) * NT + nt) * TW;",
             f"const device uint* tp = {MSL.pick('trellis', M, cond='mm == {}')} + (ulong(ks0) * NT + nt) * TW;"),
               ("(const device float4*)(xh + ks0 * 16);", "(const device float4*)(xh + ulong(mm) * MR * KD + ks0 * 16);"),
               ("part[(ulong(kblock) * MR + r) * N + blk * 128 + c] = v;", "part[(ulong(kblock) * MR + r) * NTOT + COFF + blk * 128 + c] = v;"))


@functools.lru_cache(maxsize=None)
def fused_multi_source(K: int, rows: int, cb: str, M: int, in_half: bool, fq8: bool, xsr: int, distinct: bool = False) -> str:
    """The M-member group as ONE launch (rot + GEMV + finalize, metal_src.fuse_gemv over gemv_multi_source). Inputs x, suh [M, in], svh [N_total], trellis0.., params
    (the gemv params + the counter base at [3 + 4 M]), ctr.
    Same-input members share x [rows, in] and write M outputs y0..; `distinct` members (equal shapes, DS4.1 8-group wo_a) read x [M, rows, in] and write one y [M, rows, N]."""
    rows_x = "(ulong(mm) * MR + rr)" if distinct else "ulong(rr)"
    base, pre = ("y + (ulong(mm) * MR + warp)", "") if distinct else ("ym + ulong(warp)", f"        device OT* ym = {MSL.pick('y', M, cond='mm == {}')};")
    return S.fuse_gemv(gemv_multi_source(K, rows, cb, M, True), rows, xsr, in_half, fq8,
                       xo=f"{rows_x} * KD + bb * 128 + lane * 4", suh="suh + ulong(mm) * KD + bb * 128 + lane * 4", ctri="params[3 + 4 * M] + (COFF >> 7) + blk",
                       pb="ulong(warp) * NTOT + COFF + blk * 128 + lane * 4", ks="ulong(MR) * NTOT", svh="svh + COFF + blk * 128 + lane * 4",
                       yout=f"{base} * (NT * 16) + blk * 128 + lane * 4", tail_pre=pre,
                       xp_old="    const device float4* xp = (const device float4*)(xh + ulong(mm) * MR * KD + ks0 * 16);\n")


# the finalize of two members at once: simdgroup w turns member w's sums, then one of them writes silu(gate) * up. The sigmoid is MLX's for a half: fp32
# inside, rounded once (the bits of nn.silu(g) * u on the two stored outputs)
_NAME = str.maketrans(".-+", "___")       # a number in a kernel name
_GLU_OUT = """        gl[warp][lane] = half4(o4);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (warp == 0u) {
        const half4 a = gl[0][lane], b = gl[1][lane];
        const float4 e = 1.0f / (1.0f + metal::precise::exp(metal::abs(float4(a))));
        const half4 s = half4(select(1.0f - e, e, a < 0.0h));
        const half4 t = a * s;
        *((device half4*)(y + blk * 128 + lane * 4)) = t * b;
    }
"""


@functools.lru_cache(maxsize=None)
def fused_glu_source(K: int, cb: str, in_half: bool, xsr: int, limit: float = 0.0) -> str:
    """fused_multi_source of a gate and an up of one shape, one row, with the gated activation in its tail: y [1, N] = silu(gate x) * (up x), no launch of its own
    (limit > 0: silu(min(gate x, limit)) * clamp(up x, -limit, limit)).
    The two members' threadgroups of a column block bump ONE counter (2 TGK arrivals a round); the last one finalizes both."""
    s = derive(fused_multi_source(K, 1, cb, 2, in_half, False, xsr),
               ("params[3 + 4 * M] + (COFF >> 7) + blk", "params[3 + 4 * M] + blk"),
               ("((old + 1u) & (TGK - 1u)) == 0u", "((old + 1u) & (2u * TGK - 1u)) == 0u"),
               ("    if (warp < MR) {\n", "    threadgroup half4 (*gl)[32] = (threadgroup half4 (*)[32])sm;\n    if (warp < 2u) {\n"),
               (f"        device OT* ym = {MSL.pick('y', 2, cond='mm == {}')};\n", "        const uint cof = warp * (NT * 16);\n"),
               ("(part + ulong(warp) * NTOT + COFF + blk * 128 + lane * 4)", "(part + cof + blk * 128 + lane * 4)"),
               ("(svh + COFF + blk * 128 + lane * 4)", "(svh + cof + blk * 128 + lane * 4)"))
    i = s.index("        *((device vec<OT, 4>*)(")
    assert s[i:].count("\n") == 2, "fused tail template changed"
    out = _GLU_OUT if not limit else derive(_GLU_OUT, ("a = gl[0][lane], b = gl[1][lane];", f"a = metal::min(gl[0][lane], half4({float(limit)!r}h)), b = metal::clamp(gl[1][lane], half4(-{float(limit)!r}h), half4({float(limit)!r}h));"))
    return s[:i] + out


class _Members(Members):
    """What the two group kinds share: the members' GEMV plans (their own trellis buffers, no weight copy), stacked suh / svh, the gemv parameter
    words, the counters of the one-launch kernel and that launch."""

    def __init__(self, members: list, cap: int, equal: bool = False):
        super().__init__(members, cap, equal)
        self.cb, self.out_dtype = members[0].cb, members[0].out_dtype
        gs = [m._g[1] for m in members]
        self.tgk = [g.tgk for g in gs]
        self.blocks = [g.blocks for g in gs]
        self.words = [g.words for g in gs]
        self.suh = mx.concatenate([g.suh.astype(mx.float16) for g in gs])          # [M * in]
        self.svh = mx.concatenate([g.svh.astype(mx.float16) for g in gs])          # [N_total]
        kt = self.kin // 16
        gp = [kt, self.total, self.M]
        for j in range(self.M):
            gp += [self.widths[j] // 16, self.tgk[j], self.blocks[j] * self.tgk[j], self.cols[j]]
        self.gp = gp
        self.count = sum(b * t for b, t in zip(self.blocks, self.tgk))
        self.max_tgk = max(self.tgk)
        self.fusable = all(t & (t - 1) == 0 for t in self.tgk)
        self.xsr = max(S.fused_dims(kt, t) for t in self.tgk)
        self.nsets, self._fnext = KN.Mul1Gemv.FUSED_SETS, 0
        self.ctr = mx.array(np.zeros(self.nsets * (self.total // 128), dtype=np.uint32))
        self.p_fused = KN.param_sets(gp, self.total // 128, self.nsets)
        mx.eval(self.suh, self.svh, *self.words, self.ctr, *self.p_fused)

    def can_fuse(self, rows: int) -> bool:
        return self.fusable and rows <= KN.fuse_rows() and max(rows * self.xsr, 512 * rows) <= KN.Mul1Gemv.FUSED_SMEM_FLOATS

    def _launch_fused(self, x: mx.array, rows: int, fq8: bool, key: str, tag: str, outputs: list, shapes: list, dtypes: list, distinct: bool, source=None, ctr=None, norm=()):
        """One launch of the whole group -> [part, outputs..]. source(cb, fp16 input): the kernel text, default fused_multi_source; ctr: its counters;
        norm (weight, eps, squares or None): x is the row before its rms_norm, one fp16 row (graph/lazy_fold "norm")."""
        ih = x.dtype == mx.float16
        dcb = self.dcb = S.dense_cb(self.cb, rows)
        stored = not norm or norm[2] is not None
        fold, suffix = KN.fold_key(norm[1] if norm else None, stored=stored)

        def text():
            t = source(dcb, ih) if source else fused_multi_source(self.K, rows, dcb, self.M, ih, fq8, self.xsr, distinct)
            return S.with_norm(t, norm[1], stored) if norm else t
        kg = KN._kern((key, self.K, rows, dcb, self.M, ih, fq8, self.xsr) + fold,
                      name=f"kyojin_{tag}_{dcb}_fused_k{self.K}_m{rows}_g{self.M}_{'h' if ih else 'f'}{'_fq' if fq8 else ''}_x{self.xsr}{suffix}",
                      input_names=["x", "suh", "svh"] + [f"trellis{j}" for j in range(self.M)] + ["params", "ctr"] + (["nw"] + ["hsq"] * stored) * bool(norm), output_names=["part"] + outputs,
                      header=S.dense_header(dcb), source=text)
        ctr = self.ctr if ctr is None else ctr
        if KN.tracing():
            params, ctr = self.p_fused[0], KN.fresh_counters(x, ctr.size // self.nsets)
        else:
            params = self.p_fused[self._fnext]
            self._fnext = (self._fnext + 1) % self.nsets
        return kg(inputs=[x, self.suh, self.svh, *self.words, params, ctr, *[a for a in norm[::2] if a is not None]], template=[("BITS", tbits(self.K)), ("MR", rows), ("OT", self.out_dtype)],
                  grid=(self.count * 256, 1, 1), threadgroup=(256, 1, 1), output_shapes=[(self.max_tgk, rows, self.total)] + shapes, output_dtypes=[mx.float32] + dtypes)


class Exl3MultiGroup(_Members):
    """G distinct-input equal-shape Exl3Linears (e.g. DS4.1 wo_a 8 slices) in ONE fused launch: x [G, rows, K] -> y [G, rows, N]."""

    def __init__(self, members: list):
        super().__init__(members, 8, equal=True)

    def can_fuse(self, rows: int) -> bool:
        return 1 <= rows and super().can_fuse(rows)

    def fused(self, x: mx.array, fq8: bool = False) -> mx.array:
        """x [G, rows, K] -> y [G, rows, N] in one Metal launch."""
        G, rows, _ = x.shape
        assert G == self.M
        return self._launch_fused(x, rows, fq8, "s5mfused", "s5m", ["y"], [(self.M, rows, self.widths[0])], [self.out_dtype], True)[1]


@functools.lru_cache(maxsize=None)
def fin_multi_source(M: int) -> str:
    """final_source over the concatenated columns of M members, M separate outputs y0.. . params u32 [M, N_total, rows, (col0_j, N_j, TGK_j) * M]."""
    return derive(S.final_source(False),
               ("const uint TGK = params[0], N = params[1], MRT = params[2];", "const uint M = params[0], NTOT = params[1], MRT = params[2];"),
               ("if (blk * 128 >= N) return;",
             "if (blk * 128 >= NTOT) return;\n"
             "    uint mm = 0;\n"
             "    while (mm + 1 < M && blk * 128 >= params[3 + 3 * (mm + 1)]) ++mm;\n"
             "    const uint COFF = params[3 + 3 * mm], N = params[3 + 3 * mm + 1], TGK = params[3 + 3 * mm + 2];\n"
             f"    device OT* ym = {MSL.pick('y', M, cond='mm == {}')};"),
               ("(part + (ulong(kb) * MRT + r) * N + blk * 128 + lane * 4)", "(part + (ulong(kb) * MRT + r) * NTOT + blk * 128 + lane * 4)"),
               ("(y + ulong(r) * N + blk * 128 + lane * 4)", "(ym + ulong(r) * N + (blk * 128 - COFF) + lane * 4)"))


def _u32(*v) -> mx.array:
    return mx.array(list(v), dtype=mx.uint32)


class Exl3Group(_Members):
    """M same-input Exl3Linears (equal K, codebook, in_features, out dtype, no bias) evaluated with 3 launches."""

    def __init__(self, members: list):
        super().__init__(members, MAX_MEMBERS)
        self.dcb = S.dense_cb(self.cb)                                   # refreshed per call, with its rows
        self.p_gemv = _u32(*self.gp)
        self._rows: dict = {}
        self.ctr_glu = mx.zeros_like(self.ctr)                           # glu() counts rounds of 2 TGK: a round of fused() would leave it half way
        mx.eval(self.p_gemv, self.ctr_glu)

    def takes(self, rows: int) -> bool:
        return 1 <= rows and (self.can_fuse(rows) or rows <= KN.MAX_ROWS)

    def ready(self, rows: int) -> bool:
        return True

    def launch(self, x: mx.array, rows: int) -> list:
        return self.run(x)

    def _params(self, rows: int):
        if rows not in self._rows:
            fp = [self.M, self.total, rows]
            for j in range(self.M):
                fp += [self.cols[j], self.widths[j], self.tgk[j]]
            self._rows[rows] = (_u32(self.kin, rows), _u32(*fp))
            mx.eval(*self._rows[rows])
        return self._rows[rows]

    def rot(self, x2: mx.array, fq8: bool = False) -> mx.array:
        rows, M = x2.shape[0], self.M
        p_rot = self._params(rows)[0]
        ih = x2.dtype == mx.float16
        kr = KN._kern(("s5rot", ih, fq8), name=f"kyojin_s5_rot_{'h' if ih else 'f'}{'_fq' if fq8 else ''}", input_names=["x", "suh", "params"], output_names=["xh"],
                      source=rot_multi_source(ih, fq8))
        grid, tg = S.had_grid(self.kin // 128, rows)
        return kr(inputs=[x2, self.suh, p_rot], grid=(grid[0], grid[1], M), threadgroup=tg, output_shapes=[(M * rows, self.kin)],
                  output_dtypes=[mx.float32])[0]

    def gemv(self, xh: mx.array, rows: int) -> mx.array:
        M = self.M
        dcb = self.dcb = S.dense_cb(self.cb, rows)
        kg = KN._kern(("s5gemv", self.K, rows, dcb, M), name=f"kyojin_s5_{dcb}_gemv_k{self.K}_m{rows}_g{M}",
                      input_names=["xh"] + [f"trellis{j}" for j in range(M)] + ["params"], output_names=["part"],
                      header=S.dense_header(dcb),
                      source=gemv_multi_source(self.K, rows, dcb, M))
        return kg(inputs=[xh, *self.words, self.p_gemv], template=[("BITS", tbits(self.K)), ("MR", rows)], grid=(self.count * 256, 1, 1),
                  threadgroup=(256, 1, 1), output_shapes=[(self.max_tgk, rows, self.total)], output_dtypes=[mx.float32])[0]

    def fin(self, part: mx.array, rows: int) -> list:
        M = self.M
        p_fin = self._params(rows)[1]
        kf = KN._kern(("s5fin", M), name=f"kyojin_s5_final_g{M}", input_names=["part", "svh", "params"], output_names=[f"y{j}" for j in range(M)],
                      source=fin_multi_source(M))
        grid, tg = S.had_grid(self.total // 128, rows)
        return kf(inputs=[part, self.svh, p_fin], template=[("OT", self.out_dtype)], grid=grid, threadgroup=tg,
                  output_shapes=[(rows, n) for n in self.widths], output_dtypes=[self.out_dtype] * M)

    def fused(self, x2: mx.array, fq8: bool = False) -> list:
        """The whole group in one launch: bit-identical to `run`. A pending norm of one fp16 row is computed here (graph/lazy_fold)."""
        rows, M = x2.shape[0], self.M
        x2, *norm = (None if rows != 1 else _lazy_get(x2, "norm")) or (x2,)
        return self._launch_fused(x2, rows, fq8, "s5fused", "s5", [f"y{j}" for j in range(M)], [(rows, n) for n in self.widths], [self.out_dtype] * M, False, norm=norm)[1:]

    def glu_ok(self, rows: int) -> bool:
        """the members are a gate and an up of one shape and glu() takes these rows"""
        return rows == 1 and self.M == 2 and self.widths[0] == self.widths[1] and self.tgk[0] == self.tgk[1] and self.out_dtype == mx.float16 and self.can_fuse(1)

    def glu(self, x2: mx.array, limit: float = 0.0) -> mx.array:
        """silu(gate x) * (up x) in one launch, the bits of the two outputs of fused() then nn.silu(g) * u (limit > 0: of block_math.glu_act with it). x2 [1, in] -> [1, N] fp16."""
        x2, *norm = _lazy_get(x2, "norm") or (x2,)
        tag = "s5glu" + (f"_c{float(limit).hex()}".translate(_NAME) if limit else "")
        return self._launch_fused(x2, 1, False, tag, tag, ["y"], [(1, self.widths[0])], [self.out_dtype], False,
                                  source=lambda cb, ih: fused_glu_source(self.K, cb, ih, self.xsr, limit), ctr=self.ctr_glu, norm=norm)[1]

    def run(self, x2: mx.array, fq8: bool = False) -> list:
        """x2 [rows, in] fp16 / fp32, rows <= KN.MAX_ROWS -> list of M outputs [rows, N_j] (out dtype). fq8: x2 is the INPUT of an fp8 fake quant, applied inside the rot."""
        rows = x2.shape[0]
        if self.can_fuse(rows):
            return self.fused(x2, fq8)
        return self.fin(self.gemv(self.rot(x2, fq8), rows), rows)
