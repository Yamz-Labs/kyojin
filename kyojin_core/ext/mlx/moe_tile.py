# SPDX-License-Identifier: MIT
"""Routed experts of many rows on the tile product of the dense matrices (tile_gemm), for every stored block format: a threadgroup owns pass rows of ONE
expert, decodes the weight tiles of that expert into threadgroup memory and multiplies. No fp16 expert in memory. The register-fed kernels (foreign_kqgmm)
are faster on the formats they read, so this one comes after them.
Measured on 128 experts of 2048 x 1024, top 8 (us, 64 / 512 / 2048 / 8192 rows), against one decode + matmul per expert: Q8_0 1350 / 1674 / 3842 / 13041 for
4581 / 5034 / 6978 / 15853; IQ2_XXS 1137 / 1473 / 10686 / 48356 for 4165 / 4558 / 6459 / 15469, hence GRID_ROWS."""
from __future__ import annotations

import functools
import re
from dataclasses import replace

import mlx.core as mx

from . import foreign_kqgmm as KQ, foreign_metal as FM, foreign_wide as FW, kernels as KN, tile_gemm as TG

# rows per expert up to which the grid formats (IQ1 .. IQ3) win: 64 rows 0.37-0.39 of the time of the pass, 96 rows 1.3-1.5
GRID_ROWS = 64.0

# threadgroup row -> its expert `ex` (tb: first tile of each expert) and pass rows [off[ex], off[ex + 1]); w0: first stored row of the expert
_EXPERT = """const uint ti = threadgroup_position_in_grid.y;
    if (ti >= tb[uint(E)]) return;
    uint ex = 0u, e_hi = uint(E);
    while (e_hi - ex > 1u) { const uint mid = (ex + e_hi) >> 1; if (tb[mid] <= ti) ex = mid; else e_hi = mid; }
    const uint w0 = ex * uint(N);
    """


def _sub(src: str, pat: str, to) -> str:
    src, n = re.subn(pat, to, src)
    assert n == 1, f"tile_gemm changed: {pat!r} found {n} times"
    return src


def source(fmt: str, rowgs: bool, scatter: bool) -> str:
    """the dense tile body, its rows and its weight rows moved to those of one expert"""
    src = _sub(TG.block_source(fmt, rowgs), r"const uint R = x_shape\[0\], m0 = ([^,;]*)threadgroup_position_in_grid\.y",
               lambda m: f"{_EXPERT}const uint R = off[ex + 1u], m0 = off[ex] + {m[1]}(ti - tb[ex])")
    src = _sub(src, r"uint\(N\) - 1u\)", "uint(N) - 1u) + w0")
    for one, there in (("gs[n]", "gs[w0 + n]"), ("gs[0]", "gs[ex]")):
        src = src.replace(one, there)
    return _sub(src, r"y\[ulong\(m0 \+ uint\(ix\[1\]\)\)", "y[ulong(orow[m0 + uint(ix[1])])") if scatter else src


@functools.lru_cache(maxsize=None)
def _kern(fmt: str, rowgs: bool, scatter: bool):
    names = [*FW.wide_inputs(fmt), "tb", "off", *(["orow"] if scatter else [])]
    return names, KN._kern(("moe_tile", fmt, rowgs, scatter), name=f"kyojin_moe_tile_{fmt}" + "r" * rowgs + "s" * scatter, input_names=names, output_names=["y"],
                           header=FW.wide_header(fmt), source=source(fmt, rowgs, scatter))


def product(dp, xp, t, S: int, orow=None):
    """xp half [S, k]: pass rows in tile_gemm.block_perm order, times their experts -> half [S, n], in pass order or (orow) in slot order"""
    names, kern = _kern(dp.fmt, dp.rowgs, orow is not None)
    arrs = {"x": xp, "qs": dp.qs, "mt": dp.meta, "gs": dp.gs, "hi": getattr(dp, "hi", None), "tb": t.first, "off": t.off, "orow": orow}
    return kern(inputs=[arrs[a] for a in names], template=[("KIN", dp.k), ("N", dp.n), ("E", dp.E)], grid=(-(-dp.n // TG.COLS) * 128, t.n, 1), threadgroup=(128, 1, 1),
                output_shapes=[(S, dp.n)], output_dtypes=[mx.float16])[0]


class TileGrouped(KQ.SwitchGrouped):
    """gate, up, one staging launch for the activation, down"""
    _FMTS = tuple(f + s for f in TG.FORMATS for s in ("", "/rowgs"))
    takes = KQ.Takes(_FMTS, _FMTS, (128, 128, 1), same=False)
    tile = 32 * TG.GEO.rb

    def __init__(self, glu, pairs: int):
        super().__init__(glu, pairs)
        if any(FM._FMMA_PAIR.get(p.fmt) == "kdec" for p in (glu.g, glu.u, glu.d)):
            self.takes = replace(self.takes, max_per_expert=GRID_ROWS)

    def rows(self, c, t):
        g, u = self.glu.g, self.glu.u
        xg = KQ.gather_perm(c.x, t.order, c.k, TG.block_perm(g.fmt, g.k)[1])
        return xg, xg if FW.wide_layout(u.fmt) == FW.wide_layout(g.fmt) else KQ.gather_perm(c.x, t.order, c.k, TG.block_perm(u.fmt, u.k)[1])

    def gate_up(self, c, t, x):
        g, u, d = self.glu.g, self.glu.u, self.glu.d
        return KQ.glu_rows(product(g, x[0], t, self.S), product(u, x[1], t, self.S), TG.block_perm(d.fmt, d.k)[1], self.glu.limit, self.act)

    def down(self, c, t, h):
        return product(self.glu.d, h, t, self.S, orow=t.order)
