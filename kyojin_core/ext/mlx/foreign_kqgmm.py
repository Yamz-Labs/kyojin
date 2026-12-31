# SPDX-License-Identifier: MIT
"""Expert-grouped GEMM on the STORED rows of a routed-expert stack (prefill of a GGUF / foreign MoE with K-quant or 4-bit experts), one resident copy.

The prefill path used to decode the whole expert stack of a projection to fp16 once per chunk and run mx.gather_mm over it (a fixed ~280 ms per 2048-token chunk on the
35B-A3B UD-Q4_K_XL: 148 GB of fp16 traffic for 18 GB of stored bytes). Here the slots are sorted by expert and every threadgroup owns a tile of at most MT sorted rows of ONE
expert: foreign_wide.wide_source_reg (register-fed NAX product, the half2 decoders write straight into the cooperative tensor, fp32 accumulation) with the weight rows offset by
the tile's expert. The stored bytes are read once per tile, nothing is decoded to memory. The tile list is built on the device from the sorted expert ids (no host readback):
tb[e] = first tile of expert e (tb[E] = tiles in use), off[e] = first sorted row of expert e. Threadgroups past tb[E] return at once.
Output: y half [S, n] in sorted order, saturated to +-65504 (the kernel clamps). Needs k % 128 == 0 and a format with a few-row MMA decoder (q4_k, q5_k, q6_k, iq4_xs, q4_0, ...)."""
from __future__ import annotations

import mlx.core as mx

from . import foreign_metal as FM, foreign_wide as FW
from . import kernels as KN
from .metal_src import glu_text
from kyojin_core.graph import grouped_experts as GE
from kyojin_core.graph.grouped_experts import Grouped, Takes
from kyojin_core.graph.ops import get_ops
from kyojin_core.weights.formats import CUDA_KQUANT_FORMATS, LEGACY_FORMATS, NVFP4_FMT

_HEAD = """    const uint mb = threadgroup_position_in_grid.y * uint(MT);
    const uint R = min(uint(MT), uint(x_shape[0]) - mb);
"""
_TILE = """    const uint ti = threadgroup_position_in_grid.y;
    if (ti >= tb[uint(E)]) return;
    uint e_lo = 0u, e_hi = uint(E);
    while (e_hi - e_lo > 1u) { const uint e_mid = (e_lo + e_hi) >> 1; if (tb[e_mid] <= ti) e_lo = e_mid; else e_hi = e_mid; }
    const uint ex = e_lo, tin = ti - tb[ex];
    const uint mb = off[ex] + tin * uint(MT);
    const uint R = min(uint(MT), off[ex + 1u] - mb);
"""
_ROWT = "rowt[j] = min(n0 + nb + 8u * j, uint(N) - 1u);"
_ROWT_E = "rowt[j] = uint(ex) * uint(N) + min(n0 + nb + 8u * j, uint(N) - 1u);"


KLOW_KINDS = ("q3_k", "q2_k")      # the grouped kernel reads q3_k / q2_k experts as stored (half2 decoders dp_q3k / dp_q2k; Hy4 Q3_K prefill T4096 899 -> 1847 tok/s, KL vs the fp32 stream unchanged)
PK_KINDS = LEGACY_FORMATS + ("iq4_nl",)
KINDS = (*sorted(CUDA_KQUANT_FORMATS), NVFP4_FMT)                      # the formats checked against the fp16 path (tools/kqgmm_micro.py)
FORMATS = KINDS + KLOW_KINDS + PK_KINDS


_YST = "y[ulong(mb + m) * uint(N) + n0 + nl]"
_YST_S = "y[ulong(orow[mb + m]) * uint(N) + n0 + nl]"


def source(fmt: str, scatter: bool = False, dep: bool = False) -> str:
    src = FW.wide_source_reg(fmt, grouped=True)
    if scatter:                                                 # output row of sorted row r = orow[r] (slot order: no unsort pass)
        assert src.count(_YST) == 1
        src = src.replace(_YST, _YST_S)
    for a, b in ((_HEAD, _TILE), (_ROWT, _ROWT_E)):
        assert src.count(a) == 1, f"wide_source_reg changed: {a[:40]!r} found {src.count(a)} times"
        src = src.replace(a, b)
    if dep:                                                     # a never-taken read of `dep`: the launch waits for the array that produced it (two NAX products running together at 4K rows are 2x slower than one after the other)
        assert src.count("if (ti >= tb[uint(E)]) return;") == 1
        src = src.replace("if (ti >= tb[uint(E)]) return;", "if (ti >= tb[uint(E)]) { if (ti > 0x7FFFFFFFu) y[0] = half(dep[0]); return; }")
    if fmt not in FM._FMMA_K:                                   # per-expert global scale (nvfp4-class gs[E]; 1.0 for Q4_K)
        assert src.count("gs[0]") == 1
        src = src.replace("gs[0]", "gs[ex]")
    return src


def names(fmt: str, scatter: bool = False, dep: bool = False):
    return FW.wide_inputs(fmt) + ["tb", "off"] + (["orow"] if scatter else []) + (["dep"] if dep else [])


_CSORT = r"""
    threadgroup atomic_uint cnt[E];
    threadgroup atomic_uint cur[E];
    const uint t = thread_position_in_threadgroup.x;
    for (uint i = t; i < uint(E); i += 1024u) atomic_store_explicit(&cnt[i], 0u, memory_order_relaxed);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint s = t; s < uint(e_shape[0]); s += 1024u) atomic_fetch_add_explicit(&cnt[e[s]], 1u, memory_order_relaxed);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (t == 0u) {
      uint o = 0u, b = 0u;
      for (uint i = 0u; i < uint(E); ++i) {
        const uint c = atomic_load_explicit(&cnt[i], memory_order_relaxed);
        off[i] = o; tb[i] = b; atomic_store_explicit(&cur[i], o, memory_order_relaxed);
        o += c; b += (c + uint(MT) - 1u) / uint(MT);
      }
      off[E] = o; tb[E] = b;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint s = t; s < uint(e_shape[0]); s += 1024u) order[atomic_fetch_add_explicit(&cur[e[s]], 1u, memory_order_relaxed)] = s;
"""


def csort(e32, E: int, MT: int):
    """One launch: counting sort of the slots by expert. Returns (order uint32 [S] (slots of one expert in arbitrary order), tb [E + 1], off [E + 1]) (graph/grouped_experts.Tiles)."""
    S = int(e32.shape[0])
    kern = KN._kern(("kq_csort",), name="kyojin_kq_csort", input_names=["e"], output_names=["order", "tb", "off"], header="", source=_CSORT)
    return kern(inputs=[e32], template=[("E", E), ("MT", MT)], grid=(1024, 1, 1), threadgroup=(1024, 1, 1),
                output_shapes=[(S,), (E + 1,), (E + 1,)], output_dtypes=[mx.uint32] * 3)


def xperm(fmt: str, k: int):
    key = (FW.wide_layout(fmt), k)
    return KN.const(("kq",) + key, lambda: mx.array(FW.wide_xperm_index_reg(fmt, k)))


def gmm(dp, xp, tb, off, S: int, MT: int = 32, orow=None, dep=None):
    """xp half [S, k] = sorted activations already permuted with xperm(dp.fmt, dp.k); returns y half [S, n] in sorted order."""
    E = dp.E
    if dp.fmt in PK_KINDS:
        from . import fired as FD
        FD.fire("moe_partialk_kqgmm_" + dp.fmt)
    ws = 1 if MT <= 32 else (3 if MT >= 48 else 4)   # one simdgroup per 32 columns walks all of k: no cross-simdgroup reduction, more resident groups (-5 % chunk vs 4 k-splits at 8K; roofline 04/11)
    rc = min(MT, 7168 // (ws * 32))
    nm = names(dp.fmt, orow is not None, dep is not None)
    arrs = {"x": xp, "qs": dp.qs, "mt": dp.meta, "gs": dp.gs, "hi": getattr(dp, "hi", None), "tb": tb, "off": off, "orow": orow, "dep": dep}
    kern = KN._kern(("kqgmm", dp.fmt, orow is not None, dep is not None), name=f"kyojin_fg_kqgmm_{dp.fmt}" + ("_s" if orow is not None else "") + ("_d" if dep is not None else ""), input_names=nm, output_names=["y"],
                    header=FW.wide_header(dp.fmt), source=source(dp.fmt, orow is not None, dep is not None))
    maxt = GE.tiles_most(S, MT, E)
    return kern(inputs=[arrs[a] for a in nm], template=[("MT", MT), ("NC", 32), ("KIN", dp.k), ("N", dp.n), ("WS", ws), ("RC", rc), ("E", E)],
                grid=(-(-dp.n // 32) * 32 * ws, maxt, 1), threadgroup=(32 * ws, 1, 1), output_shapes=[(S, dp.n)], output_dtypes=[mx.float16])[0]


_GATHER = r"""
    const uint g = thread_position_in_grid.x;                 // 4 outputs per thread
    const uint s = g / (uint(KIN) / 4u), p = (g - s * (uint(KIN) / 4u)) * 4u;
    const device half* xr = x + ulong(tok[s]) * uint(KIN);
    const int4 ix = *(device const int4*)(idx + p);
    *(device half4*)(o + ulong(s) * uint(KIN) + p) = half4(xr[ix.x], xr[ix.y], xr[ix.z], xr[ix.w]);
"""
_GATHER_ORD = _GATHER.replace("tok[s]", "(order[s] / uint(K))")
_GLU_ROWS = r"""
    const uint g = thread_position_in_grid.x;
    const uint s = g / (uint(KIN) / 4u), p = (g - s * (uint(KIN) / 4u)) * 4u;
    const device half* ar = a + ulong(s) * uint(KIN);
    const device half* br = b + ulong(s) * uint(KIN);
    LOAD
    CLAMP
    float4 hv = GLU;
    *(device half4*)(o + ulong(s) * uint(KIN) + p) = half4(hv);
"""
_LOAD = "float4 av = float4(*(device const half4*)(ar + p)), bv = float4(*(device const half4*)(br + p));"
_LOAD_PERM = """const int4 ix = *(device const int4*)(idx + p);
    float4 av = float4(float(ar[ix.x]), float(ar[ix.y]), float(ar[ix.z]), float(ar[ix.w]));
    float4 bv = float4(float(br[ix.x]), float(br[ix.y]), float(br[ix.z]), float(br[ix.w]));"""


def gather_perm(x2, order, K: int, idx):
    """x2 half [T, k] -> half [S, k]: row s = x2[order[s] // K] with its columns permuted by idx (one pass instead of two takes)."""
    S, k = int(order.shape[0]), int(x2.shape[1])
    kern = KN._kern(("kq_gather",), name="kyojin_kq_gather_perm", input_names=["x", "order", "idx"], output_names=["o"], header="", source=_GATHER_ORD)
    return kern(inputs=[x2, order, idx], template=[("KIN", k), ("K", K)], grid=(S * k // 4, 1, 1), threadgroup=(256, 1, 1), output_shapes=[(S, k)], output_dtypes=[mx.float16])[0]


def glu_rows(a, b, idx=None, limit=None, act=None):
    """a, b half [S, k] (gate, up) -> half [S, k]: the gated activation in f32 (metal_src.glu_text), the columns permuted by idx (the down projection's staged input)."""
    S, k = int(a.shape[0]), int(a.shape[1])
    clamp, glu = glu_text("av", "bv", act, limit)
    kern = KN._kern(("kq_glu", idx is None, act, None if act else limit), name="kyojin_kq_glu" + ("" if idx is None else "_perm") + ("_situ" if act else ""),
                    input_names=["a", "b"] + ([] if idx is None else ["idx"]), output_names=["o"], header="",
                    source=lambda: _GLU_ROWS.replace("LOAD", _LOAD if idx is None else _LOAD_PERM).replace("CLAMP", clamp).replace("GLU", glu))
    return kern(inputs=[a, b] + ([] if idx is None else [idx]), template=[("KIN", k)], grid=(S * k // 4, 1, 1), threadgroup=(256, 1, 1), output_shapes=[(S, k)],
                output_dtypes=[mx.float16])[0]


class SwitchGrouped(Grouped):
    """a grouped kernel bound to the stacks of a ForeignSwitchGLU; y half [S, H] in slot order (the down launch scatters)"""

    def __init__(self, glu, pairs: int):
        self.o, self.glu, self.E, self.S = get_ops("mlx"), glu, glu.g.E, pairs
        self.act = getattr(glu, "act_kind", None)

    def slots(self, c, t, y):
        return y


class KqGrouped(SwitchGrouped):
    """the register-fed kernels of this file: gate, up, one staging launch for the activation, down"""
    takes = Takes(FORMATS, FORMATS, (128, 128, 1), same=False)

    def __init__(self, glu, pairs: int):
        super().__init__(glu, pairs)
        self.tile = 16 if pairs <= 1024 and pairs <= 4 * self.E else 32       # batched decode (few rows per expert): 16 halves register pressure -> 2x occupancy

    def rows(self, c, t):
        g, u = self.glu.g, self.glu.u
        xg = gather_perm(c.x, t.order, c.k, xperm(g.fmt, g.k))
        return xg, xg if u.fmt == g.fmt else gather_perm(c.x, t.order, c.k, xperm(u.fmt, u.k))

    def gate_up(self, c, t, x):
        g, u, d = self.glu.g, self.glu.u, self.glu.d
        a = gmm(g, x[0], t.first, t.off, self.S, self.tile)
        b = gmm(u, x[1], t.first, t.off, self.S, self.tile, dep=(a if self.S >= 2048 else None))
        return glu_rows(a, b, xperm(d.fmt, d.k), self.glu.limit, self.act)

    def down(self, c, t, h):
        return gmm(self.glu.d, h, t.first, t.off, self.S, self.tile, orow=t.order)
