# SPDX-License-Identifier: MIT
"""Products of 65 to ~1000 rows on stored weights: one matmul2d body for every weight format (`tile_source`), one small reader per format family.

Why not decode + matmul there: the fp16 matrix costs its own write to memory (178 MB = 0.24 ms for 5120x17408 on an M5 Ultra, the same for every format) before
the first product, whatever the number of rows. Here a threadgroup owns 128 rows x 32 columns (or 64 rows with k split, `geo_for`): per step of 128 k its 128 threads decode the 32 x 128 weight tile
into threadgroup memory and its 4 simdgroups multiply their 32 rows by it. The decode arithmetic is a few percent; what costs is the wait at the barrier, so
the schedule is: load the stored words of step k + 1, barrier, product of step k, decode and store step k + 1 (two tiles, one barrier per step).
Measured on 5120x17408 (us, 128 / 256 / 512 rows): decode + matmul 585 / 792 / 1225, tile 338 / 652 / 1112, the same body with a free weight 288 / 521 / 976.

`dense_fin`: the product of a decoded fp16 matrix with the EXL3 output transform (H128, scale) in its epilogue, for the row counts above."""
from __future__ import annotations

import functools
from typing import NamedTuple

import mlx.core as mx

from . import foreign_metal as FM, foreign_wide as FW, kernels as KN, metal_nax as NX, metal_src as S
from kyojin_core.graph.stored_route import SHORT_DECODE
from .tuning import gpu_cores, split_ways

COLS = 32                             # output columns of a simdgroup


class Geo(NamedTuple):
    """One threadgroup: ks splits of k, each of rb simdgroups of 32 rows on the same 32 columns; bk = k per step (a thread decodes bk / (32 rb) units of
    32 weights a step)."""
    rb: int = 4
    bk: int = 128
    ks: int = 1


GEO = Geo()
SPLIT_ROWS, SPLIT_ROWS_WIDE, WIDE_N = 128, 256, 16384


def geo_for(rows: int, n: int, k: int, most: int = 4) -> Geo:
    """The threadgroup of `rows` rows: up to SPLIT_ROWS (SPLIT_ROWS_WIDE on wide outputs) 64 rows and k split in 2 or 4, so that every core has 10
    row pairs; above, 128 rows on one decode. us, 64 cores, EXL3 3 bits, 128 rows -> split: 5120x17408 R192 542 -> 472, R256 672 -> 616, R512 1170 / 1190;
    17408x5120 R96 403 -> 286, R256 583 / 654; 5120x5120 R128 140 -> 109; 2048x4096 R64 58 -> 31."""
    if rows > (SPLIT_ROWS_WIDE if n >= WIDE_N else SPLIT_ROWS):
        return GEO
    ks = split_ways(-(-n // COLS) * -(-rows // 64), 10 * gpu_cores(), most, 2)
    return Geo(2, 64, ks if k // 64 % ks == 0 else 2)

# LANE: per-thread constants | LOAD: the stored words of step KS into registers | STORE: decode them into the tile `o` (half [32, 128]) | SCALE: output scale of column n
_TILE = r"""
    const uint sp = simdgroup_index_in_threadgroup / RB, sg = simdgroup_index_in_threadgroup % RB, lane = thread_index_in_simdgroup, lid = sg * 32u + lane;
    const uint R = x_shape[0], m0 = (threadgroup_position_in_grid.y * RB + sg) * 32u;
    const uint nt0 = threadgroup_position_in_grid.x * 32u;
    const int rows = clamp(int(R) - int(m0), 0, 32);
    constexpr uint KB = uint(KIN) / BK, TILE = 32u * BK, KP = KB / SPL;      // steps of one simdgroup
    constexpr uint RED = SPL > 1 ? SPL * RB * 1024u : 0u, NH = 2u * TILE * SPL;
    threadgroup half4 tgm[(NH > 2u * RED ? NH : 2u * RED) / 4];
    threadgroup half* tile = (threadgroup half*)tgm + sp * 2u * TILE;
    constexpr auto desc = matmul2d_descriptor(32, 32, BK, false, true, false, matmul2d_descriptor::mode::multiply_accumulate);
    matmul2d<desc, execution_simdgroup> op;
    tensor<device half, dextents<int32_t, 2>, tensor_inline> tA((device half*)x + ulong(m0) * uint(KIN), dextents<int32_t, 2>(int(KIN), max(rows, 1)));
    tensor<threadgroup half, dextents<int32_t, 2>, tensor_inline> tB(tile, dextents<int32_t, 2>(int(BK), 64));
    auto sA0 = tA.slice(0, 0); auto sB0 = tB.slice(0, 0);
    auto cT = op.template get_destination_cooperative_tensor<decltype(sA0), decltype(sB0), float>();
    for (uint16_t i = 0; i < cT.get_capacity(); ++i) if (cT.is_valid_element(i)) cT[i] = 0.0f;
    LANE
    { const uint KS = sp * KP; LOAD
      threadgroup half* o = tile; STORE }
    for (uint k = 0; k < KP; ++k) {
      const uint KS = sp * KP + min(k + 1u, KP - 1u);
      LOAD
      threadgroup_barrier(mem_flags::mem_threadgroup);
      if (rows > 0) { auto sA = tA.slice(int((sp * KP + k) * BK), 0); auto sB = tB.slice(0, int((k & 1u) * 32u)); op.run(sA, sB, cT); }
      if (k + 1u < KP) { threadgroup half* o = tile + ((k + 1u) & 1u) * TILE; STORE }
    }
    if (SPL > 1) {                      // the partial sums of the splits, in the tiles' memory
      threadgroup float* red = (threadgroup float*)tgm;
      threadgroup_barrier(mem_flags::mem_threadgroup);
      for (uint16_t i = 0; i < cT.get_capacity(); ++i) if (cT.is_valid_element(i)) {
        const auto ix = cT.get_multidimensional_index(i);
        red[((sp * RB + sg) * 32u + uint(ix[1])) * 32u + uint(ix[0])] = cT[i];
      }
      threadgroup_barrier(mem_flags::mem_threadgroup);
      for (uint j = sp * 32u + lane; j < 1024u; j += 32u * SPL) {
        const uint n = nt0 + (j & 31u);
        if (int(j >> 5) < rows && n < uint(N)) {
          float v = 0.0f;
          for (uint s = 0; s < SPL; ++s) v += red[(s * RB + sg) * 1024u + j];
          y[ulong(m0 + (j >> 5)) * uint(N) + n] = half(clamp(v * (SCALE), -65504.0f, 65504.0f));
        }
      }
    } else if (rows > 0) for (uint16_t i = 0; i < cT.get_capacity(); ++i) if (cT.is_valid_element(i)) {
      const auto ix = cT.get_multidimensional_index(i);
      const uint n = nt0 + uint(ix[0]);
      if (int(ix[1]) < rows && n < uint(N)) y[ulong(m0 + uint(ix[1])) * uint(N) + n] = half(clamp(cT[i] * (SCALE), -65504.0f, 65504.0f));
    }
"""


def tile_source(lane: str, load: str, store: str, scale: str, g: Geo = GEO) -> str:
    """Body. Template ints: KIN (% 128), N. Inputs: x half [R, KIN] in the reader's k order, then the reader's arrays. Output y half [R, N]."""
    return f"    constexpr uint RB = {g.rb}, BK = {g.bk}, SPL = {g.ks};" + _TILE.replace("LANE", lane).replace("LOAD", load).replace("STORE", store).replace("SCALE", scale)


def _launch(kern, inputs, rows: int, k: int, n: int, g: Geo = GEO):
    t = 32 * g.rb * g.ks
    return kern(inputs=inputs, template=[("KIN", k), ("N", n)], grid=(-(-n // COLS) * t, -(-rows // (32 * g.rb)), 1), threadgroup=(t, 1, 1),
                output_shapes=[(rows, n)], output_dtypes=[mx.float16])[0]


# ---- block formats (nibble, byte, GGUF K / IQ): the half2 decoders of the few-row kernels; a thread owns one unit (32 weights of one row) per step
_GROUPED = tuple(f for f in FM.FORMATS if f not in FM._FMMA_PAIR and f not in FM.FORMATS8)      # iq4_nl: its half2 reader is the one of the grouped experts
FORMATS = (*FM._FMMA_PAIR, *FM.FORMATS8, *_GROUPED)


def block_source(fmt: str, rowgs: bool = False, g: Geo = GEO) -> str:
    kd, blk, dec, lut, scale = FW.reader(fmt, rowgs, fmt in _GROUPED)
    lane = f"""const uint tid = thread_position_in_threadgroup.x, UPR = uint(KIN) / 32u; constexpr uint UT = BK / 32u, NT = UT / RB, WS = RB * SPL;      // units of a tile row, units of a thread
    uint rowt[NT]; for (uint j = 0; j < NT; ++j) rowt[j] = min(nt0 + (lid + j * 32u * RB) / UT, uint(N) - 1u);
    {'auto MTP = mt;' if 'mt' in FW.wide_inputs(fmt) else ''}
    {FM.ktab_decl(fmt) if kd else ''}
    {lut}
    device const uint4* q4 = (device const uint4*)qs;"""
    store = f"""UNR for (uint j = 0; j < NT; ++j) UNR for (uint q = 0; q < 4; ++q) UNR for (uint t = 0; t < 4; ++t) {{ {dec} ((threadgroup half2*)o)[(lid + j * 32u * RB) * 16u + 4u * q + t] = w2; }}"""
    return tile_source(lane, f"const uint kb = KS / (4u / UT), c = (KS % (4u / UT)) * UT + lid % UT; {blk}", store, scale.replace("n0 + nl", "n"), g)


@functools.lru_cache(maxsize=None)      # the K / IQ headers rebuild their grid tables as source text
def _block_kern(fmt: str, rowgs: bool, g: Geo = GEO):
    return KN._kern(("tile", fmt, rowgs, g), name=f"kyojin_tile_{fmt}_{g.rb}_{g.bk}_{g.ks}" + ("r" if rowgs else ""), input_names=FW.wide_inputs(fmt), output_names=["y"],
                    header=FW.wide_header(fmt), source=block_source(fmt, rowgs, g))


def block_perm(fmt: str, k: int):
    """((format order, k), index): x[:, index] is the k order the reader of `fmt` writes its tile in; formats of one order share it"""
    key = ("tile", FW.wide_layout(fmt), k)
    return key, KN.const(key, lambda: mx.array(FW.wide_xperm_index(fmt, k)))


def block_product(fmt: str, rowgs: bool, xp, arrays: dict, n: int, g: Geo | None = None):
    """xp half [R, k] (block_perm order) x the stored matrix -> half [R, n]; arrays: qs, mt, hi, gs"""
    g = g or (geo_for(xp.shape[0], n, xp.shape[1], 2) if fmt in SHORT_DECODE else GEO)      # the longer decodes feed more rows; a split in 4 leaves no memory for a code table
    return _launch(_block_kern(fmt, rowgs, g), [xp if a == "x" else arrays[a] for a in FW.wide_inputs(fmt)], *xp.shape, n, g)


# ---- EXL3 trellis: a simdgroup owns 16 k of every 64, a lane 8 weights of a 16 x 16 trellis tile (layout of metal_nax: lane = 8 G + nb)
def trellis_source(K: int, cb: str, g: Geo = GEO) -> str:
    chunks = NX.lane_words(K)
    tiles = [(q, j) for q in range(g.bk // (16 * g.rb)) for j in range(2)]
    lane = "\n    ".join(["const uint G = lane >> 3, nb = lane & 7u, NT = uint(N) / 16u;", NX.b0_line(K), *NX._chunk_consts(K)])
    load, store = [], ["half wv[8];"]
    for q, j in tiles:
        load += [f"uint w{q}{j}[{chunks}];", *NX._tile_loads(K, f"words + (ulong(KS * {g.bk // 16}u + {g.rb * q}u + sg) * NT + (nt0 >> 4) + {j}u) * {NX.tile_words(K)}u", f"w{q}{j}")]
        store += NX._tile_decode_w(K, cb, f"w{q}{j}", "wv")
        store += [f"*(threadgroup half4*)(o + ({16 * j + 8 * h}u + nb) * BK + {16 * g.rb * q}u + sg * 16u + 4u * G) = half4(wv[{4 * h}], wv[{4 * h + 1}], wv[{4 * h + 2}], wv[{4 * h + 3}]);"
                  for h in range(2)]
    return tile_source(lane, "\n      ".join(load), "\n      ".join(store), "1.0f", g)


def trellis_product(words, K: int, cb: str, xh, n: int, g: Geo | None = None):
    """xh half [R, k] rotated, k permuted inside 16-blocks (kernels.rot perm=True) x the trellis -> half [R, n] before the output transform"""
    cb, g = NX.dec_cb(cb), g or geo_for(*xh.shape[:1], n, xh.shape[1])
    kern = KN._kern(("tile_exl3", K, cb, g), lambda: f"kyojin_tile_exl3_{cb}_{K}_{g.rb}_{g.bk}_{g.ks}", "x words", "y", lambda: trellis_source(K, cb, g), NX.HEADER_NAX)
    return _launch(kern, [xh, words], *xh.shape, n, g)


# ---- decoded fp16 matrix, EXL3 output transform in the epilogue: a threadgroup owns 32 rows x one 128-column Hadamard block
_DENSE_FIN = r"""
    const uint sg = simdgroup_index_in_threadgroup, lane = thread_index_in_simdgroup;
    const uint M = x_shape[0], mg = threadgroup_position_in_grid.y * 32u, n0 = threadgroup_position_in_grid.x * 128u + sg * 32u;
    constexpr auto desc = matmul2d_descriptor(32, 32, 64, false, true, false, matmul2d_descriptor::mode::multiply_accumulate);
    matmul2d<desc, execution_simdgroup> op;
    tensor<device half, dextents<int32_t, 2>, tensor_inline> tA((device half*)x + ulong(mg) * uint(KIN), dextents<int32_t, 2>(int(KIN), int(min(32u, M - mg))));
    tensor<device half, dextents<int32_t, 2>, tensor_inline> tB((device half*)w + ulong(n0) * uint(KIN), dextents<int32_t, 2>(int(KIN), 32));
    auto sA0 = tA.slice(0, 0); auto sB0 = tB.slice(0, 0);
    auto cT0 = op.template get_destination_cooperative_tensor<decltype(sA0), decltype(sB0), float>();
    for (uint16_t i = 0; i < cT0.get_capacity(); ++i) if (cT0.is_valid_element(i)) cT0[i] = 0.0f;
    for (uint k = 0; k < uint(KIN); k += 64u) { auto sA = tA.slice(int(k), 0); auto sB = tB.slice(int(k), 0); op.run(sA, sB, cT0); }
    device FINT* Yf = (device FINT*)y;
"""


def dense_fin(xh, w, svh, out_dtype):
    """xh half [R, k] rotated @ w.T (half [n, k], n % 128 == 0) -> H128(.) / sqrt(128) * svh in one launch: no partial in memory. The partials are rounded to fp16
    before the transform, as the two launches do."""
    n, k = w.shape
    t = NX._FIN_T[out_dtype]
    kern = KN._kern(("dense_fin", t), f"kyojin_dense_fin_{t}", "x w svh", "y",
                    lambda: (_DENSE_FIN + NX.fin_store(["cT0"], 32).replace("* N +", "* uint(N) +")).replace("FINT", t), NX.HEADER_NAX)
    return kern(inputs=[xh, w, svh], template=[("KIN", k), ("N", n)], grid=(n, -(-xh.shape[0] // 32), 1), threadgroup=(128, 1, 1),
                output_shapes=[(xh.shape[0], n)], output_dtypes=[out_dtype])[0]
