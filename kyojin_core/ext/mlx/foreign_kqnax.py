# SPDX-License-Identifier: MIT
# Adapted from oMLX (https://github.com/jundot/omlx), Apache-2.0, omlx/patches/m5_gather_qmm_nax.py (the "seg" schedule: BM x 64 single-expert tiles, the weight tile of each K step
# decoded ONCE into threadgroup memory between two barriers, tile-on-x grid layout, split gate/up operands with the paired-row epilogue). Re-written for our NVFP4 stack:
# fp16 activations in natural k order, fp16 decode (e2m1 x e4m3 is exact in fp16), the per-expert global scale applied in the epilogue on the fp32 accumulators,
# the tile list found in-kernel from tb / off (kqgmm.csort with MT = BM), the clamped SwiGLU of GLM-5.3 fused behind gate|up (no concatenated copy of the weights).
"""NAX sorted grouped GEMM on the stored NVFP4 rows, weights decoded once per tile (the tile-decode schedule).

Same stored bytes as kqgmm (qs uint32 [E, n, k / 8] = nibble j of word w is k = 8 w + j, meta = e4m3 scale bytes [E, n, k / 16], gs float [E]); the only difference is the schedule:
kqgmm feeds the matrix units from registers decoded per simdgroup; here a threadgroup of BM / 32 x 2 simdgroups owns a BM x 64 output tile of ONE expert, decodes the 64 x BK
weight tile once into threadgroup memory (fp16) and every simdgroup multiplies its 32 x 32 block against it. The activations are read natural-order from the sorted rows (no xperm).
down: output rows scattered to the slot order through orow. gate|up: one launch on the token rows in place, both operands, silu(clamp(g)) * clamp(u) in the epilogue."""
from __future__ import annotations

import re
from dataclasses import dataclass, replace
from typing import Any

import mlx.core as mx

from . import foreign_kqgmm as KQ, kernels as KN
from .metal_src import glu_text, unary_text
from kyojin_core.graph import packed_experts as PX
from kyojin_core.graph import grouped_experts as GE
from kyojin_core.graph.grouped_experts import Grouped, Takes
from kyojin_core.graph.moe_block import fp16_rows
from kyojin_core.graph.ops import get_ops
from kyojin_core.weights.formats import MXFP4_FMT, NVFP4_FMT

BN = 64
# relu(L tanh(a / L))^2 of an f32 value that was rounded to 16 bits: the bits of metal::precise::tanh after the rounding of the output, over every bf16 input
# (fp16: one input in 65536 at 1 ulp for some L). fast::tanh is 2e-7 off from 0.25 on, loses small arguments and overflows past 40. 512 experts of
# 768 -> 4096, 81920 slots: 7.38 -> 6.70 ms for the product with its activation, 6.32 without one.
_RELU2_CLAMP = """
inline float relu2_clamp16(const float a, const float L) {
  const float t = max(a, 0.0f) / L, s = t * t;
  const float series = t * (1.0f + s * (-0.333333333f + s * (0.133333333f + s * (-0.0539682540f + s * 0.0218694885f))));
  const float u = L * (t < 0.25f ? series : metal::fast::tanh(min(t, 10.0f)));
  return u * u;
}
"""


def _unary(act, limit: float) -> str:
    """the non-gated activation of the 16-bit value `a`"""
    return f"relu2_clamp16(a, {float(limit)!r}f)" if act == "relu2_clamp" and limit else unary_text("a", act, limit)


def _mlx_headers() -> str:
    """the matrix-unit gemm tiles and the fp4 / fp8 types; the utility headers are already in the preamble of a metal_kernel"""
    return KN.mlx_headers("steel/gemm/nax.h", "fp4.h", "fp8.h", skip=("utils.h", "bf16.h", "bf16_math.h", "complex.h", "defines.h", "logging.h"))


_HEADER = r"""
using namespace metal;
using namespace mlx::steel;

namespace kq_nax {
STEEL_CONST int kBN = 64;
STEEL_CONST int kWN = 2;
STEEL_CONST short kSM = 32;
STEEL_CONST short kSN = 32;
STEEL_CONST short kSK = 32;
STEEL_CONST short kTM = 2;
STEEL_CONST short kTN = 2;
STEEL_CONST short kTK = 2;

template <int BM, int BK>
struct Geo {
  STEEL_CONST int kWM = BM / kSM;
  STEEL_CONST int kThreads = kWM * kWN * 32;
  STEEL_CONST int kLT = (kThreads & (kThreads - 1)) == 0 ? kThreads : (kThreads > 256 ? 256 : (kThreads > 128 ? 128 : 64));
  STEEL_CONST int kVPT = kBN * BK / kLT;
  STEEL_CONST int kTPR = BK / kVPT;
  STEEL_CONST int kBK = BK;
  STEEL_CONST int kBKP = BK + 8;
  static_assert(BM % kSM == 0 && BK % kSK == 0, "tile geometry");
  static_assert(kTPR >= 1 && kTPR * kVPT == BK && kVPT % 16 == 0, "loader split");
};

// fused gate|up: 16-row blocks of the 64-row weight tile alternate gate / up rows of the same 16 output columns (row of the operand: pair_row(r, 0)).
METAL_FUNC int pair_row(const int r) { return ((r >> 5) << 4) + (r & 15); }

// Weight-tile loader: thread lid owns row lid / kTPR of the 64 x BK tile and the kVPT values from column (lid % kTPR) * kVPT (kNG groups of 16, one e4m3 scale each).
// RS = stored rows between two rows of the operand; BlockFmt = the weight format: kGS inputs per scale, kSB bytes per scale, scale(ptr, i), value(code, scale, offset).
template <typename G, bool PAIR, int RS>
struct TileLoader {
  STEEL_CONST int kVPT = G::kVPT;
  STEEL_CONST int kWords = kVPT / 8;
  STEEL_CONST int kGS = BlockFmt::kGS;
  STEEL_CONST int kNG = kVPT > kGS ? kVPT / kGS : 1;
  const device uint32_t* src;
  const device uint8_t* sc;
  const device uint8_t* zs;
  const short row;
  const short col;
  uint32_t raw[kWords];
  float p[kNG];
  float z[kNG];

  METAL_FUNC TileLoader(const device uint8_t* w_tile, const device uint8_t* s_tile, const device uint8_t* z_tile, const int K, const uint lid) thread
      : row(short(lid / G::kTPR)), col(short((lid % G::kTPR) * kVPT)) {
    const size_t w_off = size_t(PAIR ? pair_row(row) : int(row)) * RS;
    src = (const device uint32_t*)(w_tile + w_off * (K / 2) + col / 2);
    sc = s_tile + w_off * (K / kGS) * BlockFmt::kSB;
    zs = z_tile + w_off * (K / kGS) * BlockFmt::kSB;
  }
  METAL_FUNC void fetch(const int kb) thread {
    const device uint32_t* ptr = src + kb * G::kBK / 8;
    STEEL_PRAGMA_UNROLL
    for (short i = 0; i < kWords; i++) raw[i] = ptr[i];
    STEEL_PRAGMA_UNROLL
    for (short g = 0; g < kNG; g++) {
      const int at = (kb * G::kBK + col + g * kGS) / kGS;
      p[g] = BlockFmt::scale(sc, at);
      z[g] = BlockFmt::kOffset ? BlockFmt::scale(zs, at) : 0.0f;
    }
  }
  METAL_FUNC void store(threadgroup half* Ws) const thread {
    threadgroup half* dst = Ws + row * G::kBKP + col;
    STEEL_PRAGMA_UNROLL
    for (short i = 0; i < kWords; i++) {
      vec<half, 8> v;
      STEEL_PRAGMA_UNROLL
      for (short j = 0; j < 8; j++) {
        const short g = kNG > 1 ? i * 8 / kGS : 0;
        v[j] = static_cast<half>(BlockFmt::value((raw[i] >> (4 * j)) & 15u, p[g], z[g]));
      }
      *(threadgroup vec<half, 8>*)(dst + i * 8) = v;
    }
  }
};

template <int BKP, bool FULL>
METAL_FUNC void sub_step(thread NAXTile<float, kTM, kTN>& Dtile, const device half* xn, const threadgroup half* ws, const int K, const short sgp_sm) {
  NAXTile<half, kTN, kTK> Btile;
  if constexpr (FULL) {
    NAXTile<half, kTM, kTK> Atile;
    volatile int compiler_barrier;
    Atile.load(xn, K);
    Btile.template load<half, BKP, 1>(ws);
    tile_matmad_nax(Dtile, Atile, metal::bool_constant<false>{}, Btile, metal::bool_constant<true>{});
    (void)compiler_barrier;
  } else {
    Btile.template load<half, BKP, 1>(ws);
    STEEL_PRAGMA_UNROLL
    for (short mm = 0; mm < kTM; mm++) {
      if (mm * 16 < sgp_sm) {
        NAXTile<half, 1, kTK> Arow;
        Arow.load_safe(xn + mm * 16 * K, K, short2(kSK, sgp_sm - mm * 16));
        STEEL_PRAGMA_UNROLL
        for (short nn = 0; nn < kTN; nn += 2) {
          STEEL_PRAGMA_UNROLL
          for (short kk = 0; kk < kTK; kk++) {
            BaseNAXFrag::mma(Dtile.frag_at(mm, nn), Dtile.frag_at(mm, nn + 1), Arow.frag_at(0, kk), metal::bool_constant<false>{}, Btile.frag_at(nn, kk), Btile.frag_at(nn + 1, kk),
                             metal::bool_constant<true>{});
          }
        }
      }
    }
  }
}


// Row-mapped activations (oMLX load_a_map / sub_step_map): sorted row r of the product is token row order[r] / KTOP of x, read in place (no replicated [S, k] copy).
// a_off[i][h] = this lane's element offset of activation row i * 16 + h * 8 + sc.y of its block (rows past the tile point at its last row).
METAL_FUNC void load_a_map(thread NAXTile<half, kTM, kTK>& A, const device half* xk, const thread uint (&a_off)[kTM][2], const short i0, const short nr) {
  STEEL_PRAGMA_UNROLL
  for (short r = 0; r < nr; r++) {
    STEEL_PRAGMA_UNROLL
    for (short h = 0; h < 2; h++) {
      const device half* xp = xk + a_off[i0 + r][h];
      STEEL_PRAGMA_UNROLL
      for (short kk = 0; kk < kTK; kk++) {
        const vec<half, 4> v = *(const device vec<half, 4>*)(xp + kk * 16);
        STEEL_PRAGMA_UNROLL
        for (short c = 0; c < 4; c++) A.frag_at(r, kk)[h * 4 + c] = v[c];
      }
    }
  }
}

template <int BKP, bool FULL>
METAL_FUNC void sub_step_map(thread NAXTile<float, kTM, kTN>& Dtile, const device half* xk, const thread uint (&a_off)[kTM][2], const threadgroup half* ws, const short sgp_sm) {
  NAXTile<half, kTN, kTK> Btile;
  if constexpr (FULL) {
    NAXTile<half, kTM, kTK> Atile;
    volatile int compiler_barrier;
    load_a_map(Atile, xk, a_off, 0, kTM);
    Btile.template load<half, BKP, 1>(ws);
    tile_matmad_nax(Dtile, Atile, metal::bool_constant<false>{}, Btile, metal::bool_constant<true>{});
    (void)compiler_barrier;
  } else {
    const short2 sc = BaseNAXFrag::get_coord();
    Btile.template load<half, BKP, 1>(ws);
    STEEL_PRAGMA_UNROLL
    for (short mm = 0; mm < kTM; mm++) {
      if (mm * 16 < sgp_sm) {
        NAXTile<half, 1, kTK> Arow;
        {
          NAXTile<half, kTM, kTK> Atmp;
          load_a_map(Atmp, xk, a_off, 0, kTM);
          STEEL_PRAGMA_UNROLL
          for (short kk = 0; kk < kTK; kk++) Arow.frag_at(0, kk) = Atmp.frag_at(mm, kk);
        }
        STEEL_PRAGMA_UNROLL
        for (short h = 0; h < 2; h++) {
          if (mm * 16 + h * 8 + sc.y >= sgp_sm) {
            STEEL_PRAGMA_UNROLL
            for (short kk = 0; kk < kTK; kk++) {
              STEEL_PRAGMA_UNROLL
              for (short c = 0; c < 4; c++) Arow.frag_at(0, kk)[h * 4 + c] = half(0);
            }
          }
        }
        STEEL_PRAGMA_UNROLL
        for (short nn = 0; nn < kTN; nn += 2) {
          STEEL_PRAGMA_UNROLL
          for (short kk = 0; kk < kTK; kk++) {
            BaseNAXFrag::mma(Dtile.frag_at(mm, nn), Dtile.frag_at(mm, nn + 1), Arow.frag_at(0, kk), metal::bool_constant<false>{}, Btile.frag_at(nn, kk), Btile.frag_at(nn + 1, kk),
                             metal::bool_constant<true>{});
          }
        }
      }
    }
  }
}

// EPI 0: y[row] = UNARY(clamp(acc * gs) as half), row = orow[sorted row] (SCAT) or the sorted row; N output columns.
// EPI 1 / 2: fused gate|up (split operands), y = silu(g) * u (EPI 2: g = min(g, lim), u = clamp(u, -lim, lim) first), both rounded to half first like the two stored projections; HN output columns.
// Stored row r of operand o (0 = the first, 1 = up) of expert e: base_o + e * ES + r * RS.
template <int BM, int BK, int EPI, bool SCAT, bool MAP, int KTOP, int ES, int RS>
METAL_FUNC void gather_seg(const device half* x, const device uint8_t* w, const device uint8_t* sc, const device uint8_t* zo, const device uint8_t* wu, const device uint8_t* su, const device uint8_t* zu, const float gs_a, const float gs_b,
                           const float lim, const device uint32_t* orow, const device uint32_t* rmap, const int row_start, const uint ex, const int rows, const int y_col, device half* y, const int N, const int K,
                           threadgroup half* Ws, const uint sgid, const uint lane) {
  using G = Geo<BM, BK>;
  constexpr bool kPair = EPI != 0;
  constexpr int BKP = G::kBKP;
  const int K_it = K / BK;
  const int HN = N / 2;
  const int w_col = kPair ? y_col / 2 : y_col;
  const size_t w_row = size_t(ex) * ES + size_t(w_col) * RS;
  const uint lid = sgid * 32 + lane;
  const bool up_row = kPair && (((lid / G::kTPR) >> 4) & 1);
  const device uint8_t* wb = up_row ? wu : w;
  const device uint8_t* sb = up_row ? su : sc;
  const device uint8_t* zb = up_row ? zu : zo;
  const size_t s_row = w_row * (K / BlockFmt::kGS) * BlockFmt::kSB;
  TileLoader<G, kPair, RS> loader(wb + w_row * (K / 2), sb + s_row, zb + s_row, K, lid);
  const bool loads = G::kLT == G::kThreads || lid < uint(G::kLT);

  if constexpr (!MAP) x += size_t(row_start) * K;
  const short tm = kSM * short(sgid / kWN);
  const short tn = kSN * short(sgid % kWN);
  const short sgp_sm = short(min(int(kSM), max(0, rows - int(tm))));
  const bool sg_active = sgp_sm > 0;
  NAXTile<float, kTM, kTN> Dtile;
  Dtile.clear();
  uint a_off[kTM][2];
  const short2 sc0 = BaseNAXFrag::get_coord();
  if constexpr (MAP) {
    STEEL_PRAGMA_UNROLL
    for (short i = 0; i < kTM; i++) {
      STEEL_PRAGMA_UNROLL
      for (short h = 0; h < 2; h++) {
        const int r = min(int(tm) + i * 16 + h * 8 + int(sc0.y), rows - 1);
        a_off[i][h] = (rmap[row_start + r] / uint(KTOP)) * uint(K) + uint(sc0.x);
      }
    }
  }
  const device half* xn = MAP ? x : x + tm * K;
  const threadgroup half* ws = Ws + tn * BKP;

  dispatch_bool(sgp_sm == kSM, [&](auto kAlignedM) {
    for (int k = 0; k < K_it; k++) {
      threadgroup_barrier(mem_flags::mem_threadgroup);
      if (loads) {
        loader.fetch(k);
        loader.store(Ws);
      }
      threadgroup_barrier(mem_flags::mem_threadgroup);
      STEEL_PRAGMA_NO_UNROLL
      for (int kk1 = 0; kk1 < BK; kk1 += kSK) {
        if (sg_active) {
          if constexpr (MAP) sub_step_map<BKP, kAlignedM.value>(Dtile, xn + kk1, a_off, ws + kk1, sgp_sm);
          else sub_step<BKP, kAlignedM.value>(Dtile, xn + kk1, ws + kk1, K, sgp_sm);
        }
      }
      xn += BK;
    }
    if (!sg_active) return;
    const short2 sc2 = BaseNAXFrag::get_coord();
    if constexpr (kPair) {
      device half* yb = y + size_t(row_start + tm) * HN + w_col + tn / 2 + sc2.x;
      STEEL_PRAGMA_UNROLL
      for (short i = 0; i < kTM; i++) {
        STEEL_PRAGMA_UNROLL
        for (short h = 0; h < BaseNAXFrag::kElemRows; h++) {
          const int r = i * BaseNAXFrag::kFragRows + h * BaseNAXFrag::kElemRowsJump + sc2.y;
          if (r < sgp_sm) {
            vec<half, BaseNAXFrag::kElemCols> v;
            STEEL_PRAGMA_UNROLL
            for (short j = 0; j < BaseNAXFrag::kElemCols; j++) {
              const short e = h * BaseNAXFrag::kElemCols + j;
              float a = float(half(clamp(Dtile.frag_at(i, 0)[e] * gs_a, -65504.0f, 65504.0f)));
              float b = float(half(clamp(Dtile.frag_at(i, 1)[e] * gs_b, -65504.0f, 65504.0f)));
              if constexpr (EPI == 2) {
                a = min(a, lim);
                b = clamp(b, -lim, lim);
              }
              v[j] = half(GLU);
            }
            *(device vec<half, BaseNAXFrag::kElemCols>*)(yb + size_t(r) * HN) = v;
          }
        }
      }
    } else {
      STEEL_PRAGMA_UNROLL
      for (short i = 0; i < kTM; i++) {
        STEEL_PRAGMA_UNROLL
        for (short h = 0; h < BaseNAXFrag::kElemRows; h++) {
          const int r = i * BaseNAXFrag::kFragRows + h * BaseNAXFrag::kElemRowsJump + sc2.y;
          if (r < sgp_sm) {
            const size_t yr = SCAT ? size_t(orow[row_start + tm + r]) : size_t(row_start + tm + r);
            device half* yp = y + yr * N + y_col + tn + sc2.x;
            STEEL_PRAGMA_UNROLL
            for (short jj = 0; jj < kTN; jj++) {
              vec<half, BaseNAXFrag::kElemCols> v;
              STEEL_PRAGMA_UNROLL
              for (short j = 0; j < BaseNAXFrag::kElemCols; j++) {
                const float a = float(half(clamp(Dtile.frag_at(i, jj)[h * BaseNAXFrag::kElemCols + j] * gs_a, -65504.0f, 65504.0f)));
                v[j] = half(UNARY);
              }
              *(device vec<half, BaseNAXFrag::kElemCols>*)(yp + jj * 16) = v;
            }
          }
        }
      }
    }
  });
}
}  // namespace kq_nax
"""

# Weight formats of 4-bit codes, low nibble first: inputs per scale, bytes per scale, scale read, code value.
_FP4 = "uint8_t c = uint8_t(q); return p * float(*(thread fp4_e2m1*)(&c));"
_FMT = """
struct BlockFmt {{
  static constant constexpr const int kGS = {gs};
  static constant constexpr const int kSB = {sb};
  static constant constexpr const bool kOffset = {off};
  static METAL_FUNC float scale(const device uint8_t* s, const int i) {{ {scale} }}
  static METAL_FUNC float value(const uint q, const float p, const float z) {{ {value} }}
}};
"""


def _fmt_text(w: "Operand") -> str:
    if w.mode == NVFP4_FMT:
        return _FMT.format(gs=16, sb=1, off="false", scale="uint8_t b = s[i]; return float(static_cast<bfloat>(*(thread fp8_e4m3*)(&b)));", value=_FP4)
    if w.mode == MXFP4_FMT:
        return _FMT.format(gs=32, sb=1, off="false", scale="const uint b = s[i]; return as_type<float>(b == 0u ? 0x400000u : b == 255u ? 0x7FC00000u : b << 23);", value=_FP4)
    ct = _CTYPE[w.sc.dtype]
    return _FMT.format(gs=w.group, sb=w.sc.dtype.size, off="true", scale=f"return float(((const device {ct}*)s)[i]);", value="return p * float(q) + z;")


# Template ints: BM BK GX PAD N K E EPI ES RS; bools SCAT MAP. N = rows of the weight operand per expert (plain) or 2 x half_n (fused: the grid covers gate|up).
_BODY = r"""
    using G = kq_nax::Geo<BM, BK>;
    threadgroup half Ws[kq_nax::kBN * G::kBKP + PAD / 2];
    const uint n_cols = uint((N + kq_nax::kBN - 1) / kq_nax::kBN);
    uint ti, c;
    if (GX > 0) { ti = (threadgroup_position_in_grid.y / n_cols) * uint(GX) + threadgroup_position_in_grid.x; c = threadgroup_position_in_grid.y % n_cols; }
    else { ti = threadgroup_position_in_grid.y; c = threadgroup_position_in_grid.x; }
    if (ti >= tb[uint(E)]) return;
    uint e_lo = 0u, e_hi = uint(E);
    while (e_hi - e_lo > 1u) { const uint e_mid = (e_lo + e_hi) >> 1; if (tb[e_mid] <= ti) e_lo = e_mid; else e_hi = e_mid; }
    const uint ex = e_lo;
    const uint rs = off[ex] + (ti - tb[ex]) * uint(BM);
    const int rows = int(min(uint(BM), off[ex + 1u] - rs));
    kq_nax::gather_seg<BM, BK, EPI, SCAT, MAP, KTOP, ES, RS>(x, @W@, @S@, @Z@, @WU@, @SU@, @ZU@, @GSA@, @GSB@, @LIM@, order, order, int(rs), ex, rows, int(c) * kq_nax::kBN, y, N, K, Ws,
        simdgroup_index_in_threadgroup, thread_index_in_simdgroup);
"""

_CTYPE = {mx.float16: "half", mx.bfloat16: "bfloat", mx.float32: "float"}


@dataclass
class Operand:
    """stored rows of one product for every expert: codes, scales, offsets (affine) and the per-expert factor (None = 1). `up`: the second operand of a gated
    launch in buffers of its own; None: gate and up share these buffers, `rows` "interleaved" (g0 u0 g1 ..) or "concat" (all g, then all u)"""
    mode: str
    q: Any
    sc: Any
    z: Any = None
    gs: Any = None
    group: int = 32
    rows: str = "concat"
    up: Any = None


def of_stack(q: PX.PackedExperts) -> Operand:
    return Operand(q.mode, q.q, q.scales, q.biases, q.factor, q.group_size, q.rows)


def of_pack(dp, up=None) -> Operand:
    """a foreign_pack NVFP4 stack (`up`: the up projection of a gate stack)"""
    return Operand(NVFP4_FMT, dp.qs, meta_bytes(dp), None, dp.gs, 16, up=None if up is None else of_pack(up))


@dataclass(frozen=True)
class Tile:
    """BM rows x 64 columns per threadgroup, BK inputs per step, GX threadgroups of the first grid axis, PAD bytes behind the tile"""
    bm: int = 96
    bk: int = 128
    gx: int = 32
    pad: int = 0


PLAN = Tile()                      # best or tied at 16K .. 64K slots, 57 .. 228 rows per expert (G5f sweep)
THIN = Tile(64, 64)                # the tile under THIN_ROWS rows per expert: a third of the threads and half the threadgroup memory idle less on short tiles
THIN_ROWS = 64


def tile_for(per_expert: float) -> Tile:
    """512 experts of 768 -> 4096 -> 768, MXFP4, k = 10, M5 Ultra, ms per layer (one product per launch and an activation pass of its own -> this tile):
    160 rows per expert 19.35 -> 13.30, 80: 10.68 -> 7.42, 20: 4.57 -> 4.14, 10: 3.69 -> 3.27. Two weight tiles with the decode behind the product lose at every size
    (32 KB of threadgroup memory: one resident group per core; 160 rows 17.02)."""
    return THIN if per_expert < THIN_ROWS else PLAN


def meta_bytes(dp):
    """e4m3 scale bytes [E, n, k / 16] of a stored nvfp4 pack (the stored uint16 meta, same memory)."""
    return mx.view(dp.meta, mx.uint8).reshape(dp.E, dp.n, dp.k // 16)


def launch(w: Operand, x, t, S: int, *, E: int, n: int, K: int, act=None, limit: float = 0.0, by_token: int = 0, scatter: bool = False, tile: Tile = PLAN):
    """One product of the routed experts and its activation: y [S, n] in the type of x (half / bfloat16), fp32 sums.
    x      rows [S, K] in pass order, or the token rows [T, K] read in place with by_token = slots per token
    act    None: the product; "relu2_clamp": relu(limit tanh(y / limit))^2; "glu" (limit 0 = none) or ("situ", beta, linear_beta): w holds gate and up, n columns out
    t      graph/grouped_experts.Tiles cut at tile.bm rows; scatter: y row = the slot of the pass row"""
    gated = act is not None and act != "relu2_clamp"
    ty, two, glu = _CTYPE[x.dtype], gated and w.up is not None, None if act == "glu" else act
    step = 2 if gated and not two and w.rows == "interleaved" else 1
    P = lambda name, skip="": f"(const device uint8_t*){name}{skip}"
    row = "" if two or not gated else " + 1" if step == 2 else f" + {n}"
    arrs = {"x": x, "w": w.q, "sc": w.sc, "z": w.z, "gs": w.gs, "tb": t.first, "off": t.off, "order": t.order}
    if two:
        arrs.update(wu=w.up.q, su=w.up.sc, zu=w.up.z, gsu=w.up.gs)
    if gated and limit:
        arrs["lim"] = mx.array([float(limit)], dtype=mx.float32)
    arrs = {k: a for k, a in arrs.items() if a is not None}
    skip = lambda b: f" + ({row[3:]}) * {b}" if row else ""
    sbytes = f"(K / BlockFmt::kGS) * BlockFmt::kSB"
    wu, su, zu = ("wu", "su", "zu" if "zu" in arrs else "su") if two else ("w", "sc", "z" if "z" in arrs else "sc")
    text = {"W": P("w"), "S": P("sc"), "Z": P("z" if "z" in arrs else "sc"), "WU": P(wu, skip("(K / 2)")), "SU": P(su, skip(sbytes)), "ZU": P(zu, skip(sbytes)),
            "GSA": "gs[ex]" if "gs" in arrs else "1.0f", "GSB": ("gsu[ex]" if "gsu" in arrs else "1.0f") if two else "gs[ex]" if "gs" in arrs else "1.0f",
            "LIM": "lim[0]" if "lim" in arrs else "0.0f"}

    def header():
        body = _HEADER.replace("GLU", glu_text("a", "b", glu)[1] if gated else "a").replace("UNARY", _unary(None if gated else act, limit))
        return _mlx_headers() + "\nusing namespace metal;\n" + _RELU2_CLAMP + _fmt_text(w) + (body if ty == "half" else re.sub(r"\bhalf\b", ty, body))

    def source():
        out = re.sub(r"@(\w+)@", lambda m: text[m[1]], _BODY)
        return out if ty == "half" else re.sub(r"\bhalf\b", ty, out)

    key = ("kq_nax", w.mode, w.group, str(w.sc.dtype), ty, act, 0.0 if gated else float(limit), row, tuple(arrs))
    kern = KN._kern(key, name=lambda: f"kyojin_moe_tile_{w.mode}_{ty}" + (f"_{act if isinstance(act, str) else act[0]}" if act else ""), input_names=list(arrs), output_names="y",
                    header=header, source=source)
    N = 2 * n if gated else n
    maxt, n_cols = GE.tiles_most(S, tile.bm, E), -(-N // BN)
    tg = (tile.gx, -(-maxt // tile.gx) * n_cols) if tile.gx else (n_cols, maxt)
    return kern(inputs=list(arrs.values()), template=[("BM", tile.bm), ("BK", tile.bk), ("GX", tile.gx), ("PAD", tile.pad), ("N", N), ("K", K), ("E", E),
                                                      ("EPI", 0 if not gated else 2 if "lim" in arrs else 1), ("SCAT", scatter), ("MAP", bool(by_token)), ("KTOP", max(1, by_token)),
                                                      ("ES", n if two or not gated else N), ("RS", step)],
                grid=(tg[0] * 32, tg[1] * 2, tile.bm // 32), threadgroup=(32, 2, tile.bm // 32), output_shapes=[(S, n)], output_dtypes=[x.dtype])[0]


class NaxGrouped(KQ.SwitchGrouped):
    """the tile-decode schedule: gate | up and the clamped SwiGLU in one launch on the token rows in place, then down. GLM-FP4 prefill at its served 4096-row
    chunk: 1466 -> 1517 tok/s; below 48 rows per expert the register-fed kernels are as fast or faster (57 rows: 1.03x)."""
    takes = Takes((NVFP4_FMT,), (NVFP4_FMT,), (128, 128, BN), max_experts=1024, min_per_expert=48)
    tile = PLAN.bm

    def rows(self, c, t):
        return c.x

    def gate_up(self, c, t, x):
        g, u, lim = self.glu.g, self.glu.u, self.glu.limit
        return launch(of_pack(g, u), x, t, self.S, E=g.E, n=g.n, K=g.k, act=self.act or "glu", limit=0.0 if self.act else float(lim or 0.0), by_token=c.k)

    def down(self, c, t, h):
        d = self.glu.d
        return launch(of_pack(d), h, t, self.S, E=d.E, n=d.n, K=d.k, scatter=True)


class PackedGrouped(Grouped):
    """the same launches on PackedExperts stacks: any 4-bit block format, gated or not, rows and hidden layer in the type of the stream (fp32 rows:
    bfloat16; affine weights: fp16).
    4096 rows, 128 experts, k = 8: NVFP4 2304 -> 1152 gated 7.47 -> 6.51 ms, affine 4-bit 2048 -> 1024 gated 6.13 -> 5.12 ms (M5 Ultra)"""
    takes = Takes((NVFP4_FMT, MXFP4_FMT, "affine"), (NVFP4_FMT, MXFP4_FMT, "affine"), (128, 128, BN), acts=("situ", "swiglu", "silu", "relu2_clamp"), max_experts=1024,
                  min_per_expert=8)

    def __init__(self, c, gate_up, down, plan: Tile | None = None):
        plan, self.takes = plan or tile_for(c.T * c.k / gate_up.n_expert), self.bounds(c)
        self.o, self.E, self.S, self.gu, self.dn, self.plan, self.tile = get_ops("mlx"), gate_up.n_expert, c.T * c.k, gate_up, down, plan, plan.bm

    @staticmethod
    def reads(q: PX.PackedExperts) -> bool:
        """4-bit codes under block scales, a whole number of blocks per row"""
        return q.bits == 4 and q.n_in % q.group_size == 0 and (q.mode != "affine" or q.biases is not None and q.scales.dtype in _CTYPE)

    @staticmethod
    def rows_ok(x, q: PX.PackedExperts) -> bool:
        """16-bit rows; fp32 rows only where the per-expert pass rounds them too"""
        return x.dtype in (mx.bfloat16, mx.float16) or (x.dtype == mx.float32 and q.mode == NVFP4_FMT)

    @classmethod
    def serves(cls, c) -> bool:
        """these launches take the call: format, shape, rows, and enough slots"""
        return cls.reads(c.gate_up) and cls.reads(c.down) and cls.rows_ok(c.x, c.gate_up) and not cls.bounds(c).why_not(PX.shape(c))

    @classmethod
    def bounds(cls, c) -> Takes:
        return replace(cls.takes, min_per_expert=0.0) if cls.few(c) else cls.takes

    @classmethod
    def few(cls, c) -> bool:
        """non-gated rows take these launches before min_per_expert: past 160 slots and 5 slots for 8 experts of the stack (MXFP4, k 10 / 8, us, a gather per slot -> this:
        512 experts 768 -> 4096, 480 slots 1247 -> 981, 1000: 2479 -> 1350; 128 of 1024 -> 2048, 256: 602 -> 476; 256 of 2048 -> 1024, 256: 652 -> 455)"""
        return c.relu2 and c.T * c.k > max(160, 5 * c.gate_up.n_expert // 8)

    def rows(self, c, t):
        if self.gu.mode == "affine" or self.dn.mode == "affine":           # code * scale + offset needs the 11 bits of fp16; E2M1 x scale is exact in both types
            return fp16_rows(self.o, c.x)
        return c.x.astype(mx.bfloat16) if c.x.dtype == mx.float32 else c.x

    def gate_up(self, c, t, x):
        act = "relu2_clamp" if c.relu2 else ("situ", c.beta, c.linear_beta) if c.act == "situ" else "glu"
        return launch(of_stack(self.gu), x, t, self.S, E=self.E, n=c.ff, K=self.gu.n_in, act=act, limit=0.0 if c.act == "situ" else c.limit, by_token=c.k, tile=self.plan)

    def down(self, c, t, h):
        return launch(of_stack(self.dn), h, t, self.S, E=self.E, n=self.dn.n_out, K=self.dn.n_in, scatter=True, tile=self.plan)

    def slots(self, c, t, y):
        from kyojin_core.backends.mlx_moe_experts import weighted_sum_k
        y = y.reshape(c.T, c.k, -1)
        return y if c.w is None else weighted_sum_k(y, c.w, mx.float32)
