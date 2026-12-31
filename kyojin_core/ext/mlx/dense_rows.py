# SPDX-License-Identifier: MIT
"""Few rows by a dense 16-bit matrix on the matrix units: y [R, N] = x [R, K] @ w [N, K]^T, 2 <= R <= 40, w as stored, fp32 sums, y in w's dtype.

At so few rows the memory should set the time, but MLX's GEMV for few rows spends one dot product per row and weight, and its GEMM tiles read the matrix through
padded blocks. Here a simdgroup owns 32 output columns and loads the weights straight into the operand registers of the 16 x 32 x 16 product, one product per
block of 16 rows on the same loads. A product is the same for any order of K, so the order is the one the loads want: a lane owns a quarter of the K block and
reads 32 bytes of a weight row in one go. The NSG simdgroups of a threadgroup split K (`split`), their fp32 partials are added in threadgroup memory. The sums
run in another order than MLX's: same rounding, other bits.
M5 Ultra, chain of distinct bf16 matrices, us, MLX -> this: 8 rows 18432x3072 285 -> 182, 12288x3072 178 -> 120, 4096x3072 69 -> 53, 3072x4096 68 -> 51,
3072x1536 39 -> 32, 3072x768 33 -> 26, 768x3072 34 -> 31, 512x3072 tie; 16 rows 194 -> 166, 136 -> 118, 72 -> 52, 46 -> 37, 43 -> 31, 32 -> 26, 60 -> 31. At 2..4 rows
MLX reads a large matrix once too (tie from 12288x3072 up, 768x3072 loses): 4096x3072 51 -> 49 and 62 -> 49, 3072x768 35 -> 25 and 29 -> 26. 24 / 32 / 40 rows: 18432x3072
198 -> 183, 192 -> 185, 302 -> 237; 3072x4096 82 -> 58, 72 -> 62, 80 -> 72; 768x3072 61 -> 40, 54 -> 43, tie. 64 rows: MLX's tiles tie or win."""
from __future__ import annotations

import mlx.core as mx

from . import kernels as KN
from .metal_nax import nax_available
from .foreign_metal import HDR
from .metal_src import unary_text
from kyojin_core.weights.formats import MXFP4_FMT, NVFP4_FMT

_SRC = """
    using namespace mlx::steel;
    using frag = BaseNAXFrag;
    const uint sg = simdgroup_index_in_threadgroup, n0 = threadgroup_position_in_grid.x * 32u;
    const short2 at = frag::get_coord();                         // this lane holds rows m, m + 8 and columns c .. c + 3 of a 16 x 16 block
    const uint m = at.y, c = at.x, u = c >> 2;
    constexpr uint BK = 16 * UV, HI = R > 8 ? 2 : 1, RB = (R + 15) / 16;      // K values of a step, halves of a row block in use, blocks of 16 rows
    const uint NR = R > 8 ? uint(x_shape[0]) : uint(R);          // above 8 rows R is the tier of the program (`tier`), the real rows come with x
    const device uint4* W = (const device uint4*)w;              // UV = float4 of x a lane feeds in a step
    const device vec<T, 4>* X = (const device vec<T, 4>*)x;
    vec<float, 8> C0[RB], C1[RB];
    UNR for (uint t = 0; t < RB; ++t) C0[t] = C1[t] = vec<float, 8>(0.0f);
    for (uint k = sg * BK; k < K; k += NSG * BK) {
      LOAD
      vec<T, 8> a[RB][UV];
      UNR for (uint t = 0; t < RB; ++t) UNR for (uint j = 0; j < UV; ++j) {
        const uint r = 16 * t + m;
        a[t][j] = vec<T, 8>(T(0));
        if (r < R && r < NR) a[t][j].lo = X[r * (K / 4) + XAT];
        if (HI == 2 && r + 8 < R && r + 8 < NR) a[t][j].hi = X[(r + 8) * (K / 4) + XAT];
      }
      UNR for (uint j = 0; j < UV; ++j) {
        vec<T, 4> v[4];
        UNR for (uint i = 0; i < 4; ++i) { VALUE }
        const vec<T, 8> b0(v[0], v[1]), b1(v[2], v[3]);
        UNR for (uint t = 0; t < RB; ++t) frag::mma(C0[t], C1[t], a[t][j], metal::false_type{}, b0, b1, metal::true_type{});
      }
    }
    if (NSG == 1) {
      UNR for (uint t = 0; t < RB; ++t) UNR for (uint h = 0; h < HI; ++h) UNR for (uint b = 0; b < 2; ++b) {
        const uint r = 16 * t + m + 8 * h, n = n0 + 16 * b + c;
        const float4 s = b ? (h ? C1[t].hi : C1[t].lo) : (h ? C0[t].hi : C0[t].lo);
        if (r < R && r < NR && n < N) *(device packed_vec<T, 4>*)(y + r * N + n) = packed_vec<T, 4>(vec<T, 4>(OUT));
      }
    } else {
      threadgroup float4 part[NSG][HI * 64];                     // [simdgroup][row, columns / 4] of one block of rows, the blocks one after the other
      for (uint t = 0; t < RB; ++t) {
        UNR for (uint h = 0; h < HI; ++h) {
          part[sg][(m + 8 * h) * 8 + u] = h ? C0[t].hi : C0[t].lo;
          part[sg][(m + 8 * h) * 8 + 4 + u] = h ? C1[t].hi : C1[t].lo;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        for (uint i = sg * 32 + thread_index_in_simdgroup; i < min(NR - 16 * t, 16u) * 8; i += NSG * 32) {
          float4 s = 0.0f;
          UNR for (uint g = 0; g < NSG; ++g) s += part[g][i];
          const uint n = n0 + (i & 7u) * 4;
          if (n < N) *(device packed_vec<T, 4>*)(y + (16 * t + (i >> 3)) * N + n) = packed_vec<T, 4>(vec<T, 4>(OUT));
        }
        if (t + 1 < RB) threadgroup_barrier(mem_flags::mem_threadgroup);
      }
    }
"""
# how a lane loads its share of the four weight rows n of a step (all loads before the products: a product between two loads waits for both), makes v[i] = values 4 j .. 4 j + 3 of row i, and
# what is stored of the fp32 sums s of columns n .. n + 3
_ROWS = "UNR for (uint i = 0; i < 4; ++i) { const ulong n = min(n0 + m + 8 * i, uint(N) - 1); %s }"
_AT = "k / 4 + u * UV + j"                               # the vec4 of x a lane feeds as its step j: natural order
_BITS16 = {"XAT": _AT, "UV": "4", "OUT": "s", "LOAD": "uint4 q[4][2]; " + _ROWS % "const device uint4* p = W + n * (K / 8) + k / 8 + u * 2; q[i][0] = p[0]; q[i][1] = p[1];",
           "VALUE": "v[i] = as_type<vec<T, 4>>(j & 1 ? q[i][j / 2].zw : q[i][j / 2].xy);"}
# 4-bit block formats: 32 codes and their scale(s) e; E2M1 code (sign bit 3) -> the half of value / 2^14, exact; the 2^14 is in e
_FP4 = {"XAT": _AT, "UV": "8", "OUT": "clamp(s * GAIN, -65504.0f, 65504.0f)",
        "LOAD": "uint4 q[4]; float2 e[4]; " + _ROWS % "const ulong at = n * (K / 32) + k / 32 + u; q[i] = W[at]; SCALE",
        # code k of h is moved to bits 12..15: its sign is in place and its magnitude is one shift from the half's (bits 9..11)
        "VALUE": "const uint h = q[i][j / 2] >> (j & 1 ? 16 : 0); const ushort4 z = ushort4(h << 12, h << 8, h << 4, h); "
                 "v[i] = vec<T, 4>(float4(as_type<half4>(ushort4((z & 0x8000) | ((z & 0x7000) >> 3)))) * e[i][j / 4]);"}
_SCALE = {MXFP4_FMT: "e[i] = float2(ldexp(1.0f, int(meta[at]) - 113));",                                        # one E8M0 byte
          NVFP4_FMT: "const uint2 b = uint2(meta[at] & 0x7F, (meta[at] >> 8) & 0x7F); "                          # two E4M3 bytes, never negative
                     "e[i] = select(as_type<float2>((b << 20) + (134u << 23)), float2(b) * 32.0f, b < 8u);"}

FP4_FORMATS = tuple(_SCALE)
# Q4_K: unit uu = 32 codes in one uint4, the low nibbles 16 consecutive weights from `base` (kUnitQ of a 256 super-block: 4 groups of 64), the high nibbles the 16
# from base + 32, each run with its own sub-block scale and min. Step j of a lane = bytes 4 (j / 2) .. + 3, low (j even) or high nibbles, so x is read at the same
# four places and no permuted copy of x is made.
_Q4K = {"UV": "8", "OUT": "clamp(s, -65504.0f, 65504.0f)",
        "XAT": "(256 * ((k / 32 + u) >> 3) + 64 * (((k / 32 + u) & 7) >> 1) + 16 * ((k / 32 + u) & 1) + 32 * (j & 1)) / 4 + (j >> 1)",
        "LOAD": "uint4 q[4]; float2 e[4], z0[4]; " + _ROWS % ("const uint uu = k / 32 + u; q[i] = W[n * (K / 32) + uu]; "
                "float Ad, Am, Bd, Bm; q4k_scales(((const device uint4*)meta)[n * (K / 256) + (uu >> 3)], uu & 7u, Ad, Am, Bd, Bm); e[i] = float2(Ad, Bd); z0[i] = float2(Am, Bm);"),
        "VALUE": "v[i] = vec<T, 4>(float4(as_type<uchar4>((q[i][j / 2] >> (4 * (j & 1))) & 0x0F0F0F0Fu)) * e[i][j & 1] - z0[i][j & 1]);"}
# Q6_K: unit uu = 32 consecutive weights in one uint4, the low nibbles the first 16 and the high nibbles the next 16, each half with its own scale; the two high bits
# of the weights are two words of `hi` a unit, one a half, 2 bits a weight. Steps as for Q4_K
_Q6K = {"UV": "8", "OUT": "clamp(s, -65504.0f, 65504.0f)", "XAT": "k / 4 + u * 8 + 4 * (j & 1) + (j >> 1)",
        "LOAD": "uint4 q[4]; uint2 b[4]; float2 e[4]; " + _ROWS % ("const uint uu = k / 32 + u; q[i] = W[n * (K / 32) + uu]; b[i] = ((const device uint2*)hi)[n * (K / 32) + uu]; "
                "const device uint* p = meta + (n * (K / 256) + (uu >> 3)) * 5; const device char* sc = (const device char*)p + 2 * (uu & 7u); "
                "e[i] = float(as_type<half2>(p[4]).x) * float2(sc[0], sc[1]);"),
        "VALUE": "const uint h = (b[i][j & 1] >> (8 * (j / 2))) & 255u, g = (h | (h << 12)) & 0x000F000Fu; "
                 "v[i] = vec<T, 4>((float4(as_type<uchar4>(((q[i][j / 2] >> (4 * (j & 1))) & 0x0F0F0F0Fu) | (((g | (g << 6)) & 0x03030303u) << 4))) - 32.0f) * e[i][j & 1]);"}
_BLOCKS = {"q4_k": _Q4K, "q6_k": _Q6K}                       # block formats without a factor of the output columns
ROWS_FORMATS = FP4_FORMATS + tuple(_BLOCKS)


# gated (the matrix is gate | up, N = 2 H rows): a threadgroup owns 16 columns of the gate and the same 16 of the up half, so C0 holds the gate and C1 the up of
# one output column and y [R, H] = silu(gate) up is stored: the two products and the activation of a gated MLP in one launch. Both are rounded to x's dtype first
# (the values a later activation launch would read).
_GATED_COL = "(n0 + m + 8 * (i & 1) + (i >> 1) * (uint(N) / 2))"
_GATED_END = """
    const uint H = uint(N) / 2;
    threadgroup float4 part[NSG][HI * 64];
    for (uint t = 0; t < RB; ++t) {
      UNR for (uint h = 0; h < HI; ++h) {
        part[sg][(m + 8 * h) * 8 + u] = h ? C0[t].hi : C0[t].lo;
        part[sg][(m + 8 * h) * 8 + 4 + u] = h ? C1[t].hi : C1[t].lo;
      }
      threadgroup_barrier(mem_flags::mem_threadgroup);
      for (uint i = sg * 32 + thread_index_in_simdgroup; i < min(NR - 16 * t, 16u) * 4; i += NSG * 32) {
        const uint at = (i >> 2) * 8 + (i & 3u), n = n0 + (i & 3u) * 4;
        float4 a = 0.0f, b = 0.0f;
        UNR for (uint g = 0; g < NSG; ++g) { a += part[g][at]; b += part[g][at + 4]; }
        if (n < H) {
          a = float4(vec<T, 4>(clamp(a * GAINAT(n), -65504.0f, 65504.0f)));
          b = float4(vec<T, 4>(clamp(b * GAINAT(n + H), -65504.0f, 65504.0f)));
          *(device packed_vec<T, 4>*)(y + (16 * t + (i >> 2)) * H + n) = packed_vec<T, 4>(vec<T, 4>(a * (1.0f / (1.0f + metal::precise::exp(-a))) * b));
        }
      }
      if (t + 1 < RB) threadgroup_barrier(mem_flags::mem_threadgroup);
    }
"""


def _source(fmt=None, rowgs=False, act=None, limit=0.0, gated=False):
    s, t = _SRC, _BITS16 if fmt is None else _BLOCKS.get(fmt, _FP4)
    if act is not None:                                        # on the product as it would have been stored, in fp32
        t = {**t, "OUT": unary_text("float4(vec<T, 4>(s))", act, limit)}
    if gated:
        s = s[:s.index("    if (NSG == 1) {")] + _GATED_END.replace("GAINAT(n + H)", _gain(fmt, rowgs, "n + H")).replace("GAINAT(n)", _gain(fmt, rowgs, "n"))
        s = s.replace("threadgroup_position_in_grid.x * 32u", "threadgroup_position_in_grid.x * 16u")
        t = {**t, "LOAD": t["LOAD"].replace("min(n0 + m + 8 * i, uint(N) - 1)", "min(" + _GATED_COL + ", uint(N) - 1)")}
    for name in ("LOAD", "VALUE", "OUT", "XAT", "UV"):
        s = s.replace(name, t[name])
    return s if fmt is None or fmt in _BLOCKS else s.replace("SCALE", _SCALE[fmt]).replace("GAIN", _gain(fmt, rowgs, "n"))


def _gain(fmt, rowgs: bool, at: str) -> str:
    """the factor of the four output columns from `at` (a matrix of _BLOCKS has none)"""
    return "1.0f" if fmt in _BLOCKS else f"float4(*(const device packed_float4*)(gs + {at}))" if rowgs else "gs[0]"


def _header() -> str:
    q4k = HDR[HDR.index("inline uint k4b"):HDR.index("inline void dec_hl")]      # q4k_scales and what it reads
    return q4k + KN.mlx_headers("steel/gemm/nax.h", skip=("utils.h", "bf16.h", "bf16_math.h", "complex.h", "logging.h")) + '\n#define UNR _Pragma("clang loop unroll(full)")\n'


MAX_ROWS, MIN_BYTES = 40, 4 << 20
ONCE_ROWS, ONCE_BYTES, ONCE_N = 4, 32 << 20, 1024          # rows MLX's kernel serves in one read of the matrix: it is beaten below this size, from this many columns
WIDE_ROWS, WIDE_BYTES = 32, 8 << 20                        # above these rows a smaller matrix ties


def takes(rows: int, n: int, k: int) -> bool:
    """the measured rule, on the shape alone"""
    size = 2 * n * k
    if not (2 <= rows <= MAX_ROWS and k % 64 == 0 and n % 4 == 0 and size >= MIN_BYTES):
        return False
    return n >= ONCE_N and size <= ONCE_BYTES if rows <= ONCE_ROWS else rows <= WIDE_ROWS or size >= WIDE_BYTES


def use(x, w) -> bool:
    return (x.ndim == w.ndim == 2 and w.dtype in (mx.bfloat16, mx.float16) and x.dtype == w.dtype and takes(x.shape[0], *w.shape)
            and mx.default_device() == mx.gpu and nax_available())


def split(rows: int, n: int, k: int) -> int:
    """simdgroups that share the K of 32 output columns: a short product (few columns, or several blocks of rows on a small matrix) needs more of them to keep
    every core busy"""
    return 8 if n < 1024 or (rows > 16 and 2 * n * k <= ONCE_BYTES) else 4


def tier(rows: int) -> int:
    """the row count a program is built for: exact for the rows of a decode round, else whole halves of a 16-row block. Keyed on the exact
    count, every new length of a short prompt or of its uncached tail built about 7 programs inside the request (0.3 to 1 s before its first token)"""
    return rows if rows <= 8 else -(-rows // 8) * 8


def product(x, w, nsg: int = 0, act=None, limit: float = 0.0):
    """x [R, K], w [N, K], one 16-bit dtype -> [R, N]; act, limit: a non-gated activation of it (metal_src.unary_text), the bits of its own launch"""
    (R, K), N = x.shape, w.shape[0]
    nsg = nsg or split(R, N, K)
    return KN._kern((act, limit), "kyojin_dense_rows" + ("" if act is None else f"_{act}"), "x w", "y", lambda: _source(act=act, limit=limit), _header)(
        inputs=[mx.contiguous(x), mx.contiguous(w)], template=[("T", w.dtype), ("R", tier(R)), ("K", K), ("N", N), ("NSG", nsg)],
        grid=(-(-N // 32) * 32 * nsg, 1, 1), threadgroup=(32 * nsg, 1, 1), output_shapes=[(R, N)], output_dtypes=[w.dtype])[0]


def mm(x, w):
    """x @ w.T by the measured rule, for a caller that holds plain arrays: `product` where it wins, else MLX's kernel"""
    return product(x, w) if use(x, w) else x @ w.T


FP4_SPLIT = 8


def fp4_product(x, codes, meta, gs, fmt: str, n: int, k: int, rowgs: bool = False, gated: bool = False, hi=None):
    """x [R, k] by the stored rows of a 4-bit block format (foreign_pack: uint32 codes [n, k / 8], scales), k % 128 == 0, n % 4 == 0 -> [R, n]; gs: the factor of
    the result, one or (rowgs) one per column. The weights are decoded once for all rows.
    M5 Ultra, fp16 rows, us, the route before -> this. MXFP4: 17408x5120 4 rows 219 -> 172, 5 rows 209 -> 176, 8 rows 216 -> 173; 4096x3072 61 -> 50, 57 -> 50, 57 -> 49,
    16 rows 58 -> 49; 3072x4096 65 -> 56, 56 -> 54, 56 -> 54, 58 -> 55. NVFP4: 17408x5120 186 -> 182, 214 -> 181, 215 -> 183; 3072x4096 58 -> 55, 56 -> 55, 56 -> 55."""
    R, out, cols = x.shape[0], n // 2 if gated else n, 16 if gated else 32
    name = f"kyojin_fp4_rows_{fmt}" + ("_rg" if rowgs else "") + ("_gated" if gated else "")
    return KN._kern((fmt, rowgs, gated), name, "x w meta " + ("gs" if hi is None else "hi"), "y", lambda: _source(fmt, rowgs, gated=gated), _header)(
        inputs=[mx.contiguous(x), codes, meta, hi if hi is not None else mx.ones(1) if gs is None else gs], template=[("T", x.dtype), ("R", tier(R)), ("K", k), ("N", n), ("NSG", FP4_SPLIT)],
        grid=(-(-out // cols) * 32 * FP4_SPLIT, 1, 1), threadgroup=(32 * FP4_SPLIT, 1, 1), output_shapes=[(R, out)], output_dtypes=[x.dtype])[0]
