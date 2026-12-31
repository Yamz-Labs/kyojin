# SPDX-License-Identifier: MIT
"""2..5 rows by the 11.25-bit copy of a bf16-valued matrix (gemv_bx.pack): y [R, N] = x [R, K] @ w [N, K]^T. A weight is decoded once for all rows, and every row
is added in the order of the one-row kernel (gemv_bx.gemv, its `splits` included): a row has the bits it gets alone, so a verify pass repeats the decode step's products.
M5 Ultra, whole pass of a 28-layer model by turns, 16-bit route -> this from 16 MB, ms saved in two reads: 2 rows 2.15 / 2.20 of 13.6, 3 rows 1.74 / 1.76 of 14.3,
4 rows 1.54 / 1.40 of 15.3, 5 rows 0.86 / 0.81 of 16.2; 6 rows tie, 8 rows lose 1.4; from 4 MB every width gains less. A chain of this product alone does not show it
(3 rows -8 %, 4 rows -13 % there): choose the limits on a whole pass.
The matrix units do not help here: behind the decode they wait for it (18432x3072, 2..8 rows: 190 us against 165 on 16 bits)."""
from __future__ import annotations

import mlx.core as mx

from kyojin_core.graph import block_exp as BX

from . import gemv_bx as G
from . import kernels as KN
from .metal_src import unary_text

NB, SGN = 2, 2                      # output rows of a simdgroup (or of the simdgroups that share them), least simdgroups of a threadgroup
_SRC = r"""
    const uint lane = thread_index_in_simdgroup;
    const uint sg = simdgroup_index_in_threadgroup, piece = sg % uint(KS), n0 = (threadgroup_position_in_grid.x * uint(SGN / KS) + sg / uint(KS)) * uint(NB);
    constexpr uint UPR = uint(K) / 32u, RUN = (UPR + uint(KS) - 1u) / uint(KS);
    const uint at0 = piece * RUN, end = min(UPR, at0 + RUN);             // KS simdgroups share NB output rows, lane l has units l, l + 32, ... of a run
    threadgroup float part[SGN][NB][R];
    device const uint4* mp = (device const uint4*)low;
    device const packed_uint3* np = (device const packed_uint3*)high;
    device const vec<T, 4>* X = (device const vec<T, 4>*)x;
    float acc[NB][R];
    UNR for (uint b = 0; b < NB; ++b) UNR for (uint r = 0; r < R; ++r) acc[b][r] = 0.0f;
    for (uint u = at0 + lane; u < end; u += 32u) {
      uint4 q[NB][2]; uint3 g3[NB]; float z[NB], s[NB][R];
      UNR for (uint b = 0; b < NB; ++b) {
        const ulong v = ulong(min(n0 + b, uint(N) - 1u)) * UPR + u;
        q[b][0] = mp[2u * v]; q[b][1] = mp[2u * v + 1u]; g3[b] = uint3(np[v]); z[b] = as_type<float>(uint(top[v]) << 23);
        UNR for (uint r = 0; r < R; ++r) s[b][r] = 0.0f;
      }
      UNR for (uint h = 0; h < 2; ++h) UNR for (uint w = 0; w < 2; ++w) {
        float4 fa[NB], fb[NB];                                           // weights k .. k + 3 and k + 8 .. k + 11 of the half
        UNR for (uint b = 0; b < NB; ++b) {
          const uint2 m = w ? q[b][h].zw : q[b][h].xy;
          const uint e = g3[b][h] >> (8u * w), n = g3[b][2] >> (8u * h + 4u * w);
          const uint4 c = uint4(m.x, m.x >> 8, m.y, m.y >> 8) & 0x00FF00FFu, g = (uint4(e) >> uint4(0, 2, 4, 6)) & 0x00030003u;
          const uint4 f = (c << 3) | (g << 11) | (((uint4(n) >> uint4(0, 1, 2, 3)) & 0x00010001u) << 15);
          fa[b] = float4(as_type<half4>(ushort4(f))); fb[b] = float4(as_type<half4>(ushort4(f >> 16)));
        }
        UNR for (uint r = 0; r < R; ++r) {
          device const vec<T, 4>* xp = X + r * (uint(K) / 4u) + u * 8u + 4u * h + w;
          const float4 xa = float4(xp[0]), xb = float4(xp[2]);
          UNR for (uint b = 0; b < NB; ++b) UNR for (uint t = 0; t < 4; ++t) s[b][r] = fma(fb[b][t], xb[t], fma(fa[b][t], xa[t], s[b][r]));
        }
      }
      UNR for (uint b = 0; b < NB; ++b) UNR for (uint r = 0; r < R; ++r) acc[b][r] = fma(s[b][r], z[b], acc[b][r]);
    }
    UNR for (uint b = 0; b < NB; ++b) UNR for (uint r = 0; r < R; ++r) {
      const float v = simd_sum(acc[b][r]);
      if (lane == 0u) part[sg][b][r] = v;
    }
    if (KS > 1) threadgroup_barrier(mem_flags::mem_threadgroup);
    if (lane == 0u && piece == 0u) UNR for (uint b = 0; b < NB; ++b) UNR for (uint r = 0; r < R; ++r) {
      float v = part[sg][b][r];
      UNR for (uint j = 1; j < uint(KS); ++j) v += part[sg + j][b][r];
      if (n0 + b < uint(N)) { const float a = T(is_same_v<T, half> ? clamp(v, -65504.0f, 65504.0f) : v); y[r * N + n0 + b] = T(UNARY); }
    }
"""


LIMITS = {r: 16 << 20 for r in range(2, 6)}                # rows: least bytes of the matrix in 16 bits


def use(x, w) -> bool:
    R = x.shape[0]
    return (R in LIMITS and w.dtype in (mx.bfloat16, mx.float16) and x.dtype == w.dtype and w.ndim == 2 and BX.takes(R, (R, LIMITS[R]), w)
            and mx.default_device() == mx.gpu)


def gemv(x, planes, act=None, limit: float = 0.0):
    """act, limit: as gemv_bx.gemv"""
    (N, K), R = planes[0].shape, x.shape[0]
    ks = G.splits(K)
    sgn = max(SGN, ks)
    return KN._kern((act, limit), "kyojin_gemv_bx_rows" + (f"_{act}" if act else ""), "x low high top", "y", lambda: _SRC.replace("UNARY", unary_text("a", act, limit)), G._HEADER)(
        inputs=[mx.contiguous(x), *planes], template=[("T", x.dtype), ("R", R), ("K", K), ("N", N), ("NB", NB), ("SGN", sgn), ("KS", ks)],
        grid=(-(-N * ks // (sgn * NB)) * 32 * sgn, 1, 1), threadgroup=(32 * sgn, 1, 1), output_shapes=[(R, N)], output_dtypes=[x.dtype])[0]
