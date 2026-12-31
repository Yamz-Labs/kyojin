# SPDX-License-Identifier: MIT
"""Metal kernel of graph/block_exp's integer codes: y [R, N] = x [R, K] @ w [N, K]^T from the 8.25-bit copy of w, fp32 sums, x and y in w's dtype. A weight is
decoded once for all rows, and a row has the bits it gets alone (the order of a sum depends on K only).
M5 Ultra, dependent chain, us, the 11.25-bit copy -> this at 1 / 2 / 4 / 5 rows: 18432x3072 155 -> 125 / 164 -> 143 / 202 -> 177 / 245 -> 221, 3072x12288
89 -> 74 / 114 -> 107 / 142 -> 123 / 191 -> 152, 4096x3072 54 -> 46 / 55 -> 53 / 65 -> 62 / 76 -> 72, 3072x1536 38 -> 35 / 43 -> 39 / 45 -> 44 / 49 -> 47. A whole one-row step of a
28-layer MoE, two reads of 60 by turns: 10.08 -> 8.85, 10.15 -> 8.94 ms (60 of 60 each)."""
from __future__ import annotations

import mlx.core as mx

from kyojin_core.graph import block_exp as BX

from . import gemv_bx as G
from . import kernels as KN
from .metal_src import unary_text

_PACK_ROWS = 2048
_SRC = r"""
    const uint lane = thread_index_in_simdgroup;
    const uint sg = simdgroup_index_in_threadgroup, piece = sg % uint(KS), n0 = (threadgroup_position_in_grid.x * uint(SGN / KS) + sg / uint(KS)) * uint(NB);
    constexpr uint UPR = uint(K) / 32u, RUN = (UPR + uint(KS) - 1u) / uint(KS);
    const uint at0 = piece * RUN, end = min(UPR, at0 + RUN);             // KS simdgroups share NB output rows, lane l has units l, l + 32, ... of a run
    threadgroup float part[SGN][NB][R];
    device const uint4* Q = (device const uint4*)codes;
    device const vec<T, 4>* X = (device const vec<T, 4>*)x;
    float acc[NB][R];
    UNR for (uint b = 0; b < NB; ++b) UNR for (uint r = 0; r < R; ++r) acc[b][r] = 0.0f;
    for (uint u = at0 + lane; u < end; u += 32u) {
      uint4 q[NB][2]; float z[NB], s[NB][R];
      UNR for (uint b = 0; b < NB; ++b) {
        const ulong v = ulong(min(n0 + b, uint(N) - 1u)) * UPR + u;
        q[b][0] = Q[2u * v]; q[b][1] = Q[2u * v + 1u]; z[b] = as_type<float>((uint(steps[v]) + uint(base[0])) << 19);
        UNR for (uint r = 0; r < R; ++r) s[b][r] = 0.0f;
      }
      UNR for (uint t = 0; t < 8; ++t) {
        float4 f[NB];
        UNR for (uint b = 0; b < NB; ++b) f[b] = float4(as_type<char4>(q[b][t >> 2][t & 3u]));
        UNR for (uint r = 0; r < R; ++r) {
          const float4 xv = float4(X[r * (uint(K) / 4u) + u * 8u + t]);
          UNR for (uint b = 0; b < NB; ++b) UNR for (uint i = 0; i < 4; ++i) s[b][r] = fma(f[b][i], xv[i], s[b][r]);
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


def pack(w):
    """[codes int8 [N, K], steps uint8 [N, K / 32], base int32 [1]] of w [N, K], evaluated; None: some weight is not a bf16 number in range, or the model fills
    the machine (the copy is speed, not needed to serve)"""
    total = mx.device_info().get("max_recommended_working_set_size", 0)      # the Metal budget: what macOS keeps for itself is already outside it
    if not BX.fits(mx.get_active_memory(), total, w, 0, headroom=BX.keep_free(total)):
        return None
    (N, K), tops = w.shape, []
    for a in range(0, N, _PACK_ROWS):
        r = w[a:a + _PACK_ROWS]
        if r.dtype != mx.bfloat16 and not mx.array_equal(r.astype(mx.bfloat16).astype(r.dtype), r).item():
            return None
        tops.append((mx.abs(r.astype(mx.float32)).reshape(-1, K // BX.UNIT, BX.UNIT).max(-1) / 127).view(mx.int32))
        mx.eval(tops[-1])
    tops = mx.concatenate(tops)
    most = tops.max()
    if not 2.0 ** -107 < most.view(mx.float32).item() < 2.0 ** 93:
        return None
    code, base = BX.steps(mx, tops, int(most.item()))
    parts = []
    for a in range(0, N, _PACK_ROWS):
        s = ((code[a:a + _PACK_ROWS] + base) << 19).view(mx.float32)
        v = w[a:a + _PACK_ROWS].astype(mx.float32).reshape(-1, K // BX.UNIT, BX.UNIT) / s[..., None]
        parts.append(mx.clip(mx.round(v), -127, 127).astype(mx.int8).reshape(-1, K))
        mx.eval(parts[-1])
    out = [mx.concatenate(parts), code.astype(mx.uint8), mx.array([base], dtype=mx.int32)]
    mx.eval(out)
    return out


LIMITS = {1: 4 << 20, **{r: 16 << 20 for r in range(2, 7)}}   # rows: least bytes of the matrix in 16 bits (M5 Ultra: b8 beats dense_rows through R=6)


def use(x, w) -> bool:
    R = x.shape[0]
    return (R in LIMITS and w.dtype in (mx.bfloat16, mx.float16) and x.dtype == w.dtype and w.ndim == 2
            and BX.takes(R, (R, LIMITS[R]), w) and mx.default_device() == mx.gpu)


def gemv(x, planes, act=None, limit: float = 0.0, nb: int = 0):
    """act: a non-gated activation (metal_src.unary_text) of the rounded product, in fp32, rounded once"""
    (N, K), R = planes[0].shape, x.shape[0]
    ks, nb = G.splits(K), nb or 2
    sgn = max(G.SGN if R == 1 else 2, ks)      # 2 output rows a simdgroup: 18432x3072 1 row 134 -> 125 us, 4 rows 236 -> 177
    return KN._kern((act, limit), "kyojin_gemv_b8" + (f"_{act}" if act else ""), "x codes steps base", "y", lambda: _SRC.replace("UNARY", unary_text("a", act, limit)), G._HEADER)(
        inputs=[mx.contiguous(x), *planes], template=[("T", x.dtype), ("R", R), ("K", K), ("N", N), ("NB", nb), ("SGN", sgn), ("KS", ks)],
        grid=(-(-N * ks // (sgn * nb)) * 32 * sgn, 1, 1), threadgroup=(32 * sgn, 1, 1), output_shapes=[(R, N)], output_dtypes=[x.dtype])[0]
