# SPDX-License-Identifier: MIT
"""Gathered GEMV of stacked MXFP4 matrices read as stored (one row of x and one matrix per slot), activation in the same launch.

MLX's own kernel gives a simdgroup 4 output rows; a wide output (768 -> 4096) then pays the thread launch and the load of x 1024 times per slot. Here a simdgroup
owns ROWS output rows. The values are split over the lanes and added in MLX's order (16 per lane when K % 512 == 0, else 8), so the rows are bit-equal to
mx.gather_qmm. 320 slots of 768 -> 4096: 721 -> 493 us (M5 Ultra), 10 slots: 87 -> 55 us; with the activation 734 -> 512 us.
The rows of a simdgroup end on one lane each: at k = 768 an activation run once a row by one lane cost a fifth of the launch (80 slots 165 -> 134 us).
Several rows of x: `shared`, one read and one decode an expert (80 slots of 43 experts 165 -> 114 us, 40 of 26 92 -> 68, 20 of 15 56 -> 44; both products of
160 slots of 60 experts, 16 rows of 4 texts: 401 -> 350).
The shared launch keeps one block of weights in flight: it also serves the long product back (`takes_shared`)."""
from __future__ import annotations

import mlx.core as mx

from . import kernels as KN
from .metal_src import unary_text

ROWS, NSG = 8, 4                     # output rows of a simdgroup, simdgroups of a threadgroup (4..32 x 1..4 measured)
LONG, LONG_SLOTS = 2048, 16          # rows of LONG weights or more, up to LONG_SLOTS slots: one output row a simdgroup (see `takes_long`)
_SRC = """
    const uint lane = thread_index_in_simdgroup, slot = threadgroup_position_in_grid.y;
    const uint r0 = (threadgroup_position_in_grid.x * NSG + simdgroup_index_in_threadgroup) * RS;
    const ulong base = ulong(eids[slot]) * N + r0;
    const device ushort* W = (const device ushort*)w + base * (KIN / 4) + lane * (VPL / 4);
    const device uchar* C = scales + base * (KIN / 32) + lane * VPL / 32;
    const device bfloat* X = x + ulong(xrows[slot]) * KIN + lane * VPL;
    constexpr uint B = 32 * VPL, NB = KIN / B, PF = NB % 4 == 0 ? 4 : 1;             // PF blocks of a row in flight per lane
    float acc[RS] = {0};
    for (uint b0 = 0; b0 < NB; b0 += PF) {
      vec<ushort, VPL / 4> q[RS][PF];
      uint c[RS][PF];
      UNR for (uint r = 0; r < RS; ++r) UNR for (uint p = 0; p < PF; ++p) {
        const uint k = (b0 + p) * B;
        q[r][p] = *(const device vec<ushort, VPL / 4>*)(W + r * (KIN / 4) + k / 4);
        c[r][p] = C[r * (KIN / 32) + k / 32];
      }
      UNR for (uint p = 0; p < PF; ++p) {
        float4 xv[VPL / 4];
        UNR for (uint i = 0; i < VPL / 4; ++i) xv[i] = float4(*(const device vec<bfloat, 4>*)(X + (b0 + p) * B + 4 * i));
        UNR for (uint r = 0; r < RS; ++r) {
          float a = 0;
          UNR for (uint i = 0; i < VPL / 4; ++i) {                    // code k of h to bits 12..15 -> half bits = value / 2^14
            const ushort h = ushort(q[r][p][i]); const ushort4 z = ushort4(h << 12, h << 8, h << 4, h);
            const float4 f = float4(as_type<half4>(ushort4((z & 0x8000) | ((z & 0x7000) >> 3))));
            a += f.x * xv[i].x + f.y * xv[i].y + f.z * xv[i].z + f.w * xv[i].w;
          }
          acc[r] += e8m0f(c[r][p]) * 16384.0f * a;
        }
      }
    }
    float t = 0.0f;                                                   // lane r ends output row r: the activation is computed once for all of them
    UNR for (uint r = 0; r < RS; ++r) { const float v = simd_sum(acc[r]); if (lane == r) t = v; }
    if (lane < RS) {
      const float a = float(bfloat(t));
      y[ulong(slot) * N + r0 + lane] = bfloat(UNARY);
    }
"""
# Several rows: slots of one expert share the read and the decode of its matrix. The first of them does the work of all, the others leave at once: every simdgroup
# compares the slots' experts (a lane has slots l, l + 32, ..), so no sort and no launch before. A slot's sums are the ones of _SRC, in its order.
SHARED_SLOTS = 512                   # slots a launch looks through for equal experts: a longer one decodes each slot alone
SHARED_ROWS = 32                     # most rows of x (one slot each of an expert); 8 of them a decode
SHARED_K = 1024                      # inputs from which a simdgroup owns 2 output rows, not 4 (768: 101 us with 4, 129 with 2; 4096: 83 with 2, 106 with 4)
_SHARED_SRC = """
    constexpr uint NW = (uint(S) + 31u) / 32u;
    const uint slot = threadgroup_position_in_grid.y, own = eids[slot];
    uint same[NW], m = 0;
    UNR for (uint w = 0; w < NW; ++w) {
      const uint s = w * 32u + thread_index_in_simdgroup;
      same[w] = simd_or(s < uint(S) && eids[min(s, uint(S) - 1u)] == own ? 1u << thread_index_in_simdgroup : 0u);
      if (m == 0u && same[w] != 0u && w * 32u + ctz(same[w]) != slot) return;
      m += popcount(same[w]);
    }
    const uint r0 = (threadgroup_position_in_grid.x * NSG + simdgroup_index_in_threadgroup) * RS;
#define RUN(M) shared_rows<M, KIN, N, RS, VPL>(x, xrows, w, scales, y, who, n, own, r0, thread_index_in_simdgroup)
    for (uint left = m; left != 0u;) {
      uint who[8], n = 0;
      UNR for (uint w = 0; w < NW; ++w) for (; same[w] != 0u && n < 8u; same[w] &= same[w] - 1u) who[n++] = w * 32u + ctz(same[w]);
      if (n == 1u) RUN(1); else if (n == 2u) RUN(2); else if (n == 3u) RUN(3); else if (n == 4u) RUN(4); else if (n <= 6u) RUN(6); else RUN(8);
      left -= n;
    }
"""
_SHARED_FN = """
template <int M, int KIN, int N, int RS, int VPL>
inline void shared_rows(const device bfloat* x, const device uint* xrows, const device uint* w, const device uchar* scales, device bfloat* y, thread const uint* who, uint m,
                        uint e, uint r0, uint lane) {
    const ulong base = ulong(e) * N + r0;
    const device ushort* W = (const device ushort*)w + base * (KIN / 4) + lane * (VPL / 4);
    const device uchar* C = scales + base * (KIN / 32) + lane * VPL / 32;
    const device bfloat* X[M];
    UNR for (int j = 0; j < M; ++j) X[j] = x + ulong(xrows[who[min(uint(j), m - 1u)]]) * KIN + lane * VPL;
    constexpr uint B = 32 * VPL, NB = KIN / B;
    float acc[RS][M];
    UNR for (int r = 0; r < RS; ++r) UNR for (int j = 0; j < M; ++j) acc[r][j] = 0;
    for (uint b0 = 0; b0 < NB; ++b0) {                                 // one block in flight: 2 or 4 fill the registers (down 111 -> 165 us)
      vec<ushort, VPL / 4> q[RS];
      uint c[RS];
      UNR for (uint r = 0; r < RS; ++r) {
        q[r] = *(const device vec<ushort, VPL / 4>*)(W + r * (KIN / 4) + b0 * B / 4);
        c[r] = C[r * (KIN / 32) + b0 * B / 32];
      }
      vec<bfloat, 4> xv[M][VPL / 4];
      UNR for (int j = 0; j < M; ++j) UNR for (uint i = 0; i < VPL / 4; ++i) xv[j][i] = *(const device vec<bfloat, 4>*)(X[j] + b0 * B + 4 * i);
      UNR for (uint r = 0; r < RS; ++r) {
        float a[M];
        UNR for (int j = 0; j < M; ++j) a[j] = 0;
        UNR for (uint i = 0; i < VPL / 4; ++i) {
          const ushort h = ushort(q[r][i]); const ushort4 z = ushort4(h << 12, h << 8, h << 4, h);
          const float4 f = float4(as_type<half4>(ushort4((z & 0x8000) | ((z & 0x7000) >> 3))));
          UNR for (int j = 0; j < M; ++j) { const float4 z = float4(xv[j][i]); a[j] += f.x * z.x + f.y * z.y + f.z * z.z + f.w * z.w; }
        }
        const float g = e8m0f(c[r]) * 16384.0f;
        UNR for (int j = 0; j < M; ++j) acc[r][j] += g * a[j];
      }
    }
    UNR for (int j0 = 0; j0 < M; j0 += 32 / RS) {
      float t = 0.0f;
      UNR for (int j = j0; j < min(M, j0 + 32 / RS); ++j) UNR for (int r = 0; r < RS; ++r) { const float v = simd_sum(acc[r][j]); if (lane == uint((j - j0) * RS + r)) t = v; }
      const uint j = uint(j0) + lane / RS;
      if (j < m && j < uint(M)) {
        const float a = float(bfloat(t));
        y[ulong(who[j]) * N + r0 + lane % RS] = bfloat(UNARY);
      }
    }
}
"""
_HEADER = """#define UNR _Pragma("clang loop unroll(full)")
inline float e8m0f(uint b) { return as_type<float>(b == 0u ? 0x400000u : b == 255u ? 0x7FC00000u : b << 23); }
"""


def takes(n: int, k: int) -> bool:
    return n % (ROWS * NSG) == 0 and k % 256 == 0


def takes_long(n: int, k: int, slots: int) -> bool:
    """4096 -> 768, 10 slots (one row): the launch waits for its reads, more simdgroups have more of them out. From 40 slots MLX's 4 rows a simdgroup win."""
    return k >= LONG and slots <= LONG_SLOTS and n % NSG == 0 and k % 256 == 0


def takes_shared(n: int, k: int, x_rows: int, slots: int) -> bool:
    """Long rows of weights, one slot an expert for each of 2 .. SHARED_ROWS rows of the batch: 80 slots of 4096 -> 768, 38 experts: 112 us (mx.gather_qmm) -> 83."""
    return takes(n, k) and k >= SHARED_K and 2 <= x_rows <= SHARED_ROWS and slots <= SHARED_SLOTS


def gather(x, xrows, eids, w, scales, n: int, k: int, act=None, limit: float = 0.0, rows: int = ROWS, shared: bool = False):
    """y bf16 [S, n]: matrix eids[s] of the stack (w [E, n, k / 8] uint32, scales uint8 [E, n, k / 32]) applied to row xrows[s] of x (bf16 [T, k]);
    act relu2_clamp: relu(limit tanh(y / limit))^2 in fp32 on the bf16 product, rounded once.
    rows: output rows of a simdgroup; shared: slots of one expert share its decode, when no expert has more than SHARED_ROWS slots (2 .. SHARED_ROWS rows of distinct experts)"""
    S = int(eids.shape[0])
    if shared and S <= SHARED_SLOTS:
        rows = 4 if k < SHARED_K else 2
        fn = lambda t: t.replace("UNARY", unary_text("a", act, limit))
        kern = KN._kern((act, limit, "shared"), name="kyojin_mxfp4_gather_shared" + ("" if act is None else "_" + act), input_names=["x", "xrows", "eids", "w", "scales"],
                        output_names=["y"], header=lambda: _HEADER + fn(_SHARED_FN), source=lambda: _SHARED_SRC)
        return kern(inputs=[x, xrows, eids, w, scales], template=[("KIN", k), ("N", n), ("S", S), ("RS", rows), ("NSG", NSG), ("VPL", 16 if k % 512 == 0 else 8)],
                    grid=(n // rows * 32, S, 1), threadgroup=(32 * NSG, 1, 1), output_shapes=[(S, n)], output_dtypes=[mx.bfloat16])[0]
    kern = KN._kern((act, limit), name="kyojin_mxfp4_gather" + ("" if act is None else "_" + act), input_names=["x", "xrows", "eids", "w", "scales"], output_names=["y"],
                    header=_HEADER, source=lambda: _SRC.replace("UNARY", unary_text("a", act, limit)))
    return kern(inputs=[x, xrows, eids, w, scales], template=[("KIN", k), ("N", n), ("RS", rows), ("NSG", NSG), ("VPL", 16 if k % 512 == 0 else 8)],
                grid=(n // rows * 32, S, 1), threadgroup=(32 * NSG, 1, 1), output_shapes=[(S, n)], output_dtypes=[mx.bfloat16])[0]
