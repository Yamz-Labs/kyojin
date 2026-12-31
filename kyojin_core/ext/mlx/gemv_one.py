# SPDX-License-Identifier: MIT
"""One row by a dense stored 4-bit float matrix (nvfp4 / mxfp4, DevPack layout): y [1, N] = x [1, K] @ w [N, K]^T, fp16 x / y, fp32 sums.
KS simdgroups share ONE output row, a run of its 32-weight units each: lane l reads units l, l + 32, ... of the run, AHEAD units in flight, x straight from
device memory. No threadgroup staging of x: at one row the launch is short, what counts is how soon every simdgroup has its reads out.
Every size takes it, so a member of a same-input group has the values of the group's launch.
M5 Ultra, dependent chain of distinct matrices, us (MLX quantized matmul -> this; plain read of the same bytes 1030 GB/s): 39936x6656 152 -> 144,
6656x19968 90 -> 82, 8704x6656 76 -> 56, 6656x4096 51 -> 33, 202048x6656 693 -> 676.
glu: w = the gate rows then the up rows of a gated MLP; the simdgroups of row n of both share a threadgroup and one writes silu(gate) * up, so the activation is
no launch of its own."""
from __future__ import annotations

import mlx.core as mx

from . import foreign_metal as FM
from . import kernels as KN

AHEAD, AHEAD_ALL = 4, 8             # units in flight per lane; a row of up to AHEAD_ALL units per lane is read whole
SGN = 4                             # simdgroups per threadgroup (1, 2, 4 equal)


def splits(k: int) -> int:
    """simdgroups on one row of k weights: a function of k alone, so the members of a same-input group keep the sums of the group's launch.
    Read on a whole decode step of 6656-wide layers (1 -> this: 17.62 -> 16.54 ms, 10 of 10 pairs; one simdgroup on the gated MLP 16.78, on k = 4096 16.70).
    A chain of one product alone says otherwise for those two (gated MLP 1.12-1.19 x, k = 2048 1.01-1.09 x the time of one simdgroup)."""
    return 1 if k < 2048 else 2 if k <= 8192 else 4


_SRC = r"""
    const uint lane = thread_index_in_simdgroup;
    @ROW@
    constexpr uint UPR = uint(K) / 32u, RUN = (UPR + uint(KS) - 1u) / uint(KS), NU = (RUN + 31u) / 32u;
    const uint at0 = piece * RUN, end = min(UPR, at0 + RUN);
    device const uint4* q4 = (device const uint4*)qs + ulong(n) * UPR;
    auto m4 = mt + ulong(n) * UPR;
    device const half4* X = (device const half4*)x;
    float acc[R];
    UNR for (uint r = 0; r < uint(R); ++r) acc[r] = 0.0f;
    for (uint i = 0; i < NU; i += uint(PF)) {
      uint4 q[PF]; uint m[PF];
      UNR for (uint p = 0; p < uint(PF); ++p) {
        const uint l = lane + 32u * (i + p), u = at0 + l; const bool on = l < RUN && u < end;
        q[p] = on ? q4[u] : uint4(0u); m[p] = on ? uint(m4[u]) : 0u;
      }
      UNR for (uint p = 0; p < uint(PF); ++p) {
        const uint l = lane + 32u * (i + p), u = at0 + l;
        device const half4* xp = X + (l < RUN && u < end ? u : 0u) * 8u;
        float2 f[4][4];                                                   // decoded once for all rows
        UNR for (uint w = 0; w < 4; ++w) UNR for (uint t = 0; t < 4; ++t) {   // E2M1 code -> half bits = value / 2^14, nibbles t and t + 4 together
          const uint c = q[p][w] << (12u - 4u * t);             // code t to bits 12..15: sign in place, magnitude one shift away
          f[w][t] = float2(as_type<half2>((c & 0x80008000u) | ((c & 0x70007000u) >> 3)));
        }
        @SCALE@
        UNR for (uint r = 0; r < uint(R); ++r) {
          float s[2] = {0.0f, 0.0f};
          UNR for (uint w = 0; w < 4; ++w) {
            const float4 a = float4(xp[r * (uint(K) / 4u) + 2u * w]), b = float4(xp[r * (uint(K) / 4u) + 2u * w + 1u]);
            UNR for (uint t = 0; t < 4; ++t) s[w >> 1] = fma(f[w][t].y, b[t], fma(f[w][t].x, a[t], s[w >> 1]));
          }
          acc[r] = fma(s[0], s0, fma(s[1], s1, acc[r]));
        }
      }
    }
    const float gain = 16384.0f, g = gs[ROWGS ? n : 0u];
    float v[R];
    UNR for (uint r = 0; r < uint(R); ++r) v[r] = simd_sum(acc[r]) * gain * g;
    @OUT@
"""
_PLAIN = ("""const uint sg = simdgroup_index_in_threadgroup, piece = sg % uint(KS), row = threadgroup_position_in_grid.x * uint(SGN / KS) + sg / uint(KS);
    const uint n = min(row, uint(N) - 1u);
    threadgroup float part[SGN][R];""", """if (KS == 1) { if (lane == 0u && row < uint(N)) UNR for (uint r = 0; r < uint(R); ++r) y[r * uint(N) + row] = half(clamp(v[r], -65504.0f, 65504.0f)); return; }
    if (lane == 0u) UNR for (uint r = 0; r < uint(R); ++r) part[sg][r] = v[r];
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (lane == 0u && piece == 0u && row < uint(N)) UNR for (uint r = 0; r < uint(R); ++r) {
      float z = part[sg][r];
      UNR for (uint j = 1; j < uint(KS); ++j) z += part[sg + j][r];
      y[r * uint(N) + row] = half(clamp(z, -65504.0f, 65504.0f));
    }""")
# the gate's KS simdgroups then the up row's, of one output. The sigmoid is MLX's for a half: fp32 inside, rounded once
_GLU = ("""const uint sg = simdgroup_index_in_threadgroup, piece = sg % uint(KS), up = (sg / uint(KS)) & 1u;
    const uint row = threadgroup_position_in_grid.x * uint(SGN / (2 * KS)) + sg / uint(2 * KS), n = min(row, uint(N) / 2u - 1u) + up * (uint(N) / 2u);
    threadgroup float part[SGN][R];""", """if (lane == 0u) UNR for (uint r = 0; r < uint(R); ++r) part[sg][r] = v[r];
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (lane == 0u && up == 0u && piece == 0u && row < uint(N) / 2u) UNR for (uint r = 0; r < uint(R); ++r) {
      float z[2] = {part[sg][r], part[sg + uint(KS)][r]};
      UNR for (uint j = 1; j < uint(KS); ++j) { z[0] += part[sg + j][r]; z[1] += part[sg + uint(KS) + j][r]; }
      const half a = half(clamp(z[0], -65504.0f, 65504.0f)), b = half(clamp(z[1], -65504.0f, 65504.0f));
      const float e = 1.0f / (1.0f + metal::precise::exp(metal::abs(float(a))));
      const half s = half(a < 0 ? e : 1.0f - e);
      const half t = a * s;
      y[r * (uint(N) / 2u) + row] = t * b;
    }""")
_SCALE = {"nvfp4": "const float s0 = e4m3f(m[p] & 255u), s1 = e4m3f(m[p] >> 8);", "mxfp4": "const float s0 = e8m0f(m[p]), s1 = s0;"}


def _kernel(fmt: str, glu: bool = False):
    row, out = _GLU if glu else _PLAIN
    return KN._kern(("gemv_one", fmt, glu), name=f"kyojin_gemv_one_{fmt}" + ("_glu" if glu else ""), input_names=FM.inputs(fmt), output_names=["y"], source=_SRC.replace("@SCALE@", _SCALE[fmt]).replace("@ROW@", row).replace("@OUT@", out),
                    header=FM.header(fmt))


def gemv(d, x2, glu: bool = False):
    ks = splits(d.k)
    sgn = max(SGN, 2 * ks) if glu else SGN
    nu = -(-d.k // (1024 * ks))
    return _kernel(d.fmt, glu)(inputs=[mx.contiguous(x2)] + d.mats(), template=[("R", x2.shape[0]), ("K", d.k), ("N", d.n), ("SGN", sgn), ("KS", ks), ("PF", nu if nu <= AHEAD_ALL else AHEAD), ("ROWGS", int(d.rowgs))],
                          grid=(-(-d.n * ks // sgn) * 32 * sgn, 1, 1), threadgroup=(32 * sgn, 1, 1), output_shapes=[(x2.shape[0], d.n >> glu)], output_dtypes=[mx.float16])[0]
