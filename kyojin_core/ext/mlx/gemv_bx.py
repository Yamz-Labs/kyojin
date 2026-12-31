# SPDX-License-Identifier: MIT
"""Metal kernel of graph/block_exp: y [1, N] = x [1, K] @ w [N, K]^T from the 11.25-bit copy of w, fp32 sums, x and y in w's dtype. An fp16 matrix qualifies when
every weight is a bf16 number (a bf16 pack loaded for an fp16 stream), which `pack` checks.
M5 Ultra, dependent chain of distinct matrices, us, least of 9 reads by turns (MLX or gemv16 on 16 bits / 12.25 bits / this): 18432x3072 108 / 98 / 81,
12288x3072 - / 75 / 65 (K 12288), 4096x3072 32 / 27.9 / 26.5, 3072x4096 48 / 30.0 / 29.4, 3072x1536 18 / 16.9 / 16.4, 3072x768 24 / 21.7 / 20.5,
768x3072 19.6 / 12.9 / 12.4. One row only: at 2 rows the decode of the codes cost what the bytes saved (12.25 bits)."""
from __future__ import annotations

import mlx.core as mx

from kyojin_core.graph import block_exp as BX

from . import kernels as KN
from .metal_src import unary_text

LIMITS = (1, 4 << 20)               # block_exp.takes: 512x3072 (3 MB) 4.7 -> 5.4 us loses
EXP_BITS = 3                        # 8 low bits (last exponent bit, mantissa) and a plane of 3: two exponent bits, sign
SGN = 4                             # simdgroups per threadgroup
_PACK_ROWS = 2048


def splits(k: int) -> int:
    """simdgroups on one row of k weights, each a run of it. Read on a whole decode step of 3072- and 12288-wide products (1 -> 4: 8.88 -> 8.35 ms, 8 of 8 pairs;
    2 and 3 on k = 3072 gain less, 8 on k = 12288 and 2 under 2048 are within 0.05 ms of this)"""
    return 1 if k < 2048 else 4


_HEADER = '#define UNR _Pragma("clang loop unroll(full)")\n'
_SRC = r"""
    const uint lane = thread_index_in_simdgroup;
    const uint sg = simdgroup_index_in_threadgroup, piece = sg % uint(KS), n = threadgroup_position_in_grid.x * uint(SGN / KS) + sg / uint(KS);
    threadgroup float part[SGN];
    constexpr uint UPR = uint(K) / 32u, RUN = (UPR + uint(KS) - 1u) / uint(KS), NU = (RUN + 31u) / 32u;
    const uint at0 = piece * RUN, end = n < uint(N) ? min(UPR, at0 + RUN) : 0u;   // KS simdgroups share an output row, lane l has units l, l + 32, ... of a run
    const ulong own = ulong(min(n, uint(N) - 1u)) * UPR;
    device const uint4* mp = (device const uint4*)low + own * 2u;
    device const packed_uint3* np = (device const packed_uint3*)high + own;
    device const uchar* ep = top + own;
    device const vec<T, 4>* X = (device const vec<T, 4>*)x;
    float acc = 0.0f;
    for (uint i = 0; i < NU; i += uint(PF)) {
      uint4 a[PF], b[PF]; uint3 q[PF]; uint e[PF];
      UNR for (uint p = 0; p < uint(PF); ++p) {
        const uint l = lane + 32u * (i + p), u = at0 + l; const bool on = l < RUN && u < end; const uint v = on ? u : 0u;
        a[p] = mp[2u * v]; b[p] = mp[2u * v + 1u]; q[p] = uint3(np[v]); e[p] = on ? uint(ep[v]) : 0u;
      }
      UNR for (uint p = 0; p < uint(PF); ++p) {
        const uint l = lane + 32u * (i + p), u = at0 + l;
        device const vec<T, 4>* xp = X + (l < RUN && u < end ? u : 0u) * 8u;
        float s = 0.0f;
        UNR for (uint h = 0; h < 2; ++h) {                               // the halves of a unit, 16 weights: k and k + 8 together
          const uint4 m = h == 0u ? a[p] : b[p];
          UNR for (uint w = 0; w < 2; ++w) {
            const float4 xa = float4(xp[4u * h + w]), xb = float4(xp[4u * h + 2u + w]);
            UNR for (uint t = 0; t < 4; ++t) {
              const uint k = 4u * w + t;
              const uint c = (m[k >> 1] >> (8u * (k & 1u))) & 0x00FF00FFu;      // last exponent bit and mantissa
              const uint g = (q[p][h] >> (2u * k)) & 0x00030003u, n1 = (q[p][2] >> (8u * h + k)) & 0x00010001u;
              const float2 f = float2(as_type<half2>((c << 3) | (g << 11) | (n1 << 15)));
              s = fma(f.y, xb[t], fma(f.x, xa[t], s));
            }
          }
        }
        acc = fma(s, as_type<float>(e[p] << 23), acc);
      }
    }
    float v = simd_sum(acc);
    if (KS > 1) {
      if (lane == 0u) part[sg] = v;
      threadgroup_barrier(mem_flags::mem_threadgroup);
      if (lane == 0u && piece == 0u) UNR for (uint j = 1; j < uint(KS); ++j) v += part[sg + j];
    }
    if (lane == 0u && piece == 0u && n < uint(N)) { const float a = T(is_same_v<T, half> ? clamp(v, -65504.0f, 65504.0f) : v); y[n] = T(UNARY); }
"""


def use(x, w) -> bool:
    return w.dtype in (mx.bfloat16, mx.float16) and x.dtype == w.dtype and w.ndim == 2 and BX.takes(x.shape[0], LIMITS, w) and mx.default_device() == mx.gpu


def _pack_rows(w):
    (N, K), U = w.shape, w.shape[1] // 32
    v, top = BX.codes(mx, w.view(mx.int16).astype(mx.int32), EXP_BITS)
    lo, hi = (v & 255).astype(mx.uint8), (v >> 8).astype(mx.uint32).reshape(N, U, 2, 16)
    lo = lo.reshape(N, -1, 16)[..., mx.array([0, 1, 8, 9, 2, 3, 10, 11, 4, 5, 12, 13, 6, 7, 14, 15])].reshape(N, K)
    at = mx.array([[k % 8 + 16 * (k // 8) + 8 * h for k in range(16)] for h in range(2)], dtype=mx.uint32)           # bit of weight k of half h in the sign word
    exps = ((hi & 3) << mx.array([2 * (k % 8) + 16 * (k // 8) for k in range(16)], dtype=mx.uint32)).sum(-1).astype(mx.uint32)
    sign = ((hi >> 2) << at).reshape(N, U, 32).sum(-1).astype(mx.uint32)
    out = [lo, mx.concatenate([exps, sign[..., None]], -1).reshape(N, -1), (top + (15 - ((1 << EXP_BITS) - 1))).astype(mx.uint8)]
    mx.eval(out)
    return out


def pack(w):
    """[low bytes [N, K], high bits uint32 [N, 3 K / 32], largest exponents + 8 uint8 [N, K / 32]] of w [N, K], evaluated; None: some weight
    is not a bf16 number under 2^120, or the model fills the machine (the copy is speed, not needed to serve)"""
    total = mx.device_info().get("max_recommended_working_set_size", 0)      # the Metal budget: what macOS keeps for itself is already outside it
    if not BX.fits(mx.get_active_memory(), total, w, EXP_BITS, headroom=BX.keep_free(total)):
        return None
    parts = []
    for a in range(0, w.shape[0], _PACK_ROWS):
        r = w[a:a + _PACK_ROWS]
        b = r.astype(mx.bfloat16)
        if r.dtype != b.dtype and not mx.array_equal(b.astype(r.dtype), r).item():
            return None
        if not (mx.abs(b).max() < 2.0 ** 120).item():
            return None
        parts.append(_pack_rows(b))
    out = [mx.concatenate(p) for p in zip(*parts)]
    mx.eval(out)
    return out


def gemv(x, planes, act=None, limit: float = 0.0):
    """act: a non-gated activation (metal_src.unary_text) of the rounded product, in fp32, rounded once"""
    N, K = planes[0].shape
    ks = splits(K)
    sgn, nu = SGN if SGN % ks == 0 else ks, -(-(-(-K // 32 // ks)) // 32)
    return KN._kern((act, limit), "kyojin_gemv_bx" + (f"_{act}" if act else ""), "x low high top", "y", lambda: _SRC.replace("UNARY", unary_text("a", act, limit)), _HEADER)(
        inputs=[mx.contiguous(x), *planes], template=[("T", x.dtype), ("K", K), ("N", N), ("SGN", sgn), ("KS", ks), ("PF", nu if nu <= 4 else 1)],
        grid=(-(-N * ks // sgn) * 32 * sgn, 1, 1), threadgroup=(32 * sgn, 1, 1), output_shapes=[(1, N)], output_dtypes=[x.dtype])[0]
