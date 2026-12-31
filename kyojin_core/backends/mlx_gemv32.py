"""Group GEMV with fp32 activations and fp32 accumulation that reads the weight in its STORED width (bf16 / fp16 / fp32).

why: the core stream is fp32 (mHC), the o_group weight is bf16. `einsum(x_fp32, w_bf16)` widens the weight to fp32 on every token (335 MB read+write per layer, ~12 GB/token on ERNIE);
rounding x to bf16 instead saves the bytes but fails the KL gate (KL 0.16, 5.6 % top-1 flips on 8 x 512 rows). This kernel reads the stored weight once
and accumulates in fp32 from fp32 x: same maths as the widened einsum up to summation order, bytes of the stored width. General: any [G, R, K] low-width weight x fp32 rows, T small.

y[t, g*R + r] = sum_k x[t, g, k] * w[g, r, k]      (x float32 [T, G, K]; w [G, R, K]; y float32 [T, G*R])
One simdgroup (32 lanes) per (g, r) output column; the lanes stride over K and simd_sum. All T rows share the weight read. T <= TMAX per launch (larger T: chunks).
"""
import functools

from kyojin_core.graph.group_linear import group_gemm
from kyojin_core.graph.ops import get_ops
from kyojin_core.weights import fp8_block as _fp8

TMAX = 8
NR1, UN1 = 1, 4          # plain linear (G = 1) launch: rows per simdgroup, loads in flight (ernie shapes, step-weighted best of 2x2 4x2 2x4 1x4)

_SRC = """
    uint lane = thread_position_in_grid.x % 32;
    uint col = thread_position_in_grid.x / 32;               // g * R + r
    uint g = col / R_;
    uint wbase = col * K_;
    float acc[TT];
    for (uint t = 0; t < TT; ++t) acc[t] = 0.0f;
    for (uint k = lane * 4; k + 3 < K_; k += 128) {
        float4 wv = float4(float(w[wbase + k]), float(w[wbase + k + 1]), float(w[wbase + k + 2]), float(w[wbase + k + 3]));
        for (uint t = 0; t < TT; ++t) {
            uint xb = (t * G_ + g) * K_ + k;
            acc[t] += dot(float4(x[xb], x[xb + 1], x[xb + 2], x[xb + 3]), wv);
        }
    }
    for (uint k = (K_ / 4) * 4 + lane; k < K_; k += 32) {      // K tail (K % 4)
        float wv = float(w[wbase + k]);
        for (uint t = 0; t < TT; ++t) acc[t] += x[(t * G_ + g) * K_ + k] * wv;
    }
    for (uint t = 0; t < TT; ++t) {
        float s = simd_sum(acc[t]);
        if (lane == 0) y[t * (G_ * R_) + col] = s;
    }
"""


@functools.lru_cache(maxsize=None)
def _kernel(T, G, R, K):
    import mlx.core as mx
    src = _SRC.replace("TT", str(T)).replace("G_", str(G)).replace("R_", str(R)).replace("K_", str(K))
    return mx.fast.metal_kernel(name=f"gemv_f32acc_{T}_{G}_{R}_{K}", input_names=["x", "w"], output_names=["y"], source=src)


from kyojin_core.backends.common import group_gemv_f32acc_supported as supported


def group_gemv_f32acc(x, weight, groups):
    """x [T, G*K] fp32, weight [G*R, K] stored width -> [T, G*R] fp32.
    T <= TMAX: single-launch Metal f32acc GEMV (reads stored weight once across all T rows).
    T > TMAX (prefill): batched fp32 GEMM [G, T, K] @ [G, K, R] (reads weight ONCE instead of T/8 GEMV launches; exact fp32 math)."""
    import mlx.core as mx
    T = x.shape[0]
    R, K = weight.shape[0] // groups, weight.shape[1]
    if T > TMAX:
        return group_gemm(get_ops("mlx"), x, weight.astype(mx.float32), groups)
    k = _kernel(T, groups, R, K)
    n = groups * R * 32
    return k(inputs=[x.reshape(T, groups, K), weight.reshape(groups, R, K)], output_shapes=[(T, groups * R)], output_dtypes=[mx.float32],
             grid=(n, 1, 1), threadgroup=(128 if n % 128 == 0 else 32, 1, 1))[0]


# ---------------------------------------------------------------------------------------------------------------------------------------- block-scaled fp8 weight, in place
# y[t, g*R + r] = sum_k x[t, g, k] * w8[g*R + r, k] * s[(g*R + r) // 128, k // 128]     (w8 E4M3 bytes [G*R, K], s float32 block grid [G*R/128, K/128], x float32 [T, G, K])
# The weight is read as stored (1 byte per weight; the bf16 widening of the same matrix is 2) and decoded in registers. E4M3 -> half without a table: the byte b read as the half bits
# (s << 15) | ((b & 0x7F) << 7) is 2^-8 times the E4M3 value for normals AND subnormals (e = 0 is a half subnormal m * 2^-17, 2^8 * 2^-17 = 2^-9 = the E4M3 subnormal step); the
# factor 2^8 rides in the block scale. The NaN code 0x7F decodes to 480 (a valid checkpoint never stores it). A lane owns 16 consecutive weights (one 16-byte load) per row and step,
# NR rows per simdgroup share one read of x, UN steps in flight. Per row t the accumulation order is a function of (lane, K) only: bits do not depend on T.
_FSRC = """
    const uint lane = thread_position_in_grid.x % 32;
    const uint col0 = (thread_position_in_grid.x / 32) * NR_;
    const uint g = col0 / R_;
    const uint NB = K_ / 128;
    device const uint4* wp[NR_];
    for (uint r = 0; r < NR_; ++r) wp[r] = (device const uint4*)(w + (col0 + r) * K_);
    float acc[NR_ * TT];
    for (uint j = 0; j < NR_ * TT; ++j) acc[j] = 0.0f;
    for (uint i0 = lane; i0 < K_ / 16; i0 += 32 * UN_) {
        uint4 wv[UN_ * NR_];
        float sv[UN_ * NR_];
        for (uint u = 0; u < UN_; ++u) {
            const uint i = i0 + 32 * u;
            for (uint r = 0; r < NR_; ++r) {
                wv[u * NR_ + r] = i < K_ / 16 ? wp[r][i] : uint4(0);
                sv[u * NR_ + r] = i < K_ / 16 ? s[((col0 + r) / 128) * NB + i / 8] * 256.0f : 0.0f;
            }
        }
        for (uint u = 0; u < UN_; ++u) {
            const uint i = i0 + 32 * u;
            if (i >= K_ / 16) break;
            for (uint t = 0; t < TT; ++t) {
                device const float4* xp = (device const float4*)(x + (t * G_ + g) * K_ + i * 16);
                const float4 x0 = xp[0], x1 = xp[1], x2 = xp[2], x3 = xp[3];
                for (uint r = 0; r < NR_; ++r) {
                    const uint4 q = wv[u * NR_ + r];
                    float p = 0.0f;
                    const float4 xs[4] = {x0, x1, x2, x3};
                    for (uint v = 0; v < 4; ++v) {
                        const uint wd = q[v];
                        const uint t0 = wd & 0x00FF00FFu, t1 = (wd >> 8) & 0x00FF00FFu;
                        const half2 h0 = as_type<half2>(((t0 & 0x007F007Fu) << 7) | ((t0 & 0x00800080u) << 8));
                        const half2 h1 = as_type<half2>(((t1 & 0x007F007Fu) << 7) | ((t1 & 0x00800080u) << 8));
                        p += dot(float2(h0), xs[v].xz) + dot(float2(h1), xs[v].yw);
                    }
                    acc[r * TT + t] += p * sv[u * NR_ + r];
                }
            }
        }
    }
    for (uint r = 0; r < NR_; ++r)
        for (uint t = 0; t < TT; ++t) {
            float v = simd_sum(acc[r * TT + t]);
            if (lane == 0) y[t * (G_ * R_) + col0 + r] = v;
        }
"""


@functools.lru_cache(maxsize=None)
def _fkernel(T, G, R, K, NR, UN):
    import mlx.core as mx
    src = _FSRC.replace("TT", str(T)).replace("NR_", str(NR)).replace("UN_", str(UN)).replace("G_", str(G)).replace("R_", str(R)).replace("K_", str(K))
    return mx.fast.metal_kernel(name=f"gemv_fp8blk_{T}_{G}_{R}_{K}_{NR}_{UN}", input_names=["x", "w", "s"], output_names=["y"], source=src)


def group_gemv_fp8blk(x, w8, scale, groups, nr=4, un=2, tg=128):
    """x [T, G*K] fp32 (T <= TMAX), w8 uint8 E4M3 bytes [G*R, K], scale float32 [G*R/128, K/128] -> [T, G*R] fp32."""
    import mlx.core as mx
    T = x.shape[0]
    R, K = w8.shape[0] // groups, w8.shape[1]
    n = groups * R // nr * 32
    return _fkernel(T, groups, R, K, nr, un)(inputs=[x.reshape(T, groups, K), w8.reshape(groups, R, K), scale], output_shapes=[(T, groups * R)], output_dtypes=[mx.float32],
                                           grid=(n, 1, 1), threadgroup=(tg if n % tg == 0 else 32, 1, 1))[0]


def linear_fp8(x, w):
    """weights/fp8_block.linear on the Metal kernel (GPU only, else None)"""
    import mlx.core as mx
    return None if mx.default_device() != mx.gpu else _fp8.linear(x, w, functools.partial(group_gemv_fp8blk, nr=NR1, un=UN1), TMAX)


def group_linear_fp8(x, w, groups):
    """weights/fp8_block.group_linear on the Metal kernel"""
    return _fp8.group_linear(x, w, groups, functools.partial(group_gemv_fp8blk, nr=2, un=2), TMAX)
