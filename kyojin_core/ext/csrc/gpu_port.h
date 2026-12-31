// SPDX-License-Identifier: MIT
// Single-source restricted C++14 portability header for CUDA, ROCm HIP, and Apple Metal (MSL 3.1).
// One kernel core function written against GPU_* primitives compiles natively via:
//   - nvcc  (NVIDIA CUDA, sm_80+ warp32)
//   - hipcc (AMD ROCm HIP, gfx11xx wave32)
//   - xcrun metal / mx.fast.metal_kernel (Apple Metal 3.1, simdgroup32)
#pragma once

#if defined(__METAL_VERSION__)

#pragma METAL fp contract(off)
#include <metal_stdlib>
#include <metal_simdgroup>
using namespace metal;

#define GPU_BACKEND_MSL 1
#define GPU_DEV device
#define GPU_CDEV const device
#define GPU_SHM threadgroup
#define GPU_THREAD thread
#define GPU_SHM_DECL threadgroup
#define GPU_INLINE inline __attribute__((always_inline))   // plain inline leaves a large core as a call on device pointers: up to 3x slower
#define GPU_BARRIER() threadgroup_barrier(metal::mem_flags::mem_threadgroup)

using gpu_u32 = uint;
using gpu_u64 = ulong;
using gpu_f16 = half;
using gpu_bf16 = bfloat;

GPU_INLINE float gpu_to_f32(float x) { return x; }
GPU_INLINE float gpu_to_f32(gpu_f16 x) { return static_cast<float>(x); }
GPU_INLINE float gpu_to_f32(gpu_bf16 x) { return static_cast<float>(x); }

// four neighbours as fp32
struct GpuFour { float v[4]; };
template <typename T>
GPU_INLINE GpuFour gpu_read4(GPU_CDEV T* p) {
    GpuFour t;
    for (int i = 0; i < 4; ++i) { t.v[i] = gpu_to_f32(p[i]); }
    return t;
}

template <typename T>
GPU_INLINE T gpu_from_f32(float x) { return static_cast<T>(x); }

template <typename T>
GPU_INLINE T gpu_sat_from_f32(float x) {
    return static_cast<T>(is_same<T, half>::value ? metal::clamp(x, -65504.0f, 65504.0f) : x);
}

template <typename T>
GPU_INLINE T gpu_mul_t(T a, T b) { return a * b; }

GPU_INLINE float gpu_abs(float x) { return metal::abs(x); }
GPU_INLINE float gpu_exp(float x) { return metal::precise::exp(x); }
GPU_INLINE float gpu_cos(float x) { return metal::precise::cos(x); }
GPU_INLINE float gpu_sin(float x) { return metal::precise::sin(x); }
GPU_INLINE float gpu_tanh(float x) { return metal::precise::tanh(x); }
GPU_INLINE float gpu_rsqrt(float x) { return metal::precise::rsqrt(x); }
GPU_INLINE float gpu_sqrt(float x) { return metal::precise::sqrt(x); }
GPU_INLINE float gpu_log1p(float x) { return metal::precise::log(1.0f + x); }
GPU_INLINE float gpu_fma(float a, float b, float c) { return metal::fma(a, b, c); }
GPU_INLINE float gpu_mul_rn(float a, float b) { return a * b; }   // fp contract is off in this file: never fused into an fma
GPU_INLINE float gpu_max(float a, float b) { return metal::max(a, b); }
GPU_INLINE float gpu_fmul_rn(float a, float b) { return a * b; }
GPU_INLINE float gpu_fadd_rn(float a, float b) { return a + b; }
GPU_INLINE float gpu_min(float a, float b) { return metal::min(a, b); }
GPU_INLINE float gpu_clamp(float x, float lo, float hi) { return metal::clamp(x, lo, hi); }

GPU_INLINE float gpu_warp_sum(float v) { return metal::simd_sum(v); }
GPU_INLINE float gpu_warp_max(float v) { return metal::simd_max(v); }
GPU_INLINE float gpu_shfl_xor(float v, gpu_u32 m) { return metal::simd_shuffle_xor(v, static_cast<ushort>(m)); }
GPU_INLINE gpu_u32 gpu_shfl_xor_u32(gpu_u32 v, gpu_u32 m) { return metal::simd_shuffle_xor(v, static_cast<ushort>(m)); }
GPU_INLINE gpu_u32 gpu_f32_bits(float x) { return as_type<uint>(x); }
GPU_INLINE gpu_u32 gpu_popc(gpu_u32 x) { return metal::popcount(x); }
GPU_INLINE gpu_u32 gpu_ctz(gpu_u32 x) { return metal::ctz(x); }                  // x != 0
// returns the OLD value; p points into threadgroup / __shared__ memory
GPU_INLINE gpu_u32 gpu_shm_atomic_add(GPU_SHM gpu_u32* p, gpu_u32 v) {
    return atomic_fetch_add_explicit((threadgroup atomic_uint*)p, v, memory_order_relaxed);
}
GPU_INLINE gpu_u32 gpu_dev_atomic_add(GPU_DEV gpu_u32* p, gpu_u32 v) {
    return atomic_fetch_add_explicit((device atomic_uint*)p, v, memory_order_relaxed);
}

#elif defined(__HIP_PLATFORM_AMD__) || defined(__HIPCC__)

#include <hip/hip_runtime.h>
#include <hip/hip_fp16.h>
#include <hip/hip_bfloat16.h>
#include <stdint.h>

#define GPU_BACKEND_HIP 1
#define GPU_DEV
#define GPU_CDEV const
#define GPU_SHM
#define GPU_THREAD
#define GPU_SHM_DECL __shared__
#define GPU_INLINE __device__ __forceinline__
#define GPU_BARRIER() __syncthreads()

using gpu_u32 = uint32_t;
using gpu_u64 = uint64_t;
using gpu_f16 = __half;
using gpu_bf16 = hip_bfloat16;

GPU_INLINE float gpu_to_f32(float x) { return x; }
GPU_INLINE float gpu_to_f32(gpu_f16 x) { return __half2float(x); }
GPU_INLINE float gpu_to_f32(gpu_bf16 x) { return static_cast<float>(x); }

// four neighbours as fp32
struct GpuFour { float v[4]; };
template <typename T>
GPU_INLINE GpuFour gpu_read4(GPU_CDEV T* p) {
    GpuFour t;
    for (int i = 0; i < 4; ++i) { t.v[i] = gpu_to_f32(p[i]); }
    return t;
}
// one read on a 16-byte boundary
GPU_INLINE GpuFour gpu_read4(const float* p) {
    if ((reinterpret_cast<size_t>(p) & 15u) != 0u) { return {{p[0], p[1], p[2], p[3]}}; }
    const float4 v = *reinterpret_cast<const float4*>(p);
    return {{v.x, v.y, v.z, v.w}};
}

template <typename T> GPU_INLINE T gpu_from_f32(float x);
template <> GPU_INLINE float gpu_from_f32<float>(float x) { return x; }
template <> GPU_INLINE gpu_f16 gpu_from_f32<gpu_f16>(float x) { return __float2half_rn(x); }
template <> GPU_INLINE gpu_bf16 gpu_from_f32<gpu_bf16>(float x) { return hip_bfloat16(x); }

template <typename T> GPU_INLINE T gpu_sat_from_f32(float x) { return gpu_from_f32<T>(x); }
template <> GPU_INLINE gpu_f16 gpu_sat_from_f32<gpu_f16>(float x) {
    return __float2half_rn(fminf(fmaxf(x, -65504.0f), 65504.0f));
}

template <typename T>
GPU_INLINE T gpu_mul_t(T a, T b) { return gpu_from_f32<T>(gpu_to_f32(a) * gpu_to_f32(b)); }

GPU_INLINE float gpu_abs(float x) { return fabsf(x); }
GPU_INLINE float gpu_exp(float x) { return expf(x); }
GPU_INLINE float gpu_cos(float x) { return __builtin_amdgcn_cosf(x * 0.15915494309189535f); }   // v_cos_f32 / v_sin_f32 take revolutions; callers reduce to [-pi, pi] (cosf / sinf run the large-argument path: 5-6 x slower on gfx11)
GPU_INLINE float gpu_sin(float x) { return __builtin_amdgcn_sinf(x * 0.15915494309189535f); }
GPU_INLINE float gpu_tanh(float x) { return tanhf(x); }
GPU_INLINE float gpu_rsqrt(float x) { return rsqrtf(x); }
GPU_INLINE float gpu_sqrt(float x) { return sqrtf(x); }
GPU_INLINE float gpu_log1p(float x) { return log1pf(x); }
GPU_INLINE float gpu_fma(float a, float b, float c) { return fmaf(a, b, c); }
GPU_INLINE float gpu_mul_rn(float a, float b) {   // hipcc builds with -ffp-contract=fast and ignores the pragma: only an opaque asm keeps a * b - c * d from becoming an fma
    float r;
    asm("v_mul_f32 %0, %1, %2" : "=v"(r) : "v"(a), "v"(b));
    return r;
}
GPU_INLINE float gpu_max(float a, float b) { return fmaxf(a, b); }
GPU_INLINE float gpu_fmul_rn(float a, float b) { float r = a * b; __asm__ volatile("" : "+v"(r)); return r; }   // the asm barrier stops fma contraction (HIP intrinsics do not)
GPU_INLINE float gpu_fadd_rn(float a, float b) { float r = a + b; __asm__ volatile("" : "+v"(r)); return r; }
GPU_INLINE float gpu_min(float a, float b) { return fminf(a, b); }
GPU_INLINE float gpu_clamp(float x, float lo, float hi) { return fminf(fmaxf(x, lo), hi); }

GPU_INLINE float gpu_warp_sum(float v) {
    for (int off = 16; off > 0; off >>= 1) { v += __shfl_xor(v, off, 32); }
    return v;
}
GPU_INLINE float gpu_warp_max(float v) {
    for (int off = 16; off > 0; off >>= 1) { v = fmaxf(v, __shfl_xor(v, off, 32)); }
    return v;
}
GPU_INLINE float gpu_shfl_xor(float v, gpu_u32 m) { return __shfl_xor(v, static_cast<int>(m), 32); }
GPU_INLINE gpu_u32 gpu_shfl_xor_u32(gpu_u32 v, gpu_u32 m) { return static_cast<gpu_u32>(__shfl_xor(static_cast<int>(v), static_cast<int>(m), 32)); }
GPU_INLINE gpu_u32 gpu_f32_bits(float x) { return __float_as_uint(x); }
GPU_INLINE gpu_u32 gpu_popc(gpu_u32 x) { return __popc(x); }
GPU_INLINE gpu_u32 gpu_ctz(gpu_u32 x) { return __ffs(x) - 1; }                    // x != 0
// returns the OLD value; p points into threadgroup / __shared__ memory
GPU_INLINE gpu_u32 gpu_shm_atomic_add(GPU_SHM gpu_u32* p, gpu_u32 v) { return atomicAdd(p, v); }
GPU_INLINE gpu_u32 gpu_dev_atomic_add(GPU_DEV gpu_u32* p, gpu_u32 v) { return atomicAdd(p, v); }

#elif defined(__CUDACC__)

#include <cuda_runtime.h>
#include <cuda_fp16.h>
#include <cuda_bf16.h>
#include <stdint.h>

#define GPU_BACKEND_CUDA 1
#define GPU_DEV
#define GPU_CDEV const
#define GPU_SHM
#define GPU_THREAD
#define GPU_SHM_DECL __shared__
#define GPU_INLINE __device__ __forceinline__
#define GPU_BARRIER() __syncthreads()

using gpu_u32 = uint32_t;
using gpu_u64 = uint64_t;
using gpu_f16 = __half;
using gpu_bf16 = __nv_bfloat16;

GPU_INLINE float gpu_to_f32(float x) { return x; }
GPU_INLINE float gpu_to_f32(gpu_f16 x) { return __half2float(x); }
GPU_INLINE float gpu_to_f32(gpu_bf16 x) { return __bfloat162float(x); }

// four neighbours as fp32
struct GpuFour { float v[4]; };
template <typename T>
GPU_INLINE GpuFour gpu_read4(GPU_CDEV T* p) {
    GpuFour t;
    for (int i = 0; i < 4; ++i) { t.v[i] = gpu_to_f32(p[i]); }
    return t;
}
// one read on a 16-byte boundary
GPU_INLINE GpuFour gpu_read4(const float* p) {
    if ((reinterpret_cast<size_t>(p) & 15u) != 0u) { return {{p[0], p[1], p[2], p[3]}}; }
    const float4 v = *reinterpret_cast<const float4*>(p);
    return {{v.x, v.y, v.z, v.w}};
}

template <typename T> GPU_INLINE T gpu_from_f32(float x);
template <> GPU_INLINE float gpu_from_f32<float>(float x) { return x; }
template <> GPU_INLINE gpu_f16 gpu_from_f32<gpu_f16>(float x) { return __float2half_rn(x); }
template <> GPU_INLINE gpu_bf16 gpu_from_f32<gpu_bf16>(float x) { return __float2bfloat16_rn(x); }

template <typename T> GPU_INLINE T gpu_sat_from_f32(float x) { return gpu_from_f32<T>(x); }
template <> GPU_INLINE gpu_f16 gpu_sat_from_f32<gpu_f16>(float x) {
    return __float2half_rn(fminf(fmaxf(x, -65504.0f), 65504.0f));
}

template <typename T>
GPU_INLINE T gpu_mul_t(T a, T b) { return gpu_from_f32<T>(gpu_to_f32(a) * gpu_to_f32(b)); }

GPU_INLINE float gpu_abs(float x) { return fabsf(x); }
GPU_INLINE float gpu_exp(float x) { return expf(x); }
GPU_INLINE float gpu_cos(float x) { return cosf(x); }
GPU_INLINE float gpu_sin(float x) { return sinf(x); }
GPU_INLINE float gpu_tanh(float x) { return tanhf(x); }
GPU_INLINE float gpu_rsqrt(float x) { return rsqrtf(x); }
GPU_INLINE float gpu_sqrt(float x) { return sqrtf(x); }
GPU_INLINE float gpu_log1p(float x) { return log1pf(x); }
GPU_INLINE float gpu_fma(float a, float b, float c) { return fmaf(a, b, c); }
GPU_INLINE float gpu_mul_rn(float a, float b) { return __fmul_rn(a, b); }   // never contracted into an fma
GPU_INLINE float gpu_max(float a, float b) { return fmaxf(a, b); }
GPU_INLINE float gpu_fmul_rn(float a, float b) { return __fmul_rn(a, b); }
GPU_INLINE float gpu_fadd_rn(float a, float b) { return __fadd_rn(a, b); }
GPU_INLINE float gpu_min(float a, float b) { return fminf(a, b); }
GPU_INLINE float gpu_clamp(float x, float lo, float hi) { return fminf(fmaxf(x, lo), hi); }

GPU_INLINE float gpu_warp_sum(float v) {
    for (int off = 16; off > 0; off >>= 1) { v += __shfl_xor_sync(0xffffffffu, v, off); }
    return v;
}
GPU_INLINE float gpu_warp_max(float v) {
    for (int off = 16; off > 0; off >>= 1) { v = fmaxf(v, __shfl_xor_sync(0xffffffffu, v, off)); }
    return v;
}
GPU_INLINE float gpu_shfl_xor(float v, gpu_u32 m) { return __shfl_xor_sync(0xffffffffu, v, static_cast<int>(m)); }
GPU_INLINE gpu_u32 gpu_shfl_xor_u32(gpu_u32 v, gpu_u32 m) { return __shfl_xor_sync(0xffffffffu, v, static_cast<int>(m)); }
GPU_INLINE gpu_u32 gpu_f32_bits(float x) { return __float_as_uint(x); }
GPU_INLINE gpu_u32 gpu_popc(gpu_u32 x) { return __popc(x); }
GPU_INLINE gpu_u32 gpu_ctz(gpu_u32 x) { return __ffs(x) - 1; }                    // x != 0
// returns the OLD value; p points into threadgroup / __shared__ memory
GPU_INLINE gpu_u32 gpu_shm_atomic_add(GPU_SHM gpu_u32* p, gpu_u32 v) { return atomicAdd(p, v); }
GPU_INLINE gpu_u32 gpu_dev_atomic_add(GPU_DEV gpu_u32* p, gpu_u32 v) { return atomicAdd(p, v); }

#else
#error "gpu_port.h requires __METAL_VERSION__, __HIPCC__/__HIP_PLATFORM_AMD__, or __CUDACC__"
#endif

// ---------------------------------------------------------------------------
// Portable helpers shared identically by CUDA, HIP, and Metal (zero #ifdefs)
// ---------------------------------------------------------------------------

// two neighbouring elements of one dtype, read / written as ONE access (an alignas of the pair size makes the compiler emit a single wide load / store)
template <typename T>
struct alignas(2 * sizeof(T)) gpu_pair {
    T a;
    T b;
};

template <typename T>
struct alignas(4 * sizeof(T)) gpu_quad {
    T a;
    T b;
    T c;
    T d;
};

struct GpuCtx {
    gpu_u32 bid_x;
    gpu_u32 bid_y;
    gpu_u32 tid_x;
    gpu_u32 ntg_x;
    gpu_u32 lane;
    gpu_u32 sg;
    gpu_u32 gid_x;
    gpu_u32 gid_y;
};

#if defined(__METAL_VERSION__)
#define GPU_MAKE_CTX_TG() GpuCtx{ \
    threadgroup_position_in_grid.x, threadgroup_position_in_grid.y, \
    thread_position_in_threadgroup.x, threads_per_threadgroup.x, \
    thread_index_in_simdgroup, simdgroup_index_in_threadgroup, \
    0u, 0u}
#define GPU_MAKE_CTX_GRID() GpuCtx{ \
    0u, 0u, 0u, 1u, 0u, 0u, \
    thread_position_in_grid.x, thread_position_in_grid.y}
#else
#define GPU_MAKE_CTX_TG() GpuCtx{ \
    (gpu_u32)blockIdx.x, (gpu_u32)blockIdx.y, \
    (gpu_u32)threadIdx.x, (gpu_u32)blockDim.x, \
    (gpu_u32)(threadIdx.x & 31u), (gpu_u32)(threadIdx.x >> 5), \
    (gpu_u32)(blockIdx.x * blockDim.x + threadIdx.x), \
    (gpu_u32)(blockIdx.y * blockDim.y + threadIdx.y)}
#define GPU_MAKE_CTX_GRID() GPU_MAKE_CTX_TG()
#endif

// Numerically stable mirrored sigmoid & SiLU (identical op order to ext/mlx/gdn_norm.py).
GPU_INLINE float gpu_sigmoid(float g) {
    const float e = 1.0f / (1.0f + gpu_exp(gpu_abs(g)));
    return (g < 0.0f) ? e : (1.0f - e);
}

GPU_INLINE float gpu_silu(float g) {
    return g * gpu_sigmoid(g);
}

// 4 neighbours of a 16-bit row: one access on Metal, plain ones elsewhere.
#if defined(__METAL_VERSION__)
template <typename T> GPU_INLINE void gpu_load4(GPU_CDEV T* p, thread T* o) {
    const vec<T, 4> v = *reinterpret_cast<GPU_CDEV vec<T, 4>*>(p);
    o[0] = v.x; o[1] = v.y; o[2] = v.z; o[3] = v.w;
}
template <typename T> GPU_INLINE void gpu_store4(GPU_DEV T* p, const thread T* o) { *reinterpret_cast<GPU_DEV vec<T, 4>*>(p) = vec<T, 4>(o[0], o[1], o[2], o[3]); }
#else
template <typename T> GPU_INLINE void gpu_load4(const T* p, T* o) { o[0] = p[0]; o[1] = p[1]; o[2] = p[2]; o[3] = p[3]; }
template <typename T> GPU_INLINE void gpu_store4(T* p, const T* o) { p[0] = o[0]; p[1] = o[1]; p[2] = o[2]; p[3] = o[3]; }
#endif

// Two-level block sum reduction (wave32/warp32/simdgroup32, max 1024 threads = 32 subgroups).
// Reproduces the exact summation tree of mx.fast.rms_norm and ext/mlx/decfuse.py.
GPU_INLINE float gpu_block_sum(float acc, GPU_SHM float* part, gpu_u32 lane, gpu_u32 sg) {
    if (sg == 0u) { part[lane] = 0.0f; }
    GPU_BARRIER();
    acc = gpu_warp_sum(acc);
    if (lane == 0u) { part[sg] = acc; }
    GPU_BARRIER();
    if (sg == 0u) {
        const float t = gpu_warp_sum(part[lane]);
        if (lane == 0u) { part[0] = t; }
    }
    GPU_BARRIER();
    return part[0];
}

// ---------------------------------------------------------------------------
// GEMV prologue / epilogue ABI (graph block linear_pe, graph/fuse_gemv.py). Any GEMV inner (dense, EXL3, K-quant, NVFP4 ...) that
// includes this header folds the neighbouring glue with three calls and zero #ifdefs:
//   rinv = gpe_row_rinv(x_row, K, eps, part, ctx)          once per threadgroup and row (pro == GPE_PRO_RMSNORM), before the K loop
//   v    = gpe_pro_load<T>(x_row, g, k, rinv, pro)          the activation the unfused rmsnorm would have written (T-rounded)
//   y    = gpe_epi<T>(acc, aux_row, o, epi)                 the value the unfused linear + add / sigmoid_gate would have written
// Numerics = the unfused nodes: norm sum tree = gpu_block_sum over this threadgroup with 4-wide strided partials (portable_rmsnorm_core:
// bitwise when that core runs at the same threadgroup size, else KL-equivalent), linear output rounded to T, then one T rounding per op.
// ---------------------------------------------------------------------------
#define GPE_PRO_NONE 0u
#define GPE_PRO_RMSNORM 1u
#define GPE_EPI_NONE 0u
#define GPE_EPI_ADD 1u                 // y + aux
#define GPE_EPI_SIGMOID_GATE 2u        // y * sigmoid(aux)   (sigmoid_gate(x = linear output, g = aux))
#define GPE_EPI_SIGMOID_GATE_G 3u      // aux * sigmoid(y)   (sigmoid_gate(x = aux, g = linear output))

template <typename PX>
GPU_INLINE float gpe_row_rinv(PX x, gpu_u32 K, float eps, GPU_SHM float* part, GpuCtx ctx) {
    float acc = 0.0f;
    for (gpu_u32 i0 = ctx.tid_x * 4u; i0 < K; i0 += ctx.ntg_x * 4u) {
        for (gpu_u32 j = 0u; j < 4u; ++j) {
            const gpu_u32 idx = i0 + j;
            if (idx < K) { const float f = gpu_to_f32(x[idx]); acc += f * f; }
        }
    }
    const float sumsq = gpu_block_sum(acc, part, ctx.lane, ctx.sg);
    return gpu_rsqrt(sumsq / static_cast<float>(K) + eps);
}

template <typename T, typename PX, typename PW>
GPU_INLINE float gpe_pro_load(PX x, PW g, gpu_u32 k, float rinv, gpu_u32 pro) {
    if (pro == GPE_PRO_RMSNORM) {
        const T nx = gpu_from_f32<T>(gpu_to_f32(x[k]) * rinv);
        return gpu_to_f32(gpu_mul_t<T>(g[k], nx));
    }
    return gpu_to_f32(x[k]);
}

template <typename T, typename PA>
GPU_INLINE T gpe_epi(float acc, PA aux, gpu_u64 o, gpu_u32 epi) {
    const T y = gpu_sat_from_f32<T>(acc);
    if (epi == GPE_EPI_ADD) { return gpu_sat_from_f32<T>(gpu_to_f32(y) + gpu_to_f32(aux[o])); }
    if (epi == GPE_EPI_SIGMOID_GATE) { return gpu_sat_from_f32<T>(gpu_to_f32(y) * gpu_sigmoid(gpu_to_f32(aux[o]))); }
    if (epi == GPE_EPI_SIGMOID_GATE_G) { return gpu_sat_from_f32<T>(gpu_to_f32(aux[o]) * gpu_sigmoid(gpu_to_f32(y))); }
    return y;
}
