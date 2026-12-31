// SPDX-License-Identifier: MIT
// CUDA build of the 16-bit gated hyper-connection decode/verify kernels (T = 1..8) of fused_elt_rocm.cu (hc_gated_mix_dec).
// The int8-mixer variant (hc_gated_mix_dec_q8) is not built here: on Qwen4-35B-A3B it moved decode KL past the bf16 floor
// (max 0.25 vs 0.009) and failed the 32K passkey 2/2 (refusal) where the bf16 kernel passes.
// Same kernels and arithmetic: the HIP wave32 code maps lane for lane onto a CUDA warp; only the 128-bit vector type, the shuffles
// (full-mask *_sync: every early return in these kernels is per warp) and the stream / error calls differ.
#if !defined(USE_ROCM)

#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDAGuard.h>
#include <cstdint>
#include <cstdlib>

#include "hc_mix.cuh"
#include "util.h"
#include "util.cuh"
namespace {
struct __align__(16) lr_u32x4
{
    uint32_t v[4];
    __device__ __forceinline__ uint32_t operator[](int i) const { return v[i]; }
};
}  // namespace
#define HC_SHFL_DOWN(x, m) __shfl_down_sync(0xffffffffu, (x), (m))
#define HC_SHFL_XOR(x, m) __shfl_xor_sync(0xffffffffu, (x), (m))
#define HC_STREAM_T cudaStream_t
#define HC_CURRENT_STREAM(i) at::cuda::getCurrentCUDAStream(i).stream()
#define HC_PEEK_ERROR() cudaPeekAtLastError()
#define HC_WIDE_HC_OK(HC) ((HC) % 4 == 0)   // the up kernel's 8-lane groups loop h += 4; full-mask shuffles need every group in
#include "hc_mix_core.cuh"

#endif
