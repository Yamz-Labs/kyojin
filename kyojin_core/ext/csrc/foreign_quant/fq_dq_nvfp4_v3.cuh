// NVFP4 -> fp16 streaming dequant v3: one thread = one 16-value scale group (8 packed bytes in one 64-bit load,
// ONE scale load, 2 x 16-byte stores). v2 did one 2-byte store, two table loads and a scale load per value and ran
// at a fraction of the memory roof. Same per-element fp32 op order as v2 / v1 (w = (e2m1 * e4m3) * global, one
// rounding to fp16), hence bitwise-identical output. The E2M1 values come from a 16-float shared table filled from
// the v2 global table (exact copies of FQ_E2M1_LUT). Needs K % 16 == 0 and 8 / 16-byte aligned packed / out rows.
// Portable CUDA / HIP: no PTX, no wave-size assumption: this one file is compiled by nvcc and hipcc.
// BACKEND-ONLY: Metal has no separate dequant to port (MLX runs the fused mx.quantized_matmul on packed weights); old v2 per-value kernel -> this: 12288x3072 0.745 -> 0.470 ms rocm, 0.229 -> 0.119 ms cuda
#pragma once
#include <cuda_fp16.h>
#include <stdint.h>

__global__ void fq_dq_nvfp4_kernel_v3(const uint8_t* __restrict__ packed, const uint8_t* __restrict__ scales,
                                      const float* __restrict__ e2m1p, const float* __restrict__ e4m3f,
                                      __half* __restrict__ out, int64_t ngroups, int64_t gpr, float global)
{
    __shared__ float lut[16];
    if (threadIdx.x < 16)
        lut[threadIdx.x] = e2m1p[2 * threadIdx.x];     // byte i < 16: low nibble == i -> FQ_E2M1_LUT[i]
    __syncthreads();
    int64_t g = (int64_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (g >= ngroups)
        return;
    // row n = g / gpr, group j = g % gpr: packed row stride gpr * 8 bytes, scale row stride gpr bytes, out row stride gpr * 16 halves
    // -> packed byte offset of the group = g * 8, scale offset = g, out offset = g * 16 (the layout is contiguous in (n, j))
    uint2 pk = *reinterpret_cast<const uint2*>(packed + g * 8);
    float gs = e4m3f[scales[g]];
    uint32_t w[2] = {pk.x, pk.y};
    __half h[16];
#pragma unroll
    for (int i = 0; i < 2; i++)
#pragma unroll
        for (int b = 0; b < 4; b++)
        {
            uint32_t byte = (w[i] >> (8 * b)) & 0xFF;
            float lo = lut[byte & 15], hi = lut[byte >> 4];
            h[i * 8 + b * 2] = __float2half_rn(__fmul_rn(__fmul_rn(lo, gs), global));
            h[i * 8 + b * 2 + 1] = __float2half_rn(__fmul_rn(__fmul_rn(hi, gs), global));
        }
    uint4* o = reinterpret_cast<uint4*>(out + g * 16);
    o[0] = *reinterpret_cast<const uint4*>(&h[0]);
    o[1] = *reinterpret_cast<const uint4*>(&h[8]);
}
