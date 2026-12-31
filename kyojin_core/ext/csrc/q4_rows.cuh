// SPDX-License-Identifier: MIT
// The two stored forms of a Q4_K row of K = 256 nb values, for every kernel that reads one (CUDA and HIP):
//   blocks     nb x 144 bytes: d fp16, dmin fp16, 12 bytes of 6-bit multipliers, 128 bytes of codes
//   one scale  when the 8 sub-blocks of every block share both multipliers: codes [128 nb], then per block u32 (scale | dmin << 16), then per block
//              u8 min multiplier, padded to 16 bytes = 133 bytes per block. scale = d * multiplier, stored only when fp16 holds it exactly
#pragma once
#include <stdint.h>

__host__ __device__ __forceinline__ constexpr int64_t q4_one_stride(int K) { return ((int64_t)(K >> 1) + 5 * (K >> 8) + 15) & ~(int64_t)15; }
__device__ __forceinline__ const uint8_t* q4_one_codes(const uint8_t* row, int b) { return row + 128 * (int64_t)b; }
__device__ __forceinline__ uint32_t q4_one_scales(const uint8_t* row, int nb, int b) { return *reinterpret_cast<const uint32_t*>(row + 128 * (int64_t)nb + 4 * b); }
__device__ __forceinline__ uint32_t q4_one_min(const uint8_t* row, int nb, int b) { return row[132 * (int64_t)nb + b]; }
