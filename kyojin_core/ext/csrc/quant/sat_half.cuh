#pragma once

// Saturating fp32 -> fp16 store: a sum beyond the fp16 range would become +-inf, and inf - inf in a
// following Hadamard turns the whole 128-wide block into NaN. In-range values round as __float2half_rn.
// A NaN input comes out as -65504 (fmaxf / fminf drop it).
__device__ __forceinline__ half sat_half(float f)
{
    return __float2half_rn(fminf(fmaxf(f, -65504.0f), 65504.0f));
}

__device__ __forceinline__ half2 sat_half2(float a, float b)
{
    return __floats2half2_rn(fminf(fmaxf(a, -65504.0f), 65504.0f), fminf(fmaxf(b, -65504.0f), 65504.0f));
}
