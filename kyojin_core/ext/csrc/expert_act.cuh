// SPDX-License-Identifier: MIT
// Hidden units of a routed expert from its gate and up products, one source for nvcc and hipcc. DOWN: the plain product (times the routing weight).
#pragma once
#include "port.cuh"

namespace {

enum { SITU = 0, SILU = 1, GEGLU = 2, RELU2 = 3, DOWN = 4 };

__device__ __forceinline__ float expert_act(int kind, float g, float u, float beta, float lb, float limit)
{
    if (kind == RELU2) {
        const float r = fmaxf(limit * tanhf(u / limit), 0.f);
        return r * r;
    }
    if (kind == GEGLU) return 0.5f * g * (1.f + tanhf(0.7978845608028654f * (g + 0.044715f * g * g * g))) * u;
    if (kind == SITU) return beta * tanhf(g / beta) / (1.f + expf(-g)) * (lb > 0.f ? lb * tanhf(u / lb) : u);
    if (limit > 0.f) { g = fminf(g, limit); u = fminf(fmaxf(u, -limit), limit); }
    return g / (1.f + expf(-g)) * u;
}

}  // namespace
