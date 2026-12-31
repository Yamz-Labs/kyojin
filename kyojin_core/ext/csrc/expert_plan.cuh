// SPDX-License-Identifier: MIT
// The groups of a launch of routed experts (fp4_rows.cu, fp4_rows_quarters.cu): expert_groups.cuh with Tile::XR slots a group.
#pragma once
#include "rows_tile.cuh"
#include "expert_groups.cuh"

namespace {

constexpr int XR = Tile::XR, MAX_SLOTS = GROUPS_MAX_SLOTS, PLAN_HEAD = GROUPS_HEAD, PLAN_W = XR + 2;

__global__ void __launch_bounds__(256) fp4_plan_k(const int* __restrict__ ids32, const long long* __restrict__ ids64, int S, int* __restrict__ plan)
{
    expert_groups<XR>([=](int i) { return ids64 ? (int)ids64[i] : ids32[i]; }, S, plan);
}

}  // namespace
