// SPDX-License-Identifier: MIT
// The groups of a launch of routed experts: S slots (row, expert), the slots of one expert together, up to XR per group, so a block reads that expert's weights
// once for all its rows. On the device, no host sync, one block of 256 threads. int32: group count at 0, group g at GROUPS_HEAD + g * (XR + 2) = expert, slots,
// slot ids in slot order; groups in the order of their first slots. A slot of expert < 0 joins no group.
#pragma once
#include "port.cuh"

namespace {

constexpr int GROUPS_HEAD = 4, GROUPS_MAX_SLOTS = 1024;

// The search for equal ids is the only S^2 part: 8 loads in flight at once. The rest is one prefix sum over the first slots, by the warps' bit masks.
template <int XR, class Id>
__device__ __forceinline__ void expert_groups(const Id& expert_of, int S, int* __restrict__ plan)
{
    constexpr int STEP = 8, W = XR + 2;
    __shared__ int id[GROUPS_MAX_SLOTS + STEP], lead[GROUPS_MAX_SLOTS], rank[GROUPS_MAX_SLOTS], group[GROUPS_MAX_SLOTS], count[GROUPS_MAX_SLOTS];
    __shared__ int firsts[GROUPS_MAX_SLOTS / 32 + 1];
    const int tid = threadIdx.x, lane = tid & 31;
    for (int i = tid; i < S; i += 256) id[i] = expert_of(i), count[i] = 0;
    __syncthreads();
    for (int i = tid; i < S; i += 256) {
        const int mine = id[i];
        int r = 0, l = i;                                             // slots of this expert before i, and the slot that opened the group i falls in
        for (int j = 0; j < i; j += STEP) {
            int v[STEP];
            #pragma unroll
            for (int u = 0; u < STEP; u++) v[u] = id[j + u];
            #pragma unroll
            for (int u = 0; u < STEP; u++)
                if (v[u] == mine && j + u < i) {
                    if (r % XR == 0) l = j + u;
                    r++;
                }
        }
        rank[i] = mine < 0 ? 255 : r % XR;                            // 255: no group
        lead[i] = r % XR ? l : i;
    }
    __syncthreads();
    for (int base = tid - lane; base < S; base += 256) {
        const unsigned open = PORT_BALLOT(base + lane < S && rank[base + lane] == 0);
        if (lane == 0) firsts[base / 32] = __popc(open);
        if (base + lane < S) group[base + lane] = __popc(open & ((1u << lane) - 1u));
    }
    __syncthreads();
    for (int i = tid; i < S; i += 256) {                              // the groups opened in the warps before
        int g = group[i];
        for (int w = 0; w < i / 32; w++) g += firsts[w];
        rank[i] |= g << 8;
    }
    if (tid == 0) {
        int g = 0;
        for (int w = 0; w < (S + 31) / 32; w++) g += firsts[w];
        plan[0] = g;
    }
    __syncthreads();
    for (int i = tid; i < S; i += 256) {
        if (id[i] < 0) continue;
        const int l = lead[i];
        plan[GROUPS_HEAD + (rank[l] >> 8) * W + 2 + (rank[i] & 255)] = i;
        atomicAdd(&count[l], 1);
    }
    __syncthreads();
    for (int i = tid; i < S; i += 256)
        if ((rank[i] & 255) == 0) {
            int* p = plan + GROUPS_HEAD + (rank[i] >> 8) * W;
            p[0] = id[i];
            p[1] = count[i];
        }
}

}  // namespace
