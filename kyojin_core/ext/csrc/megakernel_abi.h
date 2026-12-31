/* Moonshot A: Common Decode Megakernel Binary ABI (64 bytes / task).
 * Shared across CUDA, HIP (ROCm), and Metal (MLX) backend megakernel runners.
 * Must match kyojin_core/megakernel/ir.py TASK_STRUCT_FMT byte-for-byte.
 */
#pragma once

#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

enum MKOpCode {
    MK_OP_NOP            = 0,
    MK_OP_RMSNORM        = 1,
    MK_OP_LINEAR         = 2,
    MK_OP_ADD            = 3,
    MK_OP_SIGMOID_GATE   = 4,
    MK_OP_ROPE           = 5,
    MK_OP_ATTN_DECODE    = 6,
    MK_OP_GDN_STEP       = 7,
    MK_OP_SHORT_CONV     = 8,
    MK_OP_MOE_ROUTE      = 9,
    MK_OP_MOE_EXPERTS    = 10,
    MK_OP_DENSE_MLP      = 11,
    MK_OP_HC_MIX         = 12,
    MK_OP_SPLIT_GATE     = 13,
    MK_OP_HEAD_NORM_CLIP = 14,
    MK_OP_REL_BIAS_TABLE = 15,
    MK_OP_POS_SCALE      = 16,
    MK_OP_HOST_BARRIER   = 255
};

enum MKFlagBits {
    MK_FLAG_NONE              = 0,
    MK_FLAG_FUSE_RESIDUAL_ADD = 1u << 0,
    MK_FLAG_FP32_OUT          = 1u << 1,
    MK_FLAG_SPLIT_K           = 1u << 2,
    MK_FLAG_HAS_BIAS          = 1u << 3,
    MK_FLAG_HAS_SCALE         = 1u << 4,
    MK_FLAG_IS_LM_HEAD        = 1u << 5,
    MK_FLAG_GROUPED_LINEAR    = 1u << 6
};

enum MKWeightFormat {
    MK_FMT_UNKNOWN      = 0,
    MK_FMT_FP16         = 1,
    MK_FMT_BF16         = 2,
    MK_FMT_FP32         = 3,
    MK_FMT_EXL3_TRELLIS = 4,
    MK_FMT_GGUF_Q8_0    = 5,
    MK_FMT_GGUF_KQUANT  = 6,
    MK_FMT_MXFP4        = 7,
    MK_FMT_NVFP4        = 8,
    MK_FMT_INT8_GROUP   = 9
};

/* 64-byte cache-line-aligned decode task descriptor (zero padding). */
typedef struct __attribute__((aligned(16))) MKTaskDesc {
    uint32_t task_id;       /* offset  0 */
    uint16_t op;            /* offset  4 (MKOpCode) */
    uint16_t flags;         /* offset  6 (MKFlagBits) */
    uint16_t weight_fmt;    /* offset  8 (MKWeightFormat) */
    uint16_t grid_tiles;    /* offset 10 (number of CTA/workgroup tiles) */
    int32_t  dep0_slot;     /* offset 12 (-1 = no wait) */
    uint32_t dep0_target;   /* offset 16 (expected barrier counter value) */
    int32_t  dep1_slot;     /* offset 20 (-1 = no second wait) */
    uint32_t dep1_target;   /* offset 24 (expected second barrier value) */
    int32_t  signal_slot;   /* offset 28 (-1 = no signal) */
    int16_t  in0_slot;      /* offset 32 (-1 = unused) */
    int16_t  in1_slot;      /* offset 34 (-1 = unused) */
    int16_t  out0_slot;     /* offset 36 (-1 = unused) */
    int16_t  out1_slot;     /* offset 38 (-1 = unused) */
    uint32_t weight_idx;    /* offset 40 (0xFFFFFFFF = none) */
    uint32_t state_idx;     /* offset 44 (0xFFFFFFFF = none) */
    uint32_t aux0;          /* offset 48 */
    uint32_t aux1;          /* offset 52 */
    uint32_t aux2;          /* offset 56 */
    uint32_t aux3;          /* offset 60 */
} MKTaskDesc;

#if defined(__cplusplus)
static_assert(sizeof(MKTaskDesc) == 64, "MKTaskDesc ABI must be exactly 64 bytes");
#endif

#ifdef __cplusplus
}
#endif

/* Shared CUDA / HIP persistent CTA barrier helpers (acquire-wait / release-signal). */
#if defined(__CUDACC__) || defined(__HIPCC__)
__device__ __forceinline__ void mk_wait_barrier(volatile uint32_t* barriers, int32_t slot, uint32_t target) {
    if (slot < 0) return;
    if (threadIdx.x == 0) {
#if defined(__HIP_PLATFORM_AMD__) || defined(USE_ROCM)
        while (__hip_atomic_load(&barriers[slot], __ATOMIC_ACQUIRE, __HIP_MEMORY_SCOPE_AGENT) < target) {
            __builtin_amdgcn_s_sleep(1);
        }
#else
        uint32_t val;
        do {
            asm volatile("ld.acquire.gpu.global.u32 %0, [%1];" : "=r"(val) : "l"(&barriers[slot]));
        } while (val < target);
#endif
    }
    __syncthreads();
}

__device__ __forceinline__ void mk_signal_barrier(uint32_t* barriers, int32_t slot) {
    if (slot < 0) return;
    __syncthreads();
    if (threadIdx.x == 0) {
#if defined(__HIP_PLATFORM_AMD__) || defined(USE_ROCM)
        __hip_atomic_fetch_add(&barriers[slot], 1u, __ATOMIC_RELEASE, __HIP_MEMORY_SCOPE_AGENT);
#else
        uint32_t old;
        asm volatile("atom.release.gpu.global.add.u32 %0, [%1], 1;" : "=r"(old) : "l"(&barriers[slot]));
#endif
    }
}
#endif
