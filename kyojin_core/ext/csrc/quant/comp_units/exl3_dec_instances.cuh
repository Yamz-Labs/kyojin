// SPDX-License-Identifier: MIT
#pragma once

// Out-of-line template kernel launchers for exl3_dec, split across compilation units under
// quant/comp_units/exl3_dec_*.cu so the ~600 fully unrolled decode instantiations compile in parallel.

#if defined(USE_ROCM) || defined(EXL3_PORT_DEC)

#include <cuda_runtime.h>
#include <cuda_fp16.h>

namespace exl3dec {

struct MoeArgs;
struct MoeArgsR;
struct JobsR;

// quant/comp_units/exl3_dec_moe.cu
void launch_moe_gu_all(int cb, int kb2, const half* xp, const MoeArgs& a, int kbs_h, cudaStream_t stream);
void launch_moe_down_all(int cb, int kb2, const MoeArgs& a, int kbs_i, cudaStream_t stream);
void launch_moe_sh_all(int cb, int cbs, int kb2_gu, int kb2_d, int kb2s_gu, int kb2s_d,
                       const half* xp, const MoeArgs& a, int kbs_h, int kbs_i, int rs, cudaStream_t stream);

// quant/comp_units/exl3_dec_gemv_r_12.cu
void launch_gemv_r_rm12(int cb, int rpb, int kb2, bool dec1, dim3 grid,
                        const half* xp, const JobsR& jobs, float* sp, int* cp, cudaStream_t stream);

// quant/comp_units/exl3_dec_gemv_r_46.cu
void launch_gemv_r_rm46(int cb, int kb2, bool rm6, bool dec1, dim3 grid,
                        const half* xp, const JobsR& jobs, float* sp, int* cp, cudaStream_t stream);

// quant/comp_units/exl3_dec_gemv_r_8.cu
void launch_gemv_r_rm8(int cb, int kb2, bool wide8, bool dec1, dim3 grid,
                       const half* xp, const JobsR& jobs, float* sp, int* cp, cudaStream_t stream);

// quant/comp_units/exl3_dec_moe_r_gu_lo.cu
void launch_moe_gu_r_lo(int cb, int rm, int kb2, const MoeArgsR& a, int kbs_h, cudaStream_t stream);

// quant/comp_units/exl3_dec_moe_r_gu_hi.cu
void launch_moe_gu_r_hi(int cb, int rm, int kb2, const MoeArgsR& a, int kbs_h, cudaStream_t stream);

// quant/comp_units/exl3_dec_moe_r_down_lo.cu
void launch_moe_down_r_lo(int cb, int rm, int kb2, const MoeArgsR& a, int kbs_i, int ctr_b_off, cudaStream_t stream);

// quant/comp_units/exl3_dec_moe_r_down_hi.cu
void launch_moe_down_r_hi(int cb, int rm, int kb2, const MoeArgsR& a, int kbs_i, int ctr_b_off, cudaStream_t stream);

} // namespace exl3dec

#endif
