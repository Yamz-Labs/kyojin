// SPDX-License-Identifier: MIT
#if defined(USE_ROCM) || defined(EXL3_PORT_DEC)

#include "exl3_dec_instances.cuh"
#include "../exl3_dec_impl.cuh"

namespace exl3dec {

void launch_gemv_r_rm12(int cb, int rpb, int kb2, bool dec1, dim3 grid,
                        const half* xp, const JobsR& jobs, float* sp, int* cp, cudaStream_t stream)
{
    if (kb2 == 16)
    {
        if (rpb <= 1)
        { auto kfn = gemv_kernel_r<16, 2, 1>; kfn<<<grid, THREADS, 0, stream>>>(xp, jobs, sp, cp); }
        else if (dec1)
        { auto kfn = gemv_kernel_r<16, 2, 2, 1>; kfn<<<grid, THREADS, 0, stream>>>(xp, jobs, sp, cp); }
        else
        { auto kfn = gemv_kernel_r<16, 2, 2>; kfn<<<grid, THREADS, 0, stream>>>(xp, jobs, sp, cp); }
        return;
    }
    if (rpb <= 1)
    {
        EXL3_DEC_DISPATCH_CB(cb, EXL3_DEC_DISPATCH_KB2(kb2,
        {
            auto kfn = gemv_kernel_r<KB2, CB, 1>; kfn<<<grid, THREADS, 0, stream>>>(xp, jobs, sp, cp);
        }));
    }
    else
    {
        EXL3_DEC_DISPATCH_CB(cb, EXL3_DEC_DISPATCH_KB2(kb2,
        {
            if (dec1)
            { auto kfn = gemv_kernel_r<KB2, CB, 2, 1>; kfn<<<grid, THREADS, 0, stream>>>(xp, jobs, sp, cp); }
            else
            { auto kfn = gemv_kernel_r<KB2, CB, 2>; kfn<<<grid, THREADS, 0, stream>>>(xp, jobs, sp, cp); }
        }));
    }
}

} // namespace exl3dec

#endif
