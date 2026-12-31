// SPDX-License-Identifier: MIT
#if defined(USE_ROCM) || defined(EXL3_PORT_DEC)

#include "exl3_dec_instances.cuh"
#include "../exl3_dec_impl.cuh"

namespace exl3dec {

void launch_moe_down_r_lo(int cb, int rm, int kb2, const MoeArgsR& a, int kbs_i, int ctr_b_off, cudaStream_t stream)
{
    switch (rm)
    {
        case 1: EXL3_DEC_DISPATCH_CB(cb, launch_moe_down_r<CB, 1>(kb2, a, kbs_i, ctr_b_off, stream)); break;
        case 2: EXL3_DEC_DISPATCH_CB(cb, launch_moe_down_r<CB, 2>(kb2, a, kbs_i, ctr_b_off, stream)); break;
        default: TORCH_CHECK(false, "exl3_dec_moe_union: unsupported RM ", rm);
    }
}

} // namespace exl3dec

#endif
