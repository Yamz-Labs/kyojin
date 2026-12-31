// SPDX-License-Identifier: MIT
#if defined(USE_ROCM) || defined(EXL3_PORT_DEC)

#include "exl3_dec_instances.cuh"
#include "../exl3_dec_impl.cuh"

namespace exl3dec {

// Codebook + K dispatch for the routed-MoE launches. Not EXL3_DEC_DISPATCH_CB(EXL3_DEC_DISPATCH_
// KB2(...)): the comma in the kernel's own <KB2, CB> template argument list would split the outer
// macro's arguments, so each launch gets a small template helper instead.
template <int CB>
inline void launch_moe_gu(int kb2, const half* xp, const MoeArgs& a, int kbs_h, cudaStream_t stream)
{
    dim3 grid(((a.I + STRIP - 1) / STRIP) * kbs_h, a.topk, a.gated ? 2 : 1);
    switch (kb2)
    {
        case 4:  moe_gu_kernel<4, CB><<<grid, THREADS, 0, stream>>>(xp, a, kbs_h); break;
        case 3:  moe_gu_kernel<3, CB><<<grid, THREADS, 0, stream>>>(xp, a, kbs_h); break;
        case 5:  moe_gu_kernel<5, CB><<<grid, THREADS, 0, stream>>>(xp, a, kbs_h); break;
        case 6:  moe_gu_kernel<6, CB><<<grid, THREADS, 0, stream>>>(xp, a, kbs_h); break;
        case 7:  moe_gu_kernel<7, CB><<<grid, THREADS, 0, stream>>>(xp, a, kbs_h); break;
        case 8:  moe_gu_kernel<8, CB><<<grid, THREADS, 0, stream>>>(xp, a, kbs_h); break;
        case 10: moe_gu_kernel<10, CB><<<grid, THREADS, 0, stream>>>(xp, a, kbs_h); break;
        case 12: moe_gu_kernel<12, CB><<<grid, THREADS, 0, stream>>>(xp, a, kbs_h); break;
        default: TORCH_CHECK(false, "exl3_dec_moe: unsupported K*2 ", kb2);
    }
}

template <int CB>
inline void launch_moe_down(int kb2, const MoeArgs& a, int kbs_i, cudaStream_t stream)
{
    dim3 grid((a.H / STRIP) * kbs_i, a.topk, 1);
    switch (kb2)
    {
        case 4:  moe_down_kernel<4, CB><<<grid, THREADS, 0, stream>>>(a, kbs_i); break;
        case 3:  moe_down_kernel<3, CB><<<grid, THREADS, 0, stream>>>(a, kbs_i); break;
        case 5:  moe_down_kernel<5, CB><<<grid, THREADS, 0, stream>>>(a, kbs_i); break;
        case 6:  moe_down_kernel<6, CB><<<grid, THREADS, 0, stream>>>(a, kbs_i); break;
        case 7:  moe_down_kernel<7, CB><<<grid, THREADS, 0, stream>>>(a, kbs_i); break;
        case 8:  moe_down_kernel<8, CB><<<grid, THREADS, 0, stream>>>(a, kbs_i); break;
        case 10: moe_down_kernel<10, CB><<<grid, THREADS, 0, stream>>>(a, kbs_i); break;
        case 12: moe_down_kernel<12, CB><<<grid, THREADS, 0, stream>>>(a, kbs_i); break;
        default: TORCH_CHECK(false, "exl3_dec_moe: unsupported K*2 ", kb2);
    }
}

// Folded shared expert (decB8): grid.y = topk + 1, slot 0 = shared. Instantiated for the routed
// K2 / K2.5 / K3 / K4 experts with a K4 shared expert (GLM-5.3 td205), the pairs that exist today; the
// host falls back to the unfolded path (Python eligibility) for anything else.
template <int CB, int CBS, int RS>
inline void launch_moe_gu_sh(int kb2, int kb2s, const half* xp, const MoeArgs& a, int kbs_h, cudaStream_t stream)
{
    dim3 grid((a.I / STRIP) * kbs_h, a.topk + 1, 2);
    TORCH_CHECK(kb2s == 8, "exl3_dec_moe_shared: unsupported shared K*2 ", kb2s);
    switch (kb2)
    {
        case 4:  moe_gu_kernel<4, CB, 8, CBS, RS><<<grid, THREADS, 0, stream>>>(xp, a, kbs_h); break;
        case 5:  moe_gu_kernel<5, CB, 8, CBS, RS><<<grid, THREADS, 0, stream>>>(xp, a, kbs_h); break;
        case 6:  moe_gu_kernel<6, CB, 8, CBS, RS><<<grid, THREADS, 0, stream>>>(xp, a, kbs_h); break;
        case 8:  moe_gu_kernel<8, CB, 8, CBS, RS><<<grid, THREADS, 0, stream>>>(xp, a, kbs_h); break;
        default: TORCH_CHECK(false, "exl3_dec_moe_shared: unsupported K*2 ", kb2);
    }
}

template <int CB, int CBS, int RS>
inline void launch_moe_down_sh(int kb2, int kb2s, const MoeArgs& a, int kbs_i, cudaStream_t stream)
{
    dim3 grid((a.H / STRIP) * kbs_i, a.topk + 1, 1);
    TORCH_CHECK(kb2s == 8, "exl3_dec_moe_shared: unsupported shared K*2 ", kb2s);
    switch (kb2)
    {
        case 4:  moe_down_kernel<4, CB, 8, CBS, RS><<<grid, THREADS, 0, stream>>>(a, kbs_i); break;
        case 5:  moe_down_kernel<5, CB, 8, CBS, RS><<<grid, THREADS, 0, stream>>>(a, kbs_i); break;
        case 6:  moe_down_kernel<6, CB, 8, CBS, RS><<<grid, THREADS, 0, stream>>>(a, kbs_i); break;
        case 8:  moe_down_kernel<8, CB, 8, CBS, RS><<<grid, THREADS, 0, stream>>>(a, kbs_i); break;
        default: TORCH_CHECK(false, "exl3_dec_moe_shared: unsupported K*2 ", kb2);
    }
}

template <int CB, int CBS>
inline void launch_moe_sh(int kb2_gu, int kb2_d, int kb2s_gu, int kb2s_d, const half* xp, const MoeArgs& a,
                          int kbs_h, int kbs_i, int rs, cudaStream_t stream)
{
    if (rs == 1)
    {
        launch_moe_gu_sh<CB, CBS, 1>(kb2_gu, kb2s_gu, xp, a, kbs_h, stream);
        launch_moe_down_sh<CB, CBS, 1>(kb2_d, kb2s_d, a, kbs_i, stream);
    }
    else
    {
        launch_moe_gu_sh<CB, CBS, 0>(kb2_gu, kb2s_gu, xp, a, kbs_h, stream);
        launch_moe_down_sh<CB, CBS, 0>(kb2_d, kb2s_d, a, kbs_i, stream);
    }
}

void launch_moe_gu_all(int cb, int kb2, const half* xp, const MoeArgs& a, int kbs_h, cudaStream_t stream)
{
    EXL3_DEC_DISPATCH_CB(cb, launch_moe_gu<CB>(kb2, xp, a, kbs_h, stream));
}

void launch_moe_down_all(int cb, int kb2, const MoeArgs& a, int kbs_i, cudaStream_t stream)
{
    EXL3_DEC_DISPATCH_CB(cb, launch_moe_down<CB>(kb2, a, kbs_i, stream));
}

void launch_moe_sh_all(int cb, int cbs, int kb2_gu, int kb2_d, int kb2s_gu, int kb2s_d,
                       const half* xp, const MoeArgs& a, int kbs_h, int kbs_i, int rs, cudaStream_t stream)
{
    if (cb == 1 && cbs == 1)
        launch_moe_sh<1, 1>(kb2_gu, kb2_d, kb2s_gu, kb2s_d, xp, a, kbs_h, kbs_i, rs, stream);
    else if (cb == 3 && cbs == 2)
        launch_moe_sh<3, 2>(kb2_gu, kb2_d, kb2s_gu, kb2s_d, xp, a, kbs_h, kbs_i, rs, stream);
    else if (cb == 2 && cbs == 2)
        launch_moe_sh<2, 2>(kb2_gu, kb2_d, kb2s_gu, kb2s_d, xp, a, kbs_h, kbs_i, rs, stream);
    else
        TORCH_CHECK(false, "exl3_dec_moe_shared: unsupported codebook pair ", cb, "/", cbs);
}

} // namespace exl3dec

#endif
