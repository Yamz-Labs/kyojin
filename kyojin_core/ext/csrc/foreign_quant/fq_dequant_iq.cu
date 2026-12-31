// SPDX-License-Identifier: MIT
// Unified CUDA/HIP dequant-to-fp16 kernels for GGUF IQ-quants (IQ2_XS, IQ2_S,
// IQ3_XXS, IQ3_S, IQ1_M, IQ4_NL, grouped IQ2_XXS) and Q2_K.
// Bit-exact op order vs kyojin_core/weights/ggml_dequant.py (explicit __fmul_rn /
// __fadd_rn / __fsub_rn, no FMA contraction, single __float2half_rn).
// Portable single-source: no PTX, no wave-size assumptions, chunked at 65535 rows.
#include <cuda_fp16.h>
#include <torch/extension.h>
#include <c10/cuda/CUDAGuard.h>
#include <ATen/cuda/CUDAContext.h>
#include "../util.h"
#include "fq_gemv_iq.cuh"
#include "fq_api.h"

namespace {

static const int64_t FQ_DQ_IQ_MAX_ROWS = 65535;

// Q2_K: 84 B / 256 weights
__global__ void fq_dq_q2_k_kernel(const uint8_t* __restrict__ packed_, __half* __restrict__ out_,
                                  int64_t kb, const int64_t* __restrict__ ptrs, int64_t out_stride)
{
    const uint8_t* packed = ptrs ? reinterpret_cast<const uint8_t*>(ptrs[blockIdx.z]) : packed_;
    __half* out = out_ + (int64_t)blockIdx.z * out_stride;
    int b = blockIdx.x;
    int n = blockIdx.y;
    int e = threadIdx.x;
    const uint8_t* blk = packed + ((int64_t)n * kb + b) * FQ_Q2_K_BYTES;
    __half dh, dmh;
    memcpy(&dh, blk + 80, 2);
    memcpy(&dmh, blk + 82, 2);
    float d = __half2float(dh);
    float dmin = __half2float(dmh);
    int nh = e >> 7;
    int j = (e >> 5) & 3;
    int l = e & 31;
    uint8_t scb = blk[e >> 4];
    int sc = (int)(scb & 0xFu);
    int m = (int)(scb >> 4);
    int q = (blk[16 + 32 * nh + l] >> (2 * j)) & 3;
    float d1 = __fmul_rn(d, (float)sc);
    float m1 = __fmul_rn(dmin, (float)m);
    float v = __fsub_rn(__fmul_rn(d1, (float)q), m1);
    out[((int64_t)n * kb + b) * FQ_Q2_K_GROUP + e] = __float2half_rn(v);
}

// IQ2_XS: 74 B / 256 weights
__global__ void fq_dq_iq2_xs_kernel(const uint8_t* __restrict__ packed_, __half* __restrict__ out_,
                                    int64_t kb, const int64_t* __restrict__ ptrs, int64_t out_stride)
{
    const uint8_t* packed = ptrs ? reinterpret_cast<const uint8_t*>(ptrs[blockIdx.z]) : packed_;
    __half* out = out_ + (int64_t)blockIdx.z * out_stride;
    int b = blockIdx.x;
    int n = blockIdx.y;
    int e = threadIdx.x;
    const uint8_t* blk = packed + ((int64_t)n * kb + b) * FQ_IQ2_XS_BYTES;
    __half dh;
    memcpy(&dh, blk, 2);
    float d = __half2float(dh);
    int ib = e >> 5;
    int l = (e >> 3) & 3;
    int lane = e & 7;
    uint16_t q16;
    memcpy(&q16, blk + 2 + 8 * ib + 2 * l, 2);
    uint8_t scb = blk[66 + ib];
    float sl = (float)((l < 2) ? (scb & 0xFu) : (scb >> 4));
    float db = __fmul_rn(__fmul_rn(d, __fadd_rn(0.5f, sl)), 0.25f);
    uint64_t grid = FQ_IQ2XS_GRID[q16 & 511u];
    float mag = (float)((grid >> (8 * lane)) & 0xFFu);
    uint32_t s4 = fq_unpack_ksigns((uint8_t)(q16 >> 9));
    float sgn = (s4 & (0x01010101u << lane)) ? -1.0f : 1.0f;
    float v = __fmul_rn(__fmul_rn(db, mag), sgn);
    out[((int64_t)n * kb + b) * FQ_IQ2_XS_GROUP + e] = __float2half_rn(v);
}

// IQ2_S: 82 B / 256 weights
__global__ void fq_dq_iq2_s_kernel(const uint8_t* __restrict__ packed_, __half* __restrict__ out_,
                                   int64_t kb, const int64_t* __restrict__ ptrs, int64_t out_stride)
{
    const uint8_t* packed = ptrs ? reinterpret_cast<const uint8_t*>(ptrs[blockIdx.z]) : packed_;
    __half* out = out_ + (int64_t)blockIdx.z * out_stride;
    int b = blockIdx.x;
    int n = blockIdx.y;
    int e = threadIdx.x;
    const uint8_t* blk = packed + ((int64_t)n * kb + b) * FQ_IQ2_S_BYTES;
    __half dh;
    memcpy(&dh, blk, 2);
    float d = __half2float(dh);
    int ib = e >> 5;
    int l = (e >> 3) & 3;
    int lane = e & 7;
    uint32_t qh = (uint32_t)blk[66 + ib];
    uint32_t gi = (uint32_t)blk[2 + 4 * ib + l] | ((qh << (8 - 2 * l)) & 0x300u);
    uint8_t sg = blk[34 + 4 * ib + l];
    uint8_t scb = blk[74 + ib];
    float sl = (float)((l < 2) ? (scb & 0xFu) : (scb >> 4));
    float db = __fmul_rn(__fmul_rn(d, __fadd_rn(0.5f, sl)), 0.25f);
    uint64_t grid = FQ_IQ2S_GRID[gi];
    float mag = (float)((grid >> (8 * lane)) & 0xFFu);
    float sgn = (sg & (1u << lane)) ? -1.0f : 1.0f;
    float v = __fmul_rn(__fmul_rn(db, mag), sgn);
    out[((int64_t)n * kb + b) * FQ_IQ2_S_GROUP + e] = __float2half_rn(v);
}

// IQ3_XXS: 98 B / 256 weights
__global__ void fq_dq_iq3_xxs_kernel(const uint8_t* __restrict__ packed_, __half* __restrict__ out_,
                                     int64_t kb, const int64_t* __restrict__ ptrs, int64_t out_stride)
{
    const uint8_t* packed = ptrs ? reinterpret_cast<const uint8_t*>(ptrs[blockIdx.z]) : packed_;
    __half* out = out_ + (int64_t)blockIdx.z * out_stride;
    int b = blockIdx.x;
    int n = blockIdx.y;
    int e = threadIdx.x;
    const uint8_t* blk = packed + ((int64_t)n * kb + b) * FQ_IQ3_XXS_BYTES;
    __half dh;
    memcpy(&dh, blk, 2);
    float d = __half2float(dh);
    int ib = e >> 5;
    int l = (e >> 3) & 3;
    int lane = e & 7;
    uint32_t sas = fq_ld32_a2(blk + 66 + 4 * ib);
    float db = __fmul_rn(__fmul_rn(d, __fadd_rn(0.5f, (float)(sas >> 28))), 0.5f);
    uint8_t qidx = blk[2 + 8 * ib + 2 * l + (lane >> 2)];
    uint32_t gw = FQ_IQ3XXS_GRID[qidx];
    float mag = (float)((gw >> (8 * (lane & 3))) & 0xFFu);
    uint32_t s4 = fq_unpack_ksigns((uint8_t)((sas >> (7 * l)) & 127u));
    float sgn = (s4 & (0x01010101u << lane)) ? -1.0f : 1.0f;
    float v = __fmul_rn(__fmul_rn(db, mag), sgn);
    out[((int64_t)n * kb + b) * FQ_IQ3_XXS_GROUP + e] = __float2half_rn(v);
}

// IQ3_S: 110 B / 256 weights
__global__ void fq_dq_iq3_s_kernel(const uint8_t* __restrict__ packed_, __half* __restrict__ out_,
                                   int64_t kb, const int64_t* __restrict__ ptrs, int64_t out_stride)
{
    const uint8_t* packed = ptrs ? reinterpret_cast<const uint8_t*>(ptrs[blockIdx.z]) : packed_;
    __half* out = out_ + (int64_t)blockIdx.z * out_stride;
    int b = blockIdx.x;
    int n = blockIdx.y;
    int e = threadIdx.x;
    const uint8_t* blk = packed + ((int64_t)n * kb + b) * FQ_IQ3_S_BYTES;
    __half dh;
    memcpy(&dh, blk, 2);
    float d = __half2float(dh);
    int ib = e >> 5;
    int l = (e >> 3) & 3;
    int lane = e & 7;
    int half4 = lane >> 2;
    uint32_t qh = (uint32_t)blk[66 + ib];
    uint32_t gi = (uint32_t)blk[2 + 8 * ib + 2 * l + half4] | ((qh << (8 - (2 * l + half4))) & 256u);
    uint32_t gw = FQ_IQ3S_GRID[gi];
    float mag = (float)((gw >> (8 * (lane & 3))) & 0xFFu);
    uint8_t sg = blk[74 + 4 * ib + l];
    float sgn = (sg & (1u << lane)) ? -1.0f : 1.0f;
    uint8_t scb = blk[106 + (ib >> 1)];
    int ls = 1 + 2 * (int)((ib & 1) ? (scb >> 4) : (scb & 0xFu));
    float db = __fmul_rn(d, (float)ls);
    float v = __fmul_rn(__fmul_rn(db, mag), sgn);
    out[((int64_t)n * kb + b) * FQ_IQ3_S_GROUP + e] = __float2half_rn(v);
}

// IQ1_M: 56 B / 256 weights
__global__ void fq_dq_iq1_m_kernel(const uint8_t* __restrict__ packed_, __half* __restrict__ out_,
                                   int64_t kb, const int64_t* __restrict__ ptrs, int64_t out_stride)
{
    const uint8_t* packed = ptrs ? reinterpret_cast<const uint8_t*>(ptrs[blockIdx.z]) : packed_;
    __half* out = out_ + (int64_t)blockIdx.z * out_stride;
    int b = blockIdx.x;
    int n = blockIdx.y;
    int e = threadIdx.x;
    const uint8_t* blk = packed + ((int64_t)n * kb + b) * FQ_IQ1_M_BYTES;
    const uint16_t* sc = reinterpret_cast<const uint16_t*>(blk + 48);
    uint16_t u16_d = (uint16_t)((sc[0] >> 12) | ((sc[1] >> 8) & 0x00F0u) | ((sc[2] >> 4) & 0x0F00u) | (sc[3] & 0xF000u));
    float dm = __half2float(__ushort_as_half(u16_d));
    int ib = e >> 5;
    int l = (e >> 3) & 3;
    int lane = e & 7;
    uint16_t scb = sc[ib >> 1];
    int lsh = 6 * (ib & 1) + (l >= 2 ? 3 : 0);
    int ls = 2 * (int)((scb >> lsh) & 7u) + 1;
    float dl = __fmul_rn(dm, (float)ls);
    uint32_t hb = (uint32_t)blk[32 + 2 * ib + (l >> 1)];
    uint32_t gi = (uint32_t)blk[4 * ib + l] | ((hb << ((l & 1) ? 4 : 8)) & 0x700u);
    uint64_t gw = FQ_IQ1M_GRID[gi];
    int8_t g8 = (int8_t)((gw >> (8 * lane)) & 0xFFu);
    float delta = (hb & ((l & 1) ? 0x80u : 0x08u)) ? -0.125f : 0.125f;
    float v = __fmul_rn(dl, __fadd_rn((float)g8, delta));
    out[((int64_t)n * kb + b) * FQ_IQ1_M_GROUP + e] = __float2half_rn(v);
}

// IQ2_XXS grouped variant (66 B / 256 weights) for fq_dequant_kq_grouped
__global__ void fq_dq_iq2_xxs_grp_kernel(const uint8_t* __restrict__ packed_, __half* __restrict__ out_,
                                         int64_t kb, const int64_t* __restrict__ ptrs, int64_t out_stride)
{
    const uint8_t* packed = ptrs ? reinterpret_cast<const uint8_t*>(ptrs[blockIdx.z]) : packed_;
    __half* out = out_ + (int64_t)blockIdx.z * out_stride;
    int b = blockIdx.x;
    int n = blockIdx.y;
    int e = threadIdx.x;
    const uint8_t* blk = packed + ((int64_t)n * kb + b) * FQ_IQ2_XXS_BYTES;
    __half dh;
    memcpy(&dh, blk, 2);
    float d = __half2float(dh);
    int ib = e >> 5;
    int l = (e >> 3) & 3;
    int lane = e & 7;
    uint32_t a0 = fq_ld32_a2(blk + 2 + 8 * ib);
    uint32_t a1 = fq_ld32_a2(blk + 2 + 8 * ib + 4);
    float db = __fmul_rn(__fmul_rn(d, __fadd_rn(0.5f, (float)(a1 >> 28))), 0.25f);
    uint64_t grid = FQ_IQ2XXS_GRID[(a0 >> (8 * l)) & 0xFFu];
    float mag = (float)((grid >> (8 * lane)) & 0xFFu);
    uint32_t s4 = fq_unpack_ksigns((uint8_t)((a1 >> (7 * l)) & 127u));
    float sgn = (s4 & (0x01010101u << lane)) ? -1.0f : 1.0f;
    float v = __fmul_rn(__fmul_rn(db, mag), sgn);
    out[((int64_t)n * kb + b) * FQ_IQ2_XXS_GROUP + e] = __float2half_rn(v);
}

// IQ4_NL: 18 B / 32 weights (8 blocks = 256 threads per block; K multiple of 32)
__global__ void fq_dq_iq4_nl_kernel(const uint8_t* __restrict__ packed_, __half* __restrict__ out_,
                                    int64_t kb, const int64_t* __restrict__ ptrs, int64_t out_stride)
{
    const uint8_t* packed = ptrs ? reinterpret_cast<const uint8_t*>(ptrs[blockIdx.z]) : packed_;
    __half* out = out_ + (int64_t)blockIdx.z * out_stride;
    int64_t b = (int64_t)blockIdx.x * 8 + (threadIdx.x >> 5);
    int j = threadIdx.x & 31;
    if (b >= kb) return;
    int n = blockIdx.y;
    const uint8_t* blk = packed + ((int64_t)n * kb + b) * FQ_IQ4_NL_BYTES;
    __half dh;
    memcpy(&dh, blk, 2);
    float d = __half2float(dh);
    uint8_t q = blk[2 + (j & 15)];
    int nib = (j & 16) ? (q >> 4) : (q & 0xF);
    float v = __fmul_rn((float)FQ_KVALUES_IQ4NL[nib], d);
    out[((int64_t)n * kb + b) * FQ_IQ4_NL_GROUP + j] = __float2half_rn(v);
}

static bool fq_dq_iq_check(torch::Tensor& packed, torch::Tensor& out, int64_t block_bytes, int64_t block_group,
                           int64_t& n, int64_t& kb)
{
    TORCH_CHECK_DTYPE(packed, kByte);
    TORCH_CHECK_DTYPE(out, kHalf);
    TORCH_CHECK(packed.is_cuda() && out.is_cuda(), "tensors must be CUDA");
    TORCH_CHECK(packed.is_contiguous() && out.is_contiguous(), "tensors must be contiguous");
    TORCH_CHECK(packed.dim() == 2 || packed.dim() == 3, "packed must be [N, Kb*bb] or [N, Kb, bb]");
    TORCH_CHECK_DIM(out, 2);
    n = packed.size(0);
    if (packed.dim() == 3)
    {
        TORCH_CHECK_SIZE(packed, 2, block_bytes);
        kb = packed.size(1);
    }
    else
    {
        TORCH_CHECK(packed.size(1) % block_bytes == 0, "packed row bytes must be a multiple of the block size");
        kb = packed.size(1) / block_bytes;
    }
    TORCH_CHECK(out.size(0) == n && out.size(1) == kb * block_group, "out shape mismatch");
    return n > 0 && kb > 0;
}

template <int FMT, int64_t BB, int64_t GRP>
static void fq_dq_iq_launch(torch::Tensor packed, torch::Tensor out)
{
    int64_t n, kb;
    if (!fq_dq_iq_check(packed, out, BB, GRP, n, kb)) return;
    at::cuda::CUDAGuard guard(packed.device());
    auto stream = at::cuda::getCurrentCUDAStream().stream();
    const uint8_t* p = packed.data_ptr<uint8_t>();
    __half* o = reinterpret_cast<__half*>(out.data_ptr<at::Half>());
    unsigned gx = (GRP == 32) ? (unsigned)CEIL_DIVIDE(kb, 8) : (unsigned)kb;
    for (int64_t n0 = 0; n0 < n; n0 += FQ_DQ_IQ_MAX_ROWS)
    {
        int64_t nc = (n - n0 < FQ_DQ_IQ_MAX_ROWS) ? n - n0 : FQ_DQ_IQ_MAX_ROWS;
        dim3 grid(gx, (unsigned)nc);
        const uint8_t* ps = p + n0 * kb * BB;
        __half* os = o + n0 * kb * GRP;
        if constexpr (FMT == 5)       { fq_dq_q2_k_kernel<<<grid, 256, 0, stream>>>(ps, os, kb, nullptr, 0); }
        else if constexpr (FMT == 6)  { fq_dq_iq2_xs_kernel<<<grid, 256, 0, stream>>>(ps, os, kb, nullptr, 0); }
        else if constexpr (FMT == 7)  { fq_dq_iq2_s_kernel<<<grid, 256, 0, stream>>>(ps, os, kb, nullptr, 0); }
        else if constexpr (FMT == 8)  { fq_dq_iq3_xxs_kernel<<<grid, 256, 0, stream>>>(ps, os, kb, nullptr, 0); }
        else if constexpr (FMT == 9)  { fq_dq_iq3_s_kernel<<<grid, 256, 0, stream>>>(ps, os, kb, nullptr, 0); }
        else if constexpr (FMT == 10) { fq_dq_iq1_m_kernel<<<grid, 256, 0, stream>>>(ps, os, kb, nullptr, 0); }
        else                          { fq_dq_iq4_nl_kernel<<<grid, 256, 0, stream>>>(ps, os, kb, nullptr, 0); }
    }
}

}  // namespace

void fq_dequant_q2_k(torch::Tensor packed, torch::Tensor out)    { fq_dq_iq_launch<5,  FQ_Q2_K_BYTES,    FQ_Q2_K_GROUP>(packed, out); }
void fq_dequant_iq2_xs(torch::Tensor packed, torch::Tensor out)  { fq_dq_iq_launch<6,  FQ_IQ2_XS_BYTES,  FQ_IQ2_XS_GROUP>(packed, out); }
void fq_dequant_iq2_s(torch::Tensor packed, torch::Tensor out)   { fq_dq_iq_launch<7,  FQ_IQ2_S_BYTES,   FQ_IQ2_S_GROUP>(packed, out); }
void fq_dequant_iq3_xxs(torch::Tensor packed, torch::Tensor out) { fq_dq_iq_launch<8,  FQ_IQ3_XXS_BYTES, FQ_IQ3_XXS_GROUP>(packed, out); }
void fq_dequant_iq3_s(torch::Tensor packed, torch::Tensor out)   { fq_dq_iq_launch<9,  FQ_IQ3_S_BYTES,   FQ_IQ3_S_GROUP>(packed, out); }
void fq_dequant_iq1_m(torch::Tensor packed, torch::Tensor out)   { fq_dq_iq_launch<10, FQ_IQ1_M_BYTES,   FQ_IQ1_M_GROUP>(packed, out); }
void fq_dequant_iq4_nl(torch::Tensor packed, torch::Tensor out)  { fq_dq_iq_launch<12, FQ_IQ4_NL_BYTES,  FQ_IQ4_NL_GROUP>(packed, out); }

void fq_dequant_iq_grouped(torch::Tensor ptrs, torch::Tensor out, int64_t e0, int64_t ec, int64_t n, int64_t k, int64_t fmt)
{
    TORCH_CHECK(ptrs.is_cuda() && ptrs.dtype() == torch::kInt64 && out.is_cuda() && out.dtype() == torch::kHalf, "bad args");
    const int64_t grp = (fmt == 12) ? 32 : 256;
    TORCH_CHECK(k % grp == 0 && n <= FQ_DQ_IQ_MAX_ROWS && ec <= 65535 && out.numel() >= ec * n * k, "bad shape");
    at::cuda::CUDAGuard guard(ptrs.device());
    auto stream = at::cuda::getCurrentCUDAStream().stream();
    const int64_t* pp = ptrs.data_ptr<int64_t>() + e0;
    __half* o = reinterpret_cast<__half*>(out.data_ptr<at::Half>());
    int64_t kb = k / grp;
    unsigned gx = (fmt == 12) ? (unsigned)CEIL_DIVIDE(kb, 8) : (unsigned)kb;
    dim3 grid(gx, (unsigned)n, (unsigned)ec);
    switch (fmt)
    {
        case 5:  fq_dq_q2_k_kernel<<<grid, 256, 0, stream>>>(nullptr, o, kb, pp, n * k); break;
        case 6:  fq_dq_iq2_xs_kernel<<<grid, 256, 0, stream>>>(nullptr, o, kb, pp, n * k); break;
        case 7:  fq_dq_iq2_s_kernel<<<grid, 256, 0, stream>>>(nullptr, o, kb, pp, n * k); break;
        case 8:  fq_dq_iq3_xxs_kernel<<<grid, 256, 0, stream>>>(nullptr, o, kb, pp, n * k); break;
        case 9:  fq_dq_iq3_s_kernel<<<grid, 256, 0, stream>>>(nullptr, o, kb, pp, n * k); break;
        case 10: fq_dq_iq1_m_kernel<<<grid, 256, 0, stream>>>(nullptr, o, kb, pp, n * k); break;
        case 11: fq_dq_iq2_xxs_grp_kernel<<<grid, 256, 0, stream>>>(nullptr, o, kb, pp, n * k); break;
        case 12: fq_dq_iq4_nl_kernel<<<grid, 256, 0, stream>>>(nullptr, o, kb, pp, n * k); break;
        default: TORCH_CHECK(false, "fq_dequant_iq_grouped: bad fmt ", fmt);
    }
}
