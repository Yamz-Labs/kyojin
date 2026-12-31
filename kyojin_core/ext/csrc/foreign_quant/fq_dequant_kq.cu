// Foreign-quant dequant to fp16 for the GGUF K-quants (Q4_K / Q5_K / Q6_K)
// and IQ4_XS: the unfused weight path for batched prefill. One dequant pass
// over the raw packed bytes writes the [N, K] fp16 weight, then cuBLAS fp16
// GEMM does the math (foreign_linear._dequant_rows serves these formats;
// rows >= 16 run the unfused dequant + cuBLAS fp16 GEMM prefill path).
//
// Same launch shape as the v2 kernels in fq_dequant.cu: 2D grid (Kb, N),
// 256 threads = one 256-element super-block, threadIdx.x = element index
// inside the block, one fp16 store per thread. gridDim.y caps at 65535 rows
// (the lm_head is N = 248144), so the launchers chunk the rows in groups of
// at most 65535 with pointer offsets -- kernels themselves are unchanged.
// No shared memory, no __syncthreads, no index division. Each thread re-parses the few header
// bytes its own value needs (L1-resident), which keeps the kernels free of
// cross-lane traffic and of any wave-size assumption.
//
// Bit-exactness contract (see fq_dequant.cuh): float32 op-for-op in the same
// order as exllamav3/foreign_quant/k_quants.py dequant_{q4_K,q5_K,q6_K,
// iq4_xs}_block, one rounding per op. Every float op is an explicit
// __fmul_rn/__fsub_rn (never a bare a*b, which --use_fast_math would contract
// into an FMA), then a single __float2half_rn, so the output is
// bitwise-identical to dequant_row(blocks, fmt).astype(np.float16).
//
// Portable CUDA/HIP: no inline PTX, no warp shuffles, no wave-size
// assumptions, only <cuda_fp16.h> intrinsics and the __fmul_rn family. The
// Q4_K/Q5_K 6-bit scale bytes go through the shared fq_q4k_scales()
// (fq_gemv.cuh, verbatim ggml get_scale_min_k4) and IQ4_XS reads the shared
// FQ_KVALUES_IQ4NL codebook; neither bit twiddling is re-implemented here.
#include <cuda_fp16.h>
#include <torch/extension.h>
#include <c10/cuda/CUDAGuard.h>
#include <ATen/cuda/CUDAContext.h>
#include "../util.h"
#include "fq_dequant.cuh"
#include "fq_gemv.cuh"
#include "fq_api.h"

namespace {

// Q4_K: 144 B per 256-block (d half @0, dmin half @2, scales[12] @4,
// qs[128] @16). 256 elements = 4 groups of 64 = 8 sub-groups of 32; the
// numpy loop walks those 64-groups (j = 0, 64, 128, 192) and pulls the scale
// pair (is_+0, is_+1) per group, i.e. sub-group s = e >> 5 gets the pair
// decoded by fq_q4k_scales(..., s >> 1) at index s & 1. First 32 elements of
// a 64-group take the low nibble (d1, m1), next 32 the high nibble (d2, m2):
//     y = (d*sc) * nib - (dmin*m)          (left-assoc, two roundings).
template <bool ONE>          // ONE: rows in the one-scale form (q4_rows.cuh)
__global__ void fq_dq_q4_k_kernel(const uint8_t* __restrict__ packed_, __half* __restrict__ out_,
                                   int64_t kb, const int64_t* __restrict__ ptrs, int64_t out_stride)
{
    // ptrs != null: grouped launch, blockIdx.z picks the expert (its packed pointer and out slice)
    const uint8_t* packed = ptrs ? reinterpret_cast<const uint8_t*>(ptrs[blockIdx.z]) : packed_;
    __half* out = out_ + (int64_t)blockIdx.z * out_stride;
    int b = blockIdx.x;            // 256-block index within the row
    int n = blockIdx.y;            // row
    int e = threadIdx.x;           // 0..255, element index inside the block
    const uint8_t* row = packed + (int64_t)n * (ONE ? q4_one_stride((int)kb * FQ_Q4_K_GROUP) : kb * FQ_Q4_K_BYTES);
    const uint8_t* blk = row + (int64_t)b * FQ_Q4_K_BYTES;
    const uint8_t* codes = ONE ? q4_one_codes(row, b) : blk + 16;
    uint32_t h;
    if constexpr (ONE) h = q4_one_scales(row, (int)kb, b); else memcpy(&h, blk, 4);
    __half dh, dmh;
    const uint16_t h0 = (uint16_t)h, h1 = (uint16_t)(h >> 16);
    memcpy(&dh, &h0, 2);
    memcpy(&dmh, &h1, 2);
    float d = __half2float(dh);
    float dmin = __half2float(dmh);
    int c = e >> 6;                // 64-element group 0..3
    int s = e >> 5;                // 32-element sub-group 0..7 == 2*c + (nib. hi)
    int l = e & 31;                // lane inside the sub-group
    int hi = s & 1;                // 0: low nibble of qs, 1: high nibble
    uint8_t sc[2], m[2];
    if constexpr (ONE) { sc[0] = sc[1] = 1; m[0] = m[1] = (uint8_t)q4_one_min(row, (int)kb, b); }
    else fq_q4k_scales(blk + 4, s >> 1, sc, m);
    uint8_t q = codes[32 * c + l];
    int nib = hi ? (q >> 4) : (q & 0xF);
    float d1 = __fmul_rn(d, (float)sc[hi]);
    float m1 = __fmul_rn(dmin, (float)m[hi]);
    float v = __fsub_rn(__fmul_rn(d1, (float)nib), m1);
    out[((int64_t)n * kb + b) * FQ_Q4_K_GROUP + e] = __float2half_rn(v);
}

// Q5_K: 176 B per 256-block (d @0, dmin @2, scales[12] @4, qh[32] @16,
// qs[128] @48). Identical to Q4_K plus the 5th bit, and the bit plane is the
// trap: the numpy loop shifts the masks per 64-group (u1 = 1<<(2*c),
// u2 = 2<<(2*c)) while the qh byte index restarts at 0 in every group, so the
// mask is 1 << (2*c + hi) == 1 << s and the qh byte is l, NOT l + 32*c.
//     y = (d*sc) * (nib + 16*(qh[l] >> s & 1)) - (dmin*m)
__global__ void fq_dq_q5_k_kernel(const uint8_t* __restrict__ packed_, __half* __restrict__ out_,
                                   int64_t kb, const int64_t* __restrict__ ptrs, int64_t out_stride)
{
    // ptrs != null: grouped launch, blockIdx.z picks the expert (its packed pointer and out slice)
    const uint8_t* packed = ptrs ? reinterpret_cast<const uint8_t*>(ptrs[blockIdx.z]) : packed_;
    __half* out = out_ + (int64_t)blockIdx.z * out_stride;
    int b = blockIdx.x;
    int n = blockIdx.y;
    int e = threadIdx.x;
    const uint8_t* blk = packed + ((int64_t)n * kb + b) * FQ_Q5_K_BYTES;
    __half dh, dmh;
    memcpy(&dh, blk, 2);
    memcpy(&dmh, blk + 2, 2);
    float d = __half2float(dh);
    float dmin = __half2float(dmh);
    int c = e >> 6;
    int s = e >> 5;
    int l = e & 31;
    int hi = s & 1;
    uint8_t sc[2], m[2];
    fq_q4k_scales(blk + 4, s >> 1, sc, m);
    uint8_t q = blk[48 + 32 * c + l];
    int nib = hi ? (q >> 4) : (q & 0xF);
    int bit = (blk[16 + l] >> s) & 1;      // qh index is l only; mask is 1 << s
    int q5 = nib + (bit << 4);
    float d1 = __fmul_rn(d, (float)sc[hi]);
    float m1 = __fmul_rn(dmin, (float)m[hi]);
    float v = __fsub_rn(__fmul_rn(d1, (float)q5), m1);
    out[((int64_t)n * kb + b) * FQ_Q5_K_GROUP + e] = __float2half_rn(v);
}

// Q6_K: 210 B per 256-block (ql[128] @0, qh[64] @128, 16 int8 scales @192,
// d half @208). Two 128-element halves; inside a half the 32 lanes of loop
// iteration l are laid out as 4 interleaved groups of 32 outputs, group
// (q1..q4) writing y[p], y[p+32], y[p+64], y[p+96] and taking the scales
// sc[is_+0], sc[is_+2], sc[is_+4], sc[is_+6] with is_ = l/16. So the output
// index alone gives group = (e & 127) >> 5, and the scale index is
// 8*half + 2*group + (l >> 4) -- the +2*group term is the second trap. The
// numpy ql/qh/sc slices advance per half by 64/32/8 RELATIVE to their own
// planes, so the global byte offsets are 64*half, 128 + 32*half and 192 +
// 8*half -- dropping the 128 would silently read the wrong qh plane.
//     y = (d * sc) * q          (left-assoc: d*sc first, then *q, q already -32)
__global__ void fq_dq_q6_k_kernel(const uint8_t* __restrict__ packed_, __half* __restrict__ out_,
                                   int64_t kb, const int64_t* __restrict__ ptrs, int64_t out_stride)
{
    // ptrs != null: grouped launch, blockIdx.z picks the expert (its packed pointer and out slice)
    const uint8_t* packed = ptrs ? reinterpret_cast<const uint8_t*>(ptrs[blockIdx.z]) : packed_;
    __half* out = out_ + (int64_t)blockIdx.z * out_stride;
    int b = blockIdx.x;
    int n = blockIdx.y;
    int e = threadIdx.x;
    const uint8_t* blk = packed + ((int64_t)n * kb + b) * FQ_Q6_K_BYTES;
    int half = e >> 7;            // 128-element half 0..1
    int t = e & 127;              // index inside the half
    int grp = t >> 5;             // 0..3 -> q1..q4, output offset 32*grp
    int l = t & 31;               // numpy loop index l
    __half dh;
    memcpy(&dh, blk + 208, 2);
    float d = __half2float(dh);
    uint8_t ql = blk[64 * half + l + 32 * (grp & 1)];
    uint8_t qh = blk[128 + 32 * half + l];   // qh plane starts at byte 128
    // q1/q2 take the LOW nibble (ql[l], ql[l+32]), q3/q4 the HIGH nibble
    // (ql[l], ql[l+32]) -- so the nibble follows grp >= 2, not grp & 1, while
    // the ql byte follows grp & 1.
    int q = (grp >> 1) ? (ql >> 4) : (ql & 0xF);
    q = q | (((qh >> (2 * grp)) & 3) << 4);
    q -= 32;
    float s = (float)(int8_t)blk[192 + 8 * half + 2 * grp + (l >> 4)];
    float v = __fmul_rn(__fmul_rn(d, s), (float)q);
    out[((int64_t)n * kb + b) * FQ_Q6_K_GROUP + e] = __float2half_rn(v);
}

// IQ4_XS: 136 B per 256-block (d half @0, scales_h u16 @2, scales_l[4] @4,
// qs[128] @8). 8 sub-blocks of 32, each with its own 6-bit-ish scale
// ls = (scales_l[ib/2] >> 4*(ib%2) & 0xF) | ((scales_h >> 2*ib & 3) << 4)
// and dl = d * (ls - 32); the first 16 lanes take the low nibble of 16 qs
// bytes, the next 16 the high nibble of the same bytes.
//     y = (d * (ls-32)) * kvalues[nib]
__global__ void fq_dq_iq4_xs_kernel(const uint8_t* __restrict__ packed_, __half* __restrict__ out_,
                                   int64_t kb, const int64_t* __restrict__ ptrs, int64_t out_stride)
{
    // ptrs != null: grouped launch, blockIdx.z picks the expert (its packed pointer and out slice)
    const uint8_t* packed = ptrs ? reinterpret_cast<const uint8_t*>(ptrs[blockIdx.z]) : packed_;
    __half* out = out_ + (int64_t)blockIdx.z * out_stride;
    int b = blockIdx.x;
    int n = blockIdx.y;
    int e = threadIdx.x;
    const uint8_t* blk = packed + ((int64_t)n * kb + b) * FQ_IQ4_XS_BYTES;
    __half dh;
    memcpy(&dh, blk, 2);
    float d = __half2float(dh);
    uint16_t sh;
    memcpy(&sh, blk + 2, 2);
    int ib = e >> 5;              // sub-block 0..7
    int j = e & 31;               // lane inside the sub-block
    uint8_t sl = blk[4 + (ib >> 1)];
    int ls = (int)((sl >> (4 * (ib & 1))) & 0xF) | (int)(((uint32_t)sh >> (2 * ib)) & 3u) << 4;
    uint8_t q = blk[8 + 16 * ib + (j & 15)];
    int nib = (j & 16) ? (q >> 4) : (q & 0xF);
    float dl = __fmul_rn(d, (float)(ls - 32));
    float v = __fmul_rn(dl, (float)FQ_KVALUES_IQ4NL[nib]);
    out[((int64_t)n * kb + b) * FQ_IQ4_XS_GROUP + e] = __float2half_rn(v);
}

// Q3_K: 110 B per 256-block (hmask[32] @0, qs[64] @32, scales[12] @96,
// d half @108). Two 128-element halves (nh = e>>7), four 32-element groups
// (j = (e>>5)&3), lane l = e&31, 16-element scale s = e>>4:
//     q = ((qs[32*nh + l] >> (2*j)) & 3) - (hmask[l] >> (4*nh + j) & 1 ? 0 : 4)
//     y = (d * (sc[s] - 32)) * q
__global__ void fq_dq_q3_k_kernel(const uint8_t* __restrict__ packed_, __half* __restrict__ out_,
                                  int64_t kb, const int64_t* __restrict__ ptrs, int64_t out_stride)
{
    const uint8_t* packed = ptrs ? reinterpret_cast<const uint8_t*>(ptrs[blockIdx.z]) : packed_;
    __half* out = out_ + (int64_t)blockIdx.z * out_stride;
    int b = blockIdx.x;
    int n = blockIdx.y;
    int e = threadIdx.x;
    const uint8_t* blk = packed + ((int64_t)n * kb + b) * FQ_Q3_K_BYTES;
    __half dh;
    memcpy(&dh, blk + 108, 2);
    float d = __half2float(dh);
    int nh = e >> 7;
    int j = (e >> 5) & 3;
    int l = e & 31;
    int low = (blk[32 + 32 * nh + l] >> (2 * j)) & 3;
    int bit = (blk[l] >> (4 * nh + j)) & 1;
    int q = low - (bit ? 0 : 4);
    int sc = fq_q3k_scale(blk + 96, e >> 4);
    float v = __fmul_rn(__fmul_rn(d, (float)sc), (float)q);
    out[((int64_t)n * kb + b) * FQ_Q3_K_GROUP + e] = __float2half_rn(v);
}

// Shared validation + geometry for the four launchers. packed is [N, Kb*bb]
// (a [N, Kb, bb] view is accepted too, like the fq_dequant_q8_0 caller shape);
// out is [N, Kb*256]. All four formats have 256 values per block.
static bool fq_dq_kq_check(torch::Tensor& packed, torch::Tensor& out, int64_t block_bytes,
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
    TORCH_CHECK(out.size(0) == n && out.size(1) == kb * FQ_Q4_K_GROUP, "out must be [N, Kb*256]");
    return n > 0 && kb > 0;   // empty input: nothing to launch
}


// ---- Vectorised grouped decode (bandwidth path) --------------------------------------------------------------
// One thread decodes 8 consecutive outputs of one 256-block (32 threads per block, flat over rows x blocks):
// the packed bytes of those 8 outputs are one 8-byte load (Q4_K/Q5_K, 8-aligned) and the 8 fp16 results leave as
// one 16-byte store, so a warp streams ~4.6 KB of packed bytes per instruction group instead of 256 single bytes.
// Same arithmetic, same rounding as the scalar kernels above.
__device__ __forceinline__ uint2 fq_ld8(const uint8_t* p) { return *reinterpret_cast<const uint2*>(p); }

__device__ __forceinline__ void fq_st8(__half* o, const float* v)
{
    __half2 h[4];
    #pragma unroll
    for (int i = 0; i < 4; ++i) h[i] = __halves2half2(__float2half_rn(v[2*i]), __float2half_rn(v[2*i+1]));
    *reinterpret_cast<uint4*>(o) = *reinterpret_cast<uint4*>(h);
}

template <int FMT>
__global__ void fq_dqv_kq_kernel(__half* __restrict__ out_, int64_t kb, int64_t rows,
                                 const int64_t* __restrict__ ptrs, int64_t out_stride)
{
    const int64_t gid = (int64_t)blockIdx.x * blockDim.x + threadIdx.x;
    const int64_t bi = gid >> 5;                   // block index inside the expert (row * kb + b)
    if (bi >= rows * kb) return;
    const int t = gid & 31;
    const int e0 = t * 8;                          // first output inside the 256-block
    constexpr int BYTES = FMT == 0 ? FQ_Q4_K_BYTES : FMT == 1 ? FQ_Q5_K_BYTES : FMT == 2 ? FQ_Q6_K_BYTES : FQ_Q3_K_BYTES;
    const uint8_t* blk = reinterpret_cast<const uint8_t*>(ptrs[blockIdx.y]) + bi * BYTES;
    __half* o = out_ + (int64_t)blockIdx.y * out_stride + bi * 256 + e0;
    float v[8];
    if constexpr (FMT < 2)
    {
        __half dh, dmh;
        memcpy(&dh, blk, 2);
        memcpy(&dmh, blk + 2, 2);
        const float d = __half2float(dh), dmin = __half2float(dmh);
        const int c = e0 >> 6, s = e0 >> 5, l = e0 & 31, hi = s & 1;
        uint8_t sc[2], m[2];
        fq_q4k_scales(blk + 4, s >> 1, sc, m);
        const uint2 q = fq_ld8(blk + (FMT == 0 ? 16 : 48) + 32 * c + l);
        uint32_t hb0 = 0, hb1 = 0;
        if constexpr (FMT == 1) { uint2 h = fq_ld8(blk + 16 + l); hb0 = h.x; hb1 = h.y; }
        const float d1 = __fmul_rn(d, (float)sc[hi]);
        const float m1 = __fmul_rn(dmin, (float)m[hi]);
        #pragma unroll
        for (int i = 0; i < 8; ++i)
        {
            uint32_t w = i < 4 ? q.x : q.y;
            int qb = (w >> (8 * (i & 3))) & 0xFF;
            int nib = hi ? (qb >> 4) : (qb & 0xF);
            if constexpr (FMT == 1)
            {
                uint32_t hw = i < 4 ? hb0 : hb1;
                nib += (((hw >> (8 * (i & 3))) >> s) & 1) << 4;
            }
            v[i] = __fsub_rn(__fmul_rn(d1, (float)nib), m1);
        }
    }
    else if constexpr (FMT == 2)
    {
        __half dh;
        memcpy(&dh, blk + 208, 2);
        const float d = __half2float(dh);
        const int half = e0 >> 7, tt = e0 & 127, grp = tt >> 5, l = tt & 31;
        const uint8_t* qlp = blk + 64 * half + l + 32 * (grp & 1);
        const uint8_t* qhp = blk + 128 + 32 * half + l;
        const float ds = __fmul_rn(d, (float)(int8_t)blk[192 + 8 * half + 2 * grp + (l >> 4)]);
        #pragma unroll
        for (int i = 0; i < 8; ++i)
        {
            uint8_t ql = qlp[i], qh = qhp[i];
            int q = (grp >> 1) ? (ql >> 4) : (ql & 0xF);
            q = (q | (((qh >> (2 * grp)) & 3) << 4)) - 32;
            v[i] = __fmul_rn(ds, (float)q);
        }
    }
    else
    {
        __half dh;
        memcpy(&dh, blk + 108, 2);
        const float d = __half2float(dh);
        const int nh = e0 >> 7, j = (e0 >> 5) & 3, l = e0 & 31;
        const int qs_shift = 2 * j, hm_shift = 4 * nh + j;
        const float ds = __fmul_rn(d, (float)fq_q3k_scale(blk + 96, e0 >> 4));
        const uint8_t* qsp = blk + 32 + 32 * nh + l;
        const uint8_t* hmp = blk + l;
        #pragma unroll
        for (int i = 0; i < 8; ++i)
        {
            int low = (qsp[i] >> qs_shift) & 3;
            int bit = (hmp[i] >> hm_shift) & 1;
            int q = low - (bit ? 0 : 4);
            v[i] = __fmul_rn(ds, (float)q);
        }
    }
    fq_st8(o, v);
}

}  // namespace

// gridDim.y caps at 65535: the lm_head dequant is N = 248144 rows, so every
// launcher below chunks the rows (pointer offsets, kernels unchanged).
static const int64_t FQ_DQ_KQ_MAX_ROWS = 65535;

void fq_dequant_q4_k(torch::Tensor packed, torch::Tensor out)
{
    int64_t n, kb;
    const int64_t K = out.dim() == 2 ? out.size(1) : 0;
    const bool one = packed.dim() == 2 && K >= 2 * FQ_Q4_K_GROUP && K % FQ_Q4_K_GROUP == 0 && packed.size(1) == q4_one_stride((int)K);
    if (one)
    {
        TORCH_CHECK_DTYPE(packed, kByte);
        TORCH_CHECK_DTYPE(out, kHalf);
        TORCH_CHECK(packed.is_cuda() && out.is_cuda() && packed.is_contiguous() && out.is_contiguous(), "tensors must be contiguous CUDA");
        n = packed.size(0);
        kb = K / FQ_Q4_K_GROUP;
        TORCH_CHECK(out.size(0) == n, "out rows must match packed rows");
        if (n == 0) return;
    }
    else if (!fq_dq_kq_check(packed, out, FQ_Q4_K_BYTES, n, kb)) return;
    const int64_t rb = one ? q4_one_stride((int)K) : kb * FQ_Q4_K_BYTES;
    at::cuda::CUDAGuard guard(packed.device());
    auto stream = at::cuda::getCurrentCUDAStream().stream();
    const uint8_t* p = packed.data_ptr<uint8_t>();
    __half* o = reinterpret_cast<__half*>(out.data_ptr<at::Half>());
    for (int64_t n0 = 0; n0 < n; n0 += FQ_DQ_KQ_MAX_ROWS)
    {
        int64_t nc = (n - n0 < FQ_DQ_KQ_MAX_ROWS) ? n - n0 : FQ_DQ_KQ_MAX_ROWS;
        dim3 grid((unsigned)kb, (unsigned)nc);
        if (one)
        {
            fq_dq_q4_k_kernel<true><<<grid, 256, 0, stream>>>(p + n0 * rb, o + n0 * kb * FQ_Q4_K_GROUP, kb, nullptr, 0);
        }
        else
        {
            fq_dq_q4_k_kernel<false><<<grid, 256, 0, stream>>>(p + n0 * rb, o + n0 * kb * FQ_Q4_K_GROUP, kb, nullptr, 0);
        }
    }
}

void fq_dequant_q5_k(torch::Tensor packed, torch::Tensor out)
{
    int64_t n, kb;
    if (!fq_dq_kq_check(packed, out, FQ_Q5_K_BYTES, n, kb)) return;
    at::cuda::CUDAGuard guard(packed.device());
    auto stream = at::cuda::getCurrentCUDAStream().stream();
    const uint8_t* p = packed.data_ptr<uint8_t>();
    __half* o = reinterpret_cast<__half*>(out.data_ptr<at::Half>());
    for (int64_t n0 = 0; n0 < n; n0 += FQ_DQ_KQ_MAX_ROWS)
    {
        int64_t nc = (n - n0 < FQ_DQ_KQ_MAX_ROWS) ? n - n0 : FQ_DQ_KQ_MAX_ROWS;
        dim3 grid((unsigned)kb, (unsigned)nc);
        fq_dq_q5_k_kernel<<<grid, 256, 0, stream>>>(
            p + n0 * kb * FQ_Q5_K_BYTES, o + n0 * kb * FQ_Q5_K_GROUP, kb, nullptr, 0);
    }
}

void fq_dequant_q6_k(torch::Tensor packed, torch::Tensor out)
{
    int64_t n, kb;
    if (!fq_dq_kq_check(packed, out, FQ_Q6_K_BYTES, n, kb)) return;
    at::cuda::CUDAGuard guard(packed.device());
    auto stream = at::cuda::getCurrentCUDAStream().stream();
    const uint8_t* p = packed.data_ptr<uint8_t>();
    __half* o = reinterpret_cast<__half*>(out.data_ptr<at::Half>());
    for (int64_t n0 = 0; n0 < n; n0 += FQ_DQ_KQ_MAX_ROWS)
    {
        int64_t nc = (n - n0 < FQ_DQ_KQ_MAX_ROWS) ? n - n0 : FQ_DQ_KQ_MAX_ROWS;
        dim3 grid((unsigned)kb, (unsigned)nc);
        fq_dq_q6_k_kernel<<<grid, 256, 0, stream>>>(
            p + n0 * kb * FQ_Q6_K_BYTES, o + n0 * kb * FQ_Q6_K_GROUP, kb, nullptr, 0);
    }
}

void fq_dequant_iq4_xs(torch::Tensor packed, torch::Tensor out)
{
    int64_t n, kb;
    if (!fq_dq_kq_check(packed, out, FQ_IQ4_XS_BYTES, n, kb)) return;
    at::cuda::CUDAGuard guard(packed.device());
    auto stream = at::cuda::getCurrentCUDAStream().stream();
    const uint8_t* p = packed.data_ptr<uint8_t>();
    __half* o = reinterpret_cast<__half*>(out.data_ptr<at::Half>());
    for (int64_t n0 = 0; n0 < n; n0 += FQ_DQ_KQ_MAX_ROWS)
    {
        int64_t nc = (n - n0 < FQ_DQ_KQ_MAX_ROWS) ? n - n0 : FQ_DQ_KQ_MAX_ROWS;
        dim3 grid((unsigned)kb, (unsigned)nc);
        fq_dq_iq4_xs_kernel<<<grid, 256, 0, stream>>>(
            p + n0 * kb * FQ_IQ4_XS_BYTES, o + n0 * kb * FQ_IQ4_XS_GROUP, kb, nullptr, 0);
    }
}

void fq_dequant_q3_k(torch::Tensor packed, torch::Tensor out)
{
    int64_t n, kb;
    if (!fq_dq_kq_check(packed, out, FQ_Q3_K_BYTES, n, kb)) return;
    at::cuda::CUDAGuard guard(packed.device());
    auto stream = at::cuda::getCurrentCUDAStream().stream();
    const uint8_t* p = packed.data_ptr<uint8_t>();
    __half* o = reinterpret_cast<__half*>(out.data_ptr<at::Half>());
    for (int64_t n0 = 0; n0 < n; n0 += FQ_DQ_KQ_MAX_ROWS)
    {
        int64_t nc = (n - n0 < FQ_DQ_KQ_MAX_ROWS) ? n - n0 : FQ_DQ_KQ_MAX_ROWS;
        dim3 grid((unsigned)kb, (unsigned)nc);
        fq_dq_q3_k_kernel<<<grid, 256, 0, stream>>>(
            p + n0 * kb * FQ_Q3_K_BYTES, o + n0 * kb * FQ_Q3_K_GROUP, kb, nullptr, 0);
    }
}
// Grouped dequant: experts e0 .. e0+ec-1 of a pointer table (int64 device pointers to [n, kb*bytes] packed rows) into
// out[ec, n, k] fp16 in ONE launch (the per-expert path launches once per expert and matrix).
void fq_dequant_kq_grouped(torch::Tensor ptrs, torch::Tensor out, int64_t e0, int64_t ec, int64_t n, int64_t k, int64_t fmt)
{
    if (fmt >= 5)
    {
        fq_dequant_iq_grouped(ptrs, out, e0, ec, n, k, fmt);
        return;
    }
    TORCH_CHECK(ptrs.is_cuda() && ptrs.dtype() == torch::kInt64 && out.is_cuda() && out.dtype() == torch::kHalf, "bad args");
    TORCH_CHECK(k % 256 == 0 && n <= FQ_DQ_KQ_MAX_ROWS && ec <= 65535 && out.numel() >= ec * n * k, "bad shape");
    at::cuda::CUDAGuard guard(ptrs.device());
    auto stream = at::cuda::getCurrentCUDAStream().stream();
    const int64_t* pp = ptrs.data_ptr<int64_t>() + e0;
    __half* o = reinterpret_cast<__half*>(out.data_ptr<at::Half>());
    int64_t kb = k / 256;
    if ((fmt >= 0 && fmt <= 2) || fmt == 4)
    {
        int64_t nthr = n * kb * 32;
        dim3 vg((unsigned)((nthr + 255) / 256), (unsigned)ec);
        // braces: hipify mangles `else <<<...>>>` into `elsehipLaunchKernelGGL`
        if (fmt == 0) { fq_dqv_kq_kernel<0><<<vg, 256, 0, stream>>>(o, kb, n, pp, n * k); }
        else if (fmt == 1) { fq_dqv_kq_kernel<1><<<vg, 256, 0, stream>>>(o, kb, n, pp, n * k); }
        else if (fmt == 2) { fq_dqv_kq_kernel<2><<<vg, 256, 0, stream>>>(o, kb, n, pp, n * k); }
        else { fq_dqv_kq_kernel<4><<<vg, 256, 0, stream>>>(o, kb, n, pp, n * k); }
        return;
    }
    dim3 grid((unsigned)(k / 256), (unsigned)n, (unsigned)ec);
    switch (fmt)
    {
        case 0: fq_dq_q4_k_kernel<false><<<grid, 256, 0, stream>>>(nullptr, o, kb, pp, n * k); break;
        case 1: fq_dq_q5_k_kernel<<<grid, 256, 0, stream>>>(nullptr, o, kb, pp, n * k); break;
        case 2: fq_dq_q6_k_kernel<<<grid, 256, 0, stream>>>(nullptr, o, kb, pp, n * k); break;
        case 3: fq_dq_iq4_xs_kernel<<<grid, 256, 0, stream>>>(nullptr, o, kb, pp, n * k); break;
        case 4: fq_dq_q3_k_kernel<<<grid, 256, 0, stream>>>(nullptr, o, kb, pp, n * k); break;
        default: TORCH_CHECK(false, "fq_dequant_kq_grouped: bad fmt ", fmt);
    }
}
