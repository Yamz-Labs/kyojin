#pragma once
// Tensor-core Q4_K x q8_1 multi-row GEMV (CUDA sm_80+, 4 <= M <= 16): mma.m16n8k32 s8 gives the exact int32 dot of one 32-value sub-block for
// 16 weight rows x 8 activation rows, so the packed weights are read once for all rows and the dp4a work (8 * M per weight word) disappears.
//   out[m, n] += da[m] * (d_n * sc_n,s * dot[n, m] - dmin_n * mn_n,s * sum_a[m, s])
// with sum_a the exact integer sum of the activation sub-block (dp4a against ones, reduced over the 4 lanes of a column, fetched by shuffle).
// Per lane (g = lane >> 2, t = lane & 3): weight rows g and g + 8, k 4t..4t+3 and 16 + 4t.. of each sub-block (A fragment, nibble extraction of two
// dwords of the 32-byte run), activation column g (B fragment), C rows g / g + 8 x columns 2t, 2t + 1. KW warps split the super-blocks, partial sums are
// added through shared memory in a fixed order (deterministic; fp32 add tree differs from the dp4a kernels, ~1e-6 relative).
// NT: tiles of 8 activation rows. NW: tiles of 16 weight rows a block multiplies by the same activations: the activation words, their sums and scales are read
// and made once for all of them (at 9+ rows they are more bytes per block than the weights).
#ifndef FQ_KQMMA_KW
#define FQ_KQMMA_KW 4
#endif

// (float)i for |i| < 2^22, exact, without the conversion unit
__device__ __forceinline__ float fq_i2f(int i) { return __fsub_rn(__int_as_float(0x4B400000 + i), 12582912.0f); }

template <typename OUT, int NT, bool ONE = false, int NW = 1>          // ONE: rows in the one-scale form (q4_rows.cuh)
__global__ void __launch_bounds__(32 * FQ_KQMMA_KW) fq_gemv_q4k_mma_kernel(const uint8_t* __restrict__ aqb, const uint8_t* __restrict__ packed,
                                                                         OUT* __restrict__ out, int M, int N, int K, int64_t pstride, int64_t qb_stride)
{
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    const int tid = threadIdx.x;
    const int warp = tid >> 5, lane = tid & 31;
    const int g = lane >> 2, t = lane & 3;
    const int n0 = blockIdx.x * 16 * NW;
    const int nb = K >> 8;
    const uint8_t* wr0[NW];
    const uint8_t* wr1[NW];
    #pragma unroll
    for (int w = 0; w < NW; w++)
    {
        wr0[w] = packed + (int64_t)min(n0 + 16 * w + g, N - 1) * pstride;
        wr1[w] = packed + (int64_t)min(n0 + 16 * w + g + 8, N - 1) * pstride;
    }
    const uint8_t* ab[NT];
    const uint8_t* ca0[NT];
    const uint8_t* ca1[NT];
    #pragma unroll
    for (int j = 0; j < NT; j++)
    {
        ab[j] = aqb + (int64_t)min(j * 8 + g, M - 1) * qb_stride;
        ca0[j] = aqb + (int64_t)min(j * 8 + 2 * t, M - 1) * qb_stride;
        ca1[j] = aqb + (int64_t)min(j * 8 + 2 * t + 1, M - 1) * qb_stride;
    }
    float acc[NW][NT][4];
    #pragma unroll
    for (int w = 0; w < NW; w++)
        #pragma unroll
        for (int j = 0; j < NT; j++)
            #pragma unroll
            for (int i = 0; i < 4; i++)
                acc[w][j][i] = 0.0f;
    // every packed word a lane reads of one block, loaded together one block ahead of its use: one load stall per block instead of one per sub-block pair
    struct Raw { uint4 h0, h1; uint32_t q[4][4]; };
    uint32_t hss[NW][4] = {};
    auto load = [&](int b, int w, Raw& r)
    {
        const uint8_t* wp0 = wr0[w];
        const uint8_t* wp1 = wr1[w];
        uint32_t* hs = hss[w];
        const uint8_t* c0 = ONE ? q4_one_codes(wp0, b) : wp0 + (size_t)b * FQ_Q4_K_BYTES + 16;
        const uint8_t* c1 = ONE ? q4_one_codes(wp1, b) : wp1 + (size_t)b * FQ_Q4_K_BYTES + 16;
        if constexpr (ONE)
        {
            // the 4 lanes of a column fetch the headers of the warp's next 4 blocks, one each, and hand them over by shuffle: a header per block and
            // lane re-read its line after the codes had pushed it out of L1 (0.7-0.9 x the speed)
            const int v = (b / FQ_KQMMA_KW) & 3, bt = b + t * FQ_KQMMA_KW;
            if (v == 0 && bt < nb)
            {
                hs[0] = q4_one_scales(wp0, nb, bt); hs[1] = q4_one_min(wp0, nb, bt);
                hs[2] = q4_one_scales(wp1, nb, bt); hs[3] = q4_one_min(wp1, nb, bt);
            }
            const int from = (lane & ~3) | v;
            r.h0 = make_uint4(__shfl_sync(0xffffffffu, hs[0], from), __shfl_sync(0xffffffffu, hs[1], from), 0, 0);
            r.h1 = make_uint4(__shfl_sync(0xffffffffu, hs[2], from), __shfl_sync(0xffffffffu, hs[3], from), 0, 0);
        }
        else
        {
            r.h0 = *reinterpret_cast<const uint4*>(c0 - 16);
            r.h1 = *reinterpret_cast<const uint4*>(c1 - 16);
        }
        #pragma unroll
        for (int p = 0; p < 4; p++)
        {
            r.q[p][0] = *reinterpret_cast<const uint32_t*>(c0 + 32 * p + 4 * t);
            r.q[p][1] = *reinterpret_cast<const uint32_t*>(c0 + 32 * p + 16 + 4 * t);
            r.q[p][2] = *reinterpret_cast<const uint32_t*>(c1 + 32 * p + 4 * t);
            r.q[p][3] = *reinterpret_cast<const uint32_t*>(c1 + 32 * p + 16 + 4 * t);
        }
    };
    Raw next[NW];
    if (warp < nb)
        #pragma unroll
        for (int w = 0; w < NW; w++)
            load(warp, w, next[w]);
    for (int b = warp; b < nb; b += FQ_KQMMA_KW)
    {
        Raw cur[NW];
        float d[NW][2], dm[NW][2];              // weight rows g and g + 8
        uint8_t s12[NW][2][12];
        #pragma unroll
        for (int w = 0; w < NW; w++)
        {
            cur[w] = next[w];
            if (b + FQ_KQMMA_KW < nb)
                load(b + FQ_KQMMA_KW, w, next[w]);
            #pragma unroll
            for (int u = 0; u < 2; u++)
            {
                const uint4 h = u ? cur[w].h1 : cur[w].h0;
                __half hd[2];
                memcpy(hd, &h.x, 4);
                d[w][u] = __half2float(hd[0]);
                dm[w][u] = __half2float(hd[1]);
                memcpy(s12[w][u], &h.y, 4); memcpy(s12[w][u] + 4, &h.z, 4); memcpy(s12[w][u] + 8, &h.w, 4);
            }
        }
        #pragma unroll
        for (int p = 0; p < 4; p++)
        {
            uint8_t sc[NW][2][2], mn[NW][2][2];
            #pragma unroll
            for (int w = 0; w < NW; w++)
                #pragma unroll
                for (int u = 0; u < 2; u++)
                    if constexpr (ONE)
                    {
                        sc[w][u][0] = sc[w][u][1] = 1;
                        mn[w][u][0] = mn[w][u][1] = s12[w][u][0];
                    }
                    else
                        fq_q4k_scales(s12[w][u], p, sc[w][u], mn[w][u]);
            #pragma unroll
            for (int i = 0; i < 2; i++)
            {
                const int c = b * 8 + 2 * p + i;
                #pragma unroll
                for (int j = 0; j < NT; j++)
                {
                    const uint8_t* a = ab[j] + (size_t)c * FQ_Q8_1_BYTES + 4;
                    const uint32_t bb0 = *reinterpret_cast<const uint32_t*>(a + 4 * t);
                    const uint32_t bb1 = *reinterpret_cast<const uint32_t*>(a + 16 + 4 * t);
                    __half e0, e1;
                    memcpy(&e0, ca0[j] + (size_t)c * FQ_Q8_1_BYTES, 2);
                    memcpy(&e1, ca1[j] + (size_t)c * FQ_Q8_1_BYTES, 2);
                    int sg = __dp4a(0x01010101, (int)bb0, 0);
                    sg = __dp4a(0x01010101, (int)bb1, sg);
                    sg += __shfl_xor_sync(0xffffffffu, sg, 1);
                    sg += __shfl_xor_sync(0xffffffffu, sg, 2);
                    const float sa0 = fq_i2f(__shfl_sync(0xffffffffu, sg, (2 * t) * 4));
                    const float sa1 = fq_i2f(__shfl_sync(0xffffffffu, sg, (2 * t + 1) * 4));
                    const float da0 = __half2float(e0), da1 = __half2float(e1);
                    #pragma unroll
                    for (int w = 0; w < NW; w++)
                    {
                        const uint32_t a0 = (cur[w].q[p][0] >> (4 * i)) & 0x0F0F0F0Fu, a2 = (cur[w].q[p][1] >> (4 * i)) & 0x0F0F0F0Fu;
                        const uint32_t a1 = (cur[w].q[p][2] >> (4 * i)) & 0x0F0F0F0Fu, a3 = (cur[w].q[p][3] >> (4 * i)) & 0x0F0F0F0Fu;
                        int r0, r1, r2, r3;
                        asm volatile("mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%10,%10,%10,%10};\n"
                                     : "=r"(r0), "=r"(r1), "=r"(r2), "=r"(r3)
                                     : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(bb0), "r"(bb1), "r"(0));
                        const float f0 = fq_i2f(r0), f1 = fq_i2f(r1), f2 = fq_i2f(r2), f3 = fq_i2f(r3);
                        const float fs0 = d[w][0] * (float)sc[w][0][i], fm0 = dm[w][0] * (float)mn[w][0][i];
                        const float fs1 = d[w][1] * (float)sc[w][1][i], fm1 = dm[w][1] * (float)mn[w][1][i];
                        float* o = acc[w][j];
                        o[0] = __fadd_rn(o[0], __fmul_rn(da0, __fsub_rn(__fmul_rn(fs0, f0), __fmul_rn(fm0, sa0))));
                        o[1] = __fadd_rn(o[1], __fmul_rn(da1, __fsub_rn(__fmul_rn(fs0, f1), __fmul_rn(fm0, sa1))));
                        o[2] = __fadd_rn(o[2], __fmul_rn(da0, __fsub_rn(__fmul_rn(fs1, f2), __fmul_rn(fm1, sa0))));
                        o[3] = __fadd_rn(o[3], __fmul_rn(da1, __fsub_rn(__fmul_rn(fs1, f3), __fmul_rn(fm1, sa1))));
                    }
                }
            }
        }
    }
    __shared__ float red[FQ_KQMMA_KW][NW][NT][4][32];
    #pragma unroll
    for (int w = 0; w < NW; w++)
        #pragma unroll
        for (int j = 0; j < NT; j++)
            #pragma unroll
            for (int i = 0; i < 4; i++)
                red[warp][w][j][i][lane] = acc[w][j][i];
    __syncthreads();
    if (warp >= NW)
        return;
    #pragma unroll
    for (int j = 0; j < NT; j++)                 // warp w writes weight tile w
        #pragma unroll
        for (int i = 0; i < 4; i++)
        {
            float s = red[0][warp][j][i][lane];
            #pragma unroll
            for (int k = 1; k < FQ_KQMMA_KW; k++)
                s = __fadd_rn(s, red[k][warp][j][i][lane]);
            const int m = j * 8 + 2 * t + (i & 1);
            const int n = n0 + 16 * warp + g + ((i >> 1) << 3);
            if (m < M && n < N)
            {
                if constexpr (std::is_same<OUT, __half>::value)
                    out[(int64_t)m * N + n] = __float2half_rn(s);
                else
                    out[(int64_t)m * N + n] = s;
            }
        }
#endif
}
