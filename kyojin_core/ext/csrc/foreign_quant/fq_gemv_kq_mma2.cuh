#pragma once
// Tensor-core Q5_K / Q6_K / IQ4_XS x q8_1 multi-row GEMV (CUDA sm_80+, 4 <= M <= 16); same scheme as fq_gemv_kq_mma.cuh (Q4_K):
// 16 weight rows x 8 activation rows per mma, packed weights read once for all rows. FMT 1 = Q5_K (m16n8k32, mins via the activation sums),
// FMT 2 = Q6_K (two m16n8k16 per 32 values, one int8 scale each, weights re-centered by -32), FMT 3 = IQ4_XS (one dword per lane and sub-block,
// both nibble halves through the LUT).
#ifndef FQ_KQMMA_KW
#define FQ_KQMMA_KW 4
#endif

__device__ __forceinline__ uint32_t fq_mma2_iq4xs_lut4(uint32_t x)
{
    uint32_t r = 0;
    #pragma unroll
    for (int k = 0; k < 4; k++) r |= fq_iq4xs_lut((x >> (8 * k)) & 0xFu) << (8 * k);
    return r;
}

__device__ __forceinline__ uint32_t fq_ld32_u16x2(const uint8_t* p)
{
    return (uint32_t)*reinterpret_cast<const uint16_t*>(p) | ((uint32_t)*reinterpret_cast<const uint16_t*>(p + 2) << 16);
}

template <typename OUT, int FMT, int NT>
__global__ void __launch_bounds__(32 * FQ_KQMMA_KW) fq_gemv_kq_mma2_kernel(const uint8_t* __restrict__ aqb, const uint8_t* __restrict__ packed,
                                                                         OUT* __restrict__ out, int M, int N, int K, int64_t pstride, int64_t qb_stride)
{
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    constexpr int BYTES = FMT == 1 ? FQ_Q5_K_BYTES : (FMT == 2 ? FQ_Q6_K_BYTES : (FMT == 4 ? FQ_Q3_K_BYTES : FQ_IQ4_XS_BYTES));
    const int tid = threadIdx.x;
    const int warp = tid >> 5, lane = tid & 31;
    const int g = lane >> 2, t = lane & 3;
    const int n0 = blockIdx.x * 16;
    const int nb = K >> 8;
    const uint8_t* wp[2];
    wp[0] = packed + (int64_t)min(n0 + g, N - 1) * pstride;
    wp[1] = packed + (int64_t)min(n0 + g + 8, N - 1) * pstride;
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
    float acc[NT][4];
    #pragma unroll
    for (int j = 0; j < NT; j++)
        #pragma unroll
        for (int i = 0; i < 4; i++)
            acc[j][i] = 0.0f;
    for (int b = warp; b < nb; b += FQ_KQMMA_KW)
    {
        const uint8_t* bw[2] = {wp[0] + (size_t)b * BYTES, wp[1] + (size_t)b * BYTES};
        float dd[2], dm[2];
        uint8_t sc[2][8], mn[2][8];
        uint32_t qh[2][2];
        uint32_t shl[2] = {0, 0};
        #pragma unroll
        for (int r = 0; r < 2; r++)
        {
            if constexpr (FMT == 1)
            {
                const uint4 h = *reinterpret_cast<const uint4*>(bw[r]);
                __half hd[2];
                memcpy(hd, &h.x, 4);
                dd[r] = __half2float(hd[0]);
                dm[r] = __half2float(hd[1]);
                uint8_t s12[12];
                memcpy(s12, &h.y, 4); memcpy(s12 + 4, &h.z, 4); memcpy(s12 + 8, &h.w, 4);
                #pragma unroll
                for (int p = 0; p < 4; p++)
                    fq_q4k_scales(s12, p, &sc[r][2 * p], &mn[r][2 * p]);
                qh[r][0] = *reinterpret_cast<const uint32_t*>(bw[r] + 16 + 4 * t);
                qh[r][1] = *reinterpret_cast<const uint32_t*>(bw[r] + 32 + 4 * t);
            }
            else if constexpr (FMT == 3)
            {
                const uint2 h = *reinterpret_cast<const uint2*>(bw[r]);
                __half hd;
                const uint16_t dl = (uint16_t)(h.x & 0xFFFFu);
                memcpy(&hd, &dl, 2);
                dd[r] = __half2float(hd);
                shl[r] = h.y;                       // scales_l (4 bytes)
                qh[r][0] = h.x >> 16;               // scales_h
            }
            else
            {
                __half hd;
                memcpy(&hd, bw[r] + (FMT == 4 ? 108 : 208), 2);
                dd[r] = __half2float(hd);
            }
        }
        #pragma unroll
        for (int s = 0; s < 8; s++)
        {
            const int c = b * 8 + s;
            uint32_t a[4];
            float fs[2] = {0.f, 0.f}, fm[2] = {0.f, 0.f};
            if constexpr (FMT == 1)
            {
                const int p = s >> 1, i = s & 1;
                #pragma unroll
                for (int r = 0; r < 2; r++)
                {
                    const uint32_t q0 = *reinterpret_cast<const uint32_t*>(bw[r] + 48 + 32 * p + 4 * t);
                    const uint32_t q1 = *reinterpret_cast<const uint32_t*>(bw[r] + 48 + 32 * p + 16 + 4 * t);
                    a[r] = ((q0 >> (4 * i)) & 0x0F0F0F0Fu) | (((qh[r][0] >> s) << 4) & 0x10101010u);
                    a[2 + r] = ((q1 >> (4 * i)) & 0x0F0F0F0Fu) | (((qh[r][1] >> s) << 4) & 0x10101010u);
                    fs[r] = dd[r] * (float)sc[r][s];
                    fm[r] = dm[r] * (float)mn[r][s];
                }
            }
            else if constexpr (FMT == 3)
            {
                #pragma unroll
                for (int r = 0; r < 2; r++)
                {
                    const uint32_t w = *reinterpret_cast<const uint32_t*>(bw[r] + 8 + 16 * s + 4 * t);
                    a[r] = fq_mma2_iq4xs_lut4(w & 0x0F0F0F0Fu);
                    a[2 + r] = fq_mma2_iq4xs_lut4((w >> 4) & 0x0F0F0F0Fu);
                    const uint32_t sl = (shl[r] >> (8 * (s >> 1))) & 0xFFu;
                    const int ls = (int)(((sl >> (4 * (s & 1))) & 0xFu) | (((qh[r][0] >> (2 * s)) & 3u) << 4));
                    fs[r] = dd[r] * (float)(ls - 32);
                }
            }
            if constexpr (FMT != 2 && FMT != 4)
            {
                #pragma unroll
                for (int j = 0; j < NT; j++)
                {
                    const uint8_t* ap = ab[j] + (size_t)c * FQ_Q8_1_BYTES + 4;
                    const uint32_t bb0 = *reinterpret_cast<const uint32_t*>(ap + 4 * t);
                    const uint32_t bb1 = *reinterpret_cast<const uint32_t*>(ap + 16 + 4 * t);
                    __half e0, e1;
                    memcpy(&e0, ca0[j] + (size_t)c * FQ_Q8_1_BYTES, 2);
                    memcpy(&e1, ca1[j] + (size_t)c * FQ_Q8_1_BYTES, 2);
                    int r0, r1, r2, r3;
                    asm volatile("mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%10,%10,%10,%10};\n"
                                 : "=r"(r0), "=r"(r1), "=r"(r2), "=r"(r3)
                                 : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(bb0), "r"(bb1), "r"(0));
                    const float da0 = __half2float(e0), da1 = __half2float(e1);
                    if constexpr (FMT == 1)
                    {
                        int sg = __dp4a(0x01010101, (int)bb0, 0);
                        sg = __dp4a(0x01010101, (int)bb1, sg);
                        sg += __shfl_xor_sync(0xffffffffu, sg, 1);
                        sg += __shfl_xor_sync(0xffffffffu, sg, 2);
                        const float sa0 = (float)__shfl_sync(0xffffffffu, sg, (2 * t) * 4);
                        const float sa1 = (float)__shfl_sync(0xffffffffu, sg, (2 * t + 1) * 4);
                        acc[j][0] = __fadd_rn(acc[j][0], __fmul_rn(da0, __fsub_rn(__fmul_rn(fs[0], (float)r0), __fmul_rn(fm[0], sa0))));
                        acc[j][1] = __fadd_rn(acc[j][1], __fmul_rn(da1, __fsub_rn(__fmul_rn(fs[0], (float)r1), __fmul_rn(fm[0], sa1))));
                        acc[j][2] = __fadd_rn(acc[j][2], __fmul_rn(da0, __fsub_rn(__fmul_rn(fs[1], (float)r2), __fmul_rn(fm[1], sa0))));
                        acc[j][3] = __fadd_rn(acc[j][3], __fmul_rn(da1, __fsub_rn(__fmul_rn(fs[1], (float)r3), __fmul_rn(fm[1], sa1))));
                    }
                    else
                    {
                        acc[j][0] = __fadd_rn(acc[j][0], __fmul_rn(__fmul_rn(fs[0], da0), (float)r0));
                        acc[j][1] = __fadd_rn(acc[j][1], __fmul_rn(__fmul_rn(fs[0], da1), (float)r1));
                        acc[j][2] = __fadd_rn(acc[j][2], __fmul_rn(__fmul_rn(fs[1], da0), (float)r2));
                        acc[j][3] = __fadd_rn(acc[j][3], __fmul_rn(__fmul_rn(fs[1], da1), (float)r3));
                    }
                }
            }
            else
            {
                const int h = s >> 2, qd = s & 3;
                uint32_t v[2][2];
                int scv[2][2];
                #pragma unroll
                for (int r = 0; r < 2; r++)
                    #pragma unroll
                    for (int cc = 0; cc < 2; cc++)
                    {
                        const int l = 16 * cc + 4 * t;
                        if constexpr (FMT == 4)
                        {
                            const uint32_t qsw = fq_ld32_u16x2(bw[r] + 32 + 32 * h + l);
                            const uint32_t hmw = fq_ld32_u16x2(bw[r] + l);
                            v[r][cc] = fq_vsub4((qsw >> (2 * qd)) & 0x03030303u, (0x01010101u - ((hmw >> (4 * h + qd)) & 0x01010101u)) << 2);
                            scv[r][cc] = fq_q3k_scale(bw[r] + 96, 2 * s + cc);
                        }
                        else
                        {
                            const uint32_t ql = fq_ld32_u16x2(bw[r] + 64 * h + 32 * (qd & 1) + l);
                            const uint32_t qhv = fq_ld32_u16x2(bw[r] + 128 + 32 * h + l);
                            v[r][cc] = fq_vsub4(((ql >> (4 * (qd >> 1))) & 0x0F0F0F0Fu) | (((qhv >> (2 * qd)) << 4) & 0x30303030u), 0x20202020u);
                            scv[r][cc] = (int)(int8_t)bw[r][192 + 8 * h + 2 * qd + cc];
                        }
                    }
                #pragma unroll
                for (int j = 0; j < NT; j++)
                {
                    const uint8_t* ap = ab[j] + (size_t)c * FQ_Q8_1_BYTES + 4;
                    __half e0, e1;
                    memcpy(&e0, ca0[j] + (size_t)c * FQ_Q8_1_BYTES, 2);
                    memcpy(&e1, ca1[j] + (size_t)c * FQ_Q8_1_BYTES, 2);
                    int si0 = 0, si1 = 0, si2 = 0, si3 = 0;
                    #pragma unroll
                    for (int cc = 0; cc < 2; cc++)
                    {
                        const uint32_t bb = *reinterpret_cast<const uint32_t*>(ap + 16 * cc + 4 * t);
                        int r0, r1, r2, r3;
                        asm volatile("mma.sync.aligned.m16n8k16.row.col.s32.s8.s8.s32 {%0,%1,%2,%3}, {%4,%5}, {%6}, {%7,%7,%7,%7};\n"
                                     : "=r"(r0), "=r"(r1), "=r"(r2), "=r"(r3)
                                     : "r"(v[0][cc]), "r"(v[1][cc]), "r"(bb), "r"(0));
                        si0 += scv[0][cc] * r0; si1 += scv[0][cc] * r1;
                        si2 += scv[1][cc] * r2; si3 += scv[1][cc] * r3;
                    }
                    const float da0 = __half2float(e0), da1 = __half2float(e1);
                    acc[j][0] = __fadd_rn(acc[j][0], __fmul_rn(__fmul_rn(dd[0], da0), (float)si0));
                    acc[j][1] = __fadd_rn(acc[j][1], __fmul_rn(__fmul_rn(dd[0], da1), (float)si1));
                    acc[j][2] = __fadd_rn(acc[j][2], __fmul_rn(__fmul_rn(dd[1], da0), (float)si2));
                    acc[j][3] = __fadd_rn(acc[j][3], __fmul_rn(__fmul_rn(dd[1], da1), (float)si3));
                }
            }
        }
    }
    __shared__ float red[FQ_KQMMA_KW][NT][4][32];
    #pragma unroll
    for (int j = 0; j < NT; j++)
        #pragma unroll
        for (int i = 0; i < 4; i++)
            red[warp][j][i][lane] = acc[j][i];
    __syncthreads();
    if (warp == 0)
    {
        #pragma unroll
        for (int j = 0; j < NT; j++)
            #pragma unroll
            for (int i = 0; i < 4; i++)
            {
                float s = red[0][j][i][lane];
                #pragma unroll
                for (int w = 1; w < FQ_KQMMA_KW; w++)
                    s = __fadd_rn(s, red[w][j][i][lane]);
                const int m = j * 8 + 2 * t + (i & 1);
                const int n = n0 + g + ((i >> 1) << 3);
                if (m < M && n < N)
                {
                    if constexpr (std::is_same<OUT, __half>::value)
                        out[(int64_t)m * N + n] = __float2half_rn(s);
                    else
                        out[(int64_t)m * N + n] = s;
                }
            }
    }
#endif
}
