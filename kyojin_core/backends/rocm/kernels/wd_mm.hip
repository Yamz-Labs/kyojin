// x [M][K] (fp32 / fp16 / bf16) @ w [N][K] bf16 (stored weight, read in place) -> y [M][N] fp32 on the gfx11 bf16 WMMA (v_wmma_f32_16x16x16_bf16).
// x is split while it is staged to LDS into P bf16 pieces whose exact sum is x (fp32: 3 pieces of 8 mantissa bits = the 24 of fp32; fp16: 2; bf16: 1),
// the pieces times the same weight fragment of one 16-wide k step go through the WMMA into a zeroed fp32 tile that is then added to the accumulator
// (letting the WMMA accumulate over the whole K costs ~10x the error: gfx1151, K 4096, rel. 2.6e-5; with the per-step add 6e-7, the fp32 SGEMM 2.6e-6).
// bf16 x bf16 products are exact in fp32, so the result is x.float() @ w.float().T up to the fp32 summation order (no fp32 copy of the weight, no hipBLASLt / SGEMM: the torch fp32 path runs
// the 16-bit weight through an fp32 widening copy + an SGEMM without WMMA, and torch.mm(out_dtype=float32) is a ~4 TF fallback on gfx1151).
// An fp16 weight takes the fp16 WMMA (v_wmma_f32_16x16x16_f16) with x in one fp16 piece: exact products too, x rounded only when it is fp32.
// Block = 8 waves (2 x 4), tile BM = 32 * MT rows x BN = 128 weight rows, K steps of KS = 32 / 64 / 128 (few rows are bound by the reads of w: a wider step = longer bursts); global loads of step k + 1 are issued before the WMMAs of step k.
#include <hip/hip_runtime.h>
#include <stdint.h>

typedef short short16 __attribute__((ext_vector_type(16)));
typedef float float8 __attribute__((ext_vector_type(8)));
typedef _Float16 half16 __attribute__((ext_vector_type(16)));
typedef unsigned int u32;

static constexpr int NT = 256, BN = 128;

__device__ __forceinline__ u32 rne16(float f)               // fp32 -> bf16 bits, round to nearest even (finite inputs)
{
    u32 u = __builtin_bit_cast(u32, f);
    return (u + 0x7fffu + ((u >> 16) & 1u)) >> 16;
}
__device__ __forceinline__ float bf2f(u32 h) { return __builtin_bit_cast(float, h << 16); }

// 4 consecutive x values (as fp32, exact for fp16 / bf16 inputs) -> P pieces of 4 bf16 (8 bytes each)
template <int P>
__device__ __forceinline__ void split4(const float (&v)[4], uint2 (&o)[3])
{
    u32 h[3][4];
    #pragma unroll
    for (int j = 0; j < 4; j++) {
        float r = v[j];
        #pragma unroll
        for (int p = 0; p < P; p++) {
            u32 b = rne16(r);
            h[p][j] = b;
            r = r - bf2f(b);                 // exact: the rounding residual of an fp32 value to 8 mantissa bits
        }
    }
    #pragma unroll
    for (int p = 0; p < P; p++) o[p] = make_uint2(h[p][0] | (h[p][1] << 16), h[p][2] | (h[p][3] << 16));
}

__device__ __forceinline__ uint2 half4(const float (&v)[4])
{
    u32 h[4];
    #pragma unroll
    for (int j = 0; j < 4; j++) h[j] = __builtin_bit_cast(unsigned short, (_Float16)v[j]);
    return make_uint2(h[0] | (h[1] << 16), h[2] | (h[3] << 16));
}

template <bool WH> __device__ __forceinline__ float8 wmma(short16 a, short16 b, float8 c)      // WH: both operands are fp16, else bf16
{
    if constexpr (WH) return __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(__builtin_bit_cast(half16, a), __builtin_bit_cast(half16, b), c);
    else return __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32(a, b, c);
}

// 4 x values: the caller loads `raw` (+0 in a row it does not have) and value() converts it where x is staged. The load must stay alone: with its conversion
// next to it, inside the row test, the compiler waits for each x load before it issues the next one (gfx1151: one memory round trip per x item and K step,
// ahead of the weights of the step).
template <typename IN> struct XLoad;
template <> struct XLoad<float> {           // 4 fp32 = 16 bytes
    typedef float4 raw;
    static __device__ __forceinline__ void value(const float4& q, float (&v)[4])
    {
        v[0] = q.x; v[1] = q.y; v[2] = q.z; v[3] = q.w;
    }
};
template <> struct XLoad<_Float16> {        // 4 fp16 = 8 bytes
    typedef uint2 raw;
    static __device__ __forceinline__ void value(const uint2& r, float (&v)[4])
    {
        const u32 a = r.x, b = r.y;
        v[0] = (float)__builtin_bit_cast(_Float16, (unsigned short)(a & 0xffff)); v[1] = (float)__builtin_bit_cast(_Float16, (unsigned short)(a >> 16));
        v[2] = (float)__builtin_bit_cast(_Float16, (unsigned short)(b & 0xffff)); v[3] = (float)__builtin_bit_cast(_Float16, (unsigned short)(b >> 16));
    }
};
template <> struct XLoad<unsigned short> {  // 4 bf16 = 8 bytes
    typedef uint2 raw;
    static __device__ __forceinline__ void value(const uint2& r, float (&v)[4])
    {
        const u32 a = r.x, b = r.y;
        v[0] = bf2f(a & 0xffff); v[1] = bf2f(a >> 16); v[2] = bf2f(b & 0xffff); v[3] = bf2f(b >> 16);
    }
};

// a result element: YK 0 fp32 | 1 fp16 | 2 bf16 | 3 rounded to bf16, stored as fp16 | 4 rounded to bf16, stored as fp32 (the casts a caller launched after the product)
__device__ __forceinline__ void put(void* y, size_t i, float v, int yk)
{
    if (yk == 0) { ((float*)y)[i] = v; return; }
    if (yk == 1) { ((_Float16*)y)[i] = (_Float16)v; return; }
    u32 b = rne16(v);
    if (yk == 2) ((unsigned short*)y)[i] = (unsigned short)b;
    else if (yk == 3) ((_Float16*)y)[i] = (_Float16)bf2f(b);
    else ((float*)y)[i] = bf2f(b);
}

template <typename IN, int P, bool WH, int MT, int KS, int H>
__global__ void __launch_bounds__(NT) wdmm_k(const IN* __restrict__ x, const unsigned short* __restrict__ w, void* __restrict__ y,
                                             int M, int N, int K, int ldx, int ldw, int ldy, int yk, int rot)
{
    x += (size_t)blockIdx.z * K;                  // gridDim.z cuts of the columns, K wide each: cut z adds up its own columns into y[z]
    w += (size_t)blockIdx.z * K;
    y = (float*)y + (size_t)blockIdx.z * M * ldy;
    constexpr int BM = 32 * MT, LDK = KS + 8;     // LDK: padded LDS row (bf16 elements)
    constexpr int XQ = BM * KS / 4 / NT;     // 4-value x items per thread per step (KS 32, MT 1 / 2 / 4: 1 / 2 / 4)
    constexpr int XI = BM * KS / 4;          // x items per step
    constexpr int WQ = BN * KS / 8 / NT;     // 8-bf16 weight items per thread per step (KS 32: 2)
    __shared__ unsigned short xs[P][H][BM * LDK];       // H start steps inside a block: group h of BN / H weight rows reads its own k range
    __shared__ unsigned short ws[BN * LDK];

    const int t = threadIdx.x, lane = t & 31, wv = t >> 5, wm = wv & 1, wn = wv >> 1;
    const int n0 = blockIdx.x * BN, m0 = blockIdx.y * BM;
    constexpr int XQN = XQ > 0 ? XQ : 1;
    static_assert(XQ * NT == XI && WQ * NT * 8 == BN * KS, "tile");

    const int nk = K / KS, k0 = (int)(blockIdx.x * (u32)rot * (128 / KS) % (u32)nk);       // in units of 128 columns: a row's bits do not depend on KS
    auto at = [&](int s, int h) { int k = k0 + s + h * (K / 128 / H) * (128 / KS); k = k < nk ? k : k - nk; return k < nk ? k : k - nk; };
    typename XLoad<IN>::raw xr[H][XQN];
    uint4 wr[WQ];
    auto load = [&](int ks) {
        #pragma unroll
        for (int h = 0; h < H; h++)
            #pragma unroll
            for (int q = 0; q < XQN; q++) {
                int it = t + q * NT, row = it / (KS / 4), c = it % (KS / 4);
                const bool ok = it < XI && m0 + row < M;
                xr[h][q] = ok ? *reinterpret_cast<const typename XLoad<IN>::raw*>(x + (size_t)(m0 + row) * ldx + at(ks, h) * KS + c * 4) : typename XLoad<IN>::raw{};
            }
        #pragma unroll
        for (int q = 0; q < WQ; q++) {
            int it = t + q * NT, row = it / (KS / 8), c = it % (KS / 8);
            bool ok = n0 + row < N;
            wr[q] = ok ? *reinterpret_cast<const uint4*>(w + (size_t)(n0 + row) * ldw + at(ks, row / (BN / H)) * KS + c * 8) : make_uint4(0, 0, 0, 0);
        }
    };
    auto store = [&]() {
        #pragma unroll
        for (int h = 0; h < H; h++)
            #pragma unroll
            for (int q = 0; q < XQN; q++) {
                int it = t + q * NT, row = it / (KS / 4), c = it % (KS / 4);
                if (it < XI) {
                    float v[4];
                    XLoad<IN>::value(xr[h][q], v);
                    uint2 o[3];
                    if constexpr (WH) o[0] = half4(v);
                    else split4<P>(v, o);
                    #pragma unroll
                    for (int p = 0; p < P; p++) *reinterpret_cast<uint2*>(&xs[p][h][row * LDK + c * 4]) = o[p];
                }
            }
        #pragma unroll
        for (int q = 0; q < WQ; q++) {
            int it = t + q * NT, row = it / (KS / 8), c = it % (KS / 8);
            *reinterpret_cast<uint4*>(&ws[row * LDK + c * 8]) = wr[q];
        }
    };

    float8 acc[MT][2];
    #pragma unroll
    for (int a = 0; a < MT; a++) { acc[a][0] = float8{0, 0, 0, 0, 0, 0, 0, 0}; acc[a][1] = acc[a][0]; }

    load(0);
    store();
    __syncthreads();
    for (int ks = 0; ks < nk; ks++) {
        if (ks + 1 < nk) load(ks + 1);
        #pragma unroll
        for (int kk = 0; kk < KS / 16; kk++) {
            short16 b0 = *reinterpret_cast<const short16*>(&ws[(wn * 32 + (lane & 15)) * LDK + kk * 16]);
            short16 b1 = *reinterpret_cast<const short16*>(&ws[(wn * 32 + 16 + (lane & 15)) * LDK + kk * 16]);
            #pragma unroll
            for (int a = 0; a < MT; a++) {
                float8 z0 = float8{0, 0, 0, 0, 0, 0, 0, 0}, z1 = z0;     // one 16-wide k step (all pieces, smallest first), added to acc in fp32
                #pragma unroll
                for (int p = P - 1; p >= 0; p--) {
                    short16 av = *reinterpret_cast<const short16*>(&xs[p][wn * H / 4][(wm * 16 * MT + a * 16 + (lane & 15)) * LDK + kk * 16]);
                    z0 = wmma<WH>(av, b0, z0);
                    z1 = wmma<WH>(av, b1, z1);
                }
                acc[a][0] += z0;
                acc[a][1] += z1;
            }
        }
        if (ks + 1 < nk) {
            __syncthreads();
            store();
            __syncthreads();
        }
    }
    #pragma unroll
    for (int a = 0; a < MT; a++) {
        #pragma unroll
        for (int i = 0; i < 8; i++) {
            int r = m0 + wm * 16 * MT + a * 16 + 2 * i + (lane >> 4);
            if (r >= M) continue;
            #pragma unroll
            for (int h = 0; h < 2; h++) {
                int c = n0 + wn * 32 + h * 16 + (lane & 15);
                if (c < N) put(y, (size_t)r * ldy + c, acc[a][h][i], yk);
            }
        }
    }
}

template <typename IN, int P, bool WH = false>
static int go(const void* x, const void* w, void* y, int M, int N, int K, int ldx, int ldw, int ldy, int mt, int ks, int hp, int rot, int yk, int cuts, hipStream_t st)
{
    dim3 g((N + BN - 1) / BN, (M + 32 * mt - 1) / (32 * mt), cuts);
#define WDMM_TILE(MT, KS, H) if (mt == MT && ks == KS && hp == H) { wdmm_k<IN, P, WH, MT, KS, H><<<g, NT, 0, st>>>((const IN*)x, (const unsigned short*)w, y, M, N, K, ldx, ldw, ldy, yk, rot); return 0; }
    WDMM_TILE(1, 32, 1) WDMM_TILE(2, 32, 1) WDMM_TILE(1, 64, 1) WDMM_TILE(2, 64, 1) WDMM_TILE(1, 128, 1) WDMM_TILE(1, 32, 4)
    if constexpr (P <= 2) { WDMM_TILE(1, 64, 4) WDMM_TILE(2, 32, 4) }          // P x H x-tiles of LDS
#undef WDMM_TILE
    return -1;
}

// ---- the same product on the 8.25-bit planes of graph/block_exp (int8 codes, one step byte per unit of 32 inputs), for M <= 64 rows ----
// Planes by output (q [N][K], s [N][K / 32]) or, COLS, by input (q [K][N], s [K / 32][N]); step = fp32 pattern (s + base) << 19. An int8 code is exact in bf16 and in
// fp16, so x picks the WMMA (WH: fp16, else bf16; an fp32 x is P = 3 bf16 pieces) and the step is never multiplied into a 16-bit weight: the two 16-column slices of a
// unit add up in a zeroed fp32 tile z, then acc = fma(z, step, acc). A block owns BN columns x 32 * MT rows (MT = 2 for M > 32) and reads its codes once for all of them.
// Every row runs the same sums in the same order in both tiles and in any place of them, so a row's bits depend neither on M nor on its place.
template <typename IN, int P, bool WH, int KS, int H, bool COLS, int MT>
__global__ void __launch_bounds__(NT) wdmm8_k(const IN* __restrict__ x, const int8_t* __restrict__ q, const uint8_t* __restrict__ s, int base, void* __restrict__ y,
                                              int M, int N, int K, int ldx, size_t ldq, size_t lds, int yk, int rot)
{
    const size_t cut = blockIdx.z;                             // gridDim.z cuts of the columns, K wide each: codes and steps move together
    x += cut * K;
    q += cut * K * (COLS ? ldq : 1);
    s += cut * (K / 32) * (COLS ? lds : 1);
    y = (float*)y + cut * M * N;
    constexpr int BM = 32 * MT, LDK = KS + 8, U = KS / 32;
    constexpr int XI = BM * KS / 4, XQ = XI / NT, XQN = XQ > 0 ? XQ : 1;      // 4-value x items per step / per thread
    constexpr int WQ = BN * KS / 16 / NT;                                      // 16-code weight items per thread per step
    __shared__ unsigned short xs[P][H][BM * LDK];
    __shared__ unsigned short ws[BN * LDK];
    __shared__ float ss[BN][U];

    const int t = threadIdx.x, lane = t & 31, wv = t >> 5, wm = wv & 1, wn = wv >> 1;
    const int n0 = blockIdx.x * BN, m0 = 0;
    static_assert(XQ * NT == XI && WQ * NT * 16 == BN * KS, "tile");

    const int nk = K / KS, k0 = (int)(blockIdx.x * (u32)rot * (128 / KS) % (u32)nk);
    auto at = [&](int st, int h) { int k = k0 + st + h * (K / 128 / H) * (128 / KS); k = k < nk ? k : k - nk; return k < nk ? k : k - nk; };
    typename XLoad<IN>::raw xr[H][XQN];
    uint4 wr[WQ];
    u32 sr[U];                                                 // by input: the steps of 4 outputs per unit; by output: sr[0] = the U steps of one output
    auto load = [&](int st) {
        #pragma unroll
        for (int h = 0; h < H; h++)
            #pragma unroll
            for (int i = 0; i < XQN; i++) {
                int it = t + i * NT, row = it / (KS / 4), c = it % (KS / 4);
                const bool ok = it < XI && m0 + row < M;
                xr[h][i] = ok ? *reinterpret_cast<const typename XLoad<IN>::raw*>(x + (size_t)(m0 + row) * ldx + at(st, h) * KS + c * 4) : typename XLoad<IN>::raw{};
            }
        if constexpr (COLS) {
            // item = 4 inputs x 4 outputs: four dwords, one per input row; consecutive threads read consecutive outputs
            #pragma unroll
            for (int i = 0; i < WQ; i++) {
                int it = t + i * NT, nq = it % (BN / 4), kq = it / (BN / 4);
                bool ok = n0 + 4 * nq < N;
                const size_t k = (size_t)at(st, nq / (BN / 4 / H)) * KS + 4 * kq;
                const int8_t* p = q + k * ldq + n0 + 4 * nq;
                wr[i] = ok ? make_uint4(*reinterpret_cast<const u32*>(p), *reinterpret_cast<const u32*>(p + ldq),
                                        *reinterpret_cast<const u32*>(p + 2 * ldq), *reinterpret_cast<const u32*>(p + 3 * ldq))
                           : make_uint4(0, 0, 0, 0);
            }
            const int nq = t % (BN / 4), u = t / (BN / 4);
            if (u < U && n0 + 4 * nq < N)
                sr[0] = *reinterpret_cast<const u32*>(s + (size_t)(at(st, nq / (BN / 4 / H)) * U + u) * lds + n0 + 4 * nq);
        } else {
            #pragma unroll
            for (int i = 0; i < WQ; i++) {
                int it = t + i * NT, row = it / (KS / 16), c = it % (KS / 16);
                bool ok = n0 + row < N;
                wr[i] = ok ? *reinterpret_cast<const uint4*>(q + (size_t)(n0 + row) * ldq + at(st, row / (BN / H)) * KS + c * 16) : make_uint4(0, 0, 0, 0);
            }
            if (t < BN && n0 + t < N) {
                const uint8_t* p = s + (size_t)(n0 + t) * lds + at(st, t / (BN / H)) * U;
                if constexpr (U == 1) sr[0] = *p;
                else if constexpr (U == 2) sr[0] = *reinterpret_cast<const uint16_t*>(p);
                else sr[0] = *reinterpret_cast<const u32*>(p);
            }
        }
    };
    auto code = [](u32 byte) -> u32 {                          // int8 -> the 16-bit operand, exact
        const float f = (float)(int8_t)(byte & 255u);
        if constexpr (WH) return __builtin_bit_cast(unsigned short, (_Float16)f);
        else return __builtin_bit_cast(u32, f) >> 16;
    };
    auto pack4 = [&](u32 a, u32 b, u32 c, u32 d) { return make_uint2(code(a) | (code(b) << 16), code(c) | (code(d) << 16)); };
    auto stepf = [&](u32 byte) { return __builtin_bit_cast(float, (u32)((int)(byte & 255u) + base) << 19); };
    auto store = [&]() {
        #pragma unroll
        for (int h = 0; h < H; h++)
            #pragma unroll
            for (int i = 0; i < XQN; i++) {
                int it = t + i * NT, row = it / (KS / 4), c = it % (KS / 4);
                if (it < XI) {
                    float v[4];
                    XLoad<IN>::value(xr[h][i], v);
                    uint2 o[3];
                    if constexpr (WH) o[0] = half4(v);
                    else split4<P>(v, o);
                    #pragma unroll
                    for (int p = 0; p < P; p++) *reinterpret_cast<uint2*>(&xs[p][h][row * LDK + c * 4]) = o[p];
                }
            }
        if constexpr (COLS) {
            #pragma unroll
            for (int i = 0; i < WQ; i++) {
                int it = t + i * NT, nq = it % (BN / 4), kq = it / (BN / 4);
                const u32 d0 = wr[i].x, d1 = wr[i].y, d2 = wr[i].z, d3 = wr[i].w;
                #pragma unroll
                for (int j = 0; j < 4; j++)                    // 4 x 4 bytes transposed: output 4 nq + j, inputs 4 kq .. + 3
                    *reinterpret_cast<uint2*>(&ws[(4 * nq + j) * LDK + 4 * kq]) = pack4(d0 >> (8 * j), d1 >> (8 * j), d2 >> (8 * j), d3 >> (8 * j));
            }
            const int nq = t % (BN / 4), u = t / (BN / 4);
            if (u < U && n0 + 4 * nq < N)
                #pragma unroll
                for (int j = 0; j < 4; j++) ss[4 * nq + j][u] = stepf(sr[0] >> (8 * j));
        } else {
            #pragma unroll
            for (int i = 0; i < WQ; i++) {
                int it = t + i * NT, row = it / (KS / 16), c = it % (KS / 16);
                const u32 d[4] = {wr[i].x, wr[i].y, wr[i].z, wr[i].w};
                #pragma unroll
                for (int j = 0; j < 4; j++)
                    *reinterpret_cast<uint2*>(&ws[row * LDK + c * 16 + 4 * j]) = pack4(d[j], d[j] >> 8, d[j] >> 16, d[j] >> 24);
            }
            if (t < BN && n0 + t < N)
                #pragma unroll
                for (int u = 0; u < U; u++) ss[t][u] = stepf(sr[0] >> (8 * u));
        }
    };

    float8 acc[MT][2];
    #pragma unroll
    for (int a = 0; a < MT; a++) { acc[a][0] = float8{0, 0, 0, 0, 0, 0, 0, 0}; acc[a][1] = acc[a][0]; }
    const int c0 = wn * 32 + (lane & 15), c1 = c0 + 16;        // this lane's two output columns in the block

    load(0);
    store();
    __syncthreads();
    for (int st = 0; st < nk; st++) {
        if (st + 1 < nk) load(st + 1);
        #pragma unroll
        for (int u = 0; u < U; u++) {
            float8 z[MT][2];
            #pragma unroll
            for (int a = 0; a < MT; a++) { z[a][0] = float8{0, 0, 0, 0, 0, 0, 0, 0}; z[a][1] = z[a][0]; }
            #pragma unroll
            for (int p = P - 1; p >= 0; p--) {
                #pragma unroll
                for (int kk = 2 * u; kk < 2 * u + 2; kk++) {
                    short16 b0 = *reinterpret_cast<const short16*>(&ws[c0 * LDK + kk * 16]);
                    short16 b1 = *reinterpret_cast<const short16*>(&ws[c1 * LDK + kk * 16]);
                    #pragma unroll
                    for (int a = 0; a < MT; a++) {
                        short16 av = *reinterpret_cast<const short16*>(&xs[p][wn * H / 4][(wm * 16 * MT + a * 16 + (lane & 15)) * LDK + kk * 16]);
                        z[a][0] = wmma<WH>(av, b0, z[a][0]);
                        z[a][1] = wmma<WH>(av, b1, z[a][1]);
                    }
                }
            }
            const float s0 = ss[c0][u], s1 = ss[c1][u];
            #pragma unroll
            for (int a = 0; a < MT; a++)
                #pragma unroll
                for (int i = 0; i < 8; i++) { acc[a][0][i] = __builtin_fmaf(z[a][0][i], s0, acc[a][0][i]); acc[a][1][i] = __builtin_fmaf(z[a][1][i], s1, acc[a][1][i]); }
        }
        if (st + 1 < nk) {
            __syncthreads();
            store();
            __syncthreads();
        }
    }
    #pragma unroll
    for (int a = 0; a < MT; a++)
        #pragma unroll
        for (int i = 0; i < 8; i++) {
            int r = m0 + wm * 16 * MT + a * 16 + 2 * i + (lane >> 4);
            if (r >= M) continue;
            #pragma unroll
            for (int h = 0; h < 2; h++) {
                int c = n0 + wn * 32 + h * 16 + (lane & 15);
                if (c < N) put(y, (size_t)r * N + c, acc[a][h][i], yk);
            }
        }
}

template <typename IN, int P, bool WH, bool COLS>
static int go8(const void* x, const void* q, const void* s, int base, void* y, int M, int N, int K, int ldx, size_t ldq, size_t lds, int ks, int hp, int rot, int yk, int cuts, hipStream_t st)
{
    dim3 g((N + BN - 1) / BN, 1, cuts);
#define WDMM8_TILE(KS, H, MT) \
    if constexpr ((P * H * 32 * MT + BN) * (KS + 8) * 2 + BN * KS / 8 <= 65536) \
        if (ks == KS && hp == H && (M > 32) == (MT == 2)) { wdmm8_k<IN, P, WH, KS, H, COLS, MT><<<g, NT, 0, st>>>((const IN*)x, (const int8_t*)q, (const uint8_t*)s, base, y, M, N, K, ldx, ldq, lds, yk, rot); return 0; }
    WDMM8_TILE(32, 1, 1) WDMM8_TILE(64, 1, 1) WDMM8_TILE(128, 1, 1) WDMM8_TILE(32, 4, 1) WDMM8_TILE(64, 4, 1)
    WDMM8_TILE(32, 1, 2) WDMM8_TILE(64, 1, 2) WDMM8_TILE(128, 1, 2) WDMM8_TILE(32, 4, 2) WDMM8_TILE(64, 4, 2)
#undef WDMM8_TILE
    return -1;
}

template <bool COLS, typename... A>
static int pick8(int x_kind, int pieces, int wh, A... a)
{
    if (x_kind == 0) {
        if (wh) return pieces == 1 ? go8<float, 1, true, COLS>(a...) : -2;
        if (pieces == 3) return go8<float, 3, false, COLS>(a...);
        return pieces == 1 ? go8<float, 1, false, COLS>(a...) : -2;
    }
    if (pieces != 1) return -2;
    if (x_kind == 1) return wh ? go8<_Float16, 1, true, COLS>(a...) : go8<_Float16, 1, false, COLS>(a...);
    if (x_kind == 2) return wh ? go8<unsigned short, 1, true, COLS>(a...) : go8<unsigned short, 1, false, COLS>(a...);
    return -2;
}

extern "C" {
int wdmm_api() { return 10; }
// x_kind 0 fp32 (pieces 1..3), 1 fp16 (pieces 1..2), 2 bf16 (1 piece); 1 piece = x rounded to bf16; 3 fp16 / 4 fp32 rounded to fp16: w is fp16 (1 piece); y_kind: put(); K % 32 == 0; ldx / ldw / ldy in elements; x rows 16-byte (fp32) / 8-byte aligned,
// w rows 16-byte aligned. cuts > 1: y is fp32 [cuts, M, ldy], partial sums over K / cuts columns each. mt = 1 / 2: 32 / 64 rows per block tile, ks = K step, a divisor of K, hp = start steps inside a block, rot = 128-column steps between the starts of two blocks (the tiles of go()). Returns 0, or < 0 when the shape / kind is refused (nothing launched).
int wdmm_launch(const void* x, int x_kind, int pieces, const void* w, void* y, int M, int N, int K, int ldx, int ldw, int ldy, int mt, int ks, int hp, int rot, int y_kind, int cuts, void* stream)
{
    if (M < 1 || N < 1 || mt < 1 || ks < 32 || K < ks || K % ks || y_kind < 0 || y_kind > 4 || rot < 0 || cuts < 1 || (cuts > 1 && (y_kind || K % cuts || K / cuts % ks))) return -1;
    K /= cuts;
    hipStream_t st = (hipStream_t)stream;
    if (x_kind == 0) {
        if (pieces == 3) return go<float, 3>(x, w, y, M, N, K, ldx, ldw, ldy, mt, ks, hp, rot, y_kind, cuts, st);
        else if (pieces == 2) return go<float, 2>(x, w, y, M, N, K, ldx, ldw, ldy, mt, ks, hp, rot, y_kind, cuts, st);
        else if (pieces == 1) return go<float, 1>(x, w, y, M, N, K, ldx, ldw, ldy, mt, ks, hp, rot, y_kind, cuts, st);
    } else if (x_kind == 1) {
        if (pieces == 2) return go<_Float16, 2>(x, w, y, M, N, K, ldx, ldw, ldy, mt, ks, hp, rot, y_kind, cuts, st);
        else if (pieces == 1) return go<_Float16, 1>(x, w, y, M, N, K, ldx, ldw, ldy, mt, ks, hp, rot, y_kind, cuts, st);
    } else if (x_kind == 2) {
        if (pieces != 1) return -2;
        return go<unsigned short, 1>(x, w, y, M, N, K, ldx, ldw, ldy, mt, ks, hp, rot, y_kind, cuts, st);
    } else if (x_kind == 3 && pieces == 1) return go<_Float16, 1, true>(x, w, y, M, N, K, ldx, ldw, ldy, mt, ks, hp, rot, y_kind, cuts, st);
    else if (x_kind == 4 && pieces == 1) return go<float, 1, true>(x, w, y, M, N, K, ldx, ldw, ldy, mt, ks, hp, rot, y_kind, cuts, st);
    return -2;
}
// The 8.25-bit planes: x_kind 0 fp32 | 1 fp16 | 2 bf16; wh: x rounded to fp16 on the fp16 WMMA, else bf16 pieces (3 = an fp32 x exactly, 1 = x rounded to bf16).
// cols: q [K][N], s [K / 32][N] (N % 4 == 0), else q [N][K], s [N][K / 32]; contiguous. M <= 64 (a tile that does not fit the LDS is refused), K % ks == 0, x rows as in wdmm_launch; ks / hp as there; y [M][N] in y_kind,
// or fp32 [cuts][M][N] partial sums. Returns 0, or < 0 when refused (nothing launched).
int wdmm8_launch(const void* x, int x_kind, int pieces, int wh, const void* q, const void* s, int base, int cols, void* y, int M, int N, int K, int ldx, int ks, int hp, int rot, int y_kind, int cuts, void* stream)
{
    if (M < 1 || M > 64 || N < 1 || ks < 32 || K < ks || K % ks || y_kind < 0 || y_kind > 4 || rot < 0 || cuts < 1 || (cuts > 1 && (y_kind || K % cuts || K / cuts % ks))) return -1;
    if (cols && N % 4) return -1;
    const size_t ldq = cols ? N : K, lds = cols ? N : K / 32;       // of the whole matrix: a cut moves inside a row
    K /= cuts;
    hipStream_t st = (hipStream_t)stream;
    return cols ? pick8<true>(x_kind, pieces, wh, x, q, s, base, y, M, N, K, ldx, ldq, lds, ks, hp, rot, y_kind, cuts, st)
                : pick8<false>(x_kind, pieces, wh, x, q, s, base, y, M, N, K, ldx, ldq, lds, ks, hp, rot, y_kind, cuts, st);
}
}
