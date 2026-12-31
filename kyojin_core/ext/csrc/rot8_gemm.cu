// SPDX-License-Identifier: MIT
// Many-row product in int8 after a rotation: Y [M, N] = X [M, K] @ W [N, K]^T, all fp16 / stored bytes outside (backends/rot8_gemm.py).
//
// Every 256 values of K of both operands go through R = H diag(s): s = fixed signs, H = the 256-point Walsh-Hadamard matrix (Sylvester order, not
// normalized). R R^T = 256 I, so (R x) . (R w) = 256 x . w: the product does not change, but an outlier spreads over its 256 neighbours and ONE int8 scale
// a row (largest value / 127) is enough on each side. The int8 x int8 sums are then whole int32 dot products over K.
//
//   rot8_rows    rows -> int8 codes + one fp32 scale a row (largest rotated value, then the codes). What the codes come from waits in registers: one read
//                of the row, two only for rows too long for that. Nothing else in memory
//   rot8_dot     codes x codes -> fp16, saturated, or silu(g) * u of two products. |sum| <= K * 127^2: exact while K <= 133144
#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <math.h>
#include <stdint.h>
#include <string.h>

namespace {

typedef uint32_t u32;
#define R8_FN __device__ __forceinline__

constexpr int BLOCK = 256;         // size-ok: points of the transform
constexpr int LANES = 32, EACH = BLOCK / LANES, WARPS = 8, THREADS = LANES * WARPS;
constexpr float TOP = 127.f;

// bit i set = value i of a block changes sign before the transform (tests/backends/test_rot8_gemm.py reads this line)
__constant__ u32 FLIP[8] = {0x93402fd1u, 0xc56fce27u, 0x763d6096u, 0xc6b8bea1u, 0x07c26361u, 0x869ac806u, 0x925885f3u, 0xb725075cu};

R8_FN float as_f32(u32 u) { float f; memcpy(&f, &u, 4); return f; }

// index i = 8 * lane + e: index bits 0-2 pair values of one lane, bits 3-7 pair lanes
R8_FN void rotate(float* v, int lane)
{
    const u32 flip = FLIP[lane >> 2] >> (EACH * (lane & 3));
#pragma unroll
    for (int i = 0; i < EACH; i++) v[i] = as_f32(__float_as_uint(v[i]) ^ (((flip >> i) & 1u) << 31));
#pragma unroll
    for (int d = 1; d < EACH; d *= 2)
#pragma unroll
        for (int i = 0; i < EACH; i++)
            if (!(i & d)) {
                const float a = v[i], b = v[i + d];
                v[i] = a + b;
                v[i + d] = a - b;
            }
#pragma unroll
    for (int d = 1; d < LANES; d *= 2) {
        const bool up = lane & d;
#pragma unroll
        for (int i = 0; i < EACH; i++) {
            const float o = __shfl_xor_sync(0xffffffffu, v[i], d);
            v[i] = up ? o - v[i] : v[i] + o;
        }
    }
}

// ---- readers: take(): what a lane keeps of block b of a row; values(): its 8 rotated values from that, in an order of its own, in units of 1 / unit();
// placed(): their codes as the 8 bytes from 8 * the returned lane on
struct Half
{
    const uint16_t* x;
    size_t ld;
    R8_FN float unit() const { return 1.f; }
    R8_FN void start(int) {}
    struct Held { float v[EACH]; };
    R8_FN void take(int row, int b, int lane, Held& to) const
    {
        float* const v = to.v;
        const uint4 u = *reinterpret_cast<const uint4*>(x + row * ld + b * BLOCK + lane * EACH);
        const u32 w[4] = {u.x, u.y, u.z, u.w};
#pragma unroll
        for (int i = 0; i < EACH; i++) v[i] = __half2float(__ushort_as_half((unsigned short)(w[i >> 1] >> (16 * (i & 1)))));
        rotate(v, lane);
    }
    R8_FN void values(const Held& from, float* v) const
    {
#pragma unroll
        for (int i = 0; i < EACH; i++) v[i] = from.v[i];
    }
    static R8_FN int placed(u32*, int lane) { return lane; }
};

// e2m1 nibbles [N][K / 2], e4m3 scale [N][K / 16], one global scale. The tensor cores rotate: H256 = H16 x H16, first inside the 16 values of a scale (exact in
// fp16), then, scaled, across the 16 groups. mma m16n8k16 leaves its sums where the next one wants its second operand, no value changes lanes between the two
struct Nvfp4
{
    const uint8_t *q, *s;
    float g;
    int K;
    u32 h[4], flip[2][2];                                      // H16 as a first operand; the sign changes of the bytes a lane reads
    R8_FN float unit() const { return g * 0x1p7f; }
    static R8_FN u32 signs(int r, int c)                       // (+-1, +-1) of columns c, c + 1 of row r
    {
        return 0x3c003c00u | (u32)(__popc(r & c) & 1) << 15 | (u32)(__popc(r & (c + 1)) & 1) << 31;
    }
    R8_FN void start(int lane)
    {
        const int r = lane >> 2, c = 2 * (lane & 3);
#pragma unroll
        for (int t = 0; t < 4; t++) h[t] = signs(r + 8 * (t & 1), c + 8 * (t >> 1));
#pragma unroll
        for (int t = 0; t < 4; t++) {
            const int i = 16 * (r + 8 * (t >> 1)) + c + 8 * (t & 1);
            const u32 f = FLIP[i >> 5] >> (i & 31);
            flip[t >> 1][t & 1] = (f & 1u) << 3 | (f & 2u) << 6;
        }
    }
    static R8_FN u32 values(u32 byte)                          // two nibbles -> two fp16, 2^-14 of their value: the fields go into exponent + mantissa
    {
        const u32 t = (byte & 0x0fu) | (byte & 0xf0u) << 12;
        return (t & 0x00070007u) << 9 | (t & 0x00080008u) << 12;
    }
    static R8_FN u32 times(u32 a, u32 b)
    {
        u32 r;
        asm("mul.rn.f16x2 %0, %1, %2;" : "=r"(r) : "r"(a), "r"(b));
        return r;
    }
    struct Held { u32 z[2][2]; };                               // the scaled groups in fp16: half the registers of the values, two instructions away from them
    R8_FN void take(int row, int b, int lane, Held& to) const
    {
#pragma unroll
        for (int e = 0; e < 2; e++) {                          // groups 8 e .. 8 e + 7
            const uint2 c = *reinterpret_cast<const uint2*>(q + (size_t)row * (K / 2) + b * (BLOCK / 2) + ((lane >> 2) + 8 * e) * 8);
            const u32 n = *reinterpret_cast<const uint16_t*>(s + (size_t)row * (K / 16) + b * (BLOCK / 16) + 2 * (lane & 3) + 8 * e);
            const int at = 8 * (lane & 3);
            const u32 x0 = values((c.x >> at & 255u) ^ flip[e][0]), x1 = values((c.y >> at & 255u) ^ flip[e][1]), t = (n & 255u) | n >> 8 << 16;
            const u32 f = times((t & 0x007f007fu) << 7 | (t & 0x00800080u) << 8, 0x78007800u);          // 2^7 of the two scales
            u32 y0 = 0, y1 = 0;
            asm volatile("mma.sync.aligned.m16n8k16.row.col.f16.f16.f16.f16 {%0,%1}, {%2,%3,%4,%5}, {%6,%7}, {%0,%1};\n"
                         : "+r"(y0), "+r"(y1) : "r"(h[0]), "r"(h[1]), "r"(h[2]), "r"(h[3]), "r"(x0), "r"(x1));
            to.z[0][e] = times(y0, f);
            to.z[1][e] = times(y1, f);
        }
    }
    R8_FN void values(const Held& from, float* v) const
    {
#pragma unroll
        for (int u = 0; u < 2; u++) {
            float* const d = v + 4 * u;
            d[0] = d[1] = d[2] = d[3] = 0.f;
            asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n"
                         : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3]) : "r"(h[0]), "r"(h[1]), "r"(h[2]), "r"(h[3]), "r"(from.z[u][0]), "r"(from.z[u][1]));
        }
    }
    // a lane holds index bits 0, 7, 3 of a block and stands for bits 1, 2, 4, 5, 6: it trades bit 3 for bit 1, then bit 7 for bit 2
    static R8_FN int placed(u32* w, int lane)
    {
        const u32 r = __shfl_xor_sync(0xffffffffu, lane & 1 ? w[0] : w[1], 1);
        const u32 w0 = lane & 1 ? r : w[0], w1 = lane & 1 ? w[1] : r;
        const u32 low = (w0 & 0xffffu) | w1 << 16, high = w0 >> 16 | (w1 & 0xffff0000u);
        const u32 o = __shfl_xor_sync(0xffffffffu, lane & 2 ? low : high, 2);
        w[0] = lane & 2 ? o : low;
        w[1] = lane & 2 ? high : o;
        return (lane & 1) | (lane >> 2) << 1 | (lane & 2) << 3;
    }
};

// v * inv, |v * inv| <= 127 up to a rounding: the sum with 1.5 * 2^23 leaves the nearest integer in its low bits
R8_FN u32 four(const float* v, float inv)
{
    u32 w = 0;
#pragma unroll
    for (int i = 0; i < 4; i++) w |= (__float_as_uint(__fmaf_rn(v[i], inv, 12582912.f)) & 255u) << (8 * i);
    return w;
}

// one block a row, its warps take the 256-value blocks in turn. HOLD > 0: a warp keeps its (at most HOLD) rotated blocks in registers until the row's
// peak is known, the row is read and rotated once. HOLD == 0 (longer rows): it rotates them a second time
template <class Reader, int HOLD>
__global__ void rot8_rows_k(Reader in, int8_t* __restrict__ out, float* __restrict__ scale, int K)
{
    __shared__ float peak[32];
    const int row = blockIdx.x, lane = threadIdx.x & (LANES - 1), warp = threadIdx.x / LANES, warps = blockDim.x / LANES, blocks = K / BLOCK;
    in.start(lane);
    typename Reader::Held held[HOLD ? HOLD : 1];
    float v[EACH], top = 0.f;
#pragma unroll
    for (int h = 0; h < (HOLD ? HOLD : 1); h++)
        for (int b = warp + h * warps; b < blocks; b += HOLD ? blocks : warps) {
            in.take(row, b, lane, held[h]);
            in.values(held[h], v);
#pragma unroll
            for (int i = 0; i < EACH; i++) top = fmaxf(top, fabsf(v[i]));
        }
#pragma unroll
    for (int d = 1; d < LANES; d *= 2) top = fmaxf(top, __shfl_xor_sync(0xffffffffu, top, d));
    if (lane == 0) peak[warp] = top;
    __syncthreads();
    for (int w = 0; w < warps; w++) top = fmaxf(top, peak[w]);
    const float inv = top > 0.f ? TOP / top : 0.f;
    if (threadIdx.x == 0) scale[row] = top * in.unit() / TOP;
    const auto store = [&](int b, const typename Reader::Held& of) {
        in.values(of, v);
        u32 w[2] = {four(v, inv), four(v + 4, inv)};
        const int at = Reader::placed(w, lane);
        *reinterpret_cast<uint2*>(out + (size_t)row * K + b * BLOCK + at * EACH) = make_uint2(w[0], w[1]);
    };
    if (HOLD) {
#pragma unroll
        for (int h = 0; h < (HOLD ? HOLD : 1); h++)
            if (warp + h * warps < blocks) store(warp + h * warps, held[h]);
    } else
        for (int b = warp; b < blocks; b += warps) {
            in.take(row, b, lane, held[0]);
            store(b, held[0]);
        }
}

// ---------------------------------------------------------------------------------------------------------------- the product
// Y = codes X [M][K] . codes W [N][K]^T, summed in int32 registers and stored as the result: SIDES 1  sum * scale * scale / 256 -> fp16, saturated;
// SIDES 2  silu(g) * u of two weights (gate, up) of the same rows, g and u rounded to fp16 first. No sum goes through memory.
// Block = 8 warps on BM rows x BN columns (SIDES 2: half of them of each weight), up to 128 sums a lane, one block an SM. The codes of WIN values of K are
// staged in shared memory, one window in use, one arriving. A staged row starts at chunk c ^ swizzle: the 8 rows of a fragment read come from 8 bank groups
constexpr int WIN = 64, KEPT = 2, BM = 128, GROUP_M = 16;          // size-ok: block geometry
template <int BN_> struct Geo
{
    static constexpr int BN = BN_, PN = BN == 256 ? 4 : 2, PM = WARPS / PN, MT = BM / PM / 16, NT = BN / PN / 8;
    static constexpr int STAGE = (BM + BN) * WIN, CHUNKS = (STAGE / 16 + THREADS - 1) / THREADS;
};
extern __shared__ __attribute__((aligned(16))) int8_t pool[];

R8_FN u32 in_shared(const void* p) { return (u32)__cvta_generic_to_shared(p); }
R8_FN int spot(int row, int chunk) { return row * WIN + ((chunk ^ ((row >> 1) & 3)) << 4); }
R8_FN void read4(u32* r, const int8_t* p)
{
    asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];\n" : "=r"(r[0]), "=r"(r[1]), "=r"(r[2]), "=r"(r[3]) : "r"(in_shared(p)));
}
R8_FN void dot(int* c, const u32* a, const u32* b)
{
    asm volatile("mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n"
                 : "+r"(c[0]), "+r"(c[1]), "+r"(c[2]), "+r"(c[3]) : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b[0]), "r"(b[1]));
}
R8_FN float sat16(float v) { return __half2float(__float2half_rn(fminf(fmaxf(v, -65504.f), 65504.f))); }

template <int SIDES, int COLUMNS>
__global__ void __launch_bounds__(THREADS, 1)
rot8_dot_k(const int8_t* __restrict__ X, const float* __restrict__ xs, const int8_t* __restrict__ W0, const float* __restrict__ ws0, const int8_t* __restrict__ W1,
           const float* __restrict__ ws1, uint16_t* __restrict__ y, int M, int N, int K, size_t ldy)
{
    typedef Geo<COLUMNS> G;
    constexpr int BN = G::BN, PN = G::PN, PM = G::PM, MT = G::MT, NT = G::NT, STAGE = G::STAGE, CHUNKS = G::CHUNKS;
    constexpr int COLS = BN / SIDES, EACH_N = NT / SIDES;      // columns of a block, column tiles of a warp, per weight
    auto staged = reinterpret_cast<int8_t (*)[STAGE]>(pool);
    // GROUP_M row tiles of one column tile are neighbours in the launch order: they read the same weights at the same time
    const int gm = (M + BM - 1) / BM, at = blockIdx.x, size = GROUP_M * (int)((N + COLS - 1) / COLS), g = at / size, eff = min(GROUP_M, gm - g * GROUP_M), i0 = at - g * size;
    const int bm = (g * GROUP_M + i0 % eff) * BM, bn = i0 / eff * COLS;
    const int lane = threadIdx.x & 31, warp = threadIdx.x >> 5, r0 = warp / PN * (BM / PM), c0 = warp % PN * (BN / PN / SIDES);

    const int8_t* from[CHUNKS];                                // null = past the last row or column: zeros
    int to[CHUNKS];
#pragma unroll
    for (int j = 0; j < CHUNKS; j++) {
        const int chunk = threadIdx.x + j * THREADS, row = chunk / (WIN / 16), c = chunk % (WIN / 16);
        to[j] = row < BM + BN ? spot(row, c) : -1;
        if (row < BM) from[j] = bm + row < M ? X + (size_t)(bm + row) * K + c * 16 : nullptr;
        else {                                                 // a chunk past the stage reads nothing, whatever it says
            const int n = row - BM, col = bn + (SIDES == 2 ? n % COLS : n);
            from[j] = col < N ? (SIDES == 2 && n >= COLS ? W1 : W0) + (size_t)col * K + c * 16 : nullptr;
        }
    }
    int sum[MT][NT][4];
#pragma unroll
    for (int i = 0; i < MT * NT * 4; i++) sum[0][0][i] = 0;

    const auto stage = [&](int8_t* dst, int k) {
#pragma unroll
        for (int j = 0; j < CHUNKS; j++)
            if (CHUNKS * THREADS * 16 == STAGE || to[j] >= 0) asm volatile("cp.async.cg.shared.global [%0], [%1], 16, %2;\n" :: "r"(in_shared(dst + to[j])), "l"(from[j] ? from[j] + k : X), "r"(from[j] ? 16 : 0));
        asm volatile("cp.async.commit_group;\n" ::);
    };
    // the operands of half a window wait in registers while the half before is multiplied: a lane never waits for a load
    struct Half2 { u32 a[MT][4], b[NT / 2][4]; } part[2];
    const auto load = [&](int q, const int8_t* in) {
#pragma unroll
        for (int i = 0; i < MT; i++) read4(part[q].a[i], in + spot(r0 + i * 16 + (lane & 15), 2 * q + (lane >> 4)));
#pragma unroll
        for (int j = 0; j < NT; j += 2) {
            const int t = j + (lane >> 4);
            read4(part[q].b[j / 2], in + spot(BM + t / EACH_N * COLS + c0 + t % EACH_N * 8 + (lane & 7), 2 * q + ((lane >> 3) & 1)));
        }
    };
    const auto multiply = [&](int q) {
#pragma unroll
        for (int j = 0; j < NT; j++)
#pragma unroll
            for (int i = 0; i < MT; i++) dot(sum[i][j], part[q].a[i], part[q].b[j / 2] + 2 * (j & 1));
    };
#pragma unroll
    for (int s = 0; s < KEPT; s++) stage(staged[s], s * WIN);
    asm volatile("cp.async.wait_group %0;\n" :: "n"(KEPT - 1));
    __syncthreads();
    load(0, staged[0]);
    for (int k = 0, s = 0; k < K; k += WIN) {
        load(1, staged[s]);
        multiply(0);
        asm volatile("cp.async.wait_group %0;\n" :: "n"(KEPT - 2));
        __syncthreads();                                       // the next window is there, this one is in registers everywhere
        if (k + KEPT * WIN < K) stage(staged[s], k + KEPT * WIN);
        else asm volatile("cp.async.commit_group;\n" ::);
        s = s + 1 == KEPT ? 0 : s + 1;
        if (k + WIN < K) load(0, staged[s]);
        multiply(1);
    }

#pragma unroll
    for (int i = 0; i < MT; i++)
#pragma unroll
        for (int half = 0; half < 2; half++) {
            const int row = bm + r0 + i * 16 + half * 8 + (lane >> 2);
            if (row >= M) continue;
            const float x = xs[row] * (1.f / BLOCK);
#pragma unroll
            for (int j = 0; j < EACH_N; j++) {
                const int col = bn + c0 + j * 8 + 2 * (lane & 3);
                if (col >= N) continue;                        // N is even: both of the pair or none
                u32 out = 0;
#pragma unroll
                for (int e = 0; e < 2; e++) {
                    float v = sat16((float)sum[i][j][2 * half + e] * x * ws0[col + e]);
                    if (SIDES == 2) {
                        const float u = sat16((float)sum[i][j + NT / 2][2 * half + e] * x * ws1[col + e]);
                        const float up = __fdividef(1.0f, 1.0f + __expf(fabsf(v)));      // gpu_silu as the extension compiles it (--use_fast_math)
                        v = v * (v < 0.0f ? up : 1.0f - up) * u;
                    }
                    out |= (u32)__half_as_ushort(__float2half_rn(v)) << (16 * e);
                }
                *reinterpret_cast<u32*>(y + (size_t)row * ldy + col) = out;
            }
        }
}

template <class Reader> int rows(Reader in, void* out, void* scale, int n, int K, void* stream)
{
    // few warps a row: blocks of 13 to 20 warps lost 5 to 11 % on 26 and 78 of the 256-value blocks (sm_86)
    const int blocks = K / BLOCK, hold = blocks <= 24 ? 2 : blocks <= 48 ? 4 : blocks <= 256 ? 8 : 0, warps = hold ? (blocks + hold - 1) / hold : 32;
    const auto kernel = hold == 2 ? rot8_rows_k<Reader, 2> : hold == 4 ? rot8_rows_k<Reader, 4> : hold == 8 ? rot8_rows_k<Reader, 8> : rot8_rows_k<Reader, 0>;
    kernel<<<(unsigned)n, warps * LANES, 0, (cudaStream_t)stream>>>(in, (int8_t*)out, (float*)scale, K);
    return cudaGetLastError() == cudaSuccess ? 0 : -4;
}

bool bad(const void* in, const void* out, int n, int K) { return n < 1 || K < BLOCK || K % BLOCK || ((uintptr_t)in & 15) || ((uintptr_t)out & 15); }

}  // namespace

// every entry: 0 = launched, else refused / failed. Rows are contiguous except y (ldy values from one row to the next)
extern "C" {
int rot8_rows_f16(const void* x, void* out, void* scale, int n, int K, void* stream)
{
    return bad(x, out, n, K) ? -1 : rows(Half{(const uint16_t*)x, (size_t)K}, out, scale, n, K, stream);
}

int rot8_rows_nvfp4(const void* q, const void* s, float g, void* out, void* scale, int n, int K, void* stream)
{
    return bad(q, out, n, K) ? -1 : rows(Nvfp4{(const uint8_t*)q, (const uint8_t*)s, g, K}, out, scale, n, K, stream);
}

// y fp16 [M][ldy], N columns, of the codes and scales of rot8_rows_*; w1 null = the product, else silu(product with w0) * product with w1
int rot8_dot(const void* x, const void* xs, const void* w0, const void* ws0, const void* w1, const void* ws1, void* y, int M, int N, int K, int ldy, void* stream)
{
    if (M < 1 || N < 1 || N & 1 || ldy & 1 || K % BLOCK || (uintptr_t)y & 3) return -1;
    static int sms = 0;
    int dev = 0;
    if (!sms && (cudaGetDevice(&dev) != cudaSuccess || cudaDeviceGetAttribute(&sms, cudaDevAttrMultiProcessorCount, dev) != cudaSuccess)) return -2;
    // every SM runs one block at a time: the last round of blocks is as long as a full one. The narrower block where it needs less rounds x columns
    const int sides = w1 ? 2 : 1, gm = (M + BM - 1) / BM;
    const auto blocks = [&](int bn) { return gm * ((N + bn / sides - 1) / (bn / sides)); };
    const auto cost = [&](int bn) { return (long long)((blocks(bn) + sms - 1) / sms) * bn; };
    const auto run = [&](auto kernel, int bn) {
        const int shared = KEPT * (BM + bn) * WIN;
        if (cudaFuncSetAttribute(kernel, cudaFuncAttributeMaxDynamicSharedMemorySize, shared) != cudaSuccess) return -5;
        kernel<<<(unsigned)blocks(bn), THREADS, shared, (cudaStream_t)stream>>>((const int8_t*)x, (const float*)xs, (const int8_t*)w0, (const float*)ws0,
                                                                                 (const int8_t*)w1, (const float*)ws1, (uint16_t*)y, M, N, K, (size_t)ldy);
        return cudaGetLastError() == cudaSuccess ? 0 : -4;
    };
    if (32 * cost(224) < 31 * cost(256)) return w1 ? run(rot8_dot_k<2, 224>, 224) : run(rot8_dot_k<1, 224>, 224);          // size-ok: the two block widths
    return w1 ? run(rot8_dot_k<2, 256>, 256) : run(rot8_dot_k<1, 256>, 256);                                                    // size-ok: the two block widths
}
}
