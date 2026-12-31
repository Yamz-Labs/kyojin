// SPDX-License-Identifier: MIT
// Prompt rows of a token index: the K best keys of each row out of the candidates one scoring launch kept (graph/tokidx_select.StreamSelect drives them).
//   kp_norms_launch : fp16 copies of fp32 vectors, their lengths and the lengths of what the rounding left out
//   kp_score_launch : fp16 operands on the matrix units, fp32 sums: the scores of a sample, or straight the candidates of each row with their error intervals
//   kp_bound_launch : a row's lower bound from the scores of a sample of the keys
//   kp_pick_launch  : one block per row: rank of the error intervals, exact fp32 scores of the keys they leave open, ids ascending, -1 past the last. A row whose
//                     candidates do not hold its K best (a sample that misled, a pile of equal scores) is ranked from all its keys in the same block.

#if defined(USE_ROCM) || defined(__HIP_PLATFORM_AMD__) || defined(__HIPCC__)
#include <hip/hip_runtime.h>
#include <hip/hip_fp16.h>
#else
#include <cuda_runtime.h>
#include <cuda_fp16.h>
#endif
#include <math.h>
#include <stdint.h>
#include "port.cuh"

static constexpr int NT = 256;
static constexpr int HELD = 4096;        // candidates a block copies to its shared memory; more are read where they are
static constexpr int OPEN = 1024;        // keys between the bounds a block scores again; more: the whole row

__device__ __forceinline__ float lane_sum(float v)
{
    #pragma unroll
    for (int o = 16; o >= 1; o >>= 1) v += PORT_SHFL_XOR(v, o);
    return v;
}
__device__ __forceinline__ int lane_from(int v, int src)
{
#if defined(USE_ROCM)
    return __builtin_amdgcn_ds_bpermute((src & 31) << 2, v);
#else
    return __shfl_sync(0xffffffffu, v, src & 31);
#endif
}
// sum of v over the threads before this one, *all = over the block. Three barriers
__device__ __forceinline__ int before(int v, int* part, int* all)
{
    const int lane = threadIdx.x & 31, wp = threadIdx.x >> 5;
    int x = v;
    #pragma unroll
    for (int o = 1; o < 32; o <<= 1) { const int y = lane_from(x, lane - o); if (lane >= o) x += y; }
    __syncthreads();
    if (lane == 31) part[wp] = x;
    __syncthreads();
    int b = 0, t = 0;
    #pragma unroll
    for (int i = 0; i < NT / 32; i++) { if (i < wp) b += part[i]; t += part[i]; }
    __syncthreads();
    *all = t;
    return b + x - v;
}
// fp32 -> uint32 in the same order, -0 == 0
__device__ __forceinline__ unsigned image(float f)
{
    const uint32_t b = __float_as_uint(f + 0.f);
    return b ^ ((uint32_t)((int32_t)b >> 31) | 0x80000000u);
}
__device__ __forceinline__ float value(unsigned u) { return __uint_as_float(u & 0x80000000u ? u ^ 0x80000000u : ~u); }

struct Work { int part[8]; int hist[256]; int got[2]; };

// one digit of the need-th largest image: the counts of `hist` -> its digit; need becomes the rank inside it
__device__ __forceinline__ unsigned digit(Work& s, int& need)
{
    int all;
    const int bin = 255 - (int)threadIdx.x, n = s.hist[bin], b = before(n, s.part, &all);
    if (b < need && b + n >= need) { s.got[0] = bin; s.got[1] = b; }
    __syncthreads();
    const unsigned g = s.got[0];
    need -= s.got[1];
    __syncthreads();
    return g;
}
// image of the need-th largest of at(0 .. c - 1), its low `skip` bytes left 0
template <typename F>
__device__ __forceinline__ unsigned nth(F at, int c, int need, Work& s, int skip = 0)
{
    unsigned pre = 0;
    for (int sh = 24; sh >= 8 * skip; sh -= 8) {
        s.hist[threadIdx.x] = 0;
        __syncthreads();
        for (int i = threadIdx.x; i < c; i += NT) {
            const unsigned u = image(at(i));
            if (sh == 24 || (u >> (sh + 8)) == pre) atomicAdd(&s.hist[(u >> sh) & 255], 1);
        }
        __syncthreads();
        pre = (pre << 8) | digit(s, need);
    }
    return pre << (8 * skip);
}

// y = scale[0] x, x [n, d] -> h = fp16(y), len = |y|, err = |y - h|. A vector outside the fp16 range: h = 0, err = len
__global__ void __launch_bounds__(NT) kp_norms_k(const float* __restrict__ x, half* __restrict__ h, float* __restrict__ len, float* __restrict__ err, const float* scale, int d, int n)
{
    const int lane = threadIdx.x & 31;
    const float by = *scale;
    for (int r = blockIdx.x * 128 + (threadIdx.x >> 5), e = min(n, (int)(blockIdx.x + 1) * 128); r < e; r += NT / 32) {
        const float* v = x + (size_t)r * d;
        float a = 0.f, b = 0.f, out = 0.f;
        for (int i = lane; i < d; i += 32) {
            const float f = v[i] * by, g = __half2float(__float2half_rn(f)), o = f - g;
            a = fmaf(f, f, a); b = fmaf(o, o, b); out += fabsf(f) < 65504.f ? 0.f : 1.f;
        }
        const bool ok = lane_sum(out) == 0.f;
        a = lane_sum(a); b = lane_sum(b);
        for (int i = lane; i < d; i += 32) h[(size_t)r * d + i] = ok ? __float2half_rn(v[i] * by) : __float2half_rn(0.f);
        if (lane == 0) { len[r] = sqrtf(a); err[r] = sqrtf(ok ? b : a); }
    }
}

// sc [T, m]: scores of the sampled keys, -inf = not seen by the row -> lo [T], rounded down. Its rank in the sample leaves K keys above it with 5 deviations to spare
__global__ void __launch_bounds__(NT) kp_bound_k(const float* __restrict__ sc, const long long* __restrict__ nvis, float* __restrict__ lo, int m, int K)
{
    __shared__ Work s;
    const float* row = sc + (size_t)blockIdx.x * m;
    int seen = 0, all;
    for (int i = threadIdx.x; i < m; i += NT) seen += row[i] > -INFINITY;
    before(seen, s.part, &all);
    const long long nv = nvis[blockIdx.x];
    const float mu = (float)K / (float)max(nv, 1LL) * all;
    const int r = min((int)ceilf(mu + 5.f * sqrtf(mu) + 8.f), m);
    float b = -INFINITY;
    if (r < all && nv > K) b = value(nth([&](int i) { return row[i]; }, m, r, s, 1));
    if (threadIdx.x == 0) lo[blockIdx.x] = b;
}

struct Pick {
    const float* q; const float* ik; const float* w;             // [T, H, d], [N, d], [T, H]: the exact operands
    const float* ub; const float* lb; const int* ci; const int* cnt; const float* lo;    // [T, cap] candidates: exact score in [lb, ub], key id; [T]
    const long long* nvis; int* ids; int H, d, K, cap;
};

// lanes a key takes in `exact`: a power of two that holds the heads
__device__ __forceinline__ int lanes(int H) { int g = 1; while (g < H && g < 32) g <<= 1; return g; }
// the fp32 score every route agrees on: per head one multiply-add at a time in order, then the heads in order. A head a lane, `g` lanes a key: every lane returns its key's
__device__ __forceinline__ float exact(const Pick& a, const float* q, const float* w, int key, int g)
{
    const float* k = a.ik + (size_t)key * a.d;
    const int lane = threadIdx.x & 31, me = lane & (g - 1);
    float acc = 0.f;
    for (int h0 = 0; h0 < a.H; h0 += g) {
        const float* qh = q + min(h0 + me, a.H - 1) * a.d;
        float s = 0.f;
        int i = 0;
        for (; i + 32 <= a.d; i += 32) {                                   // the loads of 32 elements in flight together
            float4 x[8], y[8];
            #pragma unroll
            for (int j = 0; j < 8; j++) { x[j] = *reinterpret_cast<const float4*>(k + i + 4 * j); y[j] = *reinterpret_cast<const float4*>(qh + i + 4 * j); }
            #pragma unroll
            for (int j = 0; j < 8; j++) s = fmaf(y[j].w, x[j].w, fmaf(y[j].z, x[j].z, fmaf(y[j].y, x[j].y, fmaf(y[j].x, x[j].x, s))));
        }
        for (; i < a.d; i++) s = fmaf(qh[i], k[i], s);
        s = fmaxf(s, 0.f);
        for (int h = 0; h < g && h0 + h < a.H; h++) acc = fmaf(__uint_as_float((unsigned)lane_from((int)__float_as_uint(s), lane - me + h)), w[h0 + h], acc);
    }
    return acc;
}

__global__ void __launch_bounds__(NT) kp_pick_k(Pick a)
{
    __shared__ union { float f[HELD]; unsigned bits[HELD]; } u;            // with the rest under 24 KB: two rows on a processor of 48
    __shared__ Work s;
    __shared__ int oi[OPEN];
    const int tid = threadIdx.x, t = blockIdx.x, nv = (int)a.nvis[t], n = min(a.K, nv), c = a.cnt[t], g = lanes(a.H), first = (tid & (g - 1)) == 0, at = tid / g, per_turn = NT / g;
    const float *q = a.q + (size_t)t * a.H * a.d, *w = a.w + (size_t)t * a.H, *ub = a.ub + (size_t)t * a.cap, *lb = a.lb + (size_t)t * a.cap;
    const int* ci = a.ci + (size_t)t * a.cap;
    int* out = a.ids + (size_t)t * a.K;
    bool good = c >= n && c <= a.cap;
    float U = -INFINITY;
    int no = 0;                                                            // keys the bounds leave open
    if (good && n > 0) {
        auto rank = [&](const float* x, int r) {
            if (c > HELD) return value(nth([&](int i) { return x[i]; }, c, r, s));
            for (int i = tid; i < c; i += NT) u.f[i] = x[i];
            __syncthreads();
            return value(nth([&](int i) { return u.f[i]; }, c, r, s));
        };
        const float L = rank(lb, n);
        if (c > n) U = rank(ub, n + 1);
        good = L >= a.lo[t];
        int in = 0, mid = 0, all;
        for (int i = tid; i < c; i += NT) { const bool sure = lb[i] > U; in += sure; mid += !sure && ub[i] >= L; }
        before(in, s.part, &all);
        const int need = n - all;
        int o = before(mid, s.part, &no);
        good = good && no <= OPEN && no >= need;
        if (good) {
            for (int i = tid; i < c; i += NT) if (!(lb[i] > U) && ub[i] >= L) oi[o++] = ci[i];
            __syncthreads();
            if (no > need) {                                               // else all of them are in
                for (int i0 = 0; i0 < no; i0 += per_turn) {                // the lanes of a warp take the same turns: they exchange values
                    const int i = i0 + at;
                    const float v = exact(a, q, w, oi[min(i, no - 1)], g);
                    if (first && i < no) u.f[i] = v;
                }
                __syncthreads();
                unsigned keep = 0;                                         // OPEN / NT = 4 keys a thread
                for (int i = tid; i < no; i += NT) {
                    const float v = u.f[i];
                    const int id = oi[i];
                    int over = 0;
                    for (int j = 0; j < no; j++) { const float x = u.f[j]; over += x > v || (x == v && oi[j] < id); }
                    keep |= (unsigned)(over < need) << (i / NT);
                }
                __syncthreads();
                for (int i = tid; i < no; i += NT) if (!(keep >> (i / NT) & 1u)) oi[i] = -1;
            }
        }
    }
    unsigned T0 = 0;
    int ties = 0;                                                          // ranked whole: keys above T0, and the first `ties` equal to it
    if (!good && n > 0) {
        ties = n;
        for (int sh = 24; sh >= 0; sh -= 8) {
            s.hist[tid] = 0;
            __syncthreads();
            for (int i0 = 0; i0 < nv; i0 += per_turn) {
                const int i = i0 + at;
                const unsigned v = image(exact(a, q, w, min(i, nv - 1), g));
                if (first && i < nv && (sh == 24 || (v >> (sh + 8)) == T0)) atomicAdd(&s.hist[(v >> sh) & 255], 1);
            }
            __syncthreads();
            T0 = (T0 << 8) | digit(s, ties);
        }
    }
    int done = 0;
    constexpr int TURN = 32 * HELD;                                        // ids in order: a bitmap of 131072 keys at a time
    for (int base = 0; base < nv && done < n; base += TURN) {
        const int words = min(HELD, (nv - base + 31) >> 5), per = (words + NT - 1) / NT;
        __syncthreads();
        for (int i = tid; i < words; i += NT) u.bits[i] = 0u;
        __syncthreads();
        auto set = [&](int id) { const int x = id - base; if (x >= 0 && x < TURN) atomicOr(&u.bits[x >> 5], 1u << (x & 31)); };
        if (good) {
            for (int i = tid; i < c; i += NT) if (lb[i] > U) set(ci[i]);
            for (int i = tid; i < no; i += NT) set(oi[i]);
        } else
            for (int i0 = base; i0 < min(nv, base + TURN); i0 += per_turn) {
                const int i = i0 + at;
                const unsigned v = image(exact(a, q, w, min(i, nv - 1), g));
                int eq;
                const bool same = first && i < nv && v == T0;
                const int b = before(same, s.part, &eq);
                if (first && i < nv && (v > T0 || (same && b < ties))) set(i);
                ties -= min(ties, eq);
            }
        __syncthreads();
        int mine = 0, all;
        for (int i = tid * per, e = min(words, (tid + 1) * per); i < e; i++) mine += __popc(u.bits[i]);
        int o = done + before(mine, s.part, &all);
        for (int i = tid * per, e = min(words, (tid + 1) * per); i < e; i++)
            for (unsigned b = u.bits[i]; b; b &= b - 1) out[o++] = base + i * 32 + __ffs(b) - 1;
        done += all;
    }
    for (int i = tid; i < a.K; i += NT) if (i >= done) out[i] = -1;
}

struct Score {
    const half* q; const half* k; const float* w;                // fp16 [T, H, d], [N, d]; fp32 [T, H]
    const float *aq, *bq, *kn, *ekn;                             // rounding: row t, key n: aq kn + (aq + bq) ekn + 2^-15 bq kn
    const float* lo; const long long* nvis;                      // [T]: the bound, the keys the row sees (the first ones); null: scores alone
    float* ub; float* lb; int* ci; int* cnt; int H, T, N, cap;   // ub [T, cap]: scores alone = [T, N], -inf where vis[n] > pos[t]
    const long long *vis, *pos;
};

static constexpr int SPAN = 4096;        // keys a block walks

#if defined(USE_ROCM)
typedef _Float16 h16 __attribute__((ext_vector_type(16)));
typedef float f8 __attribute__((ext_vector_type(8)));
__device__ __forceinline__ h16 half16(const half* p)
{
    union { uint4 u[2]; h16 h; } x;
    x.u[0] = *reinterpret_cast<const uint4*>(p); x.u[1] = *reinterpret_cast<const uint4*>(p + 8);
    return x.h;
}
// BACKEND-ONLY: rocm, the matrix instruction of gfx11 (2048 rows x 131072 keys, the whole selection: 33.0 ms with the compiler's dot, 15.8 with this kernel): A lane l = row l & 15, B lane l = key l & 15 (16 consecutive elements each), C register r = row 2 r + (l >> 4)
// against key l & 15. A wave keeps 32 keys in registers, the rows of the block lie in LDS: ROWS rows x 256 keys, the rows of a tile of keys run side by side
template <int D, int H, int ROWS>
__global__ void __launch_bounds__(256) kp_score_k(Score a)
{
    constexpr int C = D / 16, KT = 2, LDQ = H * D + 8;                      // the 16 bytes past a row spread the lanes over the banks
    __shared__ __attribute__((aligned(16))) half qs[ROWS * LDQ];
    __shared__ float rw[ROWS][H], ra[ROWS], rb[ROWS], rl[ROWS];
    __shared__ int rv[ROWS], count[16], first[16], mine[8][16];
    const int tid = threadIdx.x, lane = tid & 31, wv = tid >> 5, col = lane & 15, hi = lane >> 4;
    const int t0 = blockIdx.x * ROWS, end = min((int)(blockIdx.y + 1) * SPAN, a.N);
    for (int i = tid; i < ROWS * H * D / 8; i += 256) {
        const int t = t0 + i / (H * D / 8);
        reinterpret_cast<uint4*>(qs)[i + i / (H * D / 8)] = t < a.T ? reinterpret_cast<const uint4*>(a.q)[(size_t)t0 * (H * D / 8) + i] : make_uint4(0, 0, 0, 0);
    }
    if (tid < ROWS) {
        const int t = t0 + tid; const bool in = t < a.T;
        for (int h = 0; h < H; h++) rw[tid][h] = in ? a.w[(size_t)t * H + h] : 0.f;
        ra[tid] = in && a.lo ? a.aq[t] * 1.0625f : 0.f; rb[tid] = in && a.lo ? a.bq[t] * 1.0625f : 0.f;
        rl[tid] = in && a.lo ? a.lo[t] : INFINITY; rv[tid] = in && a.lo ? (int)a.nvis[t] : 0;
    }
    __syncthreads();
    #pragma unroll 1
    for (int n0 = blockIdx.y * SPAN + wv * 32; n0 - wv * 32 < end; n0 += 256) {
    h16 k[KT][C];
    float kn[KT], ke[KT];
    #pragma unroll
    for (int x = 0; x < KT; x++) {
        const int n = min(n0 + 16 * x + col, a.N - 1);
        #pragma unroll
        for (int c = 0; c < C; c++) k[x][c] = half16(a.k + (size_t)n * D + c * 16);
        if (a.lo) { kn[x] = a.kn[n]; ke[x] = a.ekn[n]; } else kn[x] = ke[x] = 0.f;
    }
    for (int g = 0; g < ROWS && t0 + g < a.T; g += 16) {
        f8 acc[KT] = {};
        #pragma unroll 1
        for (int h = 0; h < H; h++) {
            f8 s[KT] = {};
            #pragma unroll
            for (int c = 0; c < C; c++) {
                const h16 q = half16(qs + (g + col) * LDQ + h * D + c * 16);
                #pragma unroll
                for (int x = 0; x < KT; x++) s[x] = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(q, k[x][c], s[x]);
            }
            #pragma unroll
            for (int r = 0; r < 8; r++) {
                const float w = rw[g + 2 * r + hi][h];
                #pragma unroll
                for (int x = 0; x < KT; x++) acc[x][r] = fmaf(fmaxf(s[x][r], 0.f), w, acc[x][r]);
            }
        }
        if (!a.lo) {
            #pragma unroll
            for (int r = 0; r < 8; r++) {
                const int t = t0 + g + 2 * r + hi;
                #pragma unroll
                for (int x = 0; x < KT; x++) {
                    const int n = n0 + 16 * x + col;
                    if (t < a.T && n < a.N) a.ub[(size_t)t * a.N + n] = a.vis[n] <= a.pos[t] ? acc[x][r] : -INFINITY;
                }
            }
            continue;
        }
        // the keys that can reach the bound: places inside the block first, then one reservation a row for the whole block
        if (tid < 16) count[tid] = 0;
        __syncthreads();
        float slack[KT][8];
        uint32_t hit[KT][8];
        int got = 0;
        #pragma unroll
        for (int r = 0; r < 8; r++) {
            const int i = g + 2 * r + hi;
            const float A = ra[i], B = rb[i], L = rl[i];
            const int see = rv[i];
            #pragma unroll
            for (int x = 0; x < KT; x++) {
                slack[x][r] = A * kn[x] + (A + B) * ke[x] + B * 3.0517578125e-05f * kn[x];
                acc[x][r] += slack[x][r];
                hit[x][r] = PORT_BALLOT(acc[x][r] >= L && n0 + 16 * x + col < see);
                if (lane >> 1 == r) got += __popc(hit[x][r] >> (16 * (lane & 1)) & 0xffffu);
            }
        }
        if (lane < 16) mine[wv][lane] = got ? atomicAdd(&count[lane], got) : 0;
        __syncthreads();
        if (tid < 16) { const int n = count[tid]; first[tid] = n ? atomicAdd(&a.cnt[t0 + g + tid], n) : 0; }
        __syncthreads();
        #pragma unroll
        for (int r = 0; r < 8; r++) {
            if (!(hit[0][r] | hit[1][r])) continue;
            int at = first[2 * r + hi] + mine[wv][2 * r + hi];
            const size_t row = (size_t)(t0 + g + 2 * r + hi) * a.cap;
            #pragma unroll
            for (int x = 0; x < KT; x++) {
                const uint32_t m = hit[x][r] >> (16 * hi) & 0xffffu;
                const int p = at + __popc(m & ((1u << col) - 1u));
                if ((m >> col & 1u) && p < a.cap) {
                    a.ub[row + p] = acc[x][r]; a.lb[row + p] = acc[x][r] - 2.02f * slack[x][r]; a.ci[row + p] = n0 + 16 * x + col;
                }
                at += __popc(m);
            }
        }
        __syncthreads();
    }
    }
}
template <int D, int H>
static bool score_d(const Score& a, PORT_STREAM_T st)
{
    constexpr int ROWS = 64 * H * D <= 32768 ? 32 : 16;                    // 32 KB of queries at most
    kp_score_k<D, H, ROWS><<<dim3((a.T + ROWS - 1) / ROWS, (a.N + SPAN - 1) / SPAN), 256, 0, st>>>(a);
    return true;
}
#else
struct Frag4 { unsigned r[4]; };
__device__ __forceinline__ void mma16(const Frag4& a, const unsigned (&b)[2], float (&f)[4])
{
    asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n"
                 : "+f"(f[0]), "+f"(f[1]), "+f"(f[2]), "+f"(f[3]) : "r"(a.r[0]), "r"(a.r[1]), "r"(a.r[2]), "r"(a.r[3]), "r"(b[0]), "r"(b[1]));
}
__device__ __forceinline__ void copy16(void* dst, const void* src)
{
    asm volatile("cp.async.cg.shared.global [%0], [%1], 16;\n" :: "r"((unsigned)__cvta_generic_to_shared(dst)), "l"(src));
}
// BACKEND-ONLY: cuda, tensor-core fragments (2048 rows x 131072 keys, the whole selection: 11.1 ms with the compiler's dot, 5.5 with this kernel): lane l holds rows l / 4 and l / 4 + 8 against keys 2 (l % 4) and 2 (l % 4) + 1 of a product of 16 rows x 8 keys.
// A warp keeps its 16 rows in registers and walks SPAN keys; the 4 warps of the block share every tile of keys, read one tile ahead
template <int D, int H>
__global__ void __launch_bounds__(128) kp_score_k(Score a)
{
    constexpr int C = D / 16, KT = 4, KEYS = 8 * KT, C8 = D / 8, ITEMS = KEYS * C8;
    static_assert(C8 % 8 == 0, "the chunk map below is a bijection on whole groups of 8");
    __shared__ __align__(16) uint4 ks[2][ITEMS];                           // chunk c of key j at c ^ (j & 7): a fragment read touches every bank once
    __shared__ __align__(16) float nm[2][2][KEYS];                         // |k|, |k - fp16(k)|
    const int tid = threadIdx.x, lane = tid & 31, wv = tid >> 5, hr = lane >> 2, l4 = lane & 3;
    const int t0 = blockIdx.x * 64 + wv * 16, n0 = blockIdx.y * SPAN, n1 = min(n0 + SPAN, a.N);
    Frag4 q[H][C];
    float w[2][H], A[2], B[2], lo[2];
    int see[2];
    #pragma unroll
    for (int i = 0; i < 2; i++) {
        const int t = t0 + hr + 8 * i;
        const bool in = t < a.T;
        const half* qr = a.q + (size_t)(in ? t : 0) * H * D;
        #pragma unroll
        for (int h = 0; h < H; h++) {
            w[i][h] = in ? a.w[(size_t)t * H + h] : 0.f;
            #pragma unroll
            for (int c = 0; c < C; c++)
                #pragma unroll
                for (int y = 0; y < 2; y++) q[h][c].r[i + 2 * y] = *reinterpret_cast<const unsigned*>(qr + h * D + c * 16 + 8 * y + 2 * l4);
        }
        A[i] = in && a.lo ? a.aq[t] * 1.0625f : 0.f; B[i] = in && a.lo ? a.bq[t] * 1.0625f : 0.f;
        lo[i] = in && a.lo ? a.lo[t] : INFINITY; see[i] = in && a.lo ? (int)a.nvis[t] : 0;
    }
    auto load = [&](int n, int b) {
        #pragma unroll
        for (int i = tid; i < ITEMS; i += 128) {
            const int j = i / C8, c = i % C8;
            if (n + j < a.N) copy16(&ks[b][j * C8 + (c ^ (j & 7))], a.k + (size_t)(n + j) * D + c * 8);
        }
        if (a.lo && tid < KEYS / 2) {                                      // both arrays are allocated in whole groups of 16 bytes
            const int i = tid % (KEYS / 4) * 4;
            if (n + i < a.N) copy16(&nm[b][tid / (KEYS / 4)][i], (tid / (KEYS / 4) ? a.ekn : a.kn) + n + i);
        }
        asm volatile("cp.async.commit_group;\n" ::);
    };
    load(n0, 0);
    #pragma unroll 1
    for (int n = n0, b = 0; n < n1; n += KEYS, b ^= 1) {
        if (n + KEYS < n1) { load(n + KEYS, b ^ 1); asm volatile("cp.async.wait_group 1;\n" ::); }
        else asm volatile("cp.async.wait_group 0;\n" ::);
        __syncthreads();
        float acc[KT][4] = {};                                             // [2 i + y]: row hr + 8 i, key 2 l4 + y
        #pragma unroll
        for (int x = 0; x < KT; x++) {
            const int j = 8 * x + hr;
            unsigned k[C][2];
            #pragma unroll
            for (int c = 0; c < C; c++)
                #pragma unroll
                for (int y = 0; y < 2; y++) k[c][y] = reinterpret_cast<const unsigned*>(&ks[b][j * C8 + ((2 * c + y) ^ hr)])[l4];
            #pragma unroll
            for (int h = 0; h < H; h++) {
                float s[4] = {0.f, 0.f, 0.f, 0.f};
                #pragma unroll
                for (int c = 0; c < C; c++) mma16(q[h][c], k[c], s);
                #pragma unroll
                for (int e = 0; e < 4; e++) acc[x][e] = fmaf(fmaxf(s[e], 0.f), w[e >> 1][h], acc[x][e]);
            }
        }
        if (!a.lo) {
            #pragma unroll
            for (int x = 0; x < KT; x++)
                #pragma unroll
                for (int e = 0; e < 4; e++) {
                    const int t = t0 + hr + 8 * (e >> 1), m = n + 8 * x + 2 * l4 + (e & 1);
                    if (t < a.T && m < a.N) a.ub[(size_t)t * a.N + m] = a.vis[m] <= a.pos[t] ? acc[x][e] : -INFINITY;
                }
            __syncthreads();
            continue;
        }
        uint32_t hit[2] = {0u, 0u};                                        // the keys that can reach the bound: bit 2 x + y
        float slack[KT][4];
        #pragma unroll
        for (int x = 0; x < KT; x++)
            #pragma unroll
            for (int y = 0; y < 2; y++) {
                const int m = 8 * x + 2 * l4 + y;
                const float kn = nm[b][0][m], ke = nm[b][1][m];
                #pragma unroll
                for (int i = 0; i < 2; i++) {
                    const int e = 2 * i + y;
                    slack[x][e] = A[i] * kn + (A[i] + B[i]) * ke + B[i] * 3.0517578125e-05f * kn;
                    acc[x][e] += slack[x][e];
                    hit[i] |= (uint32_t)(acc[x][e] >= lo[i] && n + m < see[i]) << (2 * x + y);
                }
            }
        #pragma unroll
        for (int i = 0; i < 2; i++) {
            if (!PORT_BALLOT(hit[i] != 0u)) continue;
            const int c = __popc(hit[i]), c1 = PORT_SHFL_XOR(c, 1), pair = c + c1, other = PORT_SHFL_XOR(pair, 2);    // a row sits on 4 lanes: one reservation
            int p = 0;
            const size_t t = t0 + hr + 8 * i;
            if (l4 == 0 && pair + other) p = atomicAdd(&a.cnt[t], pair + other);
            p = lane_from(p, lane & ~3) + (l4 & 1 ? c1 : 0) + (l4 & 2 ? other : 0);
            #pragma unroll
            for (int x = 0; x < KT; x++)
                #pragma unroll
                for (int y = 0; y < 2; y++)
                    if (hit[i] >> (2 * x + y) & 1u) {
                        const int e = 2 * i + y;
                        if (p < a.cap) { const size_t at = t * a.cap + p; a.ub[at] = acc[x][e]; a.lb[at] = acc[x][e] - 2.02f * slack[x][e]; a.ci[at] = n + 8 * x + 2 * l4 + y; }
                        p++;
                    }
        }
        __syncthreads();                                                   // the tile after next goes where this one was
    }
}
template <int D, int H>
static bool score_d(const Score& a, PORT_STREAM_T st)
{
    kp_score_k<D, H><<<dim3((a.T + 63) / 64, (a.N + SPAN - 1) / SPAN), 128, 0, st>>>(a);
    return true;
}
#endif

static bool score_launch(const Score& a, int d, PORT_STREAM_T st)
{
    if (d == 128 && a.H == 4) return score_d<128, 4>(a, st);
    return false;
}

extern "C" {
// -1: no kernel for these widths
int kp_score_launch(const void* q, const void* k, const void* w, const void* aq, const void* bq, const void* kn, const void* ekn, const void* lo, const void* nvis,
                    void* ub, void* lb, void* ci, void* cnt, const void* vis, const void* pos, int H, int d, int T, int N, int cap, void* stream)
{
    const Score a = {(const half*)q, (const half*)k, (const float*)w, (const float*)aq, (const float*)bq, (const float*)kn, (const float*)ekn, (const float*)lo,
                     (const long long*)nvis, (float*)ub, (float*)lb, (int*)ci, (int*)cnt, H, T, N, cap, (const long long*)vis, (const long long*)pos};
    return score_launch(a, d, (PORT_STREAM_T)stream) ? PORT_LAST_ERROR_INT() : -1;
}
int kp_norms_launch(const void* x, void* h, void* len, void* err, const void* scale, int d, int n, void* stream)
{
    kp_norms_k<<<(n + 127) / 128, NT, 0, (PORT_STREAM_T)stream>>>((const float*)x, (half*)h, (float*)len, (float*)err, (const float*)scale, d, n);
    return PORT_LAST_ERROR_INT();
}
int kp_bound_launch(const void* sc, const void* nvis, void* lo, int m, int K, int T, void* stream)
{
    kp_bound_k<<<T, NT, 0, (PORT_STREAM_T)stream>>>((const float*)sc, (const long long*)nvis, (float*)lo, m, K);
    return PORT_LAST_ERROR_INT();
}
int kp_pick_launch(const void* q, const void* ik, const void* w, const void* ub, const void* lb, const void* ci, const void* cnt, const void* lo, const void* nvis,
                   void* ids, int H, int d, int K, int cap, int T, void* stream)
{
    const Pick a = {(const float*)q, (const float*)ik, (const float*)w, (const float*)ub, (const float*)lb, (const int*)ci, (const int*)cnt, (const float*)lo,
                    (const long long*)nvis, (int*)ids, H, d, K, cap};
    kp_pick_k<<<T, NT, 0, (PORT_STREAM_T)stream>>>(a);
    return PORT_LAST_ERROR_INT();
}
}
