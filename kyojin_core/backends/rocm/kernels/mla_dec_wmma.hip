// SPDX-License-Identifier: MIT
// Split-K full-context MLA decode on the gfx11 WMMA (wave32): for T query rows and H heads, row t attends keys [0, pos[t] + 1) of one
// latent cache k_buf [CAP, DA + DR] (score over the DA + DR columns, value = the first DA columns), and each program writes the
// partials of one key split: m (natural-log running max, scale applied), l (sum of exp), acc [DA] (unnormalised P V), the layout of the
// Triton mla_full_decode partials (pm / pl [T, H, SP], pa [T, H, SP, DA]) so the same merge applies.
// Program = (key split, group of 16 * NHG heads, row). 4 waves per 16-head group: each wave owns 1/4 of the score depth (Q fragments
// held in registers) and 1/4 of the output columns (fp32 accumulators in registers), so no wave holds the full [16, DA] tile.
// Per 16-key tile: the tile is staged once in LDS (row-major for the score, a transposed fp16 copy of the value columns for P V),
// S^T = K Q^T partials are summed across the 4 waves through LDS, the online softmax runs in-lane (one head per lane after a
// lane ^ 16 exchange), P (fp16) feeds O += P V directly as the WMMA A operand. The next tile is prefetched in registers.
// Score operands are the cache dtype (bf16 or fp16 WMMA, exact); P and V are fp16 (V converted, clamped to the fp16 range).
// q8 caches (int8 codes + fp16 scale per 64-value group) are dequantised to the q dtype while staging: half the bytes read.
#include <hip/hip_runtime.h>
#include <stdint.h>

typedef _Float16 half16 __attribute__((ext_vector_type(16)));
typedef short short16 __attribute__((ext_vector_type(16)));
typedef float float8 __attribute__((ext_vector_type(8)));
typedef unsigned int u32;
typedef unsigned short u16;

static constexpr int KT = 16;            // keys per tile (WMMA k for P V)
static constexpr int WS = 4;             // waves per 16-head group
static constexpr int LVT = KT + 8;       // padded row of the transposed value tile (fp16 elements)
static constexpr int IDXN = 512;         // gather: selected blocks per split (host keeps chunk / block size + 1 <= IDXN)

__device__ __forceinline__ float bf2f(u32 h) { return __builtin_bit_cast(float, h << 16); }
template <int KIND>
__device__ __forceinline__ u16 to_h(u32 x)          // one cache element -> fp16 bits
{
    if constexpr (KIND == 0) {
        return (u16)x;
    } else {
        float f = fminf(fmaxf(bf2f(x), -65504.0f), 65504.0f);
        return __builtin_bit_cast(u16, (_Float16)f);
    }
}

template <int KIND>
__device__ __forceinline__ u32 h16(float f)          // fp32 -> cache dtype bits, round to nearest even (fp16 / bf16)
{
    if constexpr (KIND == 0) {
        return __builtin_bit_cast(u16, (_Float16)f);
    } else {
        const u32 u = __builtin_bit_cast(u32, f);
        return (u + 0x7fffu + ((u >> 16) & 1u)) >> 16;
    }
}

template <int KIND>
__device__ __forceinline__ uint4 deq(uint4 c)        // 8 int8 codes (c.x, c.y) * fp16 group scale (c.z) -> 8 cache-dtype values (code * s in fp32)
{
    const float sc = (float)__builtin_bit_cast(_Float16, (u16)c.z);
    u32 w[4];
    #pragma unroll
    for (int e = 0; e < 4; e++) {
        const u32 src = e < 2 ? c.x : c.y;
        const int sh = (e & 1) * 16;
        const float lo = (float)(signed char)(src >> sh) * sc, hi = (float)(signed char)(src >> (sh + 8)) * sc;
        w[e] = h16<KIND>(lo) | (h16<KIND>(hi) << 16);
    }
    return make_uint4(w[0], w[1], w[2], w[3]);
}

template <int KIND>
__device__ __forceinline__ float8 wmma_s(short16 a, short16 b, float8 c)
{
    if constexpr (KIND == 0)
        return __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(__builtin_bit_cast(half16, a), __builtin_bit_cast(half16, b), c);
    else
        return __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32(a, b, c);
}

template <int DA, int DR, int NHG, int KIND, bool G, bool Q8>
__global__ void __launch_bounds__(NHG * WS * 32) mla_dec_k(const u16* __restrict__ Q, const u16* __restrict__ KB, const long long* __restrict__ POS,
                                                           float* __restrict__ PM, float* __restrict__ PL, float* __restrict__ PA,
                                                           long long sqt, int sqh, long long sk, float scale2, int SP, int H, int minch,
                                                           const long long* __restrict__ TP, const unsigned char* __restrict__ VP, long long stp,
                                                           int ntop, int kshift, int seltail, const u16* __restrict__ KSC, long long sks, int window,
                                                           const long long* __restrict__ BASE)
{
    constexpr int D = DA + DR;
    constexpr int NKS = D / 16;                      // score k-steps
    constexpr int NQ = (NKS + WS - 1) / WS;          // score k-steps per wave
    constexpr int NCT = DA / 16 / WS;                // output column tiles per wave
    constexpr int NT = NHG * WS * 32;
    constexpr int CPR = D / 8;                       // 8-element chunks per key row
    constexpr int ITEMS = KT * CPR;
    constexpr int NI = (ITEMS + NT - 1) / NT;
    constexpr int LDK = D + 8;
    __shared__ __attribute__((aligned(16))) u16 ks_[KT * LDK];
    __shared__ __attribute__((aligned(16))) u16 vt_[DA * LVT];
    __shared__ __attribute__((aligned(16))) float4 red[NHG * WS * 2 * 32];   // score partials: [wave][i / 4][lane] float4
    __shared__ int idx_[G ? IDXN : 1];               // gather: first key row of each selected block of this split (-1 = invalid)
    __shared__ unsigned char kv_[G ? KT : 1];        // gather: key valid flags of the staged tile

    const int t = threadIdx.x, lane = t & 31, wv = t >> 5, g = wv / WS, s = wv % WS, hl = lane & 15, hb = lane >> 4;
    const int c = blockIdx.x, row = blockIdx.z;
    const int h0 = (blockIdx.y * NHG + g) * 16;
    // key space: contiguous [0, pos], or (gather) ntop selected blocks of 2^kshift keys then the current partial block (tail)
    long long posr = POS[row];
    if (BASE) {                                  // rows of several caches in one launch: row t reads the cache BASE[t] names
        KB = reinterpret_cast<const u16*>(BASE[3 * row]);
        KSC = reinterpret_cast<const u16*>(BASE[3 * row + 1]);
        if (BASE[3 * row + 2]) posr -= *reinterpret_cast<const int*>(BASE[3 * row + 2]);   // a sliding cache: the position of its first row
    }
    const int kb = 1 << kshift, ntk = G ? ntop << kshift : 0;
    long long t0 = 0;
    if constexpr (G) {
        if (seltail) {
            t0 = posr - (posr & (kb - 1));
        } else {
            const long long rem = (posr + 1) & (kb - 1);
            t0 = rem == 0 ? posr + 1 : posr + 1 - rem;
        }
    }
    const int hi = G ? ntk + kb : (int)posr + 1;
    const int start_floor = (!G && window > 0) ? max(0, (int)posr - window + 1) : 0;
    const int active = hi - start_floor;
    int chunk = (active + SP - 1) / SP;
    chunk = chunk < minch ? minch : chunk;
    chunk = (chunk + KT - 1) / KT * KT;
    const int start = start_floor + c * chunk;
    const int end = min(hi, start + chunk);
    const size_t ob = ((size_t)row * H + h0) * SP + c;            // partial index of head h0 (head stride SP)

    float m = -INFINITY, l = 0.0f;
    float8 acc[NCT];
    #pragma unroll
    for (int j = 0; j < NCT; j++) acc[j] = float8{0, 0, 0, 0, 0, 0, 0, 0};

    if (start < end) {
        short16 qf[NQ];
        const u16* qrow = Q + row * sqt + (size_t)(h0 + hl) * sqh;
        #pragma unroll
        for (int j = 0; j < NQ; j++) {
            const int kk = j * WS + s;
            if (kk < NKS) qf[j] = *reinterpret_cast<const short16*>(qrow + kk * 16);
            else qf[j] = short16{};
        }
        const int p0 = start >> kshift;
        if constexpr (G) {
            const int p1 = min(ntop, ((end - 1) >> kshift) + 1);
            for (int p = p0 + t; p < p1; p += NT)
                idx_[p - p0] = VP[row * stp + p] ? (int)(TP[row * stp + p] << kshift) : -1;
            __syncthreads();
        }
        auto krow = [&](int j) -> long long {        // key row of key j, -1 when masked
            if (j >= end) return -1;
            if constexpr (!G) return j;
            if (j < ntk) {
                const int b = idx_[(j >> kshift) - p0];
                return b < 0 ? -1 : (long long)b + (j & (kb - 1));
            }
            const long long r = t0 + (j - ntk);
            return r <= posr ? r : -1;
        };
        uint4 pf[NI];
        auto gload = [&](int k0) {
            #pragma unroll
            for (int q = 0; q < NI; q++) {
                const int it = t + q * NT, r = it % KT, ch = it / KT;
                const long long kr = it < ITEMS ? krow(k0 + r) : -1;
                if constexpr (Q8) {                  // int8 codes of the chunk + the fp16 scale of its 64-value group (the rope tail is one group)
                    if (kr >= 0) {
                        const uint2 cd = *reinterpret_cast<const uint2*>(reinterpret_cast<const signed char*>(KB) + (size_t)kr * sk + ch * 8);
                        pf[q] = make_uint4(cd.x, cd.y, KSC[(size_t)kr * sks + (ch * 8 < DA ? ch * 8 : DA) / 64], 0);
                    } else {
                        pf[q] = make_uint4(0, 0, 0, 0);
                    }
                } else {
                    pf[q] = kr >= 0 ? *reinterpret_cast<const uint4*>(KB + (size_t)kr * sk + ch * 8) : make_uint4(0, 0, 0, 0);
                }
            }
        };
        auto stage = [&](int k0) {
            if constexpr (G) {
                if (t < KT) kv_[t] = krow(k0 + t) >= 0;
            }
            #pragma unroll
            for (int q = 0; q < NI; q++) {
                const int it = t + q * NT, r = it % KT, ch = it / KT;
                if (it >= ITEMS) continue;
                uint4 v = pf[q];
                if constexpr (Q8) v = deq<KIND>(v);
                *reinterpret_cast<uint4*>(&ks_[r * LDK + ch * 8]) = v;
                if (ch * 8 < DA) {
                    const u32 w[4] = {v.x, v.y, v.z, v.w};
                    #pragma unroll
                    for (int e = 0; e < 4; e++) {
                        vt_[(ch * 8 + 2 * e) * LVT + r] = to_h<KIND>(w[e] & 0xffffu);
                        vt_[(ch * 8 + 2 * e + 1) * LVT + r] = to_h<KIND>(w[e] >> 16);
                    }
                }
            }
        };
        gload(start);
        stage(start);
        __syncthreads();
        for (int k0 = start; k0 < end; k0 += KT) {
            const bool more = k0 + KT < end;
            if (more) gload(k0 + KT);
            // S^T partial [16 keys, 16 heads] over this wave's k-steps
            float8 sp = float8{0, 0, 0, 0, 0, 0, 0, 0};
            #pragma unroll
            for (int j = 0; j < NQ; j++) {
                const int kk = j * WS + s;
                if (kk < NKS) sp = wmma_s<KIND>(*reinterpret_cast<const short16*>(&ks_[hl * LDK + kk * 16]), qf[j], sp);
            }
            red[(wv * 2) * 32 + lane] = float4{sp[0], sp[1], sp[2], sp[3]};
            red[(wv * 2 + 1) * 32 + lane] = float4{sp[4], sp[5], sp[6], sp[7]};
            __syncthreads();
            float sv[8] = {0, 0, 0, 0, 0, 0, 0, 0};
            #pragma unroll
            for (int w = 0; w < WS; w++) {
                const float4 a = red[((g * WS + w) * 2) * 32 + lane], b = red[((g * WS + w) * 2 + 1) * 32 + lane];
                sv[0] += a.x; sv[1] += a.y; sv[2] += a.z; sv[3] += a.w;
                sv[4] += b.x; sv[5] += b.y; sv[6] += b.z; sv[7] += b.w;
            }
            // lane holds keys 2i + hb of head hl; the partner lane ^ 16 holds keys 2i + 1 - hb -> all 16 keys of head hl in-lane
            float p[16];
            #pragma unroll
            for (int i = 0; i < 8; i++) {
                const float o = __builtin_bit_cast(float, __builtin_amdgcn_permlanex16(__builtin_bit_cast(unsigned, sv[i]),   // lane ^ 16
                                                     __builtin_bit_cast(unsigned, sv[i]), 0x76543210u, 0xfedcba98u, false, false));
                p[2 * i] = hb ? o : sv[i];
                p[2 * i + 1] = hb ? sv[i] : o;
            }
            float mt = -INFINITY;
            #pragma unroll
            for (int k = 0; k < 16; k++) {
                bool ok;
                if constexpr (G) ok = kv_[k] != 0;
                else ok = k0 + k < end;
                p[k] = ok ? p[k] * scale2 : -INFINITY;
                mt = fmaxf(mt, p[k]);
            }
            const float mn = fmaxf(m, mt);
            const float ms = mn == -INFINITY ? 0.0f : mn;
            const float alpha = exp2f(m - ms);
            half16 ph;
            float ls = 0.0f;
            #pragma unroll
            for (int k = 0; k < 16; k++) {
                const float e = exp2f(p[k] - ms);
                ls += e;
                ph[k] = (_Float16)e;
            }
            l = l * alpha + ls;
            m = mn;
            if (__ballot(alpha != 1.0f)) {
                float al[8];
                #pragma unroll
                for (int i = 0; i < 8; i++) al[i] = __shfl(alpha, 2 * i + hb);
                #pragma unroll
                for (int j = 0; j < NCT; j++) {
                    #pragma unroll
                    for (int i = 0; i < 8; i++) acc[j][i] *= al[i];
                }
            }
            #pragma unroll
            for (int j = 0; j < NCT; j++) {
                const int c0 = (s * NCT + j) * 16;
                acc[j] = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(ph, *reinterpret_cast<const half16*>(&vt_[(c0 + hl) * LVT]), acc[j]);
            }
            if (more) {
                __syncthreads();
                stage(k0 + KT);
                __syncthreads();
            }
        }
    }
    if (s == 0 && hb == 0) {
        PM[ob + (size_t)hl * SP] = m == -INFINITY ? -INFINITY : m * 0.69314718055994531f;
        PL[ob + (size_t)hl * SP] = l;
    }
    if (start < end) {
        #pragma unroll
        for (int j = 0; j < NCT; j++) {
            const int col = (s * NCT + j) * 16 + hl;
            #pragma unroll
            for (int i = 0; i < 8; i++) PA[(ob + (size_t)(2 * i + hb) * SP) * DA + col] = acc[j][i];
        }
    }
}

struct Gat {                                      // gather key space (tp == nullptr: contiguous [0, pos])
    const long long* tp;
    const unsigned char* vp;
    long long stp;
    int ntop, kshift, seltail;
    int nhg;                                      // head groups of 16 per program (0: largest dividing H, up to 4)
    const u16* ks;                                // q8 cache: fp16 group scales [CAP, DA / 64 + (DR > 0)] (row stride sks), nullptr = 16-bit cache
    long long sks;
    int window;                                   // sliding window size (> 0: attend [max(0, pos - window + 1), pos]; 0: full context)
    const long long* base;                        // [T, 3] device addresses of each row's cache, scales and first position (0 = none); nullptr = kb / ks for all rows
};

template <int DA, int DR, int NHG, int KIND, bool Q8>
static int go_q(const void* q, const void* kb, const long long* pos, float* pm, float* pl, float* pa, long long sqt, int sqh, long long sk,
                float scale2, int SP, int H, int T, int minch, Gat ga, hipStream_t st)
{
    dim3 grid(SP, H / (16 * NHG), T);
    if (ga.tp)
        mla_dec_k<DA, DR, NHG, KIND, true, Q8><<<grid, NHG * WS * 32, 0, st>>>((const u16*)q, (const u16*)kb, pos, pm, pl, pa, sqt, sqh, sk, scale2,
                                                                             SP, H, minch, ga.tp, ga.vp, ga.stp, ga.ntop, ga.kshift, ga.seltail,
                                                                             ga.ks, ga.sks, 0, ga.base);
    else
        mla_dec_k<DA, DR, NHG, KIND, false, Q8><<<grid, NHG * WS * 32, 0, st>>>((const u16*)q, (const u16*)kb, pos, pm, pl, pa, sqt, sqh, sk, scale2,
                                                                              SP, H, minch, nullptr, nullptr, 0, 0, 0, 0, ga.ks, ga.sks, ga.window, ga.base);
    return 0;
}

template <int DA, int DR, int NHG, int KIND>
static int go(const void* q, const void* kb, const long long* pos, float* pm, float* pl, float* pa, long long sqt, int sqh, long long sk,
              float scale2, int SP, int H, int T, int minch, Gat ga, hipStream_t st)
{
    if (!ga.ks) return go_q<DA, DR, NHG, KIND, false>(q, kb, pos, pm, pl, pa, sqt, sqh, sk, scale2, SP, H, T, minch, ga, st);
    if constexpr (DR == 0 || DR == 64 || DR == 128)          // q8 caches: the rope tail is one 64 / 128-value group
        return go_q<DA, DR, NHG, KIND, true>(q, kb, pos, pm, pl, pa, sqt, sqh, sk, scale2, SP, H, T, minch, ga, st);
    return -3;
}

#define ARGS q, kb, pos, pm, pl, pa, sqt, sqh, sk, scale2, SP, H, T, minch, ga, st
#define PARAMS const void *q, const void *kb, const long long *pos, float *pm, float *pl, float *pa, long long sqt, int sqh, long long sk, \
               float scale2, int SP, int H, int T, int minch, Gat ga, hipStream_t st

template <int DA, int DR, int KIND>
static int go_h(PARAMS)
{
    if (H % 64 == 0 && (ga.nhg == 0 || ga.nhg >= 4)) return go<DA, DR, 4, KIND>(ARGS);
    if (H % 32 == 0 && (ga.nhg == 0 || ga.nhg >= 2)) return go<DA, DR, 2, KIND>(ARGS);
    return go<DA, DR, 1, KIND>(ARGS);
}

template <int DA, int KIND>
static int go_r(int dr, PARAMS)
{
    switch (dr) {
    case 0: return go_h<DA, 0, KIND>(ARGS);
    case 16: return go_h<DA, 16, KIND>(ARGS);
    case 32: return go_h<DA, 32, KIND>(ARGS);
    case 64: return go_h<DA, 64, KIND>(ARGS);
    case 128: return go_h<DA, 128, KIND>(ARGS);
    default: return -3;
    }
}

static int dispatch(int kind, int da, int dr, PARAMS)
{
    if (H < 16 || H % 16 || T < 1 || T > 65535 || SP < 1 || SP > 65535 || minch < 1 || (kind != 0 && kind != 1)) return -1;
    int rc;
    if (da == 512) rc = kind ? go_r<512, 1>(dr, ARGS) : go_r<512, 0>(dr, ARGS);
    else if (da == 256) rc = kind ? go_r<256, 1>(dr, ARGS) : go_r<256, 0>(dr, ARGS);
    else return -2;
    if (rc) return rc;
    return hipGetLastError() == hipSuccess ? 0 : -4;
}

extern "C" {
int mla_dec_api() { return 3; }
// q [T, H, DA + DR] (row stride sqt, head stride sqh, last dim contiguous), kb [CAP, DA + DR] (row stride sk), pos int64 [T] on device,
// partials pm / pl [T, H, SP] and pa [T, H, SP, DA] fp32. kind 0 fp16, 1 bf16 (q and kb the same). scale2 = softmax scale * log2(e).
// DA in {256, 512}, DR in {0, 16, 32, 64, 128}, H % 16 == 0, strides multiples of 8 elements, 16-byte aligned bases (caller checks).
// minch: smallest key split (short contexts use fewer splits; idle splits write m = -inf, l = 0 and no acc).
// q8 cache (ks != nullptr): kb int8 codes [CAP, DA + DR] (row stride sk bytes, 8-byte aligned), ks fp16 scales [CAP, DA / 64 + (DR > 0)] (row
// stride sks), value = code * scale in fp32 rounded to the q dtype (kind); DR in {0, 64, 128}.
int mla_dec_launch(const void* q, const void* kb, const void* pos, void* pm, void* pl, void* pa, int kind, int da, int dr, int H, int T,
                   int SP, long long sqt, int sqh, long long sk, float scale2, int minch, const void* ks, long long sks, void* stream)
{
    return dispatch(kind, da, dr, q, kb, (const long long*)pos, (float*)pm, (float*)pl, (float*)pa, sqt, sqh, sk, scale2, SP, H, T, minch,
                    Gat{nullptr, nullptr, 0, 0, 0, 0, 0, (const u16*)ks, sks, 0}, (hipStream_t)stream);
}
// Windowed variant: row t attends [max(0, pos[t] - window + 1), pos[t]] (window > 0; window == 0 = full context).
int mla_window_dec_launch(const void* q, const void* kb, const void* pos, void* pm, void* pl, void* pa, int kind, int da, int dr, int H, int T,
                          int SP, long long sqt, int sqh, long long sk, float scale2, int minch, int window, const void* ks, long long sks, void* stream)
{
    if (window < 0) return -1;
    return dispatch(kind, da, dr, q, kb, (const long long*)pos, (float*)pm, (float*)pl, (float*)pa, sqt, sqh, sk, scale2, SP, H, T, minch,
                    Gat{nullptr, nullptr, 0, 0, 0, 0, 0, (const u16*)ks, sks, window}, (hipStream_t)stream);
}
// Sparse (block-selected) variant: row t attends the keys of its ntop selected blocks tp[t, :] (block b = keys [b << kshift, (b + 1) << kshift),
// int64, masked where vp[t, :] == 0) plus its current partial block (keys of the block holding pos[t] up to pos[t] when seltail, else of the
// block after the last complete one). Row stride stp of tp / vp. The host keeps ceil(split / block) + 1 <= 512 blocks per split.
// nhg: 16-head groups per program (1, 2, 4; 0 = largest dividing H): fewer heads per program = more programs re-reading the keys.
int mla_sparse_dec_launch(const void* q, const void* kb, const void* pos, const void* tp, const void* vp, long long stp, int ntop, int kshift,
                          int seltail, void* pm, void* pl, void* pa, int kind, int da, int dr, int H, int T, int SP, long long sqt, int sqh,
                          long long sk, float scale2, int minch, int nhg, const void* ks, long long sks, void* stream)
{
    if (!tp || !vp || ntop < 0 || kshift < 0 || kshift > 6) return -1;
    const int chunk = ((((ntop << kshift) + (1 << kshift) + SP - 1) / SP > minch ? ((ntop << kshift) + (1 << kshift) + SP - 1) / SP : minch) + KT - 1) / KT * KT;
    if ((chunk >> kshift) + 2 > IDXN) return -1;
    return dispatch(kind, da, dr, q, kb, (const long long*)pos, (float*)pm, (float*)pl, (float*)pa, sqt, sqh, sk, scale2, SP, H, T, minch,
                    Gat{(const long long*)tp, (const unsigned char*)vp, stp, ntop, kshift, seltail, nhg, (const u16*)ks, sks, 0}, (hipStream_t)stream);
}
// Rows of several caches in one launch (the rows of a batched step, one cache a user): base int64 [T, 3] on the device, per row the addresses of its cache,
// of its q8 scales and of the int32 position its first row holds (0 = 0). kb / ks: any one of them (dtype, strides and layout are the same for all).
int mla_dec_rows_launch(const void* q, const void* kb, const void* base, const void* pos, void* pm, void* pl, void* pa, int kind, int da, int dr,
                        int H, int T, int SP, long long sqt, int sqh, long long sk, float scale2, int minch, int window, const void* ks,
                        long long sks, void* stream)
{
    if (window < 0 || !base) return -1;
    return dispatch(kind, da, dr, q, kb, (const long long*)pos, (float*)pm, (float*)pl, (float*)pa, sqt, sqh, sk, scale2, SP, H, T, minch,
                    Gat{nullptr, nullptr, 0, 0, 0, 0, 0, (const u16*)ks, sks, window, (const long long*)base}, (hipStream_t)stream);
}
int mla_sparse_dec_rows_launch(const void* q, const void* kb, const void* base, const void* pos, const void* tp, const void* vp, long long stp, int ntop,
                               int kshift, int seltail, void* pm, void* pl, void* pa, int kind, int da, int dr, int H, int T, int SP, long long sqt,
                               int sqh, long long sk, float scale2, int minch, int nhg, const void* ks, long long sks, void* stream)
{
    if (!base || !tp || !vp || ntop < 0 || kshift < 0 || kshift > 6) return -1;
    const int chunk = ((((ntop << kshift) + (1 << kshift) + SP - 1) / SP > minch ? ((ntop << kshift) + (1 << kshift) + SP - 1) / SP : minch) + KT - 1) / KT * KT;
    if ((chunk >> kshift) + 2 > IDXN) return -1;
    return dispatch(kind, da, dr, q, kb, (const long long*)pos, (float*)pm, (float*)pl, (float*)pa, sqt, sqh, sk, scale2, SP, H, T, minch,
                    Gat{(const long long*)tp, (const unsigned char*)vp, stp, ntop, kshift, seltail, nhg, (const u16*)ks, sks, 0, (const long long*)base},
                    (hipStream_t)stream);
}
}
