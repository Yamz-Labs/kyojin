// SPDX-License-Identifier: MIT
// Decode rows of an attention that reads the keys its indexer selected: R = 1..8 rows, of one session or of several (one table entry per row).
//   ka_score_launch  : writes the new index keys and scores every key of each row, the rows of one buffer in one read of it, sum_h relu(q_h . k) * w_h fp32, -inf past the row's own key
//   ka_attend_launch : writes the new K / V rows, reads the selected keys once for all the heads that share them (split over blocks), merges the splits
// The selection between the two (portable_tok_topk) needs every score, and the attention needs the whole selection: hence separate launches.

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

static constexpr int MAXR = 8;           // rows of a table (a kernel argument)
static constexpr int WARPS = 8;          // 256 threads
static constexpr int SCORE_KEYS = 128;   // index keys per block
static constexpr int MAXQ = 8192;        // rows of a set x index heads x head width: 32 KiB of shared memory (CUDA: 48 KiB without opt-in, gfx: 64 KiB)
static constexpr int SPLIT = 32;         // selected keys per block
static constexpr int KPW = SPLIT / WARPS;
static constexpr int HEADS = 16;         // query heads per block, all on one K / V head. size-ok: one accumulator register per head, wider groups take more blocks
static constexpr int MAXD = 512;         // head width
static constexpr int MAXC = 256;         // splits per row
static constexpr int BATCH = 4;          // values in flight per thread; all 32 at once spill registers (gfx11: 155 us a call against 62)

// Rows of one buffer, at consecutive slots: they share one read of its keys. k32 / k16: the keys fp32 / fp16, either may be null (both: k16 is scored); ipos: positions
// of the keys (may be null); slot: the first row's own key, -1 = pos[r0]; back: new rows of the same buffer before it; r0, rows: its rows of q
struct ScoreSet { float* k32; half* k16; long long* ipos; long long slot; long long back; int r0; int rows; };
struct ScoreArgs { ScoreSet r[MAXR]; };
// k, v: element (key n, head h, d) at n * sn + h * sh + d; ids: [K] int32, -1 = none
struct AttnRow { half* k; half* v; const int* ids; long long sn; long long sh; };
struct AttnArgs { AttnRow r[MAXR]; };

__device__ __forceinline__ float warp_sum(float v)
{
    #pragma unroll
    for (int o = 16; o >= 1; o >>= 1) v += PORT_SHFL_XOR(v, o);
    return v;
}
__device__ __forceinline__ float warp_max(float v)
{
    #pragma unroll
    for (int o = 16; o >= 1; o >>= 1) v = fmaxf(v, PORT_SHFL_XOR(v, o));
    return v;
}

// v of lane ^ M: a permute inside the SIMD on RDNA, where a shuffle goes through the shared memory
template <int M>
__device__ __forceinline__ float lane_xor(float v)
{
#if defined(USE_ROCM)
    const uint32_t x = __builtin_bit_cast(uint32_t, v);
    if (M == 16) return __builtin_bit_cast(float, __builtin_amdgcn_permlanex16(x, x, 0x76543210u, 0xfedcba98u, false, false));
    constexpr uint32_t m = (M & 15) * 0x11111111u;                        // nibble i of the selector: the source lane of lane i, i ^ M
    return __builtin_bit_cast(float, __builtin_amdgcn_permlane16(x, x, 0x76543210u ^ m, 0xfedcba98u ^ m, false, false));
#else
    return PORT_SHFL_XOR(v, M);
#endif
}
// v of lane src
__device__ __forceinline__ uint32_t lane_of(uint32_t v, int src)
{
#if defined(USE_ROCM)
    return __builtin_amdgcn_ds_bpermute(src << 2, v);
#else
    return __shfl_sync(0xffffffffu, v, src);
#endif
}
// 32 values per lane -> lane l returns the sum of v[l] over the warp (31 shuffles; one sum at a time takes 5 each). By template: nvcc leaves the halving loop
// rolled, and v in the stack
template <int O>
__device__ __forceinline__ float warp_sums(float* v)
{
    const bool up = threadIdx.x & O;
    #pragma unroll
    for (int i = 0; i < O; i++) {
        const float keep = up ? v[i + O] : v[i], give = up ? v[i] : v[i + O];
        v[i] = keep + lane_xor<O>(give);
    }
    if constexpr (O > 1) return warp_sums<O / 2>(v);
    else return v[0];
}
// v[h] of the lanes h = 0 .. QH - 1 after this one, folded into sc with the weights of heads h0 + h
template <int h, int QH>
__device__ __forceinline__ float fold_heads(float m, const float* w, int h0, int H, float sc)
{
    if constexpr (h == QH) return sc;
    else {
        float x = m;
        if constexpr (h > 0) x = lane_xor<h>(m);
        if (h0 + h < H) sc = fmaf(x, w[h0 + h], sc);
        return fold_heads<h + 1, QH>(m, w, h0, H, sc);
    }
}

// DW = d / 32: elements of a key per lane. A warp holds KB keys and takes KB x QH products at a time: 32 sums, one per lane
template <int DW>
__device__ __forceinline__ void score_set(const ScoreSet set, const float* __restrict__ q, const float* __restrict__ w, const float* __restrict__ knew,
                                          const long long* __restrict__ pos, float* __restrict__ out, int H, int d, int N)
{
    constexpr int KB = DW <= 4 ? 8 : 32 / DW, QH = 32 / KB;               // size-ok: at most 32 key elements in registers
    extern __shared__ float qs[];                                          // [rows, H, d] of this set
    const int lane = threadIdx.x & 31, wp = threadIdx.x >> 5, R = set.rows, r0 = set.r0, me = lane / QH;
    const long long slot = set.slot >= 0 ? set.slot : pos[r0], first = slot - set.back, last = slot + R - 1;
    for (int i = threadIdx.x; i < R * H * d; i += 256) qs[i] = q[(size_t)r0 * H * d + i];
    __syncthreads();
    for (int s0 = blockIdx.x * SCORE_KEYS + wp * KB, e = min(N, (int)(blockIdx.x + 1) * SCORE_KEYS); s0 < e; s0 += WARPS * KB) {
        float kv[KB][DW];
        const bool old = s0 + KB <= first && s0 + KB <= N;
        #pragma unroll
        for (int b = 0; b < KB; b++) {
            const int s = s0 + b;
            const bool kept = old || (s < first && s < N), fresh = !kept && s <= last && s < N;    // fresh: a row of this call, its slot may not be written yet
            const float* nk = knew + (r0 - set.back + (s - first)) * (long long)d;
            if (DW > 1 && kept && set.k16) {                              // a whole cache line per load (gfx1151: 230 GB/s against 160 by half lines), then each half to the lane that sums it
                const uint32_t* line = reinterpret_cast<const uint32_t*>(set.k16 + (size_t)s * d) + lane;
                #pragma unroll
                for (int j = 0; j < DW; j += 2) {
                    const uint32_t two = line[16 * j];
                    kv[b][j] = PORT_F16_BITS_TO_F32(PORT_UBFE16(lane_of(two, lane >> 1), 16 * (lane & 1)));
                    if (j + 1 < DW) kv[b][j + 1] = PORT_F16_BITS_TO_F32(PORT_UBFE16(lane_of(two, 16 + (lane >> 1)), 16 * (lane & 1)));
                }
                continue;
            }
            #pragma unroll
            for (int j = 0; j < DW; j++) {
                const int i = lane + 32 * j;
                if (kept) kv[b][j] = set.k16 ? __half2float(set.k16[(size_t)s * d + i]) : set.k32[(size_t)s * d + i];
                else if (fresh) kv[b][j] = set.k16 ? __half2float(__float2half_rn(nk[i])) : nk[i];
                else kv[b][j] = 0.f;
            }
        }
        for (int t = 0; t < R; t++) {
            float sc = 0.f;
            for (int h0 = 0; h0 < H; h0 += QH) {
                float v[32];
                #pragma unroll
                for (int h = 0; h < QH; h++) {
                    float acc[KB];
                    #pragma unroll
                    for (int b = 0; b < KB; b++) acc[b] = 0.f;
                    if (h0 + h < H) {
                        #pragma unroll
                        for (int j = 0; j < DW; j++) {
                            const float x = qs[(t * H + h0 + h) * d + lane + 32 * j];
                            #pragma unroll
                            for (int b = 0; b < KB; b++) acc[b] = fmaf(x, kv[b][j], acc[b]);
                        }
                    }
                    #pragma unroll
                    for (int b = 0; b < KB; b++) v[b * QH + h] = acc[b];
                }
                const float m = fmaxf(warp_sums<16>(v), 0.f);                 // lane: key lane / QH, head h0 + lane % QH
                sc = fold_heads<0, QH>(m, w + (r0 + t) * H, h0, H, sc);   // heads in order, on the first lane of each key
            }
            const int s = s0 + me;
            if (lane % QH == 0 && s < N) out[(size_t)(r0 + t) * N + s] = s <= slot + t ? sc : -INFINITY;
        }
        if (s0 + KB > slot && s0 <= last)
            for (int s = max((long long)s0, slot); s < s0 + KB && s <= last && s < N; s++) {
                const int r = r0 + (int)(s - slot);
                for (int i = lane; i < d; i += 32) {
                    const float x = knew[(size_t)r * d + i];
                    if (set.k32) set.k32[(size_t)s * d + i] = x;
                    if (set.k16) set.k16[(size_t)s * d + i] = __float2half_rn(x);
                }
                if (lane == 0 && set.ipos) set.ipos[s] = pos[r];
            }
    }
}

template <int DW>
__global__ void __launch_bounds__(256) ka_score_k(ScoreArgs a, const float* __restrict__ q, const float* __restrict__ w, const float* __restrict__ knew,
                                                  const long long* __restrict__ pos, float* __restrict__ out, int H, int d, int N)
{
    score_set<DW>(a.r[blockIdx.y], q, w, knew, pos, out, H, d, N);
}

// set b = the T rows of bucket session b over the store of its slot: tab [slots, 3] = address of the fp32 keys, of their fp16 copy (0: none), rows held.
// slots int32 [B] (null: every set is row 0 of tab). Rows past the row's own key are never read, so a shorter store than N is safe
template <int DW>
__global__ void __launch_bounds__(256) ka_score_slots_k(const long long* __restrict__ tab, const int* __restrict__ slots, int T, const float* __restrict__ q,
                                                        const float* __restrict__ w, const float* __restrict__ knew, const long long* __restrict__ pos,
                                                        float* __restrict__ out, int H, int d, int N)
{
    const long long* row = tab + 3 * (size_t)(slots ? slots[blockIdx.y] : 0);
    const ScoreSet set = {reinterpret_cast<float*>(row[0]), reinterpret_cast<half*>(row[1]), nullptr, -1, 0, (int)blockIdx.y * T, T};
    score_set<DW>(set, q, w, knew, pos, out, H, d, N);
}

__device__ __forceinline__ float to_f32(half x) { return __half2float(x); }
__device__ __forceinline__ float to_f32(float x) { return x; }
__device__ __forceinline__ void put(half* p, float x) { *p = __float2half_rn(x); }
__device__ __forceinline__ void put(float* p, float x) { *p = x; }

// one split: SPLIT selected keys x up to HEADS heads. pm = the largest logit, pl = sum exp(logit - pm), pv = sum exp(logit - pm) v. DW = D / 32
template <int DW, typename T>
__device__ __forceinline__ void split_row(const AttnRow row, const T* __restrict__ q, const T* __restrict__ knew, const T* __restrict__ vnew,
                                          const long long* __restrict__ pos, float scale, int g, int K, int C,
                                          float* __restrict__ pm, float* __restrict__ pl, float* __restrict__ pv)
{
    constexpr int D = 32 * DW;                                            // size-ok: DW elements per lane of a warp, every width of WIDTH
    __shared__ float qs[HEADS * D];
    __shared__ float sc[SPLIT][HEADS];
    __shared__ half kn[D], vn[D];
    __shared__ int id[SPLIT];
    const int tid = threadIdx.x, lane = tid & 31, wp = tid >> 5, c = blockIdx.x, r = blockIdx.z;
    const int per = (g + HEADS - 1) / HEADS, hk = blockIdx.y / per, h0 = hk * g + (blockIdx.y % per) * HEADS, G = min(HEADS, (hk + 1) * g - h0);
    const int Hkv = gridDim.y / per, Hq = Hkv * g;
    const int slot = knew ? (int)pos[r] : -2;
    const half* const kb = row.k + hk * (size_t)row.sh;
    const half* const vb = row.v + hk * (size_t)row.sh;
    const size_t prow = ((size_t)r * Hq + h0) * C;
    if (tid < SPLIT) id[tid] = c * SPLIT + tid < K ? row.ids[c * SPLIT + tid] : -1;
    for (int i = tid; i < HEADS * D; i += 256) qs[i] = i < G * D ? to_f32(q[((size_t)r * Hq + h0) * D + i]) : 0.f;
    if (knew) {
        const bool store = c == 0 && blockIdx.y % per == 0;
        for (int i = tid; i < D; i += 256) {
            const size_t at = ((size_t)r * Hkv + hk) * D + i;
            const half k = __float2half_rn(to_f32(knew[at])), v = __float2half_rn(to_f32(vnew[at]));
            kn[i] = k; vn[i] = v;
            if (store) { row.k[slot * row.sn + hk * row.sh + i] = k; row.v[slot * row.sn + hk * row.sh + i] = v; }
        }
    }
    __syncthreads();
    // a split without a key (a session shorter than the list) reads nothing: the merge gives -inf no weight, so pv stays unwritten
    bool any = false;
    for (int j = 0; j < SPLIT; j++) any |= id[j] >= 0;
    if (!any) {
        if (tid < G) { pm[prow + (size_t)tid * C + c] = -INFINITY; pl[prow + (size_t)tid * C + c] = 0.f; }
        return;
    }
    // a key that is not there (-1) reads key 0 and weighs nothing; the row's own key comes from this call, its slot may not be written yet
    half kv[KPW][DW];
    #pragma unroll
    for (int x = 0; x < KPW; x++) {
        const size_t n = max(id[wp * KPW + x], 0);
        #pragma unroll
        for (int y = 0; y < DW; y++) kv[x][y] = kb[n * row.sn + lane + 32 * y];
    }
    #pragma unroll
    for (int x = 0; x < KPW; x++)
        if (id[wp * KPW + x] == slot) {
            #pragma unroll
            for (int y = 0; y < DW; y++) kv[x][y] = kn[lane + 32 * y];
        }
    #pragma unroll
    for (int x = 0; x < KPW; x += 2) {
        float acc[32];
        #pragma unroll
        for (int h = 0; h < HEADS; h++) {
            float s0 = 0.f, s1 = 0.f;
            #pragma unroll
            for (int y = 0; y < DW; y++) {
                const float qv = qs[h * D + lane + 32 * y];
                s0 = fmaf(qv, __half2float(kv[x][y]), s0);
                s1 = fmaf(qv, __half2float(kv[x + 1][y]), s1);
            }
            acc[h] = s0; acc[HEADS + h] = s1;
        }
        const float s = warp_sums<16>(acc) * scale;
        const int j = wp * KPW + x + (lane >> 4);
        sc[j][lane & 15] = id[j] < 0 ? -INFINITY : s;
    }
    __syncthreads();
    // head h: one lane per key, warp h % 8
    static_assert(SPLIT == 32 && HEADS == 16 && KPW % 2 == 0, "one lane per key, 32 sums per pair of keys");    // size-ok: the lanes of a warp
    #pragma unroll
    for (int h = wp; h < HEADS; h += WARPS) {
        const float s = sc[lane][h], m = warp_max(s), e = m == -INFINITY ? 0.f : expf(s - m), l = warp_sum(e);
        sc[lane][h] = e;
        if (lane == 0 && h < G) { pm[prow + (size_t)h * C + c] = m; pl[prow + (size_t)h * C + c] = l; }
    }
    __syncthreads();
    for (int i = tid; i < D; i += 256) {
        float acc[HEADS];
        #pragma unroll
        for (int h = 0; h < HEADS; h++) acc[h] = 0.f;
        #pragma unroll 1
        for (int j0 = 0; j0 < SPLIT; j0 += BATCH) {
            half v[BATCH];
            #pragma unroll
            for (int b = 0; b < BATCH; b++) v[b] = vb[(size_t)max(id[j0 + b], 0) * row.sn + i];
            #pragma unroll
            for (int b = 0; b < BATCH; b++) {
                const float x = __half2float(id[j0 + b] == slot ? vn[i] : v[b]);
                #pragma unroll
                for (int h = 0; h < HEADS; h++) acc[h] = fmaf(sc[j0 + b][h], x, acc[h]);
            }
        }
        #pragma unroll
        for (int h = 0; h < HEADS; h++) if (h < G) pv[(prow + (size_t)h * C + c) * D + i] = acc[h];
    }
}

template <int DW, typename T>
__global__ void __launch_bounds__(256) ka_split_k(AttnArgs a, const T* __restrict__ q, const T* __restrict__ knew, const T* __restrict__ vnew,
                                                  const long long* __restrict__ pos, float scale, int g, int K, int C,
                                                  float* __restrict__ pm, float* __restrict__ pl, float* __restrict__ pv)
{
    split_row<DW, T>(a.r[blockIdx.z], q, knew, vnew, pos, scale, g, K, C, pm, pl, pv);
}

// rows r = session r / per_slot of the bucket, its fp16 store [n_kv, cap, D] through the arena's address row: tab [slots, 3] = K, V in elements from pad, cap.
// ids int32 [R, K]
template <int DW, typename T>
__global__ void __launch_bounds__(256) ka_split_slots_k(half* pad, const long long* __restrict__ tab, const int* __restrict__ slots, int per_slot,
                                                        const int* __restrict__ ids, const T* __restrict__ q, const T* __restrict__ knew,
                                                        const T* __restrict__ vnew, const long long* __restrict__ pos, float scale, int g, int K, int C,
                                                        float* __restrict__ pm, float* __restrict__ pl, float* __restrict__ pv)
{
    const int r = blockIdx.z;
    const long long* at = tab + 3 * (size_t)(slots ? slots[r / per_slot] : 0);
    const AttnRow row = {pad + at[0], pad + at[1], ids + (size_t)r * K, 32 * DW, at[2] * 32 * DW};
    split_row<DW, T>(row, q, knew, vnew, pos, scale, g, K, C, pm, pl, pv);
}

// one (row, head): the splits weighted by exp(pm - max pm); no key at all: 0
template <typename T>
__global__ void __launch_bounds__(256) ka_merge_k(const float* __restrict__ pm, const float* __restrict__ pl, const float* __restrict__ pv, T* __restrict__ out, int D, int C)
{
    __shared__ float m[MAXC], w[MAXC];
    const int tid = threadIdx.x;
    const size_t o = (size_t)blockIdx.y * gridDim.x + blockIdx.x;
    if (tid < C) m[tid] = pm[o * C + tid];
    __syncthreads();
    float mx = -INFINITY, den = 0.f;
    for (int c = 0; c < C; c++) mx = fmaxf(mx, m[c]);
    __syncthreads();                                                      // every thread has read m
    if (tid < C) {
        w[tid] = m[tid] == -INFINITY ? 0.f : expf(m[tid] - mx);
        m[tid] = w[tid] * pl[o * C + tid];
    }
    __syncthreads();
    for (int c = 0; c < C; c++) den += m[c];
    const float inv = den > 0.f ? 1.f / den : 0.f;
    for (int i = tid; i < D; i += 256) {
        float acc = 0.f;
        for (int c = 0; c < C; c++) if (w[c] != 0.f) acc = fmaf(w[c], pv[(o * C + c) * D + i], acc);
        put(out + o * D + i, acc * inv);
    }
}

// ---------------------------------------------------------------------------------------------------------------- prompt rows
// ka_ids_launch    : the selected keys of every row, ascending, the empty slots last, and their count (a bitmap of the keys per block, no sort)
// ka_prompt_launch : every row reads its own keys in place, a tile at a time, for all the heads that share them. The ids ascend, so the rows in flight walk the
//                    store together and find each other's keys in the L2 cache.
static constexpr int ID_WORDS = 8192;    // 32-bit words of the bitmap: 262144 keys
static constexpr int SLICE_D = 256;      // head width: two tiles of 16 keys + values fill the 48 KB a block may hold

template <int W>                         // W: words of the bitmap
__global__ void __launch_bounds__(256) ka_ids_k(const long long* __restrict__ idx, const unsigned char* __restrict__ valid, int* __restrict__ ids, int* __restrict__ cnt, int K, int N)
{
    __shared__ unsigned bits[W];
    __shared__ int at[256];
    const int tid = threadIdx.x, words = (N + 31) >> 5, per = (words + 255) >> 8;
    const size_t row = (size_t)blockIdx.x * K;
    for (int i = tid; i < words; i += 256) bits[i] = 0u;
    __syncthreads();
    for (int i = tid; i < K; i += 256)
        if (valid[row + i]) { const int n = (int)idx[row + i]; if (n >= 0 && n < N) atomicOr(&bits[n >> 5], 1u << (n & 31)); }
    __syncthreads();
    int mine = 0;
    for (int i = tid * per, e = min(words, (tid + 1) * per); i < e; i++) mine += __popc(bits[i]);
    at[tid] = mine;
    __syncthreads();
    for (int o = 1; o < 256; o <<= 1) {                                   // running sum of the counts
        const int v = tid >= o ? at[tid - o] : 0;
        __syncthreads();
        at[tid] += v;
        __syncthreads();
    }
    int o = at[tid] - mine;
    for (int i = tid * per, e = min(words, (tid + 1) * per); i < e; i++)
        for (unsigned b = bits[i]; b; b &= b - 1) ids[row + o++] = i * 32 + __ffs(b) - 1;
    const int n = at[255];
    __syncthreads();
    for (int i = tid; i < K; i += 256) if (i >= n) ids[row + i] = 0;
    if (tid == 0) cnt[blockIdx.x] = n;
}

#if !defined(USE_ROCM)
struct FragQ { unsigned r[4]; };
__device__ __forceinline__ void mma16(const FragQ& a, unsigned b0, unsigned b1, float (&f)[4])
{
    asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n"
                 : "+f"(f[0]), "+f"(f[1]), "+f"(f[2]), "+f"(f[3]) : "r"(a.r[0]), "r"(a.r[1]), "r"(a.r[2]), "r"(a.r[3]), "r"(b0), "r"(b1));
}
__device__ __forceinline__ void copy16(void* dst, const void* src)
{
    asm volatile("cp.async.cg.shared.global [%0], [%1], 16;\n" :: "r"((unsigned)__cvta_generic_to_shared(dst)), "l"(src));
}
__device__ __forceinline__ unsigned pair(half a, half b) { return (unsigned)__half_as_ushort(a) | ((unsigned)__half_as_ushort(b) << 16); }

// BACKEND-ONLY: cuda, tensor-core fragments and cp.async (512 rows x 2048 of 32768 keys, 16 heads x 256: 1.25 ms here, 25.9 ms the dense mask on the RTX 3090);
// gfx11 has its own matrix registers: rocm/kernels/dsa_lat_gather_pf.hip, 2.2 ms on that shape
// W warps, a tile = 8 W keys. Warp w: scores of keys 8 w .. 8 w + 7 against the 16 heads, then D / W dims of the sum over the whole tile
template <int D, int W>
__global__ void __launch_bounds__(32 * W) ka_prompt_k(const half* __restrict__ q, const half* __restrict__ kb, const half* __restrict__ vb, long long sn, long long sh,
                                                      const int* __restrict__ ids, const int* __restrict__ cnt, half* __restrict__ out, float scale, int Hkv, int g, int K)
{
    constexpr int BN = 8 * W, C8 = D / 8, KS = BN / 16, NT = 32 * W, ITEMS = BN * C8, OC = D / W / 16;
    static_assert(BN % 16 == 0 && (D / W) % 16 == 0 && C8 % 8 == 0, "whole matrix tiles");
    __shared__ __align__(16) uint4 ks[2][ITEMS], vs[2][ITEMS];            // chunk c of key j at c ^ (j & 7): a fragment read touches every bank once
    __shared__ __align__(8) float2 sc[BN / 2][16];                        // key pair, head
    const int tid = threadIdx.x, w = tid >> 5, lane = tid & 31, hr = lane >> 2, l4 = lane & 3;
    const int per = (g + HEADS - 1) / HEADS, hk = blockIdx.x / per, h0 = (blockIdx.x % per) * HEADS, t = blockIdx.y;
    const int Hq = Hkv * g, n = cnt[t];
    const int* id = ids + (size_t)t * K;
    const half* qr = q + ((size_t)t * Hq + hk * g + h0) * D;
    kb += hk * sh; vb += hk * sh;
    FragQ qa[D / 16];
    #pragma unroll
    for (int i = 0; i < D / 16; i++)
        #pragma unroll
        for (int x = 0; x < 4; x++) {                                     // rows hr, hr + 8; columns 2 l4, 2 l4 + 8
            const int h = hr + 8 * (x & 1);
            qa[i].r[x] = h0 + h < g ? *reinterpret_cast<const unsigned*>(qr + h * D + i * 16 + 2 * l4 + 8 * (x >> 1)) : 0u;
        }
    float o[OC][2][4] = {};                                               // dims 16 c + 2 j + b of this warp's share: column j of product b
    float m[2] = {-INFINITY, -INFINITY}, l[2] = {0.f, 0.f};
    auto load = [&](int j0) {
        const int b = (j0 / BN) & 1;
        #pragma unroll
        for (int i = tid; i < ITEMS; i += NT) {
            const int j = i / C8, c = i % C8;
            if (j0 + j < n) {
                const size_t at = id[j0 + j] * sn + c * 8;
                copy16(&ks[b][j * C8 + (c ^ (j & 7))], kb + at);
                copy16(&vs[b][j * C8 + (c ^ (j & 7))], vb + at);
            }
        }
        asm volatile("cp.async.commit_group;\n" ::);
    };
    load(0);
    for (int j0 = 0; j0 < n; j0 += BN) {
        const int b = (j0 / BN) & 1;
        if (j0 + BN < n) { load(j0 + BN); asm volatile("cp.async.wait_group 1;\n" ::); }
        else asm volatile("cp.async.wait_group 0;\n" ::);
        __syncthreads();
        float s[4] = {0.f, 0.f, 0.f, 0.f};
        {
            const int j = 8 * w + hr;
            #pragma unroll
            for (int i = 0; i < D / 16; i++) {
                const unsigned* k0 = reinterpret_cast<const unsigned*>(&ks[b][j * C8 + ((2 * i) ^ hr)]);
                const unsigned* k1 = reinterpret_cast<const unsigned*>(&ks[b][j * C8 + ((2 * i + 1) ^ hr)]);
                mma16(qa[i], k0[l4], k1[l4], s);
            }
        }
        sc[4 * w + l4][hr] = make_float2(s[0], s[1]);
        sc[4 * w + l4][hr + 8] = make_float2(s[2], s[3]);
        __syncthreads();
        FragQ p[KS], pl[KS];                                              // a weight = its fp16 value + the fp16 value of what that left out
        #pragma unroll
        for (int h = 0; h < 2; h++) {
            float v[KS][4], mx = m[h];
            #pragma unroll
            for (int i = 0; i < KS; i++)
                #pragma unroll
                for (int x = 0; x < 2; x++) {
                    const int kp = 8 * i + l4 + 4 * x;
                    const float2 r = sc[kp][hr + 8 * h];
                    v[i][2 * x] = j0 + 2 * kp < n ? r.x * scale : -INFINITY;
                    v[i][2 * x + 1] = j0 + 2 * kp + 1 < n ? r.y * scale : -INFINITY;
                    mx = fmaxf(mx, fmaxf(v[i][2 * x], v[i][2 * x + 1]));
                }
            mx = fmaxf(mx, PORT_SHFL_XOR(mx, 1));
            mx = fmaxf(mx, PORT_SHFL_XOR(mx, 2));
            const float al = mx == m[h] ? 1.f : expf(m[h] - mx);
            m[h] = mx;
            l[h] *= al;
            #pragma unroll
            for (int c = 0; c < OC; c++)
                #pragma unroll
                for (int x = 0; x < 2; x++) { o[c][x][2 * h] *= al; o[c][x][2 * h + 1] *= al; }
            #pragma unroll
            for (int i = 0; i < KS; i++)
                #pragma unroll
                for (int x = 0; x < 2; x++) {
                    const float e0 = expf(v[i][2 * x] - mx), e1 = expf(v[i][2 * x + 1] - mx);
                    l[h] += e0 + e1;
                    const half p0 = __float2half_rn(e0), p1 = __float2half_rn(e1);
                    p[i].r[h + 2 * x] = pair(p0, p1);
                    pl[i].r[h + 2 * x] = pair(__float2half_rn(e0 - __half2float(p0)), __float2half_rn(e1 - __half2float(p1)));
                }
        }
        #pragma unroll
        for (int i = 0; i < KS; i++)
            #pragma unroll
            for (int c = 0; c < OC; c++) {
                unsigned r[4];                                            // keys 2 l4, + 1, + 8, + 9; dims 2 hr, 2 hr + 1
                #pragma unroll
                for (int x = 0; x < 4; x++) {
                    const int kj = 2 * l4 + (x & 1) + 8 * (x >> 1), ch = (w * OC + c) * 2 + (hr >> 2);
                    const bool there = j0 + 16 * i + kj < n;              // a slot past the last key holds an older tile: weight 0 is not enough for inf
                    const unsigned u = reinterpret_cast<const unsigned*>(&vs[b][(16 * i + kj) * C8 + (ch ^ (kj & 7))])[hr & 3];
                    r[x] = there ? u : 0u;
                }
                const unsigned a0 = (r[0] & 0xffffu) | (r[1] << 16), a1 = (r[2] & 0xffffu) | (r[3] << 16);
                const unsigned b0 = (r[0] >> 16) | (r[1] & 0xffff0000u), b1 = (r[2] >> 16) | (r[3] & 0xffff0000u);
                mma16(p[i], a0, a1, o[c][0]);
                mma16(p[i], b0, b1, o[c][1]);
                mma16(pl[i], a0, a1, o[c][0]);
                mma16(pl[i], b0, b1, o[c][1]);
            }
        __syncthreads();
    }
    #pragma unroll
    for (int h = 0; h < 2; h++) {
        float sum = l[h] + PORT_SHFL_XOR(l[h], 1);
        sum += PORT_SHFL_XOR(sum, 2);
        const float f = sum > 0.f ? 1.f / sum : 0.f;
        if (h0 + hr + 8 * h >= g) continue;
        half* y = out + ((size_t)t * Hq + hk * g + h0 + hr + 8 * h) * D + w * (D / W) + 4 * l4;
        #pragma unroll
        for (int c = 0; c < OC; c++)
            *reinterpret_cast<uint2*>(y + 16 * c) = make_uint2(pair(__float2half_rn(o[c][0][2 * h] * f), __float2half_rn(o[c][1][2 * h] * f)),
                                                               pair(__float2half_rn(o[c][0][2 * h + 1] * f), __float2half_rn(o[c][1][2 * h + 1] * f)));
    }
}
#endif

// the widths compiled: 32 x a power of two
#define WIDTH(d, CALL) switch (d) { case 32: CALL(1); break; case 64: CALL(2); break; case 128: CALL(4); break; case 256: CALL(8); break; case 512: CALL(16); break; default: return 2; }

template <typename T>
static int attend(const AttnArgs& a, int R, const void* q, const void* knew, const void* vnew, const void* pos, float scale, int Hkv, int g, int D, int K, int C,
                  void* pm, void* pl, void* pv, void* out, PORT_STREAM_T st)
{
    const dim3 grid(C, Hkv * ((g + HEADS - 1) / HEADS), R);
#define SPLIT_CALL(W) ka_split_k<W, T><<<grid, 256, 0, st>>>(a, (const T*)q, (const T*)knew, (const T*)vnew, (const long long*)pos, scale, g, K, C, (float*)pm, (float*)pl, (float*)pv)
    WIDTH(D, SPLIT_CALL)
    if (!PORT_LAST_ERROR_OK()) return 3;
    ka_merge_k<T><<<dim3(Hkv * g, R), 256, 0, st>>>((const float*)pm, (const float*)pl, (const float*)pv, (T*)out, D, C);
    return PORT_LAST_ERROR_OK() ? 0 : 3;
}

template <typename T>
static int attend_slots(void* pad, const long long* tab, const int* slots, int per_slot, const int* ids, int R, const void* q, const void* knew, const void* vnew,
                        const void* pos, float scale, int Hkv, int g, int D, int K, int C, void* pm, void* pl, void* pv, void* out, PORT_STREAM_T st)
{
    const dim3 grid(C, Hkv * ((g + HEADS - 1) / HEADS), R);
#define SLOTS_CALL(W) ka_split_slots_k<W, T><<<grid, 256, 0, st>>>((half*)pad, tab, slots, per_slot, ids, (const T*)q, (const T*)knew, (const T*)vnew, (const long long*)pos, scale, g, K, C, (float*)pm, (float*)pl, (float*)pv)
    WIDTH(D, SLOTS_CALL)
    if (!PORT_LAST_ERROR_OK()) return 3;
    ka_merge_k<T><<<dim3(Hkv * g, R), 256, 0, st>>>((const float*)pm, (const float*)pl, (const float*)pv, (T*)out, D, C);
    return PORT_LAST_ERROR_OK() ? 0 : 3;
}

extern "C" {
int ka_limit(int i) { return i == 0 ? MAXR : i == 1 ? MAXQ : i == 2 ? MAXD : i == 3 ? MAXC * SPLIT : i == 4 ? SPLIT : i == 5 ? ID_WORDS * 32 : SLICE_D; }

// q [R, H, d], w [R, H], knew [R, d] fp32, pos [R] int64 -> out [R, N] fp32; sets: ScoreSet[S], every row of q in one of them
int ka_score_launch(const void* sets, int S, const void* q, const void* w, const void* knew, const void* pos, void* out, int H, int d, int N, void* stream)
{
    if (S < 1 || S > MAXR) return 2;
    ScoreArgs a = {};
    int most = 0;
    for (int i = 0; i < S; i++) { a.r[i] = ((const ScoreSet*)sets)[i]; most = a.r[i].rows > most ? a.r[i].rows : most; }
    if (most * H * d > MAXQ) return 2;
    const dim3 grid((N + SCORE_KEYS - 1) / SCORE_KEYS, S);
#define SCORE_CALL(W) ka_score_k<W><<<grid, 256, most * H * d * sizeof(float), (PORT_STREAM_T)stream>>>(a, (const float*)q, (const float*)w, (const float*)knew, (const long long*)pos, (float*)out, H, d, N)
    WIDTH(d, SCORE_CALL)
    return PORT_LAST_ERROR_OK() ? 0 : 3;
}

// ka_score_launch over B bucket sessions of T rows each, the stores read from the arena's address rows (ka_score_slots_k); any B
int ka_score_slots_launch(const void* tab, const void* slots, int B, int T, const void* q, const void* w, const void* knew, const void* pos, void* out, int H,
                          int d, int N, void* stream)
{
    if (B < 1 || T < 1 || T * H * d > MAXQ) return 2;
    const dim3 grid((N + SCORE_KEYS - 1) / SCORE_KEYS, B);
#define SCORE_SLOTS_CALL(W) ka_score_slots_k<W><<<grid, 256, T * H * d * sizeof(float), (PORT_STREAM_T)stream>>>((const long long*)tab, (const int*)slots, T, (const float*)q, (const float*)w, (const float*)knew, (const long long*)pos, (float*)out, H, d, N)
    WIDTH(d, SCORE_SLOTS_CALL)
    return PORT_LAST_ERROR_OK() ? 0 : 3;
}

// ka_attend_launch over the arena's address rows (ka_split_slots_k); any R
int ka_attend_slots_launch(void* pad, const void* tab, const void* slots, int per_slot, const void* ids, int R, int f32, const void* q, const void* knew,
                           const void* vnew, const void* pos, float scale, int Hkv, int g, int D, int K, void* pm, void* pl, void* pv, void* out, void* stream)
{
    const int C = (K + SPLIT - 1) / SPLIT;
    if (R < 1 || per_slot < 1 || C < 1 || C > MAXC) return 2;
#define ATTEND_SLOTS(T) attend_slots<T>(pad, (const long long*)tab, (const int*)slots, per_slot, (const int*)ids, R, q, knew, vnew, pos, scale, Hkv, g, D, K, C, pm, pl, pv, out, (PORT_STREAM_T)stream)
    return f32 ? ATTEND_SLOTS(float) : ATTEND_SLOTS(half);
}

// q [R, Hkv * g, D], knew / vnew [R, Hkv, D] written at pos [R] (null: already in the store), out [R, Hkv * g, D]: all fp32 (f32) or all fp16.
// pm, pl [R, Hkv * g, C], pv [R, Hkv * g, C, D] fp32 scratch, C = ceil(K / SPLIT); rows: AttnRow[R]
int ka_attend_launch(const void* rows, int R, int f32, const void* q, const void* knew, const void* vnew, const void* pos, float scale, int Hkv, int g, int D, int K,
                     void* pm, void* pl, void* pv, void* out, void* stream)
{
    const int C = (K + SPLIT - 1) / SPLIT;
    if (R < 1 || R > MAXR || C < 1 || C > MAXC) return 2;
    AttnArgs a = {};
    for (int i = 0; i < R; i++) a.r[i] = ((const AttnRow*)rows)[i];
    return f32 ? attend<float>(a, R, q, knew, vnew, pos, scale, Hkv, g, D, K, C, pm, pl, pv, out, (PORT_STREAM_T)stream)
               : attend<half>(a, R, q, knew, vnew, pos, scale, Hkv, g, D, K, C, pm, pl, pv, out, (PORT_STREAM_T)stream);
}


// idx [T, K] int64, valid [T, K] bool -> ids [T, K] int32 ascending (0 past the count), cnt [T] int32; keys 0 .. N - 1
int ka_ids_launch(const void* idx, const void* valid, void* ids, void* cnt, int T, int K, int N, void* stream)
{
    if (N > ID_WORDS * 32) return 2;
#define IDS_CALL(W) ka_ids_k<W><<<T, 256, 0, (PORT_STREAM_T)stream>>>((const long long*)idx, (const unsigned char*)valid, (int*)ids, (int*)cnt, K, N)
    if (N <= 65536) IDS_CALL(2048); else IDS_CALL(ID_WORDS);
    return PORT_LAST_ERROR_OK() ? 0 : 3;
}

// q [T, Hkv * g, D], keys / values: element (key n, head h, d) at n * sn + h * sh + d, out [T, Hkv * g, D], all fp16; ids / cnt as ka_ids_launch writes them.
// 1: this device has no route here
int ka_prompt_launch(const void* q, const void* k, const void* v, long long sn, long long sh, const void* ids, const void* cnt, void* out, float scale, int Hkv, int g,
                     int D, int K, int T, void* stream)
{
#if defined(USE_ROCM)
    return 1;
#else
    const dim3 grid(Hkv * ((g + HEADS - 1) / HEADS), T);
#define PROMPT_CALL(DD, W) ka_prompt_k<DD, W><<<grid, 32 * W, 0, (PORT_STREAM_T)stream>>>((const half*)q, (const half*)k, (const half*)v, sn, sh, (const int*)ids, (const int*)cnt, \
                                                                                         (half*)out, scale, Hkv, g, K)
    if (T > 65535) return 2;
    switch (D) { case 64: PROMPT_CALL(64, 2); break; case 128: PROMPT_CALL(128, 2); break; case SLICE_D: PROMPT_CALL(SLICE_D, 2); break; default: return 2; }
    return PORT_LAST_ERROR_OK() ? 0 : 3;
#endif
}
}
