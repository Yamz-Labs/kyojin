// Batch-1 EXL3 decode kernels for RDNA3.5 (gfx1151). See exl3_dec.cuh.
//
// Layout facts used here (ref/frac_reconstruct.py, validated bit-exact against the port's HIP
// reconstruct kernels):
//   - trellis[kt][nt][WORDS] u32: tile (kt, nt) covers W rows 16kt.., columns 16nt.. (y = x @ W)
//   - the tile bit stream is MSB-first inside each u32; ring position p has its 16-bit window at
//     stream bits [S(p) - 16, S(p)) mod L, S(p) = (p >> 4) * BPB + sum_{j <= p & 15} D(j),
//     D(j) = KA (+1 for odd j when K = KA + 0.5)
//   - ring position p = 8t + 2jj + h maps to tile row r0 + h + 8 * (jj & 1) and tile column
//     t / 4 + 8 * (jj >> 1), r0 = 2 * (t % 4): each decoded pair is two consecutive rows of one
//     column, i.e. one v_dot2_f32_f16 against a pair of consecutive input values
//   - mul1 codebook: v = fp16(0x6400 + bytesum(w * 0x83DCD12D)) * fp16(0x1eee) + fp16(0xc931)
//   - W = diag(suh) H128 W_hat H128 diag(svh), H128 the normalised Sylvester Hadamard per 128 block

#if defined(USE_ROCM) || defined(EXL3_PORT_DEC)

#include <cuda_runtime.h>
#include <cuda_fp16.h>
#include <c10/cuda/CUDAGuard.h>
#include <ATen/cuda/CUDAContext.h>
#include <ATen/Tensor.h>
#include <type_traits>
#include <vector>
#include <map>
#include <mutex>
#include <tuple>
#include <utility>
#include <ATen/ops/empty.h>
#include "exl3_dec.cuh"
#include "../util.cuh"
#include "../port.cuh"
#include "exl3_dec_impl.cuh"
#include "comp_units/exl3_dec_instances.cuh"

namespace exl3dec {

template <int RM>
__global__ __launch_bounds__(256)
void moe_groups_kernel(const int64_t* __restrict__ sel, const half* __restrict__ wts, int slots, int experts, int* __restrict__ plan)
{
    expert_groups<RM>([=](int i) { const int64_t e = sel[i]; return e >= 0 && e < experts && __half2float(wts[i]) != 0.0f ? (int) e : -1; }, slots, plan);
}

// One block per row, sequential sum over k = 0 .. topk-1 (same order as the batch-1 epilogue).
// grid (R, colsplit): blockIdx.y owns columns [y * H / gridDim.y, (y + 1) * H / gridDim.y). Each
// output element is still one thread's sequential k-sum, so any colsplit is bitwise equal.
__global__ void moe_combine_kernel_r(MoeArgsR a)
{
    const int row = blockIdx.x;
    const int tid = threadIdx.x;
    const int cw = a.H / gridDim.y;
    const int c0 = blockIdx.y * cw;
    const int c1 = blockIdx.y + 1 == gridDim.y ? a.H : c0 + cw;
    for (int col = c0 + tid; col < c1; col += blockDim.x)
    {
        float sum = a.accumulate ? a.out[(size_t) row * a.H + col] : 0.0f;
        for (int k = 0; k < a.topk; ++k)
        {
            const int64_t es = a.sel[(size_t) row * a.topk + k];
            if (es < 0 || es >= a.experts) continue;
            const float w = __half2float(a.wts[(size_t) row * a.topk + k]);
            if (w != 0.0f) sum += a.down_part[((size_t) row * a.topk + k) * a.H + col] * w;
        }
        a.out[(size_t) row * a.H + col] = sum;
    }
}

// ------------------------------------------------------------------------------------------------
// Sigmoid top-k router (noaux_tc, one group) for 1 token: logits = fp16(x @ G) (G fp16 [H, E],
// k-major), score = sigmoid(logit), choice = score + bias, top-k by choice, weights = score / sum
// * scale. Matches routing_dots' torch fallback (fp16 logits). Blocks split H; the last block to
// arrive reduces and selects.

constexpr int ROUTER_KCHUNK = 64;
constexpr int CTR_ROUTER = 4000;          // arrival counter for single-row router

// Top-k selection key. NaN and -inf choices map to the lowest finite float, so every unpicked key
// ranks above the picked mark (-INFINITY) and each round picks a valid, distinct expert even on a
// non-finite row (non-finite ones last, lowest id first). Finite and +inf keys are unchanged.
// A plain compare, not fmaxf / isnan, so the mapping holds under fast-math builds.
__device__ __forceinline__ float router_key(float v)
{
    return v >= -3.402823466e+38f ? v : -3.402823466e+38f;
}

__global__ __launch_bounds__(256)
void router_kernel(const half* __restrict__ x, const half* __restrict__ G, const float* bias,
                   int64_t* sel, half* wts, float* scratch, int* counters, int H, int E, int topk,
                   float scale)
{
    const int tid = threadIdx.x;
    const int kb = blockIdx.x;
    const int nkb = gridDim.x;
    __shared__ float xs[ROUTER_KCHUNK];
    __shared__ float red[2048];
    const int k0 = kb * ROUTER_KCHUNK;
    // 16-byte loads: E / 8 threads cover one row of G, R = 256 / (E / 8) rows in flight
    const int gpr = E / 8;
    const int R = 256 / gpr;
    const int kr = tid / gpr;
    const int e8 = (tid % gpr) * 8;
    uint4 gv[8];
    #pragma unroll
    for (int u = 0; u < 8; ++u)
    {
        const int k = kr + u * R;
        if (kr < R && k < ROUTER_KCHUNK) gv[u] = *reinterpret_cast<const uint4*>(G + (size_t) (k0 + k) * E + e8);
    }
    if (tid < ROUTER_KCHUNK) xs[tid] = __half2float(x[k0 + tid]);
    __syncthreads();
    float acc[8];
    #pragma unroll
    for (int i = 0; i < 8; ++i) acc[i] = 0.0f;
    if (kr < R)
    {
        #pragma unroll
        for (int u = 0; u < 8; ++u)
        {
            const int k = kr + u * R;
            if (k < ROUTER_KCHUNK)
            {
                const half* gh = reinterpret_cast<const half*>(&gv[u]);
                const float xv = xs[k];
                #pragma unroll
                for (int i = 0; i < 8; ++i) acc[i] = fmaf(xv, __half2float(gh[i]), acc[i]);
            }
        }
        for (int k = kr + 8 * R; k < ROUTER_KCHUNK; k += R)
        {
            const uint4 g1 = *reinterpret_cast<const uint4*>(G + (size_t) (k0 + k) * E + e8);
            const half* gh = reinterpret_cast<const half*>(&g1);
            const float xv = xs[k];
            #pragma unroll
            for (int i = 0; i < 8; ++i) acc[i] = fmaf(xv, __half2float(gh[i]), acc[i]);
        }
        #pragma unroll
        for (int i = 0; i < 8; ++i) red[kr * E + e8 + i] = acc[i];
    }
    __syncthreads();
    for (int e = tid; e < E; e += 256)
    {
        float t = 0.0f;
        for (int r = 0; r < R; ++r) t += red[r * E + e];
        scratch[(size_t) kb * E + e] = t;
    }
    __threadfence();
    __syncthreads();
    __shared__ int s_last;
    if (tid == 0)
    {
        const int old = atomicAdd(counters + CTR_ROUTER, 1);
        s_last = (old == nkb - 1);
        if (s_last) counters[CTR_ROUTER] = 0;
    }
    __syncthreads();
    if (!s_last) return;
    __threadfence();
#if defined(EXL3_DEC_ROUTER_NOTAIL)
    if (tid == 0) { for (int j = 0; j < topk; ++j) { sel[j] = j; wts[j] = __float2half_rn(0.125f); } }
    return;
#endif

    __shared__ float score[1024];
    float ch[4];   // this thread's choices, e = tid + 256 * i (E <= 1024)
    #pragma unroll
    for (int i = 0; i < 4; ++i)
    {
        const int e = tid + 256 * i;
        ch[i] = -INFINITY;
        if (e < E)
        {
            float l = sum_coherent(scratch + e, E, nkb);
            l = __half2float(__float2half_rn(l));
            const float sc = 1.0f / (1.0f + __expf(-l));
            score[e] = sc;
            ch[i] = router_key(sc + (bias ? bias[e] : 0.0f));
        }
    }

    // top-k: per round one wave argmax (shuffles), one barrier, every thread combines the 8
    // wave winners itself (double-buffered slots), the owner retires the winner in registers
    __shared__ float s_val[2][8];
    __shared__ int s_idx[2][8];
    __shared__ int s_sel[64];
    const int lane = tid & 31;
    const int wave = tid >> 5;
    for (int j = 0; j < topk; ++j)
    {
        float bv = -INFINITY;
        int bi = 0x7fffffff;
        #pragma unroll
        for (int i = 0; i < 4; ++i)
        {
            const int e = tid + 256 * i;
            if (e < E && (ch[i] > bv || (ch[i] == bv && e < bi))) { bv = ch[i]; bi = e; }
        }
        #pragma unroll
        for (int m = 16; m >= 1; m >>= 1)
        {
            const float ov = PORT_SHFL_XOR(bv, m);
            const int oi = PORT_SHFL_XOR(bi, m);
            if (ov > bv || (ov == bv && oi < bi)) { bv = ov; bi = oi; }
        }
        const int pb = j & 1;
        if (lane == 0) { s_val[pb][wave] = bv; s_idx[pb][wave] = bi; }
        __syncthreads();
        float v = s_val[pb][0]; int w0 = s_idx[pb][0];
        #pragma unroll
        for (int w = 1; w < 8; ++w)
            if (s_val[pb][w] > v || (s_val[pb][w] == v && s_idx[pb][w] < w0)) { v = s_val[pb][w]; w0 = s_idx[pb][w]; }
        if (tid == 0) s_sel[j] = w0;
        #pragma unroll
        for (int i = 0; i < 4; ++i) if (tid + 256 * i == w0) ch[i] = -INFINITY;
    }
    __syncthreads();
    if (tid == 0)
    {
        float sum = 0.0f;
        for (int j = 0; j < topk; ++j) sum += score[s_sel[j]];
        const float f = scale / (sum + 1e-20f);
        for (int j = 0; j < topk; ++j)
        {
            sel[j] = s_sel[j];
            wts[j] = __float2half_rn(score[s_sel[j]] * f);
        }
    }
}

// Multi-row router (EXL3_DEC_ROUTER_ROWS=2): NR verify rows in ONE launch. Every block streams its
// 64-row slice of G once and keeps NR accumulator sets; the last block to arrive reduces and selects
// each row in turn. Per row, the fma order, the cross-block sum order and the top-k are exactly
// router_kernel's, so sel/wts are bitwise equal to NR single-row launches.
template <int NR>
__global__ __launch_bounds__(256)
void router_rows_kernel(const half* __restrict__ x, const half* __restrict__ G, const float* bias,
                        int64_t* sel, half* wts, float* scratch, int* counters, int H, int E, int topk,
                        float scale)
{
    const int tid = threadIdx.x;
    const int kb = blockIdx.x;
    const int nkb = gridDim.x;
    __shared__ float xs[NR][ROUTER_KCHUNK];
    __shared__ float red[2048];
    const int k0 = kb * ROUTER_KCHUNK;
    const int gpr = E / 8;
    const int R = 256 / gpr;
    const int kr = tid / gpr;
    const int e8 = (tid % gpr) * 8;
    uint4 gv[8];
    #pragma unroll
    for (int u = 0; u < 8; ++u)
    {
        const int k = kr + u * R;
        if (kr < R && k < ROUTER_KCHUNK) gv[u] = *reinterpret_cast<const uint4*>(G + (size_t) (k0 + k) * E + e8);
    }
    for (int i = tid; i < NR * ROUTER_KCHUNK; i += 256)
    {
        const int r = i / ROUTER_KCHUNK, k = i % ROUTER_KCHUNK;
        xs[r][k] = __half2float(x[(size_t) r * H + k0 + k]);
    }
    __syncthreads();
    float acc[NR][8];
    #pragma unroll
    for (int r = 0; r < NR; ++r)
        #pragma unroll
        for (int i = 0; i < 8; ++i) acc[r][i] = 0.0f;
    if (kr < R)
    {
        #pragma unroll
        for (int u = 0; u < 8; ++u)
        {
            const int k = kr + u * R;
            if (k < ROUTER_KCHUNK)
            {
                const half* gh = reinterpret_cast<const half*>(&gv[u]);
                #pragma unroll
                for (int r = 0; r < NR; ++r)
                {
                    const float xv = xs[r][k];
                    #pragma unroll
                    for (int i = 0; i < 8; ++i) acc[r][i] = fmaf(xv, __half2float(gh[i]), acc[r][i]);
                }
            }
        }
        for (int k = kr + 8 * R; k < ROUTER_KCHUNK; k += R)
        {
            const uint4 g1 = *reinterpret_cast<const uint4*>(G + (size_t) (k0 + k) * E + e8);
            const half* gh = reinterpret_cast<const half*>(&g1);
            #pragma unroll
            for (int r = 0; r < NR; ++r)
            {
                const float xv = xs[r][k];
                #pragma unroll
                for (int i = 0; i < 8; ++i) acc[r][i] = fmaf(xv, __half2float(gh[i]), acc[r][i]);
            }
        }
    }
    #pragma unroll
    for (int r = 0; r < NR; ++r)
    {
        if (kr < R)
        {
            #pragma unroll
            for (int i = 0; i < 8; ++i) red[kr * E + e8 + i] = acc[r][i];
        }
        __syncthreads();
        for (int e = tid; e < E; e += 256)
        {
            float t = 0.0f;
            for (int q = 0; q < R; ++q) t += red[q * E + e];
            scratch[((size_t) r * nkb + kb) * E + e] = t;
        }
        __syncthreads();
    }
    __threadfence();
    __shared__ int s_last;
    if (tid == 0)
    {
        const int old = atomicAdd(counters + CTR_ROUTER, 1);
        s_last = (old == nkb - 1);
        if (s_last) counters[CTR_ROUTER] = 0;
    }
    __syncthreads();
    if (!s_last) return;
    __threadfence();

    // Tail: every thread reduces the cross-block partials of all rows (same b order per element),
    // then 64-thread groups (2 waves) run the rows' top-k concurrently, group g = row g. The pick
    // (max choice, lowest index on ties) and the weight sum order equal router_kernel's.
    __shared__ float score[NR][320];
    __shared__ float chs[NR][320];
    for (int i = tid; i < NR * E; i += 256)
    {
        const int r = i / E, e = i - r * E;
        const float* sc_r = scratch + (size_t) r * nkb * E;
        float l = sum_coherent(sc_r + e, E, nkb);
        l = __half2float(__float2half_rn(l));
        const float sc = 1.0f / (1.0f + __expf(-l));
        score[r][e] = sc;
        chs[r][e] = router_key(sc + (bias ? bias[e] : 0.0f));
    }
    __syncthreads();
    __shared__ float s_val[2][8];
    __shared__ int s_idx[2][8];
    __shared__ int s_sel[NR][64];
    const int lane = tid & 31;
    const int wave = tid >> 5;
    // up to 4 rows: a row per 64-thread group (two waves, winners combined through LDS); 5..8 rows: a row per wave, no barrier in the rounds
    constexpr int GT = NR <= 4 ? 64 : 32;
    constexpr int CH = 320 / GT;
    const int g = tid / GT;
    const int gl = tid % GT;
    const bool act = g < NR;
    float ch[CH];
    #pragma unroll
    for (int i = 0; i < CH; ++i)
    {
        const int e = gl + GT * i;
        ch[i] = (act && e < E) ? chs[g][e] : -INFINITY;
    }
    for (int j = 0; j < topk; ++j)
    {
        float bv = -INFINITY;
        int bi = 0x7fffffff;
        #pragma unroll
        for (int i = 0; i < CH; ++i)
        {
            const int e = gl + GT * i;
            if (e < E && (ch[i] > bv || (ch[i] == bv && e < bi))) { bv = ch[i]; bi = e; }
        }
        #pragma unroll
        for (int m = 16; m >= 1; m >>= 1)
        {
            const float ov = PORT_SHFL_XOR(bv, m);
            const int oi = PORT_SHFL_XOR(bi, m);
            if (ov > bv || (ov == bv && oi < bi)) { bv = ov; bi = oi; }
        }
        int w0;
        if constexpr (GT == 64)
        {
            const int pb = j & 1;
            if (lane == 0) { s_val[pb][wave] = bv; s_idx[pb][wave] = bi; }
            __syncthreads();
            float v = s_val[pb][2 * g]; w0 = s_idx[pb][2 * g];
            {
                const float v1 = s_val[pb][2 * g + 1]; const int w1 = s_idx[pb][2 * g + 1];
                if (v1 > v || (v1 == v && w1 < w0)) { v = v1; w0 = w1; }
            }
        }
        else w0 = bi;   // the butterfly leaves the wave winner in every lane
        if (act && gl == 0) s_sel[g][j] = w0;
        #pragma unroll
        for (int i = 0; i < CH; ++i) if (gl + GT * i == w0) ch[i] = -INFINITY;
    }
    __syncthreads();
    if (act && gl == 0)
    {
        float sum = 0.0f;
        for (int j = 0; j < topk; ++j) sum += score[g][s_sel[g][j]];
        const float f = scale / (sum + 1e-20f);
        for (int j = 0; j < topk; ++j)
        {
            sel[g * topk + j] = s_sel[g][j];
            wts[g * topk + j] = __float2half_rn(score[g][s_sel[g][j]] * f);
        }
    }
}

// Host side

// k-tiles per wave (ktw). Measured on gfx1151 at MiMo shapes (tools/decode/sweep.py): the best
// ktw is the largest one that still leaves >= min_blocks (32) blocks (o_proj 16, q 16, mlp 32, head
// 32); when no ktw reaches that (small k/v and expert GEMVs), 8 wins over both 4 and 16.
// Blocks per strip along k (ragged split, see k_split): forced (env) wins, else the ktw pick.
inline int kbs_of(int kt, int ktw, int forced)
{
    const int G = kt / 8;
    const int lo = (G + KTW_MAX - 1) / KTW_MAX;
    if (forced > 0) return std::min(std::max(forced, lo), G);
    return kt / (WPB * ktw);
}

inline bool ktw_valid(int kt, int ring, int ktw)
{
    return ktw >= ring && ktw % ring == 0 && ktw <= KTW_MAX && kt % (WPB * ktw) == 0;
}

inline int pick_ktw(int kt, int strips_total, int ring, int min_blocks, int forced)
{
    if (forced > 0)
    {
        TORCH_CHECK(ktw_valid(kt, ring, forced), "exl3_dec: bad ktw ", forced);
        return forced;
    }
    for (int ktw = KTW_MAX; ktw >= 4; ktw >>= 1)
        if (ktw_valid(kt, ring, ktw) && strips_total * (kt / (WPB * ktw)) >= min_blocks) return ktw;
    for (int ktw : {8, 4, 16, 2, 32})
        if (ktw_valid(kt, ring, ktw)) return ktw;
    TORCH_CHECK(false, "exl3_dec: k extent ", kt * 16, " not supported");
    return 0;
}

inline int ring_of_kb2(int kb2)
{
    const int words = 4 * kb2;   // u32 words per tile
    return words <= 32 ? EXL3_DEC_RING_SMALL : EXL3_DEC_RING_BIG;
}

static int env_int(const char* name, int dflt)
{
    const char* e = getenv(name);
    return e ? atoi(e) : dflt;
}

// Process-constant knob: one getenv per call site. Knobs that tests change mid-process stay on env_int.
#define ENV_INT_ONCE(name, dflt) ([] { static const int v = env_int(name, dflt); return v; }())

inline int kb2_of(double K)
{
    const int kb2 = (int) (K * 2.0 + 0.5);
    TORCH_CHECK(kb2 >= 3 && kb2 <= 14 && (double) kb2 == K * 2.0, "exl3_dec: unsupported K ", K);
#if !defined(USE_ROCM)
    TORCH_CHECK((EXL3_PORT_DEC_KB2_MASK >> kb2) & 1, "exl3_dec: K ", K, " not in this build's EXL3_PORT_DEC_KB2_MASK");
#endif
    return kb2;
}

// K8 (kb2 16) dense launch split. Graph-timed on gfx1151 over the dense shapes of q35 / fn / ernie / glm / a 27B / lfm (38 shapes), the kernel only sees kbs (k blocks per
// strip) and a launch of 16..48 blocks beats the default's 32..64 for GEMVs of up to 16 strips (q35 2048 x 8192: 109 -> 89 us), while a launch of >= 64 blocks is
// already several full waves and the default stays. One- or two-strip GEMVs need the k axis split until ~16 blocks exist (2048 x 512: 21 -> 10 us).
// The 1-row and the multi-row launches must take the same split (a verify row must equal the token decoded alone): both call this.
constexpr int DENSE_K8_BLOCKS = 16;
constexpr int DENSE_K8_KEEP = 64;
inline int dense_launch_kbs(int kb2, int Kdim, int strips_total, int kbs_natural, bool kbs_forced)
{
    if (kb2 != 16 || kbs_forced || strips_total * kbs_natural >= DENSE_K8_KEEP) return kbs_natural;
    const int G = Kdim / 128;
    const int lo = (G + KTW_MAX - 1) / KTW_MAX;
    return std::min(G, std::max(lo, DENSE_K8_BLOCKS / strips_total));
}

// Dense GEMVs also take K = 8 (kb2 16, mul1 only: the one instance is gemv_kernel<16, 2>). The routed-MoE formats stay on kb2_of (K <= 7).
inline int dense_kb2_of(double K, int mcg)
{
    if (K == 8.0)
    {
        TORCH_CHECK(mcg == 0, "exl3_dec: dense K8 requires mul1");
#if !defined(USE_ROCM)
        TORCH_CHECK((EXL3_PORT_DEC_KB2_MASK >> 16) & 1, "exl3_dec: K 8 not in this build's EXL3_PORT_DEC_KB2_MASK");
#endif
        return 16;
    }
    return kb2_of(K);
}

// Parts of k of the routed experts, one rule for the one-row, the shared-expert and the R-row launches. Gate + up: 3 (gfx1151, 2-4 bits, 1 row: 6 parts cost
// 5 to 14 % more, 2 parts leave waves idle); down: the fewest that fill 32 blocks. Never more than MOE_R_KTW_MAX tiles a wave (staging of the row kernels)
struct MoeSplit { int gu, down; };
inline MoeSplit moe_split(int H, int I, int slots, int forced_gu, int forced_down)
{
    auto parts = [](int G, int want, int forced) { return std::min(std::max(forced > 0 ? forced : want, (G + MOE_R_KTW_MAX - 1) / MOE_R_KTW_MAX), G); };
    const int down_strips = slots * (H / STRIP);
    return { parts(H / 128, 3, forced_gu), parts(I / 128, (32 + down_strips - 1) / down_strips, forced_down) };
}

// Routed-MoE codebook argument (python `mcg` int): 0 = mul1, 1 = mcg, 2 = 3inst (the EXL3 default) -> template CB id (0 = 3inst, 1 = mcg, 2 = mul1, 3 = mul1 folded)
inline int moe_cb_of(int mcg)
{
    TORCH_CHECK(mcg >= 0 && mcg <= 2, "exl3_dec_moe: codebook code ", mcg, " (0 mul1, 1 mcg, 2 3inst)");
    if (mcg == 1) return 1;
    if (mcg == 2) return 0;
    return ENV_INT_ONCE("EXL3_DEC_MOE_FOLD", 1) ? 3 : 2;
}

// Codebook + K dispatch for the dense GEMV launch. Same reason as the launch_moe_* helpers
// below: the comma in gemv_kernel<KB2, CB> would split a nested macro's arguments.
template <int CB>
inline void launch_gemv_cb(int kb2, int blocks, const half* xp, const Jobs& jobs, float* sp,
                           int* cp, cudaStream_t stream)
{
    switch (kb2)
    {
        case 4:  gemv_kernel<4, CB><<<blocks, THREADS, 0, stream>>>(xp, jobs, sp, cp); break;
        case 3:  gemv_kernel<3, CB><<<blocks, THREADS, 0, stream>>>(xp, jobs, sp, cp); break;
        case 5:  gemv_kernel<5, CB><<<blocks, THREADS, 0, stream>>>(xp, jobs, sp, cp); break;
        case 6:  gemv_kernel<6, CB><<<blocks, THREADS, 0, stream>>>(xp, jobs, sp, cp); break;
        case 7:  gemv_kernel<7, CB><<<blocks, THREADS, 0, stream>>>(xp, jobs, sp, cp); break;
        case 8:  gemv_kernel<8, CB><<<blocks, THREADS, 0, stream>>>(xp, jobs, sp, cp); break;
        case 10: gemv_kernel<10, CB><<<blocks, THREADS, 0, stream>>>(xp, jobs, sp, cp); break;
        case 12: gemv_kernel<12, CB><<<blocks, THREADS, 0, stream>>>(xp, jobs, sp, cp); break;
        case 14: gemv_kernel<14, CB><<<blocks, THREADS, 0, stream>>>(xp, jobs, sp, cp); break;
        case 16:
            if constexpr (CB == 2)
                gemv_kernel<16, 2><<<blocks, THREADS, 0, stream>>>(xp, jobs, sp, cp);
            else
                TORCH_CHECK(false, "exl3_dec_gemv: K8 requires mul1");
            break;
        default: TORCH_CHECK(false, "exl3_dec_gemv: unsupported K*2 ", kb2);
    }
}

// Codebook template of the dense decode GEMV, shared by the 1-row launch and the 2..32-row launch (dec_gemv_r_impl):
// both must fold (or not) alike, or a verify row differs from the same token decoded alone (CB 3 vs CB 2 rounding)
// mcg: 0 = mul1, 1 = mcg, 2 = 3inst, as moe_cb_of
inline int dense_cb_of(int kb2, int mcg)
{
    TORCH_CHECK(mcg >= 0 && mcg <= 2, "exl3_dec_gemv: codebook code ", mcg, " (0 mul1, 1 mcg, 2 3inst)");
    if (mcg) return mcg == 1 ? 1 : 0;
    return (kb2 != 16 && env_int("EXL3_DEC_DENSE_FOLD", 1)) ? 3 : 2;
}

inline void launch_gemv(int kb2, int blocks, const half* xp, const Jobs& jobs, float* sp,
                        int* cp, cudaStream_t stream, int mcg)
{
    const int cb = dense_cb_of(kb2, mcg);
    if (cb == 0)      launch_gemv_cb<0>(kb2, blocks, xp, jobs, sp, cp, stream);
    else if (cb == 1) launch_gemv_cb<1>(kb2, blocks, xp, jobs, sp, cp, stream);
    else if (cb == 3) launch_gemv_cb<3>(kb2, blocks, xp, jobs, sp, cp, stream);
    else              launch_gemv_cb<2>(kb2, blocks, xp, jobs, sp, cp, stream);
}

} // namespace exl3dec

using namespace exl3dec;

static void dec_gemv_impl
(
    const at::Tensor& x,
    const std::vector<at::Tensor>& trellis,
    const std::vector<at::Tensor>& suh,
    const std::vector<at::Tensor>& svh,
    const std::vector<at::Tensor>& out,
    at::Tensor& scratch,
    at::Tensor& counters,
    const std::vector<double>& K,
    int64_t Kdim_strided,
    int64_t x_gstride,
    int mcg,
    int64_t x_job_stride = 0,   // > 0: job i reads its own input x[i * x_job_stride ..), K = x_job_stride (x is [n, K])
    int64_t strips_hint = 0,    // > 0: pick ktw as if the launch had this many strips (the strips of ONE equivalent single call)
    const c10::optional<at::Tensor>& epi_gate = c10::nullopt,   // fp16 [1]: gate logit, out = sigmoid(gate) * y (single fp16 matrix only)
    const c10::optional<at::Tensor>& epi_add = c10::nullopt     // fp16 [N]: out = y + epi_add (after the gate); never out itself
)
{
    const at::cuda::OptionalCUDAGuard device_guard(x.device());
    cudaStream_t stream = at::cuda::getCurrentCUDAStream().stream();
    const int n = trellis.size();
    TORCH_CHECK(n >= 1 && n <= MAXJ, "exl3_dec_gemv: 1..", MAXJ, " matrices");
    TORCH_CHECK(n <= 4 || x_job_stride > 0 || strips_hint > 0, "exl3_dec_gemv: more than 4 matrices need x_job_stride or strips_hint");
    TORCH_CHECK(x.dtype() == at::kHalf && x.is_contiguous(), "exl3_dec_gemv: x must be contiguous fp16");
    const int Kdim = x_job_stride ? (int) x_job_stride : x_gstride ? (int) Kdim_strided : (int) x.size(-1);
    if (x_job_stride) {
        TORCH_CHECK(!x_gstride && x.numel() == (int64_t) n * x_job_stride, "exl3_dec_gemv: x must be fp16 [n, K] for per-job inputs");
    } else {
        TORCH_CHECK(x_gstride ? (x_gstride >= 128 && x.numel() >= (int64_t) (Kdim / 128 - 1) * x_gstride + 128)
                              : x.numel() == x.size(-1), "exl3_dec_gemv: x must be fp16 [1, K] (or cover the strided groups)");
    }
    TORCH_CHECK(Kdim % 512 == 0, "exl3_dec_gemv: K must be a multiple of 512");
    const int kb2 = dense_kb2_of(K[0], mcg);
    int strips_total = 0;
    for (int i = 0; i < n; ++i) strips_total += (out[i].size(-1) + STRIP - 1) / STRIP;
    const int min_blocks = ENV_INT_ONCE("EXL3_DEC_MIN_BLOCKS", 32);
    const int forced = ENV_INT_ONCE("EXL3_DEC_KTW", 0);
    if (strips_hint > 0) strips_total = (int) strips_hint;
    const int ktw = pick_ktw(Kdim / 16, strips_total, ring_of_kb2(kb2), min_blocks, forced);
    Jobs jobs;
    jobs.count = n;
    jobs.K = Kdim;
    const int forced_kbs = ENV_INT_ONCE("EXL3_DEC_KBS", 0);
    jobs.kbs = dense_launch_kbs(kb2, Kdim, strips_total, kbs_of(Kdim / 16, ktw, forced_kbs), forced_kbs > 0);
    jobs.x_gstride = (int) x_gstride;
    jobs.epi_gate = nullptr;
    jobs.epi_add = nullptr;
    if (epi_gate.has_value() || epi_add.has_value())
    {
        TORCH_CHECK(n == 1 && out[0].dtype() == at::kHalf, "exl3_dec_gemv: an epilogue needs ONE fp16-output matrix");
        if (epi_gate.has_value())
        {
            TORCH_CHECK(epi_gate->dtype() == at::kHalf && epi_gate->numel() == 1 && epi_gate->is_cuda(), "exl3_dec_gemv: epi_gate must be one fp16 value");
            jobs.epi_gate = reinterpret_cast<const half*>(epi_gate->data_ptr());
        }
        if (epi_add.has_value())
        {
            TORCH_CHECK(epi_add->dtype() == at::kHalf && epi_add->is_contiguous() && epi_add->numel() == out[0].size(-1) && epi_add->is_cuda(),
                        "exl3_dec_gemv: epi_add must be contiguous fp16 [N]");
            TORCH_CHECK(epi_add->data_ptr() != out[0].data_ptr(), "exl3_dec_gemv: epi_add must not alias out");
            jobs.epi_add = reinterpret_cast<const half*>(epi_add->data_ptr());
        }
    }
#if QWG_ABLATE
    jobs.abl = ENV_INT_ONCE("EXL3_QWG_DABL", 0);
#endif
    int blocks = 0, part = 0, ctr = CTR_GEMV;
    for (int i = 0; i < n; ++i)
    {
        TORCH_CHECK(dense_kb2_of(K[i], mcg) == kb2, "exl3_dec_gemv: all matrices must share K");
        const int N = out[i].size(-1);
        TORCH_CHECK(N % 128 == 0 && out[i].numel() == N && out[i].is_contiguous(), "exl3_dec_gemv: out must be [1, N], N % 128 == 0");
        TORCH_CHECK(trellis[i].size(0) == Kdim / 16 && trellis[i].size(1) == N / 16 && trellis[i].size(2) == kb2 * 8,
                    "exl3_dec_gemv: trellis shape mismatch");
        Job& j = jobs.j[i];
        j.trellis = reinterpret_cast<const u32x4*>(trellis[i].data_ptr());
        j.suh = reinterpret_cast<const half*>(suh[i].data_ptr());
        j.svh = reinterpret_cast<const half*>(svh[i].data_ptr());
        j.out = out[i].data_ptr();
        j.N = N;
        j.out_fp32 = out[i].dtype() == at::kFloat;
        j.strips = (N + STRIP - 1) / STRIP;
        j.block_base = blocks;
        j.part_base = part;
        j.ctr_base = ctr;
        j.x_off = x_job_stride ? (int) (i * x_job_stride) : 0;
        blocks += j.strips * jobs.kbs;
        part += jobs.kbs * N;
        ctr += j.strips;
    }
    TORCH_CHECK(scratch.numel() >= part, "exl3_dec_gemv: scratch too small");
    TORCH_CHECK(counters.numel() >= ctr, "exl3_dec_gemv: counters too small");
    const half* xp = reinterpret_cast<const half*>(x.data_ptr());
    float* sp = scratch.data_ptr<float>();
    int* cp = counters.data_ptr<int>();
    launch_gemv(kb2, blocks, xp, jobs, sp, cp, stream, mcg);
    cuda_check(cudaPeekAtLastError());
}

void exl3_dec_gemv_multi
(
    const at::Tensor& x,
    const std::vector<at::Tensor>& trellis,
    const std::vector<at::Tensor>& suh,
    const std::vector<at::Tensor>& svh,
    const std::vector<at::Tensor>& out,
    at::Tensor& scratch,
    at::Tensor& counters,
    const std::vector<double>& K,
    int mcg
)
{
    dec_gemv_impl(x, trellis, suh, svh, out, scratch, counters, K, 0, 0, mcg);
}

void exl3_dec_gemv_x
(
    const at::Tensor& x,
    const std::vector<at::Tensor>& trellis,
    const std::vector<at::Tensor>& suh,
    const std::vector<at::Tensor>& svh,
    const std::vector<at::Tensor>& out,
    at::Tensor& scratch,
    at::Tensor& counters,
    const std::vector<double>& K,
    int mcg,
    int64_t x_job_stride,
    int64_t strips_hint
)
{
    dec_gemv_impl(x, trellis, suh, svh, out, scratch, counters, K, 0, 0, mcg, x_job_stride, strips_hint);
}

void exl3_dec_gemv
(
    const at::Tensor& x,
    const at::Tensor& trellis,
    const at::Tensor& suh,
    const at::Tensor& svh,
    at::Tensor& out,
    at::Tensor& scratch,
    at::Tensor& counters,
    double K,
    int mcg,
    const c10::optional<at::Tensor>& epi_gate,
    const c10::optional<at::Tensor>& epi_add
)
{
    dec_gemv_impl(x, {trellis}, {suh}, {svh}, {out}, scratch, counters, {K}, 0, 0, mcg, 0, 0, epi_gate, epi_add);
}

static void dec_gemv_r_impl
(
    const at::Tensor& x,
    const std::vector<at::Tensor>& trellis,
    const std::vector<at::Tensor>& suh,
    const std::vector<at::Tensor>& svh,
    const std::vector<at::Tensor>& out,
    at::Tensor& scratch,
    at::Tensor& counters,
    const std::vector<double>& K,
    int mcg,
    int64_t strips_hint = 0
)
{
    const at::cuda::OptionalCUDAGuard device_guard(x.device());
    cudaStream_t stream = at::cuda::getCurrentCUDAStream().stream();
    const int n = trellis.size();
    TORCH_CHECK(n >= 1 && n <= 4, "exl3_dec_gemv_r: 1..4 matrices");
    TORCH_CHECK((int) suh.size() == n && (int) svh.size() == n && (int) out.size() == n && (int) K.size() == n,
                "exl3_dec_gemv_r: list length mismatch");
    TORCH_CHECK(x.dtype() == at::kHalf && x.is_contiguous() && x.dim() == 2, "exl3_dec_gemv_r: x must be [R, K] fp16");
    const int R = (int) x.size(0);
    const int Kdim = (int) x.size(1);
    TORCH_CHECK(R >= 1 && R <= GEMV_R_MAX_ROWS, "exl3_dec_gemv_r: R must be 1..GEMV_R_MAX_ROWS");
    TORCH_CHECK(Kdim % 512 == 0, "exl3_dec_gemv_r: K must be a multiple of 512");
    const int kb2 = dense_kb2_of(K[0], mcg);
    int strips_total = 0;
    for (int i = 0; i < n; ++i) strips_total += ((int) out[i].size(-1) + STRIP - 1) / STRIP;
    const int strips_pick = strips_hint > 0 ? (int) strips_hint : strips_total;
    // Identical to dec_gemv_impl's own ktw/kbs choice (same pick_ktw/kbs_of call, same args) --
    // this is what makes the block-reduce partition, and so the rounding, match batch-1 exactly.
    const int min_blocks = ENV_INT_ONCE("EXL3_DEC_MIN_BLOCKS", 32);
    const int forced = ENV_INT_ONCE("EXL3_DEC_KTW", 0);
    const int ktw = pick_ktw(Kdim / 16, strips_pick, ring_of_kb2(kb2), min_blocks, forced);
    const int forced_kbs = ENV_INT_ONCE("EXL3_DEC_KBS", 0);
    const int kbs = dense_launch_kbs(kb2, Kdim, strips_pick, kbs_of(Kdim / 16, ktw, forced_kbs), forced_kbs > 0);   // the K8 split of the one-row launch, shared
    // EXL3_GEMV_R_RPB caps rows per block (grid.y = ceil(R / rpb) row chunks, each re-reading the
    // weights). Null result (glm-mtp step 4): RM 4 spills a little at KB2 >= 8 but a cap of 1 or 2
    // always lost (lm_head R 4: 1.81 ms default vs 3.53 ms cap 2; R 3 verify 80.4 vs 94.5 ms).
    int rpb = std::max(1, std::min(std::min(R, GEMV_R_ROW_BUDGET / ktw), MOE_R_MAX));
    const int rpb_cap = ENV_INT_ONCE("EXL3_GEMV_R_RPB", 0);
    if (rpb_cap > 0) rpb = std::min(rpb, rpb_cap);
    // (MiMo, R 5..8 verify, bitwise independent of rpb): the 8-row kernel variant wins at R 5-6
    // but loses at R 7-8 (131 vs 123 ms per verify forward, spills); from R 7 on run two 4-row chunks (grid.y = 2).
    else if (R >= 7 && rpb > 4 && ENV_INT_ONCE("EXL3_GEMV_R_RPB78", 4) > 0) rpb = ENV_INT_ONCE("EXL3_GEMV_R_RPB78", 4);
    // 9..32 rows: row chunks of EXL3_GEMV_R_RPB9 rows (default 4: the 4-row instantiation does not spill), grid.y = ceil(R / rpb)
    if (R > MOE_R_MAX && !(rpb_cap > 0) && rpb > 1) rpb = std::min(rpb, std::max(1, ENV_INT_ONCE("EXL3_GEMV_R_RPB9", 4)));

    // EXL3_GEMV_R_RM6 (default 1, needs EXL3_GEMV_R_DEC1): 5 or 6 rows run in ONE launch of the 6-row instantiation (one decode pass,
    // no VGPR spill at K*2 = 8 / 10) instead of a 4-row chunk plus a 1..2 row chunk. Same per-row arithmetic (rows are independent
    // in lane_gemv_r1 / pair_dot_r), rows 1..4 keep their own instantiations untouched.
    const bool rm6 = R >= 5 && R <= 6 && (kb2 == 8 || kb2 == 10) && env_int("EXL3_GEMV_R_RM6", 1) != 0 &&
                     env_int("EXL3_GEMV_R_DEC1", 1) == 1 && GEMV_R_ROW_BUDGET / ktw >= R;
    if (rm6) rpb = R;
    // 9..12 rows at K*2 = 8 / 10: two row chunks of the 6-row instantiation instead of three 4-row chunks. Every chunk decodes the whole
    // trellis again and the decode, not the weight read, bounds a chunk, so one chunk less is one decode pass less. Rows are independent in
    // lane_gemv_r1: bit-identical output.
    const bool rm6x2 = R > MOE_R_MAX && R <= 12 && (kb2 == 8 || kb2 == 10) && env_int("EXL3_GEMV_R_DEC1", 1) == 1 &&
                       rpb_cap <= 0 && GEMV_R_ROW_BUDGET / ktw >= 6;
    if (rm6x2) rpb = (R + 1) / 2;
    // K8 (kb2 16): only the 4-row instantiation is fast (q35 2048x8192 on gfx1151: 5..8 rows in one 8-row launch 366-389 us, wide or not,
    // two 4-row chunks side by side 161-175 us; 9..16 rows are 4-row chunks already). Rows are independent in lane_gemv_r1: bit-identical output.
    const bool k8 = kb2 == 16;
    if (k8) rpb = std::min(rpb, 4);

    // EXL3_GEMV_R_WIDE8 (default 1, needs EXL3_GEMV_R_DEC1): rows from EXL3_GEMV_R_WIDE8_MINR (default 5) up run in ONE launch of the
    // 8-row instantiation with the x words in SGPRs (lane_gemv_r2) instead of two 4-row chunks that each decode every tile
    // (ktw > 16: the input is staged in 16-tile phases). Grids under EXL3_GEMV_R_WIDE8_MINBLK (32) blocks keep the two chunks.
    // Same per-row arithmetic, bit-identical output. MINR 5 is the ktw > 16 classes at the 5..6-row verify (rbp 4 chunks them
    // into 2 passes that each stream the weights: 33 calls, 266.5 us vs 149.3 at 1 row; one pass: 101.0 -> 74.2 us in the
    // kernel, -2.9/-3.9 ms on the 5-row verify at 4K/131K in situ); rm6 covers kb2 8 / 10 and still wins there.
    const bool wide8 = !k8 && R >= ENV_INT_ONCE("EXL3_GEMV_R_WIDE8_MINR", 5) && R <= MOE_R_MAX && env_int("EXL3_GEMV_R_WIDE8", 1) != 0 &&
                       env_int("EXL3_GEMV_R_DEC1", 1) == 1 &&
                       (GEMV_R_ROW_BUDGET / ktw >= R || (ktw % 16 == 0 && ktw <= 64)) &&      // ktw 32 / 48 / 64: staged in 16-tile phases
                       strips_total * kbs >= ENV_INT_ONCE("EXL3_GEMV_R_WIDE8_MINBLK", 32);          // one pass runs half the blocks of the two 4-row chunks: it loses when the grid gets sparse
    if (wide8) rpb = R;

    JobsR jobs;
    jobs.count = n;
    jobs.K = Kdim;
    jobs.kbs = kbs;
    jobs.R = R;
    jobs.rpb = rpb;
    // 5..8 rows only (the <= 4 row launches keep their grid); 9..32 rows swap by default (EXL3_GEMV_R_SWAP9=0 restores the plain grid):
    // the chunks of one weight block then run side by side and share its reads through L2 instead of re-streaming the weights per chunk
    jobs.swap = (ENV_INT_ONCE("EXL3_GEMV_R_CHUNK_FAST", 0) != 0 || (R > MOE_R_MAX && ENV_INT_ONCE("EXL3_GEMV_R_SWAP9", 1) != 0)) && R > 4 && R > rpb;
    // EXL3_GEMV_R_ARR1 (default 1): one cross-block arrival per block instead of one per row (one fence + one atomic for
    // all the rows a block carries). Sound for any chunking because the counter slot is the block's own row chunk
    // (kernel: ctr_base + row0 * strips + strip): each chunk opens its own barrier after exactly its kbs blocks arrived.
    // The earlier row-0-only slot was racy once a job ran more than one chunk (7..8 row verify, 9..32 row MoE rows:
    // repeated runs gave different logits). Per-row reduction order is untouched, so output is bit-identical to ARR1=0.
    jobs.arr1 = ENV_INT_ONCE("EXL3_GEMV_R_ARR1", 1) != 0;
    jobs.x_row_pitch = Kdim;
    int blocks = 0, part = 0, ctr = 0;
    for (int i = 0; i < n; ++i)
    {
        TORCH_CHECK(dense_kb2_of(K[i], mcg) == kb2, "exl3_dec_gemv_r: all matrices must share K");
        const int N = (int) out[i].size(-1);
        TORCH_CHECK(N % 128 == 0 && out[i].size(0) == R && out[i].is_contiguous(),
                    "exl3_dec_gemv_r: out must be [R, N], N % 128 == 0");
        TORCH_CHECK(trellis[i].size(0) == Kdim / 16 && trellis[i].size(1) == N / 16 && trellis[i].size(2) == kb2 * 8,
                    "exl3_dec_gemv_r: trellis shape mismatch");
        JobR& j = jobs.j[i];
        j.trellis = reinterpret_cast<const u32x4*>(trellis[i].data_ptr());
        j.suh = reinterpret_cast<const half*>(suh[i].data_ptr());
        j.svh = reinterpret_cast<const half*>(svh[i].data_ptr());
        j.out = out[i].data_ptr();
        j.N = N;
        j.out_fp32 = out[i].dtype() == at::kFloat;
        j.strips = (N + STRIP - 1) / STRIP;
        j.block_base = blocks;
        j.part_base = part;
        j.ctr_base = ctr;
        blocks += j.strips * kbs;
        part += R * kbs * N;
        ctr += R * j.strips;
    }
    TORCH_CHECK(scratch.numel() >= part, "exl3_dec_gemv_r: scratch too small");
    TORCH_CHECK(counters.numel() >= ctr, "exl3_dec_gemv_r: counters too small");
    const half* xp = reinterpret_cast<const half*>(x.data_ptr());
    float* sp = scratch.data_ptr<float>();
    int* cp = counters.data_ptr<int>();
    const int nch = (R + rpb - 1) / rpb;
    if (jobs.swap && blocks > 65535 && R > MOE_R_MAX) jobs.swap = 0;       // the default-swapped 9+ row launch falls back to the plain grid
    TORCH_CHECK(!jobs.swap || blocks <= 65535, "exl3_dec_gemv_r: too many blocks for the swapped grid");
    const dim3 grid = jobs.swap ? dim3(nch, blocks) : dim3(blocks, nch);
    const int cb = dense_cb_of(kb2, mcg);                                  // as the 1-row launch_gemv: a verify or batched row folds like a lone decode
    const bool dec1 = env_int("EXL3_GEMV_R_DEC1", 1) == 1;
    if (rm6 || rm6x2)
        launch_gemv_r_rm46(cb, kb2, true, dec1, grid, xp, jobs, sp, cp, stream);
    else if (rpb <= 2)
        launch_gemv_r_rm12(cb, rpb, kb2, dec1, grid, xp, jobs, sp, cp, stream);
    else if (rpb <= 4)
        launch_gemv_r_rm46(cb, kb2, false, dec1, grid, xp, jobs, sp, cp, stream);
    else
        launch_gemv_r_rm8(cb, kb2, wide8, dec1, grid, xp, jobs, sp, cp, stream);
    cuda_check(cudaPeekAtLastError());
}

void exl3_dec_gemv_r
(
    const at::Tensor& x,
    const at::Tensor& trellis,
    const at::Tensor& suh,
    const at::Tensor& svh,
    at::Tensor& out,
    at::Tensor& scratch,
    at::Tensor& counters,
    double K,
    int mcg
)
{
    dec_gemv_r_impl(x, {trellis}, {suh}, {svh}, {out}, scratch, counters, {K}, mcg);
}

void exl3_dec_gemv_r_many
(
    const at::Tensor& x,
    const std::vector<at::Tensor>& trellis,
    const std::vector<at::Tensor>& suh,
    const std::vector<at::Tensor>& svh,
    const std::vector<at::Tensor>& out,
    at::Tensor& scratch,
    at::Tensor& counters,
    const std::vector<double>& K,
    int mcg,
    int64_t strips_hint
)
{
    dec_gemv_r_impl(x, trellis, suh, svh, out, scratch, counters, K, mcg, strips_hint);
}

void exl3_dec_moe
(
    const at::Tensor& x,
    at::Tensor& out,
    const at::Tensor& selected,
    const at::Tensor& weights,
    const at::Tensor& gate_trellis,
    const at::Tensor& gate_suh,
    const at::Tensor& gate_svh,
    const at::Tensor& up_trellis,
    const at::Tensor& up_suh,
    const at::Tensor& up_svh,
    const at::Tensor& down_trellis,
    const at::Tensor& down_suh,
    const at::Tensor& down_svh,
    at::Tensor& act,
    at::Tensor& scratch,
    at::Tensor& counters,
    int64_t intermediate,
    double K_gu,
    double K_down,
    bool accumulate,
    double act_limit,
    int mcg,
    double act_beta,
    double act_lb,
    const c10::optional<at::Tensor>& i_of,
    bool gated
)
{
    const at::cuda::OptionalCUDAGuard device_guard(x.device());
    cudaStream_t stream = at::cuda::getCurrentCUDAStream().stream();
    TORCH_CHECK(x.dtype() == at::kHalf && x.is_contiguous() && x.numel() == x.size(-1), "exl3_dec_moe: x must be fp16 [1, H]");
    TORCH_CHECK(out.dtype() == at::kFloat && out.is_contiguous() && out.numel() == x.numel(), "exl3_dec_moe: out must be fp32 [1, H]");
    TORCH_CHECK(selected.dtype() == at::kLong && weights.dtype() == at::kHalf &&
                selected.numel() == weights.numel() && selected.is_contiguous() && weights.is_contiguous(),
                "exl3_dec_moe: selected int64 / weights fp16 [1, topk]");
    const int H = x.numel();
    const int I = intermediate;
    const int* iop = nullptr;
    if (i_of.has_value())
    {
        TORCH_CHECK(i_of->dtype() == at::kInt && i_of->is_cuda() && i_of->is_contiguous() && i_of->numel() == gate_trellis.numel(), "exl3_dec_moe: i_of int32 [experts]");
        iop = i_of->data_ptr<int>();
    }
    const int topk = selected.numel();
    TORCH_CHECK(H % STRIP == 0 && I % 128 == 0 && I > 0, "exl3_dec_moe: H must be a multiple of 512 and I a multiple of 128");
    const int strips_i = (I + STRIP - 1) / STRIP;
    const int kb2_gu = kb2_of(K_gu);
    const int kb2_d = kb2_of(K_down);
    const auto [kbs_h, kbs_i] = moe_split(H, I, topk, ENV_INT_ONCE("EXL3_DEC_MOE_KBS_A", 0), ENV_INT_ONCE("EXL3_DEC_MOE_KBS_B", 0));
    TORCH_CHECK(act.dtype() == at::kHalf && act.numel() >= (int64_t) topk * I, "exl3_dec_moe: act too small");
    const int64_t need = std::max((int64_t) topk * 2 * kbs_h * I, (int64_t) topk * kbs_i * H);
    TORCH_CHECK(scratch.numel() >= need, "exl3_dec_moe: scratch too small");
    TORCH_CHECK(counters.numel() >= CTR_GEMV && topk * strips_i <= CTR_B - CTR_A && H / STRIP <= CTR_GEMV - CTR_B,
                "exl3_dec_moe: counters too small");

    MoeArgs a;
    a.sel = selected.data_ptr<int64_t>();
    a.wts = reinterpret_cast<const half*>(weights.data_ptr());
    a.gt = gate_trellis.data_ptr<int64_t>(); a.gs = gate_suh.data_ptr<int64_t>(); a.gv = gate_svh.data_ptr<int64_t>();
    a.ut = up_trellis.data_ptr<int64_t>(); a.us = up_suh.data_ptr<int64_t>(); a.uv = up_svh.data_ptr<int64_t>();
    a.dt = down_trellis.data_ptr<int64_t>(); a.ds = down_suh.data_ptr<int64_t>(); a.dv = down_svh.data_ptr<int64_t>();
    a.act = reinterpret_cast<half*>(act.data_ptr());
    a.out = out.data_ptr<float>();
    a.scratch = scratch.data_ptr<float>();
    a.counters = counters.data_ptr<int>();
    a.H = H; a.I = I; a.topk = topk; a.experts = gate_trellis.numel();
    a.accumulate = accumulate ? 1 : 0;
    a.act_limit = (float) act_limit;
    a.act_beta = (float) act_beta; a.act_lb = (float) act_lb;

    const half* xp = reinterpret_cast<const half*>(x.data_ptr());
    const int cb = moe_cb_of(mcg);
    a.i_of = iop; a.gated = gated ? 1 : 0;
    launch_moe_gu_all(cb, kb2_gu, xp, a, kbs_h, stream);
    launch_moe_down_all(cb, kb2_d, a, kbs_i, stream);
    cuda_check(cudaPeekAtLastError());
}


// Batch-1 routed MoE with the shared expert folded in as an extra slot (decB8,
// EXL3_DEC_SHARED_FOLD). Same two launches as exl3_dec_moe, grid.y = topk + 1; the shared slot
// has weight 1 and its own K and codebook. out = routed sum + shared (+ residual if accumulate).
// act: fp16 [topk + 1, I]. Split knobs are separate from the unfolded path's so the tuning under
// fold never moves the default: EXL3_DEC_SHF_KBS_A/B, EXL3_DEC_SHF_RING1.
void exl3_dec_moe_shared
(
    const at::Tensor& x,
    at::Tensor& out,
    const at::Tensor& selected,
    const at::Tensor& weights,
    const at::Tensor& gate_trellis,
    const at::Tensor& gate_suh,
    const at::Tensor& gate_svh,
    const at::Tensor& up_trellis,
    const at::Tensor& up_suh,
    const at::Tensor& up_svh,
    const at::Tensor& down_trellis,
    const at::Tensor& down_suh,
    const at::Tensor& down_svh,
    const at::Tensor& sh_gate_trellis,
    const at::Tensor& sh_gate_suh,
    const at::Tensor& sh_gate_svh,
    const at::Tensor& sh_up_trellis,
    const at::Tensor& sh_up_suh,
    const at::Tensor& sh_up_svh,
    const at::Tensor& sh_down_trellis,
    const at::Tensor& sh_down_suh,
    const at::Tensor& sh_down_svh,
    at::Tensor& act,
    at::Tensor& scratch,
    at::Tensor& counters,
    int64_t intermediate,
    double K_gu,
    double K_down,
    double K_sh_gu,
    double K_sh_down,
    bool accumulate,
    double act_limit,
    bool mcg,
    double act_beta,
    double act_lb
)
{
    const at::cuda::OptionalCUDAGuard device_guard(x.device());
    cudaStream_t stream = at::cuda::getCurrentCUDAStream().stream();
    TORCH_CHECK(x.dtype() == at::kHalf && x.is_contiguous() && x.numel() == x.size(-1), "exl3_dec_moe_shared: x must be fp16 [1, H]");
    TORCH_CHECK(out.dtype() == at::kFloat && out.is_contiguous() && out.numel() == x.numel(), "exl3_dec_moe_shared: out must be fp32 [1, H]");
    TORCH_CHECK(selected.dtype() == at::kLong && weights.dtype() == at::kHalf &&
                selected.numel() == weights.numel() && selected.is_contiguous() && weights.is_contiguous(),
                "exl3_dec_moe_shared: selected int64 / weights fp16 [1, topk]");
    const int H = x.numel();
    const int I = intermediate;
    const int topk = selected.numel();
    const int slots = topk + 1;
    TORCH_CHECK(H % STRIP == 0 && I % STRIP == 0, "exl3_dec_moe_shared: H and I must be multiples of 512");
    TORCH_CHECK(sh_gate_trellis.size(0) == H / 16 && sh_gate_trellis.size(1) == I / 16 &&
                sh_up_trellis.size(0) == H / 16 && sh_up_trellis.size(1) == I / 16 &&
                sh_down_trellis.size(0) == I / 16 && sh_down_trellis.size(1) == H / 16,
                "exl3_dec_moe_shared: shared expert shape must match the routed experts");
    const int kb2_gu = kb2_of(K_gu);
    const int kb2_d = kb2_of(K_down);
    const int kb2s_gu = kb2_of(K_sh_gu);
    const int kb2s_d = kb2_of(K_sh_down);
    const auto [kbs_h, kbs_i] = moe_split(H, I, slots, ENV_INT_ONCE("EXL3_DEC_SHF_KBS_A", 0), ENV_INT_ONCE("EXL3_DEC_SHF_KBS_B", 0));
    TORCH_CHECK(act.dtype() == at::kHalf && act.numel() >= (int64_t) slots * I, "exl3_dec_moe_shared: act too small");
    const int64_t need = std::max((int64_t) slots * 2 * kbs_h * I, (int64_t) slots * kbs_i * H);
    TORCH_CHECK(scratch.numel() >= need, "exl3_dec_moe_shared: scratch too small");
    TORCH_CHECK(counters.numel() >= CTR_GEMV && slots * (I / STRIP) <= CTR_B - CTR_A && H / STRIP <= CTR_GEMV - CTR_B,
                "exl3_dec_moe_shared: counters too small");

    MoeArgs a;
    a.sel = selected.data_ptr<int64_t>();
    a.wts = reinterpret_cast<const half*>(weights.data_ptr());
    a.gt = gate_trellis.data_ptr<int64_t>(); a.gs = gate_suh.data_ptr<int64_t>(); a.gv = gate_svh.data_ptr<int64_t>();
    a.ut = up_trellis.data_ptr<int64_t>(); a.us = up_suh.data_ptr<int64_t>(); a.uv = up_svh.data_ptr<int64_t>();
    a.dt = down_trellis.data_ptr<int64_t>(); a.ds = down_suh.data_ptr<int64_t>(); a.dv = down_svh.data_ptr<int64_t>();
    a.act = reinterpret_cast<half*>(act.data_ptr());
    a.out = out.data_ptr<float>();
    a.scratch = scratch.data_ptr<float>();
    a.counters = counters.data_ptr<int>();
    a.H = H; a.I = I; a.topk = topk; a.experts = gate_trellis.numel();
    a.accumulate = accumulate ? 1 : 0;
    a.act_limit = (float) act_limit;
    a.act_beta = (float) act_beta; a.act_lb = (float) act_lb;
    a.sht[0] = sh_gate_trellis.data_ptr(); a.sht[1] = sh_up_trellis.data_ptr(); a.sht[2] = sh_down_trellis.data_ptr();
    a.shs[0] = reinterpret_cast<const half*>(sh_gate_suh.data_ptr());
    a.shs[1] = reinterpret_cast<const half*>(sh_up_suh.data_ptr());
    a.shs[2] = reinterpret_cast<const half*>(sh_down_suh.data_ptr());
    a.shv[0] = reinterpret_cast<const half*>(sh_gate_svh.data_ptr());
    a.shv[1] = reinterpret_cast<const half*>(sh_up_svh.data_ptr());
    a.shv[2] = reinterpret_cast<const half*>(sh_down_svh.data_ptr());

    const half* xp = reinterpret_cast<const half*>(x.data_ptr());
    const int rs = ENV_INT_ONCE("EXL3_DEC_SHF_RING1", 0) ? 1 : 0;
    // Routed codebook as exl3_dec_moe; the shared expert keeps the dense GEMV's exact decode
    // (mul1 -> CB 2, never the MOE_FOLD variant), so only its split differs from the unfolded path.
    const int cb = mcg ? 1 : (ENV_INT_ONCE("EXL3_DEC_MOE_FOLD", 1) ? 3 : 2);
    const int cbs = mcg ? 1 : 2;
    launch_moe_sh_all(cb, cbs, kb2_gu, kb2_d, kb2s_gu, kb2s_d, xp, a, kbs_h, kbs_i, rs, stream);
    cuda_check(cudaPeekAtLastError());
}

// R rows of routed experts, see the comment above MoeArgsR: groups, gate + up, down, combine, no host sync.
// x: [R, H] fp16, out: [R, H] fp32, selected/weights: [R, topk], R * topk <= GROUPS_MAX_SLOTS.
void exl3_dec_moe_union
(
    const at::Tensor& x,
    at::Tensor& out,
    const at::Tensor& selected,
    const at::Tensor& weights,
    const at::Tensor& gate_trellis,
    const at::Tensor& gate_suh,
    const at::Tensor& gate_svh,
    const at::Tensor& up_trellis,
    const at::Tensor& up_suh,
    const at::Tensor& up_svh,
    const at::Tensor& down_trellis,
    const at::Tensor& down_suh,
    const at::Tensor& down_svh,
    at::Tensor& act,
    at::Tensor& down_part,
    at::Tensor& scratch,
    at::Tensor& counters,
    int64_t intermediate,
    double K_gu,
    double K_down,
    bool accumulate,
    double act_limit,
    int mcg,
    double act_beta,
    double act_lb,
    const c10::optional<at::Tensor>& i_of,
    bool gated
)
{
    const at::cuda::OptionalCUDAGuard device_guard(x.device());
    cudaStream_t stream = at::cuda::getCurrentCUDAStream().stream();
    TORCH_CHECK(x.dtype() == at::kHalf && x.is_contiguous() && x.dim() == 2, "exl3_dec_moe_union: x must be fp16 [R, H]");
    TORCH_CHECK(out.dtype() == at::kFloat && out.is_contiguous() && out.sizes() == x.sizes(), "exl3_dec_moe_union: out must be fp32 [R, H]");
    TORCH_CHECK(selected.dtype() == at::kLong && weights.dtype() == at::kHalf &&
                selected.sizes() == weights.sizes() && selected.dim() == 2 && selected.is_contiguous() && weights.is_contiguous(),
                "exl3_dec_moe_union: selected/weights int64/fp16 [R, topk]");
    const int R = x.size(0);
    const int H = x.size(1);
    const int I = intermediate;
    const int* iop = nullptr;
    if (i_of.has_value())
    {
        TORCH_CHECK(i_of->dtype() == at::kInt && i_of->is_cuda() && i_of->is_contiguous() && i_of->numel() == gate_trellis.numel(), "exl3_dec_moe: i_of int32 [experts]");
        iop = i_of->data_ptr<int>();
    }
    const int topk = selected.size(1);
    const int slots = R * topk;
    TORCH_CHECK(slots >= 1 && slots <= GROUPS_MAX_SLOTS, "exl3_dec_moe_union: 1..", GROUPS_MAX_SLOTS, " (row, expert) slots");
    TORCH_CHECK(H % STRIP == 0 && I % 128 == 0, "exl3_dec_moe_union: H % 512 and I % 128 required");

    const int64_t experts = gate_trellis.numel();
    // Rows of a group: an expert of more rows is read once a group
    // pure scratch, one per device, kept: no allocator call in a step. Leaked on purpose: a static tensor would die after the device context
    static std::mutex plan_mu;
    static auto* plans = new std::map<int, at::Tensor>();
    at::Tensor plan;
    {
        std::lock_guard<std::mutex> guard(plan_mu);
        at::Tensor& kept = (*plans)[(int) x.device().index()];
        if (!kept.defined()) kept = at::empty({ GROUPS_HEAD + (int64_t) GROUPS_MAX_SLOTS * (MOE_R_MAX + 2) }, selected.options().dtype(at::kInt));
        plan = kept;
    }

    const int kb2_gu = kb2_of(K_gu);
    const int kb2_d = kb2_of(K_down);
    // topk, not the slots: a row of the batch takes the split of its one-row launch (the split sets the order of the partial sums)
    const int strips_i = (I + STRIP - 1) / STRIP;
    const auto [kbs_h, kbs_i] = moe_split(H, I, topk, ENV_INT_ONCE("EXL3_DEC_MOE_KBS_A", 0), ENV_INT_ONCE("EXL3_DEC_MOE_KBS_B", 0));
    // Rows of a group (an expert of more rows is read once a group): what the staging of a block holds
    const int chunks = std::max((H / 128 + kbs_h - 1) / kbs_h, (I / 128 + kbs_i - 1) / kbs_i);
    const int rm = R <= 2 ? R : R <= 4 || MOE_R_ROWS * chunks > MOE_R_CHUNKS ? 4 : MOE_R_ROWS;
    TORCH_CHECK(act.dtype() == at::kHalf && act.numel() >= (int64_t) R * topk * I, "exl3_dec_moe_union: act too small");
    TORCH_CHECK(down_part.dtype() == at::kFloat && down_part.numel() >= (int64_t) R * topk * H, "exl3_dec_moe_union: down_part too small");
    const int64_t need = std::max((int64_t) R * topk * 2 * kbs_h * I, (int64_t) R * topk * kbs_i * H);
    TORCH_CHECK(scratch.numel() >= need, "exl3_dec_moe_union: scratch too small");
    const int ctr_a_size = R * topk * strips_i;
    const int ctr_b_off = ctr_a_size;
    const int ctr_b_size = R * topk * (H / STRIP);
    TORCH_CHECK(counters.numel() >= ctr_a_size + ctr_b_size, "exl3_dec_moe_union: counters too small");

    MoeArgsR a;
    a.plan = plan.data_ptr<int>();
    a.i_of = iop; a.gated = gated ? 1 : 0;
    a.sel = selected.data_ptr<int64_t>();
    a.wts = reinterpret_cast<const half*>(weights.data_ptr());
    a.gt = gate_trellis.data_ptr<int64_t>(); a.gs = gate_suh.data_ptr<int64_t>(); a.gv = gate_svh.data_ptr<int64_t>();
    a.ut = up_trellis.data_ptr<int64_t>(); a.us = up_suh.data_ptr<int64_t>(); a.uv = up_svh.data_ptr<int64_t>();
    a.dt = down_trellis.data_ptr<int64_t>(); a.ds = down_suh.data_ptr<int64_t>(); a.dv = down_svh.data_ptr<int64_t>();
    a.x = reinterpret_cast<const half*>(x.data_ptr());
    a.act = reinterpret_cast<half*>(act.data_ptr());
    a.down_part = down_part.data_ptr<float>();
    a.out = out.data_ptr<float>();
    a.scratch = scratch.data_ptr<float>();
    a.counters = counters.data_ptr<int>();
    a.H = H; a.I = I; a.topk = topk; a.experts = experts; a.R = R;
    a.accumulate = accumulate ? 1 : 0;
    a.act_limit = (float) act_limit;
    a.act_beta = (float) act_beta; a.act_lb = (float) act_lb;

    const int cb = moe_cb_of(mcg);
    int* pl = plan.data_ptr<int>();
    switch (rm)
    {
        case 1: moe_groups_kernel<1><<<1, 256, 0, stream>>>(a.sel, a.wts, slots, a.experts, pl); break;
        case 2: moe_groups_kernel<2><<<1, 256, 0, stream>>>(a.sel, a.wts, slots, a.experts, pl); break;
        case 4: moe_groups_kernel<4><<<1, 256, 0, stream>>>(a.sel, a.wts, slots, a.experts, pl); break;
        default: moe_groups_kernel<8><<<1, 256, 0, stream>>>(a.sel, a.wts, slots, a.experts, pl);
    }
    if (rm <= 2)
    {
        launch_moe_gu_r_lo(cb, rm, kb2_gu, a, kbs_h, stream);
        launch_moe_down_r_lo(cb, rm, kb2_d, a, kbs_i, ctr_b_off, stream);
    }
    else
    {
        launch_moe_gu_r_hi(cb, rm, kb2_gu, a, kbs_h, stream);
        launch_moe_down_r_hi(cb, rm, kb2_d, a, kbs_i, ctr_b_off, stream);
    }
    // H / 512 column blocks a row: one block a row is bound by latency
    moe_combine_kernel_r<<<dim3(R, std::max(1, H / 512)), 256, 0, stream>>>(a);
    cuda_check(cudaPeekAtLastError());
}


void exl3_dec_router
(
    const at::Tensor& x,
    const at::Tensor& gate,
    const c10::optional<at::Tensor>& bias,
    at::Tensor& selected,
    at::Tensor& weights,
    at::Tensor& scratch,
    at::Tensor& counters,
    double scale
)
{
    const at::cuda::OptionalCUDAGuard device_guard(x.device());
    cudaStream_t stream = at::cuda::getCurrentCUDAStream().stream();
    const int H = x.numel();
    TORCH_CHECK(x.dtype() == at::kHalf && x.is_contiguous() && x.numel() == x.size(-1), "exl3_dec_router: x fp16 [1, H]");
    TORCH_CHECK(gate.dtype() == at::kHalf && gate.is_contiguous() && gate.dim() == 2 && gate.size(0) == H, "exl3_dec_router: gate fp16 [H, E]");
    const int E = gate.size(1);
    const int topk = selected.numel();
    TORCH_CHECK(H % ROUTER_KCHUNK == 0 && E <= 1024 && E % 8 == 0 && topk >= 1 && topk <= 64 && topk <= E, "exl3_dec_router: unsupported shape");
    TORCH_CHECK(selected.dtype() == at::kLong && weights.dtype() == at::kHalf && weights.numel() == topk, "exl3_dec_router: outputs");
    TORCH_CHECK(scratch.numel() >= (int64_t) (H / ROUTER_KCHUNK) * E && counters.numel() > CTR_ROUTER, "exl3_dec_router: workspace");
    const float* bp = nullptr;
    if (bias.has_value() && bias->defined())
    {
        TORCH_CHECK(bias->dtype() == at::kFloat && bias->numel() == E && bias->is_contiguous(), "exl3_dec_router: bias fp32 [E]");
        bp = bias->data_ptr<float>();
    }
    router_kernel<<<H / ROUTER_KCHUNK, 256, 0, stream>>>(
        reinterpret_cast<const half*>(x.data_ptr()), reinterpret_cast<const half*>(gate.data_ptr()), bp,
        selected.data_ptr<int64_t>(), reinterpret_cast<half*>(weights.data_ptr()),
        scratch.data_ptr<float>(), counters.data_ptr<int>(), H, E, topk, (float) scale);
    cuda_check(cudaPeekAtLastError());
}

// NR = 2..8 verify rows, one launch (router_rows_kernel); bitwise = NR exl3_dec_router calls.
void exl3_dec_router_rows
(
    const at::Tensor& x,
    const at::Tensor& gate,
    const c10::optional<at::Tensor>& bias,
    at::Tensor& selected,
    at::Tensor& weights,
    at::Tensor& scratch,
    at::Tensor& counters,
    double scale
)
{
    const at::cuda::OptionalCUDAGuard device_guard(x.device());
    cudaStream_t stream = at::cuda::getCurrentCUDAStream().stream();
    TORCH_CHECK(x.dtype() == at::kHalf && x.is_contiguous() && x.dim() == 2, "exl3_dec_router_rows: x fp16 [NR, H]");
    const int NR = x.size(0);
    const int H = x.size(1);
    TORCH_CHECK(gate.dtype() == at::kHalf && gate.is_contiguous() && gate.dim() == 2 && gate.size(0) == H, "exl3_dec_router_rows: gate fp16 [H, E]");
    const int E = gate.size(1);
    TORCH_CHECK(selected.dim() == 2 && selected.size(0) == NR && selected.is_contiguous(), "exl3_dec_router_rows: selected [NR, topk]");
    const int topk = selected.size(1);
    TORCH_CHECK(NR >= 2 && NR <= 8, "exl3_dec_router_rows: NR in 2..8");
    TORCH_CHECK(H % ROUTER_KCHUNK == 0 && E <= 320 && E % 8 == 0 && topk >= 1 && topk <= 64 && topk <= E, "exl3_dec_router_rows: unsupported shape");
    TORCH_CHECK(selected.dtype() == at::kLong && weights.dtype() == at::kHalf && weights.is_contiguous() && weights.numel() == NR * topk, "exl3_dec_router_rows: outputs");
    TORCH_CHECK(scratch.numel() >= (int64_t) NR * (H / ROUTER_KCHUNK) * E && counters.numel() > CTR_ROUTER, "exl3_dec_router_rows: workspace");
    const float* bp = nullptr;
    if (bias.has_value() && bias->defined())
    {
        TORCH_CHECK(bias->dtype() == at::kFloat && bias->numel() == E && bias->is_contiguous(), "exl3_dec_router_rows: bias fp32 [E]");
        bp = bias->data_ptr<float>();
    }
    #define ROUTER_ROWS_ARGS reinterpret_cast<const half*>(x.data_ptr()), reinterpret_cast<const half*>(gate.data_ptr()), bp, \
        selected.data_ptr<int64_t>(), reinterpret_cast<half*>(weights.data_ptr()), \
        scratch.data_ptr<float>(), counters.data_ptr<int>(), H, E, topk, (float) scale
    if (NR == 2) { router_rows_kernel<2><<<H / ROUTER_KCHUNK, 256, 0, stream>>>(ROUTER_ROWS_ARGS); }
    else if (NR == 3) { router_rows_kernel<3><<<H / ROUTER_KCHUNK, 256, 0, stream>>>(ROUTER_ROWS_ARGS); }
    else if (NR == 4) { router_rows_kernel<4><<<H / ROUTER_KCHUNK, 256, 0, stream>>>(ROUTER_ROWS_ARGS); }
    else if (NR == 5) { router_rows_kernel<5><<<H / ROUTER_KCHUNK, 256, 0, stream>>>(ROUTER_ROWS_ARGS); }
    else if (NR == 6) { router_rows_kernel<6><<<H / ROUTER_KCHUNK, 256, 0, stream>>>(ROUTER_ROWS_ARGS); }
    else if (NR == 7) { router_rows_kernel<7><<<H / ROUTER_KCHUNK, 256, 0, stream>>>(ROUTER_ROWS_ARGS); }
    else { router_rows_kernel<8><<<H / ROUTER_KCHUNK, 256, 0, stream>>>(ROUTER_ROWS_ARGS); }
    #undef ROUTER_ROWS_ARGS
    cuda_check(cudaPeekAtLastError());
}

#endif
