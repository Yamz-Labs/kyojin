// TurboQuant KV (format: kyojin_core/kv/tq_format.py, docs/TQ_COMMON.md): fused decode / verify write and attention, one source for CUDA and HIP.
//
// Lane layout everywhere: a D-dim vector is held by LPK = D / 8 consecutive lanes, 8 dims per lane (lane dl holds dims [8 dl, 8 dl + 8)); a warp holds
// KPW = 32 / LPK vectors. With this layout one lane owns exactly one 32-bit word of the 4-bit plane (word g * bits + dl % 4 of group g = dl / 4), and the
// rotation y = H diag(s) x / sqrt(D) (Sylvester H) is a fast Walsh-Hadamard transform: 3 butterfly stages in registers + log2(LPK) xor-shuffle stages.
//
//   tq_write_rows  : raw post-rope K and V rows -> rotate, quantize, pack into the pool row p, fp16 rotated copy into the sink row min(p, sink) and the ring
//                    slot p % nrm. One launch for K and V, device positions (graph-capturable).
//   tq_attn_split  : split-K attention partials (m, l, o_un) in the rotated, log2 domain. Blocks [0, nspl): pool keys [S, T0), decoded in registers
//                    (codebook in shared memory), no per-row mask; blocks [nspl, nspl + nfs): sink keys + keys [T0, L) from the fp16 sink / ring, or the
//                    pool where j <= p_r - window (verify rows), rel-bias table + sink logit. q is rotated in the kernel. All bounds come from the device length.
//   tq_attn_merge  : log-sum-exp merge of the partials, un-rotation (FWHT), store in the output dtype / strides.
#include <torch/extension.h>
#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDAGuard.h>
#include <cuda_fp16.h>
#include <cstdint>
#include <cmath>
#include "../port.cuh"
#include "../portable_glue.h"

namespace tqk {

constexpr int NWV = 4;                       // warps per block
constexpr float LOG2E = 1.4426950408889634f;

__device__ __forceinline__ float ld_f(const void* p, long i, int dt)
{
    if (dt == 0) return ((const float*) p)[i];
    const unsigned short u = ((const unsigned short*) p)[i];
    if (dt == 1) return PORT_F16_BITS_TO_F32(u);
    return __uint_as_float(((uint32_t) u) << 16);                     // bf16
}

__device__ __forceinline__ void st_f(void* p, long i, int dt, float v)
{
    if (dt == 0) { ((float*) p)[i] = v; return; }
    if (dt == 1) { ((__half*) p)[i] = __float2half_rn(v); return; }
    uint32_t u = __float_as_uint(v);
    u += 0x7fffu + ((u >> 16) & 1u);                                  // round to nearest even (finite values)
    ((unsigned short*) p)[i] = (unsigned short) (u >> 16);
}

// in-place unnormalized Walsh-Hadamard transform of the vector held by the LPK lanes of this lane's group (x = this lane's 8 dims)
template <int LPK>
__device__ __forceinline__ void fwht(float (&x)[8], int dl)
{
#pragma unroll
    for (int h = 1; h < 8; h <<= 1)
#pragma unroll
        for (int i = 0; i < 8; i++)
            if (!(i & h)) { const float a = x[i], b = x[i + h]; x[i] = a + b; x[i + h] = a - b; }
#pragma unroll
    for (int o = 1; o < LPK; o <<= 1)
#pragma unroll
        for (int i = 0; i < 8; i++) {
            const float pv = PORT_SHFL_XOR(x[i], o);
            x[i] = (dl & o) ? pv - x[i] : x[i] + pv;
        }
}

template <int LPK>
__device__ __forceinline__ float group_sum(float v)
{
#pragma unroll
    for (int o = 1; o < LPK; o <<= 1) v += PORT_SHFL_XOR(v, o);
    return v;
}

// code of dim i of this lane from the words of its high plane (4 bits, 2 under 4-bit codes) and of its low plane (what is left: 0, 1 or 2 bits). A 4-bit
// plane has 8 dims a word, a 2-bit plane 16, a 1-bit plane 32: low plane of 5 and 3 bits at q4 * 8 + i, of 6 bits (and high plane of 2 / 3) at ((q4 & 1) * 8 + i) * 2
template <int BITS>
__device__ __forceinline__ int tq_code(uint32_t hw, uint32_t lw, int i, int q4, int rt)
{
    if constexpr (BITS == 0) {
        const int hi = rt >= 4 ? (hw >> (4 * i)) & 15 : (hw >> ((((q4 & 1) * 8) + i) * 2)) & 3, lo = rt >= 4 ? rt - 4 : rt - 2;
        return lo == 0 ? hi : lo == 1 ? (hi << 1) | ((lw >> (q4 * 8 + i)) & 1) : (hi << 2) | ((lw >> ((((q4 & 1) * 8) + i) * 2)) & 3);
    }
    const int hi = (hw >> (4 * i)) & 15;
    if (BITS == 4) return hi;
    if (BITS == 5) return (hi << 1) | ((lw >> (q4 * 8 + i)) & 1);
    return (hi << 2) | ((lw >> ((((q4 & 1) * 8) + i) * 2)) & 3);
}

template <int BITS>
__device__ __forceinline__ int lo_word(int g, int q4, int rt)
{
    if constexpr (BITS == 0) return g * rt + (rt >= 4 ? 4 : 2) + (rt == 6 ? q4 >> 1 : 0);
    return BITS == 5 ? g * 5 + 4 : g * 6 + 4 + (q4 >> 1);
}

__device__ __forceinline__ bool has_lo(int rt) { return rt != 4 && rt != 2; }

// word of the high plane of quarter q4 in its group: added to the pointer as a last term of its own (grouped with the g4 term it changes the address arithmetic)
#define TQ_HI_Q(BITS, q4, rt) ((BITS || (rt) >= 4) ? (q4) : (q4) >> 1)

// ------------------------------------------------------------------------------------------------------------------------------------------ write
template <int D, int KB, int VB, typename TK, typename TV>
__global__ void __launch_bounds__(NWV * 32)
tq_write_rows_typed(const TK* __restrict__ kx, const TV* __restrict__ vx, gpu_u64 krow, gpu_u64 vrow, const int64_t* __restrict__ pos,
                    const float* __restrict__ sg, const float* __restrict__ kcb, const float* __restrict__ kmid, const float* __restrict__ vcb,
                    const float* __restrict__ vmid, int* __restrict__ kw, gpu_f16* __restrict__ ks, int* __restrict__ vw, gpu_f16* __restrict__ vs,
                    gpu_f16* __restrict__ ssk, gpu_f16* __restrict__ ssv, gpu_f16* __restrict__ rk, gpu_f16* __restrict__ rv,
                    gpu_u32 n_kv, gpu_u32 T, gpu_u64 cap, gpu_u32 sink, gpu_u32 nrm, int kb, int vb)
{
    __shared__ float shm_cb[128], shm_mid[128];
    portable_tq_write_kv_core<D, TK, TV>(
        kx, vx, krow, vrow, pos, sg, kcb, kmid, vcb, vmid,
        kw, ks, vw, vs, ssk, ssv, rk, rv, n_kv, T, cap, sink, nrm, KB ? KB : kb, VB ? VB : vb,
        shm_cb, shm_mid, GPU_MAKE_CTX_TG());
}

// ------------------------------------------------------------------------------------------------------------------------------------------ attention
struct AttnArgs {
    const void* q; long qsb, qsh, qst; int qdt;                     // q [B, Hq, T, D] (strides in elements, d contiguous)
    const int* kw; const __half* ks; const int* vw; const __half* vs; // pools [B, Hk, cap, D/32*bits], scales [B, Hk, cap]
    const __half* sk; const __half* sv; const __half* rk; const __half* rv;   // sink [B, Hk, NS, D], ring [B, Hk, NRM, D] (circular)
    const float* kcb; const float* vcb; const float* sg;
    const int* len;                                                   // tokens incl. the T query rows
    const float* tab; const float* snk;                               // rel-bias [T, Hq, ext] / sink logits [T, Hq] (nullptr = none)
    float* so; float* ml;                                             // partials [B*Hk, RT, P, D] / [B*Hk, RT, P, 2] (m log2, l)
    __half* qr;                                                       // rotated q out [B, T, Hq, D] fp16 for the tensor-core pool pass (or nullptr)
    long cap; int Hk, rep, T, RT, NS, NRM, sink, window, nspl, P, ch, ext, nrb, sp0;
    float scale;
};
// + the code widths kb / vb: constants of the 4 / 5 / 6 bit kernels, which so keep the arguments and the machine code they have without the second kind (two
// more fields moved the unrolling: 6 bits at D 256 9 % slower on ROCm); read from the call by KB = VB = 0, the one kernel of every pair with a 2 or 3 bit side
template <int KB, int VB> struct AttnArgsW : AttnArgs { static constexpr int kb = KB, vb = VB; };
template <> struct AttnArgsW<0, 0> : AttnArgs { int kb, vb; };
template <int KB, int VB> static AttnArgsW<KB, VB> with_widths(const AttnArgs& a, int kb, int vb)
{
    AttnArgsW<KB, VB> w;
    static_cast<AttnArgs&>(w) = a;
    if constexpr (KB == 0) { w.kb = kb; w.vb = vb; }
    return w;
}

template <int D, int G, int KB, int VB>
__global__ void __launch_bounds__(NWV * 32)
tq_attn_split(const AttnArgsW<KB, VB> a)
{
    constexpr int LPK = D / 8, KPW = 32 / LPK, NSLOT = NWV * KPW, U = D == 256 ? 8 : 4;    // size-ok: TurboQuant codebook widths
#define KW (D / 32 * a.kb)
#define VW (D / 32 * a.vb)
    __shared__ float cbk[64], cbv[64];
    __shared__ float mrg_m[NSLOT][G], mrg_l[NSLOT][G];
    __shared__ float mrg_a[NSLOT][G][D];
    const int tid = threadIdx.x, wave = tid >> 5, lane = tid & 31, kl = lane / LPK, dl = lane % LPK, g4 = dl >> 2, q4 = dl & 3;
    const int slot = wave * KPW + kl;
    const int bh = blockIdx.x / a.nrb, rb = blockIdx.x % a.nrb, sp = a.sp0 + blockIdx.y;
    const int b = bh / a.Hk, h = bh % a.Hk;
    if (tid < 64) { cbk[tid] = tid < (1 << a.kb) ? a.kcb[tid] : 0.f; cbv[tid] = tid < (1 << a.vb) ? a.vcb[tid] : 0.f; }
    const int L = a.len[0], S = min(a.sink, L);
    const int T0 = a.window > 0 ? max(S, L - a.window - a.T + 1) : L;
    // rows of this block: r = rb * G + g -> (head in group hg = r / T, query t = r % T), position L - T + t
    float q[G][8];
    int prow[G], qhead[G];
    bool rok[G];
    const float qs = a.scale * LOG2E * rsqrtf((float) D);
#pragma unroll
    for (int g = 0; g < G; g++) {
        const int r = rb * G + g;
        rok[g] = r < a.RT;
        const int rr = rok[g] ? r : 0, t = rr % a.T;
        qhead[g] = h * a.rep + rr / a.T;
        prow[g] = L - a.T + t;
        const long qb = (long) b * a.qsb + (long) qhead[g] * a.qsh + (long) t * a.qst + dl * 8;
#pragma unroll
        for (int i = 0; i < 8; i++) q[g][i] = rok[g] ? ld_f(a.q, qb + i, a.qdt) * a.sg[dl * 8 + i] : 0.f;
        fwht<LPK>(q[g], dl);
        if (a.qr != nullptr && blockIdx.y == 0 && rok[g] && (tid >> 5) == 0 && kl == 0) {   // one copy of the rotated row
            union { uint4 u; __half h[8]; } hv;
            const float rs = rsqrtf((float) D);
#pragma unroll
            for (int i = 0; i < 8; i++) hv.h[i] = __float2half_rn(q[g][i] * rs);
            *(uint4*) (a.qr + (((long) b * a.T + t) * a.Hk * a.rep + qhead[g]) * D + dl * 8) = hv.u;
        }
#pragma unroll
        for (int i = 0; i < 8; i++) q[g][i] *= qs;
    }
    float m[G], l[G], acc[G][8];
#pragma unroll
    for (int g = 0; g < G; g++) {
        m[g] = -1e30f; l[g] = 0.f;
#pragma unroll
        for (int i = 0; i < 8; i++) acc[g][i] = 0.f;
    }
    __syncthreads();
    const long wb = (long) bh * a.cap, hb = (long) bh;
    if (sp < a.nspl) {                                                             // ------------------------------------------- pool pass
        const int n = T0 - S;
        int per = (n + a.nspl - 1) / a.nspl;
        per = (per + NSLOT - 1) / NSLOT * NSLOT;
        const int lo = S + sp * per, hi = min(T0, lo + per);
        for (int base = lo; base < hi; base += U * NSLOT) {
            uint32_t kh[U], vh[U], klw[U], vlw[U];
            float ksc[U], vsc[U];
            bool ok[U];
#pragma unroll
            for (int u = 0; u < U; u++) {
                const int key = base + u * NSLOT + slot;
                ok[u] = key < hi;
                const long kr = (wb + (ok[u] ? key : lo)) ;
                kh[u] = (uint32_t) PORT_LD_STREAM(a.kw + kr * KW + g4 * a.kb + TQ_HI_Q(KB, q4, a.kb));
                vh[u] = (uint32_t) PORT_LD_STREAM(a.vw + kr * VW + g4 * a.vb + TQ_HI_Q(VB, q4, a.vb));
                klw[u] = (KB ? KB > 4 : has_lo(a.kb)) ? (uint32_t) PORT_LD_STREAM(a.kw + kr * KW + lo_word<KB>(g4, q4, a.kb)) : 0u;
                vlw[u] = (VB ? VB > 4 : has_lo(a.vb)) ? (uint32_t) PORT_LD_STREAM(a.vw + kr * VW + lo_word<VB>(g4, q4, a.vb)) : 0u;
                ksc[u] = __half2float(a.ks[kr]);
                vsc[u] = __half2float(a.vs[kr]);
            }
#pragma unroll
            for (int u = 0; u < U; u++) {
                float kv[8], vv[8];
#pragma unroll
                for (int i = 0; i < 8; i++) { kv[i] = cbk[tq_code<KB>(kh[u], klw[u], i, q4, a.kb)]; vv[i] = cbv[tq_code<VB>(vh[u], vlw[u], i, q4, a.vb)]; }
#pragma unroll
                for (int g = 0; g < G; g++) {
                    float p = 0.f;
#pragma unroll
                    for (int i = 0; i < 8; i++) p = fmaf(q[g][i], kv[i], p);
                    p = group_sum<LPK>(p);
                    const float s = ok[u] ? p * ksc[u] : -INFINITY;
                    const float mn = fmaxf(m[g], s), al = exp2f(m[g] - mn), pr = exp2f(s - mn);
                    l[g] = l[g] * al + pr;
                    m[g] = mn;
                    const float ps = pr * vsc[u];
#pragma unroll
                    for (int i = 0; i < 8; i++) acc[g][i] = fmaf(acc[g][i], al, ps * vv[i]);
                }
            }
        }
    } else {                                                                       // ------------------------------------------- fp16 pass
        const int fs = sp - a.nspl;
        const int NF = S + (L - T0);
        const int ue = min(NF, fs * a.ch + a.ch);
        const bool mixed = a.T > 1;
        if (a.snk != nullptr && fs == 0 && slot == 0) {                           // sink logit (unscaled, zero value): one extra softmax term
#pragma unroll
            for (int g = 0; g < G; g++)
                if (rok[g]) { m[g] = a.snk[(long) (prow[g] - (L - a.T)) * a.Hk * a.rep + qhead[g]] * LOG2E; l[g] = 1.f; }
        }
        for (int u0 = fs * a.ch; u0 < ue; u0 += NSLOT) {                         // uniform trip count: the key slots of a warp shuffle together
            const int u = u0 + slot;
            const bool uok = u < ue;
            const bool insink = !uok || u < S;
            const int j = !uok ? 0 : (u < S ? u : T0 + (u - S));
            const __half* kp = insink ? a.sk + (hb * a.NS + j) * D : a.rk + (hb * a.NRM + j % a.NRM) * D;
            const __half* vp = insink ? a.sv + (hb * a.NS + j) * D : a.rv + (hb * a.NRM + j % a.NRM) * D;
            union { uint4 u; __half h[8]; } kq, vq;
            kq.u = *(const uint4*) (kp + dl * 8);
            vq.u = *(const uint4*) (vp + dl * 8);
            float kf[8], vf[8], kd[8] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f}, vd[8] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
#pragma unroll
            for (int i = 0; i < 8; i++) { kf[i] = __half2float(kq.h[i]); vf[i] = __half2float(vq.h[i]); }
            float ksc = 0.f, vsc = 0.f;
            if (mixed && !insink) {                                                // verify rows: rows with j <= p_r - window read the pool row j
                const long kr = wb + j;
                const uint32_t hk = (uint32_t) a.kw[kr * KW + g4 * a.kb + TQ_HI_Q(KB, q4, a.kb)], hv = (uint32_t) a.vw[kr * VW + g4 * a.vb + TQ_HI_Q(VB, q4, a.vb)];
                const uint32_t lk = (KB ? KB > 4 : has_lo(a.kb)) ? (uint32_t) a.kw[kr * KW + lo_word<KB>(g4, q4, a.kb)] : 0u;
                const uint32_t lv = (VB ? VB > 4 : has_lo(a.vb)) ? (uint32_t) a.vw[kr * VW + lo_word<VB>(g4, q4, a.vb)] : 0u;
                ksc = __half2float(a.ks[kr]); vsc = __half2float(a.vs[kr]);
#pragma unroll
                for (int i = 0; i < 8; i++) { kd[i] = cbk[tq_code<KB>(hk, lk, i, q4, a.kb)]; vd[i] = cbv[tq_code<VB>(hv, lv, i, q4, a.vb)]; }
            }
#pragma unroll
            for (int g = 0; g < G; g++) {
                float pf = 0.f, pd = 0.f;
#pragma unroll
                for (int i = 0; i < 8; i++) pf = fmaf(q[g][i], kf[i], pf);
                pf = group_sum<LPK>(pf);
                const bool ovl = insink || !mixed || j > prow[g] - a.window;
                if (mixed) {                                                       // not under !insink: the slots of a warp shuffle together
#pragma unroll
                    for (int i = 0; i < 8; i++) pd = fmaf(q[g][i], kd[i], pd);
                    pd = group_sum<LPK>(pd) * ksc;
                }
                float s = ovl ? pf : pd;
                if (a.tab != nullptr && ovl) {
                    const int dist = prow[g] - j;
                    if (dist >= 0 && dist < a.ext)
                        s += a.tab[((long) (prow[g] - (L - a.T)) * a.Hk * a.rep + qhead[g]) * a.ext + dist] * LOG2E;
                }
                if (!(uok && rok[g] && j <= prow[g])) s = -INFINITY;
                const float mn = fmaxf(m[g], s), al = exp2f(m[g] - mn), pr = exp2f(s - mn);
                l[g] = l[g] * al + pr;
                m[g] = mn;
                if (ovl) {
#pragma unroll
                    for (int i = 0; i < 8; i++) acc[g][i] = fmaf(acc[g][i], al, pr * vf[i]);
                } else {
                    const float ps = pr * vsc;
#pragma unroll
                    for (int i = 0; i < 8; i++) acc[g][i] = fmaf(acc[g][i], al, ps * vd[i]);
                }
            }
        }
    }
    // merge the NSLOT key slots of the block, store one partial per row
    if (dl == 0) {
#pragma unroll
        for (int g = 0; g < G; g++) { mrg_m[slot][g] = m[g]; mrg_l[slot][g] = l[g]; }
    }
#pragma unroll
    for (int g = 0; g < G; g++)
#pragma unroll
        for (int i = 0; i < 8; i++) mrg_a[slot][g][dl * 8 + i] = acc[g][i];
    __syncthreads();
    for (int e = tid; e < G * D; e += NWV * 32) {
        const int g = e / D, d = e % D, r = rb * G + g;
        if (r >= a.RT) continue;
        float M = -1e30f;
#pragma unroll
        for (int s2 = 0; s2 < NSLOT; s2++) M = fmaxf(M, mrg_m[s2][g]);
        float o = 0.f, ll = 0.f;
#pragma unroll
        for (int s2 = 0; s2 < NSLOT; s2++) {
            const float w = exp2f(mrg_m[s2][g] - M);
            o += mrg_a[s2][g][d] * w;
            ll += mrg_l[s2][g] * w;
        }
        const long po = ((long) bh * a.RT + r) * a.P + sp;
        a.so[po * D + d] = o;
        if (d == 0) { a.ml[po * 2] = M; a.ml[po * 2 + 1] = ll; }
    }
}
#undef KW
#undef VW

template <int D>
__global__ void __launch_bounds__(NWV * 32)
tq_attn_merge(const float* __restrict__ so, const float* __restrict__ ml, const float* __restrict__ sg, void* out,
              long osb, long osh, long ost, int odt, int Hk, int rep, int T, int RT, int P, int nrows)
{
    constexpr int LPK = D / 8, KPW = 32 / LPK;
    const int tid = threadIdx.x, lane = tid & 31, dl = lane % LPK;
    const int row0 = (blockIdx.x * NWV + (tid >> 5)) * KPW + lane / LPK;         // (b * Hk + h) * RT + r
    const bool live = row0 < nrows;                                               // no early exit before the FWHT shuffles
    const int row = live ? row0 : 0;
    const long base = (long) row * P;
    float M = -1e30f;
    for (int p = 0; p < P; p++) M = fmaxf(M, ml[(base + p) * 2]);
    float o[8] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f}, lt = 0.f;
    for (int p = 0; p < P; p++) {
        const float w = exp2f(ml[(base + p) * 2] - M);
        lt += ml[(base + p) * 2 + 1] * w;
        const float4* x = (const float4*) (so + (base + p) * D + dl * 8);
        const float4 x0 = x[0], x1 = x[1];
        o[0] += x0.x * w; o[1] += x0.y * w; o[2] += x0.z * w; o[3] += x0.w * w;
        o[4] += x1.x * w; o[5] += x1.y * w; o[6] += x1.z * w; o[7] += x1.w * w;
    }
    const float inv = (lt > 0.f ? 1.f / lt : 1.f) * rsqrtf((float) D);
    fwht<LPK>(o, dl);
    if (!live) return;
    const int bh = row / RT, r = row % RT, b = bh / Hk, h = bh % Hk;
    const long ob = (long) b * osb + (long) (h * rep + r / T) * osh + (long) (r % T) * ost + dl * 8;
#pragma unroll
    for (int i = 0; i < 8; i++) st_f(out, ob + i, odt, o[i] * inv * sg[dl * 8 + i]);
}

}  // namespace tqk

using namespace tqk;

static int dt_code(const at::Tensor& t)
{
    if (t.scalar_type() == at::kFloat) return 0;
    if (t.scalar_type() == at::kHalf) return 1;
    TORCH_CHECK(t.scalar_type() == at::kBFloat16, "tq: fp32 / fp16 / bf16 only");
    return 2;
}

#define TQ_VBITS_SWITCH(VB_, ...)                                                                        \
    if (VB_ == 4) { constexpr int VB = 4; __VA_ARGS__; }                                                  \
    else if (VB_ == 5) { constexpr int VB = 5; __VA_ARGS__; }                                             \
    else { constexpr int VB = 6; __VA_ARGS__; }

#define TQ_BITS_SWITCH(KB_, VB_, ...)                                                                    \
    TORCH_CHECK(KB_ >= 2 && KB_ <= 6 && VB_ >= 2 && VB_ <= 6, "tq: kbits / vbits in 2..6");                \
    if (KB_ < 4 || VB_ < 4) { constexpr int KB = 0, VB = 0; __VA_ARGS__; } /* one kernel for every pair with a 2 or 3 bit side */ \
    else if (KB_ == 4) { constexpr int KB = 4; TQ_VBITS_SWITCH(VB_, __VA_ARGS__) }                             \
    else if (KB_ == 5) { constexpr int KB = 5; TQ_VBITS_SWITCH(VB_, __VA_ARGS__) }                        \
    else { constexpr int KB = 6; TQ_VBITS_SWITCH(VB_, __VA_ARGS__) }

#define TQ_D_SWITCH(D_, ...)                                                                             \
    if (D_ == 64) { constexpr int D = 64; __VA_ARGS__; } /* size-ok: TurboQuant codebook widths */ \
    else if (D_ == 128) { constexpr int D = 128; __VA_ARGS__; } /* size-ok: TurboQuant codebook widths */ \
    else if (D_ == 256) { constexpr int D = 256; __VA_ARGS__; } /* size-ok: TurboQuant codebook widths */ \
    else TORCH_CHECK(false, "tq: head_dim 64 / 128 / 256");

// k_new / v_new [T, >= n_kv * D] (row stride any, d contiguous); pos long [T]; pools / sink / ring as allocated by kv/tq_static.alloc (B = 1)
void tq_write(at::Tensor k_new, at::Tensor v_new, at::Tensor pos, at::Tensor sg, at::Tensor kcb, at::Tensor kmid, at::Tensor vcb, at::Tensor vmid,
              at::Tensor kw, at::Tensor ks, at::Tensor vw, at::Tensor vs, at::Tensor ssk, at::Tensor ssv, at::Tensor rk, at::Tensor rv,
              int64_t n_kv, int64_t D_, int64_t kb, int64_t vb, int64_t sink, int64_t nrm)
{
    const at::cuda::OptionalCUDAGuard guard(k_new.device());
    const int T = pos.numel();
    TORCH_CHECK(k_new.stride(-1) == 1 && v_new.stride(-1) == 1 && pos.scalar_type() == at::kLong, "tq_write: layout");
    const int rows = 2 * T * n_kv;
    auto st = at::cuda::getCurrentCUDAStream();
    if (k_new.scalar_type() != v_new.scalar_type()) {
        v_new = v_new.to(k_new.scalar_type());
    }
    const int dt = dt_code(k_new);
    #define TQ_W_CALL(TY) tq_write_rows_typed<D, KB, VB, TY, TY><<<blocks, NWV * 32, 0, st>>>( \
        (const TY*) k_new.data_ptr(), (const TY*) v_new.data_ptr(), (gpu_u64) k_new.stride(0), (gpu_u64) v_new.stride(0), \
        pos.data_ptr<int64_t>(), sg.data_ptr<float>(), kcb.data_ptr<float>(), kmid.data_ptr<float>(), vcb.data_ptr<float>(), \
        vmid.data_ptr<float>(), kw.data_ptr<int>(), (gpu_f16*) ks.data_ptr(), vw.data_ptr<int>(), (gpu_f16*) vs.data_ptr(), \
        (gpu_f16*) ssk.data_ptr(), (gpu_f16*) ssv.data_ptr(), (gpu_f16*) rk.data_ptr(), (gpu_f16*) rv.data_ptr(), \
        (gpu_u32) n_kv, (gpu_u32) T, (gpu_u64) kw.size(-2), (gpu_u32) sink, (gpu_u32) nrm, (int) kb, (int) vb)
    TQ_D_SWITCH(D_, TQ_BITS_SWITCH(kb, vb, {
        constexpr int KPW = 32 / (D / 8);
        const int blocks = (rows + NWV * KPW - 1) / (NWV * KPW);
        if (dt == 1) { TQ_W_CALL(gpu_f16); }
        else if (dt == 2) { TQ_W_CALL(gpu_bf16); }
        else { TQ_W_CALL(float); }
    }))
    #undef TQ_W_CALL
}

void tq_merge(at::Tensor so, at::Tensor ml, at::Tensor sg, at::Tensor out, int64_t Hk, int64_t P);

// q [B, Hq, T, D] (any strides with d contiguous), out same shape (any strides, dtype fp32 / fp16 / bf16); so / sm / sl scratch [B*Hk*RT*P*(D|1)] fp32
void tq_attn(at::Tensor q, at::Tensor kw, at::Tensor ks, at::Tensor vw, at::Tensor vs, at::Tensor sk, at::Tensor sv, at::Tensor rk, at::Tensor rv,
             at::Tensor kcb, at::Tensor vcb, at::Tensor sg, at::Tensor len, c10::optional<at::Tensor> tab, c10::optional<at::Tensor> snk,
             at::Tensor so, at::Tensor ml, at::Tensor out, double scale, int64_t sink, int64_t window, int64_t kb, int64_t vb,
             int64_t nspl, int64_t nfs, int64_t ch, int64_t ext, int64_t nrb, int64_t sp0, c10::optional<at::Tensor> qr)
{
    const at::cuda::OptionalCUDAGuard guard(q.device());
    TORCH_CHECK(q.stride(-1) == 1 && out.stride(-1) == 1, "tq_attn: d must be contiguous");
    const int B = q.size(0), Hq = q.size(1), T = q.size(2), D_ = q.size(3), Hk = kw.size(1);
    AttnArgs a;
    a.q = q.data_ptr(); a.qsb = q.stride(0); a.qsh = q.stride(1); a.qst = q.stride(2); a.qdt = dt_code(q);
    a.kw = kw.data_ptr<int>(); a.ks = (const __half*) ks.data_ptr(); a.vw = vw.data_ptr<int>(); a.vs = (const __half*) vs.data_ptr();
    a.sk = (const __half*) sk.data_ptr(); a.sv = (const __half*) sv.data_ptr(); a.rk = (const __half*) rk.data_ptr(); a.rv = (const __half*) rv.data_ptr();
    a.kcb = kcb.data_ptr<float>(); a.vcb = vcb.data_ptr<float>(); a.sg = sg.data_ptr<float>(); a.len = len.data_ptr<int>();
    a.tab = tab.has_value() && tab->numel() ? tab->data_ptr<float>() : nullptr;
    a.snk = snk.has_value() && snk->numel() ? snk->data_ptr<float>() : nullptr;
    a.so = so.data_ptr<float>(); a.ml = ml.data_ptr<float>();
    a.qr = qr.has_value() && qr->numel() ? (__half*) qr->data_ptr() : nullptr;
    a.cap = kw.size(2); a.Hk = Hk; a.rep = Hq / Hk; a.T = T; a.RT = a.rep * T; a.NS = sk.size(2); a.NRM = std::max<int64_t>(1, rk.size(2));
    a.sink = sink; a.window = window; a.nspl = nspl; a.P = nspl + nfs; a.ch = ch; a.ext = ext; a.nrb = nrb; a.sp0 = sp0; a.scale = (float) scale;
    int G = (a.RT + nrb - 1) / nrb;
    if (kb != vb || kb < 4) { int g = 1; while (g < G) g <<= 1; G = g; }       // K and V of different widths, or 2 / 3 bits: row blocks of 1 / 2 / 4 / 8 only (fewer kernels; rows past RT are masked)
    auto st = at::cuda::getCurrentCUDAStream();
    dim3 grid(B * Hk * nrb, a.P - sp0);
#define TQ_G(GG) if (G == GG) { if constexpr ((KB && KB == VB) || (GG & (GG - 1)) == 0) tq_attn_split<D, GG, KB, VB><<<grid, NWV * 32, 0, st>>>(with_widths<KB, VB>(a, (int) kb, (int) vb)); }
    TQ_D_SWITCH(D_, TQ_BITS_SWITCH(kb, vb, { TQ_G(1) else TQ_G(2) else TQ_G(3) else TQ_G(4) else TQ_G(5) else TQ_G(6) else TQ_G(7) else TQ_G(8)
                                             else TORCH_CHECK(false, "tq_attn: rows per block 1..8"); }))
#undef TQ_G
    if (sp0 == 0) tq_merge(so, ml, sg, out, Hk, a.P);                // else the pool partials come from the tensor-core kernel, merged after it
}

// log-sum-exp merge of P partials per row + un-rotation into out [B, Hq, T, D] (any strides, d contiguous)
void tq_merge(at::Tensor so, at::Tensor ml, at::Tensor sg, at::Tensor out, int64_t Hk, int64_t P)
{
    const at::cuda::OptionalCUDAGuard guard(out.device());
    const int B = out.size(0), Hq = out.size(1), T = out.size(2), D_ = out.size(3), rep = Hq / Hk, RT = rep * T, nrows = B * Hk * RT;
    auto st = at::cuda::getCurrentCUDAStream();
    TQ_D_SWITCH(D_, {
        constexpr int KPW = 32 / (D / 8);
        tq_attn_merge<D><<<(nrows + NWV * KPW - 1) / (NWV * KPW), NWV * 32, 0, st>>>(so.data_ptr<float>(), ml.data_ptr<float>(), sg.data_ptr<float>(),
            out.data_ptr(), out.stride(0), out.stride(1), out.stride(2), dt_code(out), (int) Hk, rep, T, RT, (int) P, nrows);
    })
}
