// Gathered absorbed MLA prefill attention (DSA / k-pool indexer rows) on the gfx11 WMMA units (wave32): every query row attends ONLY its selected
// latent keys idx[row, 0 .. cnt[row]) of the latent pool [N, DC + P] (latent then rope columns), all heads of the row share those keys (MQA form:
// absorbed q [H, T, DC + P], V = the DC latent columns of the key). Same maths as triton_dsa_gather.latent_attn (fp32 scores, fp16 P, optional
// per-head sink logit with no value). Output [H, T, DC] fp16, normalised. Compiled for one (SZ_DC, SZ_P).
//
// Block = one query row x up to 64 heads, 16 waves (keys and values apart: 4): wave w = head group hg (16 heads) x latent slice qq (NQ slices). Per 16-key tile:
//  - the values (DC columns) of the 16 gathered keys are read from global once by the block and written to LDS transposed in key pairs (A operand of
//    O^T = K_c^T . P^T, contraction over the keys);
//  - S^T = K . Q^T (contraction over the DC + P columns) is split over the waves of a head group by contraction slices (the wave's q slice stays in registers).
//    Its A operand, the 16 key rows:
//      one slice a wave (keys and values apart: up to DSA_KREG slices, KREG): each lane loads its row straight into registers, the keys never pass through
//      LDS, one tile is in flight;
//      more: the key rows are read by the block with the values and written to LDS row-major, two tiles are in flight (the q slices and as many key
//      slices would not fit in the registers);
//  - the NQ partial tiles are summed through LDS; every wave of the group then runs the same online softmax on the full tile (lane = head, as in
//    attn_relbias_sink_pf_lr.hip: row max / sum in-lane plus one permlanex16 swap, P^T built in registers as the B operand);
//  - O^T rows (latent dims) are split over the group's waves: DC / NQ dims per wave.
// KREG is worth the blocks it lets on a unit: occupancy bounds this kernel, not the products or the reads (CU mode: 64 KB of LDS and 1536 vector registers
// a SIMD). gfx1151, ms a launch, 2048 selected keys a row, same bits: keys and values apart, 16 heads x 256, 8192 rows 32.3 -> 18.2 (1 block a unit -> 3);
// pool form, 2048 rows: 16 heads x 256 16.2 -> 12.2, 32 x 128 8.3 -> 7.9. With more slices a wave it loses: keys and values apart the registers run out
// (64 heads x 512 pool 26 -> 45 before the limit), the pool form +11 % at 4 slices (64 heads x 256).
// WMMA A rows are permuted (row 2i + h -> 8h + i) so each lane's 8 accumulator values are 8 consecutive keys / latent dims.
#include <hip/hip_runtime.h>
#include <hip/hip_fp16.h>
#include <stdint.h>
#include <math.h>
#include <stdlib.h>

typedef _Float16 half16 __attribute__((ext_vector_type(16)));
typedef _Float16 half2_t __attribute__((ext_vector_type(2)));
typedef float float8 __attribute__((ext_vector_type(8)));
typedef int int8v __attribute__((ext_vector_type(8)));

__device__ __forceinline__ float8 wmma(half16 a, half16 b, float8 c) { return __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(a, b, c); }
__device__ __forceinline__ int arow(int a) { return (a & 1) * 8 + (a >> 1); }
__device__ __forceinline__ float xswap(float v)
{
    return __builtin_bit_cast(float, __builtin_amdgcn_permlanex16(__builtin_bit_cast(int, v), __builtin_bit_cast(int, v), 0x76543210, 0xfedcba98, false, false));
}
__device__ __forceinline__ int xswapi(int v) { return __builtin_amdgcn_permlanex16(v, v, 0x76543210, 0xfedcba98, false, false); }

#ifndef DSA_NCH
#define DSA_NCH 2
#endif
#ifndef SZ_DC
#define SZ_DC 512             // only serves a build nobody gave sizes to
#define SZ_P 0
#endif
#ifndef DSA_KREG
#define DSA_KREG 4              // most half16 of key rows a lane holds instead of the LDS tile
#endif
constexpr int DC = SZ_DC, PC = SZ_P, BN = 16, NCH = DSA_NCH;
constexpr int LDV = BN + 8;                 // transposed tile row (halves)
constexpr float LOG2E = 1.4426950408889634f;

__device__ __forceinline__ _Float16 bf2h(unsigned short b)        // bf16 -> fp16 clamped to the fp16 range (= .float().clamp().half())
{
    return (_Float16)fminf(fmaxf(__builtin_bit_cast(float, (unsigned)b << 16), -65504.0f), 65504.0f);
}
__device__ __forceinline__ unsigned short f2bf(float f)            // round to nearest even (finite inputs)
{
    unsigned u = __builtin_bit_cast(unsigned, f);
    return (unsigned short)((u + 0x7fffu + ((u >> 16) & 1u)) >> 16);
}

// QO: q and out dtype (0 fp16, 1 bf16: converted on load / store). q row (head, row) at Q + head * qsh + row * qst, out at OUT + head * osh + row * ost.
// NWV: waves of a block, NQ of them on 16 heads. KV: the pool is two stores, values POOL and keys KEYS (DC == PC), key n of K / V head h at n * sn + h * sh, each
// for g query heads, and q has the key columns alone.
template <int NQ, int QO, int NWV, int KV>
__global__ void __launch_bounds__(NWV * 32) dsa_lat_k(const _Float16* __restrict__ Q, const _Float16* __restrict__ POOL, const _Float16* __restrict__ KEYS, const int* __restrict__ IDX,
                                               const int* __restrict__ CNT, const float* __restrict__ SINK, _Float16* __restrict__ OUT,
                                               int T, int Kpad, int H, float sc, long long qsh, long long qst, long long osh, long long ost, long long sn, long long sh, int g)
{
    constexpr int NT = NWV * 32, D = DC + PC, S0 = KV ? DC / 16 : 0, KS = D / 16, KSW = (KS - S0 + NQ - 1) / NQ, NG = NWV / NQ, OD = DC / NQ, OT = OD / 16;
    constexpr bool KREG = KSW <= (KV ? DSA_KREG : 1);                 // the pool form (16-wave blocks) only gains with one key slice a lane
    constexpr int LDK = KREG ? 1 : D + 8, C8 = (KREG ? DC : D) / 8, ITEMS = (BN / 2) * C8, IPT = (ITEMS + NT - 1) / NT;    // C8: column groups the block reads
    constexpr int IR = KREG ? 64 : 256, AHEAD = KREG ? BN : 2 * BN;   // key ids a half of the ring; keys from the tile being computed to the one fetched
    static_assert(NQ > 1, "kt of a KREG tile is read behind the barrier of the partial scores");
    static_assert(BN == 16 && C8 % 4 == 0, "item map: a wave = 8 key pairs x 4 consecutive 16-byte column groups");
    __shared__ __attribute__((aligned(16))) _Float16 ks[BN * LDK];
    __shared__ __attribute__((aligned(16))) _Float16 kt[DC * LDV];
    __shared__ __attribute__((aligned(16))) float sp[NWV][32 * 8];
    __shared__ int sid[2 * IR];

    const int row = blockIdx.x;
    const int t = threadIdx.x, w = t >> 5, l = t & 31, l16 = l & 15, hr = l >> 4;
    const int hg = w / NQ, qq = w % NQ;
    const int head = (blockIdx.y * NG + hg) * 16 + l16;
    const bool hv = head < H;
    const int ar = arow(l16);

    half16 qf[KSW];                                                   // B operand of S^T: column = head, K dim = the wave's contraction slices
    const _Float16* qrow = Q + (hv ? head : 0) * qsh + row * qst - S0 * 16;
    if constexpr (KV) { const long long at = (long long)(blockIdx.y * NG * 16 / g) * sh; POOL += at; KEYS += at; }
    auto part = [&](int id, int c8) {
        if constexpr (KV) return reinterpret_cast<const uint4*>((c8 < DC / 8 ? POOL : KEYS - DC) + (size_t)id * sn + c8 * 8);
        else return reinterpret_cast<const uint4*>(POOL + (size_t)id * D + c8 * 8);
    };
    #pragma unroll
    for (int s = 0; s < KSW; s++) {
        const int kk = S0 + qq + s * NQ;
        if constexpr (QO == 0) {
            qf[s] = (hv && kk < KS) ? *reinterpret_cast<const half16*>(qrow + kk * 16) : (half16){};
        } else {
            qf[s] = (half16){};
            if (hv && kk < KS) {
                const uint4* qp = reinterpret_cast<const uint4*>(qrow + kk * 16);
                const uint4 v0 = qp[0], v1 = qp[1];
                const unsigned w[8] = {v0.x, v0.y, v0.z, v0.w, v1.x, v1.y, v1.z, v1.w};
                #pragma unroll
                for (int e = 0; e < 8; e++) { qf[s][2 * e] = bf2h(w[e] & 0xffffu); qf[s][2 * e + 1] = bf2h(w[e] >> 16); }
            }
        }
    }
    float8 o[OT];
    #pragma unroll
    for (int c = 0; c < OT; c++) o[c] = (float8){};
    float m = -INFINITY, ls = 0.0f;

    const int n_end = CNT[row];
    const int* irow = IDX + (size_t)row * Kpad;
    auto ids_load = [&](int c0) {                                     // ring of the row's key ids: 2 halves of IR ids, refilled one half ahead
        for (int i = t; i < IR; i += NT) {
            const int j = c0 + i;
            sid[j & (2 * IR - 1)] = j < n_end ? irow[j] : 0;
        }
    };
    ids_load(0);
    ids_load(IR);
    __syncthreads();
    uint4 pa0[IPT], pa1[IPT], pb0[IPT], pb1[IPT];                     // tiles j0 (stored next) and j0 + BN, in flight (KREG: one tile, pa)
    half16 ka[KREG ? KSW : 1];                                        // KREG: this lane's row of the A operand of S^T for the tile in flight
    auto fetch = [&](int j0, uint4* r0, uint4* r1) {
        if constexpr (KREG) {
            const int j = j0 + ar;
            const int id = j < n_end ? sid[j & (2 * IR - 1)] : 0;
            #pragma unroll
            for (int s = 0; s < KSW; s++) {
                const int kk = S0 + qq + s * NQ;
                ka[s] = (kk < KS && j < n_end) ? *reinterpret_cast<const half16*>(part(id, 2 * kk)) : (half16){};
            }
        }
        #pragma unroll
        for (int q = 0; q < IPT; q++) {
            const int it = t + q * NT, kp = (it >> 2) & 7, c8 = (it >> 5) * 4 + (it & 3), j = j0 + 2 * kp;
            r0[q] = make_uint4(0, 0, 0, 0);
            r1[q] = make_uint4(0, 0, 0, 0);
            if (it < ITEMS) {
                if (j < n_end) r0[q] = *part(sid[j & (2 * IR - 1)], c8);
                if (j + 1 < n_end) r1[q] = *part(sid[(j + 1) & (2 * IR - 1)], c8);
            }
        }
    };
    fetch(0, pa0, pa1);
    if constexpr (!KREG) fetch(BN, pb0, pb1);

    auto tile = [&](const int j0, uint4* c0, uint4* c1) {             // store tile j0 (c0 / c1), refill c0 / c1 with the tile AHEAD keys on, compute
        __syncthreads();                                              // previous tile: ks / kt / sp reads done
        #pragma unroll
        for (int q = 0; q < IPT; q++) {
            const int it = t + q * NT, kp = (it >> 2) & 7, c8 = (it >> 5) * 4 + (it & 3);
            if (it < ITEMS) {
                if constexpr (!KREG) {
                    if (c8 >= S0 * 2) {
                        *reinterpret_cast<uint4*>(ks + (2 * kp) * LDK + c8 * 8) = c0[q];
                        *reinterpret_cast<uint4*>(ks + (2 * kp + 1) * LDK + c8 * 8) = c1[q];
                    }
                }
                if (c8 < DC / 8) {
                    const _Float16* a = reinterpret_cast<const _Float16*>(&c0[q]);
                    const _Float16* b = reinterpret_cast<const _Float16*>(&c1[q]);
                    #pragma unroll
                    for (int e = 0; e < 8; e++) {
                        half2_t pr = {a[e], b[e]};
                        *reinterpret_cast<half2_t*>(kt + (c8 * 8 + e) * LDV + 2 * kp) = pr;
                    }
                }
            }
        }
        auto next = [&]() {
            if (j0 % IR == 0 && j0 > 0) ids_load(j0 + IR);            // the half that held ids j0 - IR .. j0 - 1 (all fetched by now)
            if (j0 + AHEAD < n_end) fetch(j0 + AHEAD, c0, c1);
        };
        if constexpr (!KREG) {
            next();                                                   // two tiles in flight during this one
            __syncthreads();                                          // ks / kt ready
        }

        float8 sa[NCH];                                               // partial S^T: column = head, element i = key 8 hr + i; NCH independent
        #pragma unroll                                                // WMMA chains (one dependent chain: -12%)
        for (int c = 0; c < NCH; c++) sa[c] = (float8){};
        #pragma unroll
        for (int si = 0; si < KSW; si++) {
            const int kk = S0 + qq + si * NQ;
            if constexpr (KREG) {
                if (kk < KS) sa[si % NCH] = wmma(ka[si], qf[si], sa[si % NCH]);
            } else {
                if (kk < KS) sa[si % NCH] = wmma(*reinterpret_cast<const half16*>(ks + ar * LDK + kk * 16), qf[si], sa[si % NCH]);
            }
        }
        if constexpr (KREG) next();                                   // ka is read: the next tile flies while this one is finished
        float8 s = sa[0];
        #pragma unroll
        for (int c = 1; c < NCH; c++) s += sa[c];
        if (NQ > 1) {
            *reinterpret_cast<float8*>(&sp[w][l * 8]) = s;
            __syncthreads();
            s = (float8){};
            #pragma unroll
            for (int q = 0; q < NQ; q++) s += *reinterpret_cast<const float8*>(&sp[hg * NQ + q][l * 8]);
        }
        float mx = -INFINITY;
        #pragma unroll
        for (int i = 0; i < 8; i++) {
            const float v = (j0 + hr * 8 + i < n_end) ? s[i] * sc : -INFINITY;
            s[i] = v;
            mx = fmaxf(mx, v);
        }
        mx = fmaxf(mx, xswap(mx));
        if (__builtin_amdgcn_ballot_w32(mx > m)) {
            const float mn = fmaxf(m, mx);
            const float al = mn == m ? 1.0f : exp2f(m - mn);
            ls *= al;
            #pragma unroll
            for (int c = 0; c < OT; c++) o[c] *= al;
            m = mn;
        }
        int own[4];
        #pragma unroll
        for (int i = 0; i < 4; i++) {
            const float p0 = exp2f(s[2 * i] - m), p1 = exp2f(s[2 * i + 1] - m);
            ls += p0 + p1;
            half2_t pr = {(_Float16)p0, (_Float16)p1};
            own[i] = __builtin_bit_cast(int, pr);
        }
        int8v pb;                                                     // B operand of O^T += K_c^T . P^T: keys 0 .. 15 of this head
        #pragma unroll
        for (int i = 0; i < 4; i++) {
            const int oth = xswapi(own[i]);
            pb[i] = hr ? oth : own[i];
            pb[4 + i] = hr ? own[i] : oth;
        }
        const half16 pfv = __builtin_bit_cast(half16, pb);
        #pragma unroll
        for (int c = 0; c < OT; c++)
            o[c] = wmma(*reinterpret_cast<const half16*>(kt + (qq * OD + c * 16 + ar) * LDV), pfv, o[c]);
    };
    for (int j0 = 0; j0 < n_end; j0 += AHEAD) {                      // two tiles in flight: unrolled by 2, each buffer's loads get a whole tile of slack
        tile(j0, pa0, pa1);
        if constexpr (!KREG) { if (j0 + BN < n_end) tile(j0 + BN, pb0, pb1); }
    }

    const float sum = ls + xswap(ls);
    if (!hv) return;
    float f = sum > 0.0f ? 1.0f / sum : 0.0f;
    if (SINK) {
        const float sk = SINK[head] * LOG2E;
        const float M = fmaxf(m, sk);
        const float wgt = exp2f(m - M);
        f = wgt / (sum * wgt + exp2f(sk - M));
    }
    _Float16* op = OUT + head * osh + row * ost + qq * OD + hr * 8;
    #pragma unroll
    for (int c = 0; c < OT; c++) {
        if constexpr (QO == 0) {
            half2_t h[4];
            #pragma unroll
            for (int i = 0; i < 4; i++) h[i] = (half2_t){(_Float16)(o[c][2 * i] * f), (_Float16)(o[c][2 * i + 1] * f)};
            *reinterpret_cast<uint4*>(op + c * 16) = *reinterpret_cast<const uint4*>(h);
        } else {
            unsigned u[4];
            #pragma unroll
            for (int i = 0; i < 4; i++) u[i] = f2bf(o[c][2 * i] * f) | ((unsigned)f2bf(o[c][2 * i + 1] * f) << 16);
            *reinterpret_cast<uint4*>(op + c * 16) = make_uint4(u[0], u[1], u[2], u[3]);
        }
    }
}

template <int NQ, int QO>
static void launch(const void* q, const void* pool, const void* idx, const void* cnt, const void* sink, void* out, int T, int Kpad, int H, float sc,
                   long long qsh, long long qst, long long osh, long long ost, hipStream_t st)
{
    constexpr int NWV = 16, HB = (NWV / NQ) * 16;
    dim3 g(T, (H + HB - 1) / HB);
    dsa_lat_k<NQ, QO, NWV, 0><<<g, NWV * 32, 0, st>>>((const _Float16*)q, (const _Float16*)pool, nullptr, (const int*)idx, (const int*)cnt, (const float*)sink,
                                           (_Float16*)out, T, Kpad, H, sc, qsh, qst, osh, ost, 0, 0, H);
}

template <int NQ>
static int launch_qo(int qo, const void* q, const void* pool, const void* idx, const void* cnt, const void* sink, void* out, int T, int Kpad, int H,
                      float sc, long long qsh, long long qst, long long osh, long long ost, hipStream_t st)
{
    if constexpr (DC % (16 * NQ) != 0) return -1;                     // a wave owns whole 16-row tiles of the latent
    else {
        if (qo) launch<NQ, 1>(q, pool, idx, cnt, sink, out, T, Kpad, H, sc, qsh, qst, osh, ost, st);
        else launch<NQ, 0>(q, pool, idx, cnt, sink, out, T, Kpad, H, sc, qsh, qst, osh, ost, st);
        return hipGetLastError() == hipSuccess ? 0 : -2;
    }
}

static int launch_all(const void* q, const void* pool, const void* idx, const void* cnt, const void* sink, void* out, int T, int Kpad, int H, int P,
                      float sc, int qo, long long qsh, long long qst, long long osh, long long ost, void* stream)
{
    if (T <= 0) return 0;
    if (H <= 0 || H % 16 || P != PC || qo < 0 || qo > 1 || (qo && P)) return -1;
    hipStream_t st = (hipStream_t)stream;
    if (H % 64 == 0) return launch_qo<4>(qo, q, pool, idx, cnt, sink, out, T, Kpad, H, sc, qsh, qst, osh, ost, st);
    if (H % 32 == 0) return launch_qo<8>(qo, q, pool, idx, cnt, sink, out, T, Kpad, H, sc, qsh, qst, osh, ost, st);
    return launch_qo<16>(qo, q, pool, idx, cnt, sink, out, T, Kpad, H, sc, qsh, qst, osh, ost, st);
}

extern "C" {
int dsa_lat_size(int i) { return i == 0 ? DC : PC; }
// q [H, T, DC + P] fp16 (absorbed latent | rope), pool [N, DC + P] fp16, idx [T, Kpad] int32 (ascending, rows < cnt valid), cnt [T] int32,
// sink [H] fp32 or NULL, out [H, T, DC] fp16; sc = softmax scale * log2(e). P == SZ_P; H a multiple of 16.
int dsa_lat_launch(const void* q, const void* pool, const void* idx, const void* cnt, const void* sink, void* out, int T, int Kpad, int H, int P,
                   float sc, void* stream)
{
    const long long D = DC + PC;
    return launch_all(q, pool, idx, cnt, sink, out, T, Kpad, H, P, sc, 0, (long long)T * D, D, (long long)T * DC, DC, stream);
}
// strided form: q row (h, t) at q + h * qsh + t * qst, out row at out + h * osh + t * ost (elements; multiples of 8, 16-byte aligned bases);
// qo = 1: q and out bf16 (P == 0 only), converted on load / store.
int dsa_lat_launch_s(const void* q, const void* pool, const void* idx, const void* cnt, const void* sink, void* out, int T, int Kpad, int H, int P,
                     float sc, int qo, long long qsh, long long qst, long long osh, long long ost, void* stream)
{
    return launch_all(q, pool, idx, cnt, sink, out, T, Kpad, H, P, sc, qo, qsh, qst, osh, ost, stream);
}

// keys and values where the store has them: q, out [T, H, DC] fp16, k / v: element (key n, K / V head h, d) at n * sn + h * sh + d, H / Hkv query heads on each;
// idx, cnt as above; P == DC. Blocks of 4 waves: 8.6 ms against 9.6 with 8 (gfx1151, 2048 rows x 2048 keys, 16 heads x 256)
int dsa_lat_launch_kv(const void* q, const void* k, const void* v, const void* idx, const void* cnt, void* out, int T, int Kpad, int H, int Hkv, long long sn, long long sh,
                      float sc, void* stream)
{
    if constexpr (DC != PC) return -1;
    else {
        if (T <= 0) return 0;
        const int g = H / Hkv;
        if (H % Hkv || g % 16) return -1;
        dsa_lat_k<4, 0, 4, 1><<<dim3(T, H / 16), 4 * 32, 0, (hipStream_t)stream>>>((const _Float16*)q, (const _Float16*)v, (const _Float16*)k, (const int*)idx,
            (const int*)cnt, nullptr, (_Float16*)out, T, Kpad, H, sc, DC, (long long)H * DC, DC, (long long)H * DC, sn, sh, g);
        return hipGetLastError() == hipSuccess ? 0 : -2;
    }
}
}
