// Kyojin linear-attention prefill op: chunked gated delta rule (scalar per-row decay, GDN-style) on gfx11 wave32 WMMA.
// One block per value head; the head state stays in registers for the whole sequence; chunks of 16 rows = C steps, cut in tiles of 16.
//
// Recurrence (state S [K x V] fp32, row t, natural-log decay g_t <= 0, beta_t in [0, 1], l2-normalised q_t / k_t):
//     S_t = e^{g_t} S_{t-1} + beta_t k_t (v_t - e^{g_t} S_{t-1}^T k_t)^T          o_t = scale S_t^T q_t
// Chunk form for the steps of a chunk with entry state S0 and in-chunk cumulative decay G_t = g_0 + ... + g_t:
//     A_ij  = beta_i (k_i . k_j) e^{G_i - G_j}  (i > j, else 0)
//     R     = V - diag(e^G) K S0                                             (I + A) U = diag(beta) R    (corrected values, tile by tile:
//                                                                             U_p = (I + A_pp)^-1 (beta R_p - sum_{q < p} A_pq U_q))
//     O     = scale diag(e^G) Q S0 + M U,   M_ij = scale (q_i . k_j) e^{G_i - G_j}  (i >= j, else 0)
//     S1    = e^{G_last} S0 + K^T diag(e^{G_last - G}) U
// A block does its chunks one after the other and waits a few times in each, whatever their length: a long chunk pays those waits once for more rows.
// Precision: the WMMA operands are f16 (q / k are l2-normalised, so their f16 copy of a bf16 is exact down to 6e-5; state and corrected values lose what is
// under 2^-11 of themselves), every WMMA k step is added to an fp32 total outside the WMMA, and the 16 x 16 solves are plain fp32. Rows past T are zero (no
// state effect). |state| and |values| < 65504.
// KYO_NH > 1 (gated DeltaProduct): T, g, beta and k count steps, KYO_NH a row; q, v and o count rows. v holds the KYO_NH vectors of a head side by side, only the
// last step of a row reads q and writes o. KYO_DV: value width (a multiple of 16, one wave per 16 columns); KYO_QF: q / k arrive as f16; KYO_VF: v too; KYO_OF: o in fp32.
// KYO_HW: waves of a block that own no state column. They make the products of the chunk's own rows (A, its inverses, M), which need no state, while the
// state waves do K S0 and Q S0: one head is a chain of chunks, its time is the longest wave's. With 0 the state waves make them first, in line.
#include <hip/hip_runtime.h>

typedef _Float16 half16 __attribute__((ext_vector_type(16)));
typedef float float8 __attribute__((ext_vector_type(8)));
typedef unsigned int u32;
#define WMMA __builtin_amdgcn_wmma_f32_16x16x16_f16_w32

#ifndef KYO_NH
#define KYO_NH 1
#endif
#ifndef KYO_DV
#define KYO_DV 128
#endif
#ifndef KYO_QF
#define KYO_QF 0
#endif
#ifndef KYO_VF
#define KYO_VF 0
#endif
#ifndef KYO_OF
#define KYO_OF 0
#endif
#if KYO_OF
typedef float out_t;
#define OUT(x) (x)
#else
typedef unsigned short out_t;
#define OUT(x) f2bf(x)
#endif

#if KYO_VF
#define VAL(x) ((float)*reinterpret_cast<const _Float16*>(&(x)))
#else
#define VAL(x) bf2f(x)
#endif

#define DH 128                 // key head width
#define DV KYO_DV              // value head width
#define CT KYO_NH              // tiles of 16 steps in a chunk of 16 rows
#define C (16 * CT)            // chunk steps
#define QR 16                  // rows of a chunk: one output each
#ifndef KYO_HW
#define KYO_HW 0
#endif
#define NW (2 * DV / 32)       // state waves: wave w owns value columns 16 w .. 16 w + 15 of the state
#define NT (32 * (NW + KYO_HW))
#define GW (KYO_HW ? w - NW : w)                       // this wave's turn among those that make the chunk's own products (< 0: none)
#define GN (KYO_HW ? KYO_HW : NW)
#define NIP ((C * 8 + NT - 1) / NT)                    // pairs of 16-byte k pieces (two steps in a row) staged per thread
#define NIQ ((QR * 16 + NT - 1) / NT)
#define NIV ((C * DV / 8 + NT - 1) / NT)               // 16-byte v pieces
#define LQ 136                 // f16 row pitch of the q / k chunk tiles (272 B: 16 B aligned, rows on distinct banks)
#define LT (C + 8)             // f16 row pitch of the transposed k tile
#define NG (2 * CT + CT * (CT - 1) / 2)                // 16 x 16 products of a chunk's own rows: diagonal of A, the rest of it, M
#define NCK 8
#define SCHED_FENCE() __builtin_amdgcn_sched_barrier(0)      // keep the 8 state tiles' column builds from being interleaved (VGPR pressure)
#define WAVE_FENCE() do { __builtin_amdgcn_fence(__ATOMIC_RELEASE, "wavefront"); __builtin_amdgcn_wave_barrier(); __builtin_amdgcn_fence(__ATOMIC_ACQUIRE, "wavefront"); } while (0)

struct Ckpt {
    float* s[NCK];             // [HV, DH, DV] fp32 or null
    int row[NCK];              // write the state after this many steps (a multiple of C), -1 unused
};

__device__ __forceinline__ unsigned short f2bf(float f)
{
    u32 u = __float_as_uint(f);
    return (unsigned short)((u + 0x7fffu + ((u >> 16) & 1u)) >> 16);
}

__device__ __forceinline__ float bf2f(u32 h) { return __uint_as_float(h << 16); }

// a lane offset the compiler cannot prove equal to another one: the state load, checkpoint and final store each rebuild their 64
// addresses from it instead of keeping 64 hoisted 64-bit addresses alive across the chunk loop (they spilled)
__device__ __forceinline__ int opaque(int x)
{
    asm volatile("" : "+v"(x));
    return x;
}

// q / k bits as stored -> f16 bits (from bf16: exact for |x| >= 6.1e-5, |x| < 65504)
__device__ __forceinline__ uint4 to_op4(uint4 x)
{
#if !KYO_QF
    const u32 e[4] = {x.x, x.y, x.z, x.w};
    u32 o[4];
#pragma unroll
    for (int j = 0; j < 4; j++)
        o[j] = (u32)__builtin_bit_cast(unsigned short, (_Float16)bf2f(e[j] & 0xffffu)) | ((u32)__builtin_bit_cast(unsigned short, (_Float16)bf2f(e[j] >> 16)) << 16);
    return make_uint4(o[0], o[1], o[2], o[3]);
#else
    return x;
#endif
}

// C-layout column (lane holds rows 2 i + hi of column lane & 15) -> the full 16-row column, the same on both half waves
// (v_permlanex16: lane i reads lane i of the other half, a VALU op)
__device__ __forceinline__ void column16(const float8& own, int hi, float (&col)[16])
{
#pragma unroll
    for (int i = 0; i < 8; i++) {
        const u32 u = __float_as_uint(own[i]);
        const float oth = __uint_as_float(__builtin_amdgcn_permlanex16(u, u, 0x76543210u, 0xfedcba98u, false, false));
        col[2 * i] = hi ? oth : own[i];
        col[2 * i + 1] = hi ? own[i] : oth;
    }
}

__device__ __forceinline__ half16 frag(const float (&x)[16])
{
    half16 b;
#pragma unroll
    for (int j = 0; j < 16; j++)
        b[j] = (_Float16)x[j];
    return b;
}

__device__ __forceinline__ half16 at(const _Float16* p) { return *reinterpret_cast<const half16*>(p); }
__device__ __forceinline__ float8 zero8() { return float8{0, 0, 0, 0, 0, 0, 0, 0}; }
__device__ __forceinline__ float8 mm(const half16& a, const half16& b) { return WMMA(a, b, zero8()); }

struct __align__(16) Stage {
    _Float16 k[C * LQ], q[QR * LQ], kt[DH * LT];
    _Float16 A[C * C], M[QR * C], D[CT][256];          // A under its diagonal tiles, M, the inverse of each diagonal tile of I + A: rows of 16 = A fragments
    float Ad[CT][256];                                 // the diagonal tiles of A
    unsigned short v[C * DV];                          // as stored
    float G[C], E[C], Dl[C], B[C];                     // G_t, e^{G_t}, e^{G_last - G_t}, beta_t
};

// the rows of one chunk a thread brings from global memory
struct Rows {
    float g[CT], b[CT];
    uint4 k[2 * NIP], q[NIQ], v[NIV];
    __device__ __forceinline__ void load(const unsigned short* qn, const unsigned short* kn, const unsigned short* vn, int vpitch, const float* gn, const float* bn,
                                         int t0, int T, int H, int HV, int hk, int hv, int th)
    {
        const int n = min(C, T - t0), row0 = t0 / KYO_NH;
#pragma unroll
        for (int p = 0; p < CT; p++) {
            const int r = p * 16 + (th & 15);
            const bool on = th < 32 && r < n;
            g[p] = on ? gn[(size_t)(t0 + r) * HV + hv] : 0.f;
            b[p] = on ? bn[(size_t)(t0 + r) * HV + hv] : 0.f;
        }
#pragma unroll
        for (int e = 0; e < 2 * NIP; e++) {
            const int x = th + (e >> 1) * NT, r = (x >> 4 << 1) + (e & 1), c8 = (x & 15) * 8;
            k[e] = r < n ? *reinterpret_cast<const uint4*>(kn + ((size_t)(t0 + r) * H + hk) * DH + c8) : make_uint4(0, 0, 0, 0);
        }
#pragma unroll
        for (int e = 0; e < NIQ; e++) {
            const int r = (th + e * NT) >> 4, c8 = ((th + e * NT) & 15) * 8;
            q[e] = r * KYO_NH + KYO_NH <= n ? *reinterpret_cast<const uint4*>(qn + ((size_t)(row0 + r) * H + hk) * DH + c8) : make_uint4(0, 0, 0, 0);
        }
#pragma unroll
        for (int e = 0; e < NIV; e++) {
            const int r = (th + e * NT) / (DV / 8), c8 = (th + e * NT) % (DV / 8) * 8;
            v[e] = r < n ? *reinterpret_cast<const uint4*>(vn + (size_t)(row0 + r / KYO_NH) * vpitch + (size_t)(hv * KYO_NH + r % KYO_NH) * DV + c8) : make_uint4(0, 0, 0, 0);
        }
    }
};

extern "C" __global__ void __launch_bounds__(NT) linattn_delta(
    const unsigned short* __restrict__ qn, const unsigned short* __restrict__ kn,    // [rows | T, H, DH]
    const unsigned short* __restrict__ v, int vpitch,                                 // row t, head hv at v + t vpitch + hv KYO_NH DV
    const float* __restrict__ g, const float* __restrict__ beta,                      // [T, HV] fp32
    float* __restrict__ state,                                                        // [HV, DH, DV] fp32, entry state in, final out
    out_t* __restrict__ o,                                                            // [rows, HV, DV]
    int T, int H, int HV, float scale, Ckpt ck)
{
    __shared__ Stage s;

    const int hv = blockIdx.x, w = threadIdx.x >> 5, hk = hv / (HV / H);

    float8 S[8];
    float* sp = state + (size_t)hv * DH * DV;
    const bool own = w < NW;                           // a state wave
    const int lo0 = opaque((threadIdx.x >> 4 & 1) * DV + (own ? w : 0) * 16 + (threadIdx.x & 15));
#pragma unroll
    for (int kt = 0; kt < 8; kt++)
#pragma unroll
        for (int i = 0; i < 8; i++)
            S[kt][i] = sp[lo0 + (kt * 16 + 2 * i) * DV];

    for (int t0 = 0; t0 < T; t0 += C) {
        const int n = min(C, T - t0), row0 = t0 / KYO_NH;
        const int th = opaque(threadIdx.x), hi = th >> 4 & 1, cn = th & 15, col = w * 16 + cn;      // opaque: the addresses of a chunk are not kept across chunks

        Rows in;
        in.load(qn, kn, v, vpitch, g, beta, t0, T, H, HV, hk, hv, th);
        __syncthreads();                               // nobody reads the chunk before any more

        // q / k rows and k transposed to LDS, the decay prefix (16-lane shuffle scans in wave 0) and beta
        if (w == 0) {
            float G[CT], last = 0.f;                   // inclusive prefix over the steps (padding steps add 0: no decay)
#pragma unroll
            for (int p = 0; p < CT; p++) {
                G[p] = in.g[p];
#pragma unroll
                for (int d = 1; d < 16; d <<= 1) {
                    const float y = __shfl_up(G[p], d, 16);
                    if (cn >= d) G[p] += y;
                }
                G[p] += last;
                last = __shfl(G[p], 15, 16);
            }
            if (!hi) {
#pragma unroll
                for (int p = 0; p < CT; p++) {
                    s.G[p * 16 + cn] = G[p];
                    s.E[p * 16 + cn] = expf(G[p]);
                    s.Dl[p * 16 + cn] = expf(last - G[p]);
                    s.B[p * 16 + cn] = in.b[p];
                }
            }
        }
#pragma unroll
        for (int x = 0; x < NIP; x++) {                // the same column of two steps in a row: one word of the transposed tile
            const int y = th + x * NT, r = y >> 4 << 1, c8 = (y & 15) * 8;
            if (r >= C) continue;
            const uint4 ka = to_op4(in.k[2 * x]), kb = to_op4(in.k[2 * x + 1]);
            *reinterpret_cast<uint4*>(&s.k[r * LQ + c8]) = ka;
            *reinterpret_cast<uint4*>(&s.k[(r + 1) * LQ + c8]) = kb;
            const u32 ea[4] = {ka.x, ka.y, ka.z, ka.w}, eb[4] = {kb.x, kb.y, kb.z, kb.w};
            u32* kt = reinterpret_cast<u32*>(s.kt);
#pragma unroll
            for (int j = 0; j < 4; j++) {
                kt[((c8 + 2 * j) * LT + r) >> 1] = (ea[j] & 0xffffu) | (eb[j] << 16);
                kt[((c8 + 2 * j + 1) * LT + r) >> 1] = (ea[j] >> 16) | (eb[j] & 0xffff0000u);
            }
        }
#pragma unroll
        for (int x = 0; x < NIQ; x++) {
            const int r = (th + x * NT) >> 4, c8 = ((th + x * NT) & 15) * 8;
            if (r < QR) *reinterpret_cast<uint4*>(&s.q[r * LQ + c8]) = to_op4(in.q[x]);
        }
#pragma unroll
        for (int x = 0; x < NIV; x++)
            if ((th + x * NT) * 8 < C * DV) *reinterpret_cast<uint4*>(&s.v[(th + x * NT) * 8]) = in.v[x];
        __syncthreads();

        // the products of the chunk's own rows, dealt to the waves: diagonal tiles of A (first, their wave inverts them below), the tiles under them, M
        for (int j = GW; j >= 0 && j < NG; j += GN) {
            int pr = j, pc = j;
            const bool isM = j >= NG - CT;
            if (isM) pr = 0, pc = j - (NG - CT);
            else if (j >= CT) {
                pr = 1, pc = j - CT;
                while (pc >= pr) pc -= pr, pr++;
            }
            const _Float16* ar = (isM ? s.q : s.k) + (pr * 16 + cn) * LQ;
            const _Float16* br = s.k + (pc * 16 + cn) * LQ;
            float8 gm = zero8();
#pragma unroll
            for (int kt = 0; kt < 8; kt++)
                gm += mm(at(ar + kt * 16), at(br + kt * 16));
            const int gc = pc * 16 + cn;
#pragma unroll
            for (int i = 0; i < 8; i++) {
                const int r = 2 * i + hi, x = pr * 16 + r, gr = isM ? x * KYO_NH + KYO_NH - 1 : x;
                const float d = gm[i] * expf(s.G[gr] - s.G[gc]);
                if (isM) s.M[x * C + gc] = (_Float16)(gr >= gc ? scale * d : 0.f);
                else if (j < CT) s.Ad[j][r * 16 + cn] = r > cn ? s.B[gr] * d : 0.f;
                else s.A[x * C + gc] = (_Float16)(s.B[gr] * d);
            }
        }
        for (int p = GW; p >= 0 && p < CT; p += GN) {
            WAVE_FENCE();
            float tc[16];                              // column cn of (I + A_pp)^-1, forward substitution
#pragma unroll
            for (int i = 0; i < 16; i++) {
                float x = i == cn ? 1.f : 0.f;
#pragma unroll
                for (int m = 0; m < i; m++)
                    x -= s.Ad[p][i * 16 + m] * tc[m];
                tc[i] = x;
            }
            if (!hi) {
#pragma unroll
                for (int i = 0; i < 16; i++)
                    s.D[p][i * 16 + cn] = (_Float16)tc[i];
            }
        }

        // K S0 and Q S0 for this wave's 16 value columns
        float8 ks[CT], qs = zero8();
#pragma unroll
        for (int p = 0; p < CT; p++) ks[p] = zero8();
#pragma unroll
        for (int kt = 0; kt < (own ? 8 : 0); kt++) {
            float cv[16];
            column16(S[kt], hi, cv);
            const half16 b = frag(cv);
#pragma unroll
            for (int p = 0; p < CT; p++) ks[p] += mm(at(&s.k[(p * 16 + cn) * LQ + kt * 16]), b);
            qs += mm(at(&s.q[cn * LQ + kt * 16]), b);
            SCHED_FENCE();
        }
        __syncthreads();
        if (!own) continue;                            // every barrier of a chunk is behind it

        // U tile by tile
        half16 ub[CT], db[CT];                         // U and diag(e^{G_last - G}) U as operands
#pragma unroll
        for (int p = 0; p < CT; p++) {
            float8 z;
#pragma unroll
            for (int i = 0; i < 8; i++) {
                const int r = p * 16 + 2 * i + hi;
                z[i] = s.B[r] * (VAL(s.v[r * DV + col]) - s.E[r] * ks[p][i]);
            }
#pragma unroll
            for (int q = 0; q < p; q++) z -= mm(at(&s.A[(p * 16 + cn) * C + q * 16]), ub[q]);
            float c[16];
            column16(z, hi, c);
            column16(mm(at(&s.D[p][cn * 16]), frag(c)), hi, c);
            ub[p] = frag(c);
#pragma unroll
            for (int j = 0; j < 16; j++) c[j] *= s.Dl[p * 16 + j];
            db[p] = frag(c);
        }
        float8 z = zero8();
#pragma unroll
        for (int q = 0; q < CT; q++) z += mm(at(&s.M[cn * C + q * 16]), ub[q]);
#pragma unroll
        for (int i = 0; i < 8; i++) {
            const int r = 2 * i + hi, x = r * KYO_NH + KYO_NH - 1;
            if (x < n) o[((size_t)(row0 + r) * HV + hv) * DV + col] = OUT(scale * s.E[x] * qs[i] + z[i]);
        }

        // S1 = e^{G_last} S0 + K^T diag(e^{G_last - G}) U
        const float dl = s.E[C - 1];
#pragma unroll
        for (int kt = 0; kt < 8; kt++) {
            float8 z = S[kt] * dl;
#pragma unroll
            for (int q = 0; q < CT; q++) z += mm(at(&s.kt[(kt * 16 + cn) * LT + q * 16]), db[q]);
            S[kt] = z;
            SCHED_FENCE();
        }
        float* cp = nullptr;                           // at most one checkpoint per chunk end (rows are distinct multiples of 64)
#pragma unroll
        for (int q = 0; q < NCK; q++)
            cp = ck.row[q] == t0 + C ? ck.s[q] : cp;
        if (cp) {
            cp += (size_t)hv * DH * DV;
            const int lo = opaque(hi * DV + col);
#pragma unroll
            for (int kt = 0; kt < 8; kt++)
#pragma unroll
                for (int i = 0; i < 8; i++)
                    cp[lo + (kt * 16 + 2 * i) * DV] = S[kt][i];
        }
    }
    if (!own) return;
    const int lo1 = opaque((threadIdx.x >> 4 & 1) * DV + w * 16 + (threadIdx.x & 15));
#pragma unroll
    for (int kt = 0; kt < 8; kt++)
#pragma unroll
        for (int i = 0; i < 8; i++)
            sp[lo1 + (kt * 16 + 2 * i) * DV] = S[kt][i];
}
