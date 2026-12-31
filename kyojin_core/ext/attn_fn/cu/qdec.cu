// Quantized-KV flash-decoding split kernel (sm_80+): tensor-core QK^T / PV straight from packed bit-plane words.
// Same launch contract as triton_paged._paged_attn_decode_split_kernel for QCK>0 and QCV>0 (partials feed the
// existing combine kernel). Compile-time config through -D macros, see qdec_cuda.py.
//
// Per warp: slabs of 16 tokens. S^T (16 tokens x 8 rows) = Kdeq (A, from smem words, dequantized into the mma
// fragment layout) x q^T (B). P^T is transposed in registers (movmatrix) into the B fragment of O^T = V^T x P^T,
// whose A fragment is dequantized from V words the same way. Warps are independent (no block barriers in the loop);
// data arrives through a per-warp cp.async ring of ST slabs.
#ifndef KYOJIN_QDEC_COMMON_CUH
#include "qdec_common.cuh"
#endif

#ifndef TQHM
#define TQHM 0         // TurboQuant pool of kv/tq_static.py: head-major [B*NKV, cap, words] + scales [B*NKV, cap], keys [S, T0) from the device
#endif                 // length (sink SINKN, window WIN), no causal mask, row blocks of RB rows on grid x (q rotated by the caller)
#if TQHM
#define RTOT (QLEN * GROUP)
#define ROWS (RTOT < RB ? RTOT : RB)
#define NRB ((RTOT + RB - 1) / RB)
#else
#define ROWS (QLEN * GROUP)
#endif
#define NT ((ROWS + 7) / 8)
#if TQHM
#define KROW(row) (((long long)bh * capr + (row)) * KCHW)
#define VROW(row) (((long long)bh * capr + (row)) * VCHW)
#define SCI(tok) (tok)
#else
#define KROW(row) ((row) * (GPT * KB) + kvh * KCHW)
#define VROW(row) ((row) * (GPT * VB) + kvh * VCHW)
#define SCI(tok) ((tok) * 2 + (kvh & 1))
#endif
#define KSTRW (KCHW + ((KCHW % 8 == 4) ? 0 : 4))
#define VSTRW (VCHW + ((VCHW % 8 == 4) ? 0 : 4))
#define KDATA_B (16 * KSTRW * 4)
#define VDATA_B (16 * VSTRW * 4)
#define SC_B (((16 * G * 2) + 15) / 16 * 16)
#define STAGE_B (KDATA_B + VDATA_B + 2 * SC_B)
#define NSL (HD / 16)
#ifndef FASTDQ
#define FASTDQ 1
#endif
#if TQ && !FASTDQ
#error "TQ needs the FASTDQ unpack"
#endif

// dynamic smem layout: [Qs fp16 NT*8 x QSTR][ring: NW x ST x STAGE_B]   (epilogue reuses the ring for the cross-warp merge)

__device__ __forceinline__ void cp_sc(void* dst, const void* src, bool pred, u64 pol)
{
    int sz = pred ? (G * 2) : 0;
#if L2HINT
    if (G * 2 == 16) asm volatile("cp.async.cg.shared.global.L2::cache_hint [%0], [%1], 16, %2, %3;" :: "r"(smem_u32(dst)), "l"(src), "r"(sz), "l"(pol));
    else             asm volatile("cp.async.ca.shared.global.L2::cache_hint [%0], [%1], 8, %2, %3;" :: "r"(smem_u32(dst)), "l"(src), "r"(sz), "l"(pol));
#else
    if (G * 2 == 16) asm volatile("cp.async.cg.shared.global [%0], [%1], 16, %2;" :: "r"(smem_u32(dst)), "l"(src), "r"(sz));
    else             asm volatile("cp.async.ca.shared.global [%0], [%1], 8, %2;" :: "r"(smem_u32(dst)), "l"(src), "r"(sz));
#endif
}

#if FASTDQ
// Fast bit-plane dequant: every lane owns the dims {j, j+8} (+16u) of a 16-dim block as one f16x2 pair, so each plane
// field pair is one PRMT (two words) or one shift, plus one LOP3 into the 0x6400 mantissa magic. The planes are summed
// exactly in fp16 (small integers times powers of two), which gives bit-identical values to the generic path.
// K contraction order inside a 16-dim block is permuted to match (q is permuted the same way in the prologue).
__device__ __forceinline__ u32 prmt(u32 a, u32 b, u32 s) { u32 d; asm("prmt.b32 %0, %1, %2, %3;" : "=r"(d) : "r"(a), "r"(b), "r"(s)); return d; }
__device__ __forceinline__ u32 magic_mask(u32 x, u32 m) { return hsub2((x & m) | QDEC_FP16_MAGIC2, QDEC_FP16_MAGIC2); }
__device__ __forceinline__ u32 bytesel(int b) { return (u32)b | ((u32)(4 + b) << 8); }

// TurboQuant: packed raw pair (1024 + raw in each half) -> half2 (codebook[raw] * scale); the codebook sits in smem as fp16 bits
template<int B> __device__ __forceinline__ u32 lut2(u32 x, u32 s2, const u32* cb)
{
    (void)s2;
    return qdec_tq_lut_pair<B>(x, cb);       // the per-vector scale is folded into the scores (K) / the probabilities (V)
}

struct DqK { u32 sel8, sh4, sh2, sel2[2], sh1, mu8, mu4, mu2; };
template<int B> __device__ __forceinline__ DqK make_dqk(int t)
{
    DqK c;
    c.sel8 = bytesel(t); c.sh4 = 4 * t; c.sh2 = 2 * t; c.sel2[0] = 0u | (1u << 8); c.sel2[1] = 2u | (3u << 8); c.sh1 = t;
    c.mu8 = pow2h2(B & 7); c.mu4 = pow2h2(B & 3); c.mu2 = pow2h2(B & 1);
    return c;
}
// K pair register: dims (16U + 8S + t, 16U + 8S + t + 4) of one token row (kr = row words of this 32-dim group). The pair stays
// inside the 8-dim half (slots 0-7 / 8-15) of the mma k range it belongs to: permuting k inside a half is bit-neutral on
// the tensor core (tested), so the scores stay bit-identical to the plain dim order
template<int B, int U, int S> __device__ __forceinline__ u32 kdq(const u32* kr, const DqK& c, u32 sc, const u32* cb)
{
    u32 x = TQ ? QDEC_FP16_MAGIC2 : negbias2<B>();     // TQ: 1024 + raw in both halves, the low 10 bits are the codebook index
    if constexpr (B & 1) { u32 y = (kr[B & ~1] >> (c.sh1 + 16 * U + 8 * S)) & 0x11u; x = hfma2(magic_mask(y * 0x1001u, 0x00010001u), QDEC_FP16_ONE2, x); }
    if constexpr (B & 2) { u32 w = kr[(B & ~3) + U] >> c.sh2; x = hfma2(magic_mask(prmt(w, w, c.sel2[S]), 0x00030003u), c.mu2, x); }
    if constexpr (B & 4) { x = hfma2(magic_mask(kr[(B & ~7) + 2 * U + S] >> c.sh4, 0x000F000Fu), c.mu4, x); }
    if constexpr (B & 8) { x = hfma2(magic_mask(prmt(kr[4 * U + 2 * S], kr[4 * U + 2 * S + 1], c.sel8), 0x00FF00FFu), c.mu8, x); }
    if (TQ) return lut2<B>(x, sc, cb);
    return hfma2(x, sc, hmul2(sc, QDEC_FP16_HALF2));
}

struct DqV { u32 sel8, sel4, sel2[2], sel1[2][2], m8, m4, m2, m1, mu8, mu4, mu2, mu1; int gq; };
template<int B> __device__ __forceinline__ DqV make_dqv(int g)
{
    DqV c;
    c.gq = g >> 2;
    c.sel8 = bytesel(g & 3); c.sel4 = bytesel(g >> 1);
    #pragma unroll
    for (int rh = 0; rh < 2; rh++) {
        c.sel2[rh] = bytesel(2 * rh + (g >> 2));
        #pragma unroll
        for (int il = 0; il < 2; il++) c.sel1[il][rh] = bytesel(2 * il + rh);
    }
    c.m8 = 0x00FF00FFu; c.m4 = (g & 1) ? 0x00F000F0u : 0x000F000Fu;
    c.m2 = (u32)(3 << (2 * (g & 3))) * 0x10001u; c.m1 = (u32)(1 << g) * 0x10001u;
    c.mu8 = pow2h2(B & 7); c.mu4 = pow2h2((B & 3) - 4 * (g & 1));
    c.mu2 = pow2h2((B & 1) - 2 * (g & 3)); c.mu1 = pow2h2(-g);
    return c;
}
// V pair register: dim 16 il + g + 8 rh of two tokens (wA, wB = their row words of this 32-dim group)
template<int B, int IL, int RH> __device__ __forceinline__ u32 vdq(const u32* wA, const u32* wB, const DqV& c, u32 sc, const u32* cb)
{
    u32 x = TQ ? QDEC_FP16_MAGIC2 : negbias2<B>();
    if constexpr (B & 1) { const int o = B & ~1; x = hfma2(magic_mask(prmt(wA[o], wB[o], c.sel1[IL][RH]), c.m1), c.mu1, x); }
    if constexpr (B & 2) { const int o = (B & ~3) + IL; x = hfma2(magic_mask(prmt(wA[o], wB[o], c.sel2[RH]), c.m2), c.mu2, x); }
    if constexpr (B & 4) { const int o = (B & ~7) + 2 * IL + RH; x = hfma2(magic_mask(prmt(wA[o], wB[o], c.sel4), c.m4), c.mu4, x); }
    if constexpr (B & 8) { const int o = 4 * IL + 2 * RH; x = hfma2(magic_mask(prmt(wA[o + c.gq], wB[o + c.gq], c.sel8), c.m8), c.mu8, x); }
    if (TQ) return lut2<B>(x, sc, cb);
    return hfma2(x, sc, hmul2(sc, QDEC_FP16_HALF2));
}
#endif
extern "C" __global__ void __launch_bounds__(NTHREADS, 1)
qdec_split(
    const u16* __restrict__ q, const u32* __restrict__ k_cache, const u32* __restrict__ v_cache,
    const int* __restrict__ block_table, const int* __restrict__ cache_seqlens, u16* out_unused,
    float* __restrict__ partial_o, float* __restrict__ partial_ml,
    const u16* __restrict__ k_scales, const u16* __restrict__ v_scales, const u16* __restrict__ h32,
    int split_len, int num_pages_per_seq, int num_splits, const long long* __restrict__ sess,
    const u16* __restrict__ cbk, const u16* __restrict__ cbv)
{
    __shared__ __align__(16) u32 cbk_s[TQ ? (1 << (2 * KB)) : 1];
    __shared__ __align__(16) u32 cbv_s[TQ ? (1 << (2 * VB)) : 1];
    __shared__ __align__(16) u16 hraw[TQ ? 8 : 1024];      // H32 rotation matrix of the q prologue (fp16 bits, staged by cp.async)
    extern __shared__ __align__(16) unsigned char smem[];
    u16* Qs = (u16*)smem;
#if TQ
    constexpr int QRAW_B = 0;
#else
    constexpr int QRAW_B = ((NT * 8 * HD * 2 + 15) / 16) * 16;     // the q rows as loaded (fp16), rotated into Qs by the prologue
#endif
    u16* qraw = (u16*)(smem + ((NT * 8 * QSTR * 2 + 15) / 16) * 16);
    unsigned char* ring = smem + ((NT * 8 * QSTR * 2 + 15) / 16) * 16 + QRAW_B;

    const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5;
    const int g = lane >> 2, t = lane & 3;
    const int pid = blockIdx.x, split = blockIdx.y;
    if (split >= num_splits) return;
#if TQHM
    const int bh = pid / NRB, rb = pid % NRB;
    const int batch = bh / NKV, kvh = bh % NKV;
    const long long capr = (long long)num_pages_per_seq * PAGE;
    const int Ld = cache_seqlens[0];                   // tokens incl. the QLEN query rows
    const int klo = min(SINKN, Ld);
    const int T0 = WIN > 0 ? max(klo, Ld - WIN - QLEN + 1) : Ld;
    const int s16 = klo & ~15;                         // slabs start on 16-token boundaries (aligned scale fetch), keys < klo masked
    int per = (T0 - s16 + num_splits - 1) / num_splits;
    per = (per + 15) & ~15;
    const int n_start = s16 + split * per;
    const int n_end = min(n_start + per, T0);
    const int total_k = T0;
#else
    const int batch = pid / NKV, kvh = pid % NKV;
    if (sess) {                                          // N sessions: elements from the four bases to this one's own store
        const long long* at = sess + (long long)batch * 4;
        k_cache += at[0]; k_scales += at[1]; v_cache += at[2]; v_scales += at[3];
    }

    const int total_k = cache_seqlens[batch] + QLEN;   // kv_append_len == q_len (cache already holds the new tokens)
    const int n_start = split * split_len;
    const int n_end = min(n_start + split_len, total_k);
#endif

#if !TQ
    // The q rows and the H32 matrix are requested first (one group), then the first K/V slabs: the prologue below waits for the
    // q group only, and its latency-bound rotation overlaps the K/V fetch.
    for (int c = tid; c < 1024 / 8; c += NTHREADS) cp16(hraw + c * 8, h32 + c * 8, true);
    if ((((size_t)q) & 15) == 0) {
        for (int c = tid; c < ROWS * (HD / 8); c += NTHREADS) {
            int r = c / (HD / 8), d8 = c % (HD / 8);
            cp16(qraw + r * HD + d8 * 8, q + ((size_t)((batch * QLEN + r % QLEN) * NQH + kvh * GROUP + r / QLEN)) * HD + d8 * 8, true);
        }
    } else {                                  // q is a view at an odd offset: plain loads
        for (int c = tid; c < ROWS * HD; c += NTHREADS) {
            int r = c / HD, d = c % HD;
            qraw[c] = q[((size_t)((batch * QLEN + r % QLEN) * NQH + kvh * GROUP + r / QLEN)) * HD + d];
        }
    }
    asm volatile("cp.async.commit_group;");
#endif
    float m[NT][2], l[NT][2], qabs[NT][2];
    bool rvalid[NT][2];
    #pragma unroll
    for (int j = 0; j < NT; j++)
        #pragma unroll
        for (int e = 0; e < 2; e++) {
            int r = 8 * j + 2 * t + e;
            m[j][e] = -INFINITY; l[j][e] = 0.f;
#if TQHM
            rvalid[j][e] = r < ROWS && rb * RB + r < RTOT;
#else
            rvalid[j][e] = r < ROWS;
#endif
            qabs[j][e] = (float)(total_k - QLEN + (r % QLEN));
        }
    float O[NSL][NT][4];
    #pragma unroll
    for (int i = 0; i < NSL; i++)
        #pragma unroll
        for (int j = 0; j < NT; j++) { O[i][j][0] = O[i][j][1] = O[i][j][2] = O[i][j][3] = 0.f; }

    unsigned char* wring = ring + (size_t)warp * ST * STAGE_B;
#if L2HINT
    const u64 pol_f = pol_first(), pol_l = pol_last();
#else
    const u64 pol_f = 0, pol_l = 0;
#endif
    const int nslabs = (n_end > n_start) ? (n_end - n_start + 15) / 16 : 0;
    const int my_n = (nslabs > warp) ? (nslabs - warp + NW - 1) / NW : 0;

    auto ld_phys = [&](int it) -> int {         // block-table entry of slab `it` (read one iteration ahead: its latency hides behind the compute)
        int n0 = n_start + (warp + it * NW) * 16;
#if TQHM
        return n0 / PAGE;                       // one sequence per pool: identity pages
#else
        return (it < my_n) ? block_table[batch * num_pages_per_seq + n0 / PAGE] : 0;
#endif
    };
    auto fill = [&](int it, int phys_in) {
        unsigned char* st = wring + (it % ST) * STAGE_B;
        u32* ksm = (u32*)st; u32* vsm = (u32*)(st + KDATA_B);
        u16* ksc = (u16*)(st + KDATA_B + VDATA_B); u16* vsc = (u16*)(st + KDATA_B + VDATA_B + SC_B);
        if (it < my_n) {
            int n0 = n_start + (warp + it * NW) * 16;
            int page = n0 / PAGE;
            long long phys = phys_in;
            long long row0 = phys * PAGE + (n0 - page * PAGE);
            #pragma unroll
            for (int c = lane; c < 16 * (KCHW / 4); c += 32) {
                int tk = c / (KCHW / 4), pt = c % (KCHW / 4);
                #if L2HINT
                cp16h(ksm + tk * KSTRW + pt * 4, k_cache + KROW(row0 + tk) + pt * 4, n0 + tk < n_end, pol_f);
#else
                cp16(ksm + tk * KSTRW + pt * 4, k_cache + KROW(row0 + tk) + pt * 4, n0 + tk < n_end);
#endif
            }
            #pragma unroll
            for (int c = lane; c < 16 * (VCHW / 4); c += 32) {
                int tk = c / (VCHW / 4), pt = c % (VCHW / 4);
                #if L2HINT
                cp16h(vsm + tk * VSTRW + pt * 4, v_cache + VROW(row0 + tk) + pt * 4, n0 + tk < n_end, pol_f);
#else
                cp16(vsm + tk * VSTRW + pt * 4, v_cache + VROW(row0 + tk) + pt * 4, n0 + tk < n_end);
#endif
            }
#if TQHM
            // one fp16 per token of this head, 16 contiguous tokens = two 16-byte chunks per tensor (n0 is a multiple of 16, cap of 256)
            if (lane < 2)      cp16h(ksc + lane * 8, k_scales + (long long)bh * capr + n0 + lane * 8, n0 < n_end, pol_l);
            else if (lane < 4) cp16h(vsc + (lane - 2) * 8, v_scales + (long long)bh * capr + n0 + (lane - 2) * 8, n0 < n_end, pol_l);
#elif TQ
            // one fp16 per (token, kv head): fetch the 4-byte word holding it (NKV is even), the pair's parity picks the half
            if (lane < 16) cp4h(ksc + lane * 2, k_scales + (row0 + lane) * NKV + (kvh & ~1), n0 + lane < n_end, pol_l);
            else           cp4h(vsc + (lane - 16) * 2, v_scales + (row0 + lane - 16) * NKV + (kvh & ~1), n0 + lane - 16 < n_end, pol_l);
#else
            if (lane < 16) cp_sc(ksc + lane * G, k_scales + (row0 + lane) * GPT + kvh * G, n0 + lane < n_end, pol_l);
            else           cp_sc(vsc + (lane - 16) * G, v_scales + (row0 + lane - 16) * GPT + kvh * G, n0 + lane - 16 < n_end, pol_l);
#endif
        }
        asm volatile("cp.async.commit_group;");
    };

    #pragma unroll
    for (int s = 0; s < ST - 1; s++) fill(s, ld_phys(s));
    int ph_cur = ld_phys(ST - 1);

    // ---- q rows -> rotated (h32) fp16 in smem
    if (TQ) {                                            // q arrives already rotated: plain copy (K dim order permuted like below)
        for (int i = tid; i < (1 << (2 * KB)); i += NTHREADS) cbk_s[i] = qdec_tq_pair_pack<KB>(cbk, i);
        for (int i = tid; i < (1 << (2 * VB)); i += NTHREADS) cbv_s[i] = qdec_tq_pair_pack<VB>(cbv, i);
        for (int idx = tid; idx < NT * 8 * HD; idx += NTHREADS) {
            int r = idx / HD, d = idx % HD;
            u16 x = 0;
#if TQHM
            const int rg = rb * RB + r;
            if (r < ROWS && rg < RTOT) x = q[((size_t)((batch * QLEN + rg % QLEN) * NQH + kvh * GROUP + rg / QLEN)) * HD + d];
#else
            if (r < ROWS) x = q[((size_t)((batch * QLEN + r % QLEN) * NQH + kvh * GROUP + r / QLEN)) * HD + d];
#endif
            Qs[r * QSTR + ((d & ~15) | (d & 8) | ((d & 3) << 1) | ((d >> 2) & 1))] = x;
        }
        __syncthreads();
    } else {
        asm volatile("cp.async.wait_group %0;" :: "n"(ST - 1));
        __syncthreads();
        // QU independent outputs per thread (NTHREADS is a multiple of 32, so they share the column c): the 32-term sums keep
        // their order, the QU dependent chains run side by side
        constexpr int QU = 4;
        for (int base = tid; base < NT * 8 * HD; base += QU * NTHREADS) {
            const u16* qp[QU];
            float acc[QU];
            #pragma unroll
            for (int u = 0; u < QU; u++) {
                int idx = base + u * NTHREADS;
                int r = idx / HD, d = idx % HD;
                acc[u] = 0.f;
                qp[u] = (idx < NT * 8 * HD && r < ROWS) ? qraw + r * HD + (d >> 5) * 32 : nullptr;
            }
            const int c = base & 31;
            #pragma unroll
            for (int k = 0; k < QDEC_H32_DIM; k++) {
                const float hv = h2f(hraw[k * QDEC_H32_DIM + c]);
                #pragma unroll
                for (int u = 0; u < QU; u++)
                    if (qp[u]) acc[u] += h2f(qp[u][k]) * hv;
            }
            #pragma unroll
            for (int u = 0; u < QU; u++) {
                int idx = base + u * NTHREADS;
                if (idx < NT * 8 * HD) {
                    int r = idx / HD, d = idx % HD;
                    u32 hh = pack_h2(acc[u], 0.f) & 0xFFFFu;
#if FASTDQ
                    Qs[r * QSTR + ((d & ~15) | (d & 8) | ((d & 3) << 1) | ((d >> 2) & 1))] = (u16)hh;
#else
                    Qs[r * QSTR + d] = (u16)hh;
#endif
                }
            }
        }
        __syncthreads();
    }


#if FASTDQ
    const DqK dk = make_dqk<KB>(t);
    const DqV dv = make_dqv<VB>(g);
#endif
    const float sl = SCALE * LOG2E;
    for (int it = 0; it < my_n; it++) {
        __syncwarp();
        const int ph_next = ld_phys(it + ST);
        fill(it + ST - 1, ph_cur);
        ph_cur = ph_next;
        asm volatile("cp.async.wait_group %0;" :: "n"(ST - 1));
        __syncwarp();
        unsigned char* st = wring + (it % ST) * STAGE_B;
        const u32* ksm = (const u32*)st; const u32* vsm = (const u32*)(st + KDATA_B);
        const u16* ksc = (const u16*)(st + KDATA_B + VDATA_B); const u16* vsc = (const u16*)(st + KDATA_B + VDATA_B + SC_B);
        const int n0 = n_start + (warp + it * NW) * 16;

        // ---- S^T = Kdeq x q^T
        float S[NT][4];
        #pragma unroll
        for (int j = 0; j < NT; j++) { S[j][0] = S[j][1] = S[j][2] = S[j][3] = 0.f; }
        const u32* kr0 = ksm + g * KSTRW;
        const u32* kr1 = ksm + (g + 8) * KSTRW;
#if FASTDQ
        #pragma unroll
        for (int gi = 0; gi < G; gi++) {
            u32 sc0 = TQ ? 0u : scale2<KB>(ksc[g * G + gi], ksc[g * G + gi]);
            u32 sc1 = TQ ? 0u : scale2<KB>(ksc[(g + 8) * G + gi], ksc[(g + 8) * G + gi]);
            #pragma unroll
            for (int h = 0; h < 2; h++) {
                int ks = gi * 2 + h;
                u32 a0, a1, a2, a3;
                if (h == 0) {
                    a0 = kdq<KB, 0, 0>(kr0 + gi * KB, dk, sc0, cbk_s); a1 = kdq<KB, 0, 0>(kr1 + gi * KB, dk, sc1, cbk_s);
                    a2 = kdq<KB, 0, 1>(kr0 + gi * KB, dk, sc0, cbk_s); a3 = kdq<KB, 0, 1>(kr1 + gi * KB, dk, sc1, cbk_s);
                } else {
                    a0 = kdq<KB, 1, 0>(kr0 + gi * KB, dk, sc0, cbk_s); a1 = kdq<KB, 1, 0>(kr1 + gi * KB, dk, sc1, cbk_s);
                    a2 = kdq<KB, 1, 1>(kr0 + gi * KB, dk, sc0, cbk_s); a3 = kdq<KB, 1, 1>(kr1 + gi * KB, dk, sc1, cbk_s);
                }
                #pragma unroll
                for (int j = 0; j < NT; j++) {
                    const u16* qp = Qs + (8 * j + g) * QSTR + 16 * ks + 2 * t;
                    u32 b0 = *(const u32*)qp, b1 = *(const u32*)(qp + 8);
                    mma16816(S[j], a0, a1, a2, a3, b0, b1);
                }
            }
        }
#else
        #pragma unroll
        for (int gi = 0; gi < G; gi++) {
            u32 sc0 = scale2<KB>(ksc[g * G + gi], ksc[g * G + gi]);
            u32 sc1 = scale2<KB>(ksc[(g + 8) * G + gi], ksc[(g + 8) * G + gi]);
            #pragma unroll
            for (int h = 0; h < 2; h++) {
                int p0 = 16 * h + 2 * t, p1 = p0 + 8, ks = gi * 2 + h;
                u32 a0 = dequant2<KB>(raw_pair<KB>(kr0 + gi * KB, p0), sc0);
                u32 a1 = dequant2<KB>(raw_pair<KB>(kr1 + gi * KB, p0), sc1);
                u32 a2 = dequant2<KB>(raw_pair<KB>(kr0 + gi * KB, p1), sc0);
                u32 a3 = dequant2<KB>(raw_pair<KB>(kr1 + gi * KB, p1), sc1);
                #pragma unroll
                for (int j = 0; j < NT; j++) {
                    const u16* qp = Qs + (8 * j + g) * QSTR + 16 * ks + 2 * t;
                    u32 b0 = *(const u32*)qp, b1 = *(const u32*)(qp + 8);
                    mma16816(S[j], a0, a1, a2, a3, b0, b1);
                }
            }
        }

#endif

        // ---- online softmax (log2 domain), rows 2t / 2t+1 of every n-tile
        u32 plo[NT], phi[NT];
#if TQ
        const float kf0 = h2f(ksc[SCI(g)]) * sl, kf1 = h2f(ksc[SCI(g + 8)]) * sl;
        const float vf0 = h2f(vsc[SCI(g)]), vf1 = h2f(vsc[SCI(g + 8)]);
#endif
        #pragma unroll
        for (int j = 0; j < NT; j++) {
            float s[4]; bool ok[4];
            #pragma unroll
            for (int e = 0; e < 4; e++) {
                int tk = n0 + g + ((e >> 1) << 3);
                int ri = e & 1;
#if TQHM
                ok[e] = rvalid[j][ri] && tk < n_end && tk >= klo;
#else
                ok[e] = rvalid[j][ri] && tk < n_end && tk >= KEY_LO && (!CAUSAL || (float)tk <= qabs[j][ri]);
#endif
#if TQ
                s[e] = ok[e] ? S[j][e] * ((e >> 1) ? kf1 : kf0) : -INFINITY;
#else
                s[e] = ok[e] ? S[j][e] * sl : -INFINITY;
#endif
            }
            float alpha[2];
            #pragma unroll
            for (int ri = 0; ri < 2; ri++) {
                float mx = fmaxf(s[ri], s[2 + ri]);
                mx = fmaxf(mx, qdec_shfl_xor_f32(mx, 4));
                mx = fmaxf(mx, qdec_shfl_xor_f32(mx, 8));
                mx = fmaxf(mx, qdec_shfl_xor_f32(mx, 16));
                float mn = fmaxf(m[j][ri], mx);
                float me = (mn == -INFINITY) ? 0.f : mn;
                alpha[ri] = (m[j][ri] == -INFINITY) ? 0.f : qdec_exp2f(m[j][ri] - me);
                float p0 = ok[ri] ? qdec_exp2f(s[ri] - me) : 0.f;
                float p1 = ok[2 + ri] ? qdec_exp2f(s[2 + ri] - me) : 0.f;
                s[ri] = p0; s[2 + ri] = p1;
                l[j][ri] = l[j][ri] * alpha[ri] + p0 + p1;
                m[j][ri] = mn;
            }
            #pragma unroll
            for (int i = 0; i < NSL; i++) {
                O[i][j][0] *= alpha[0]; O[i][j][1] *= alpha[1]; O[i][j][2] *= alpha[0]; O[i][j][3] *= alpha[1];
            }
#if TQ
            s[0] *= vf0; s[1] *= vf0; s[2] *= vf1; s[3] *= vf1;       // V scale rides on P (token g / g+8 of this lane's rows)
#endif
            plo[j] = movtrans(pack_h2(s[0], s[1]));
            phi[j] = movtrans(pack_h2(s[2], s[3]));
        }


        // ---- O^T += Vdeq^T x P^T ; tokens 2t, 2t+1, 2t+8, 2t+9 of the slab
        const u32* vA = vsm + (2 * t) * VSTRW;
        const u32* vB = vsm + (2 * t + 1) * VSTRW;
        const u32* vC = vsm + (2 * t + 8) * VSTRW;
        const u32* vD = vsm + (2 * t + 9) * VSTRW;
#if FASTDQ
        #pragma unroll
        for (int gi = 0; gi < G; gi++) {
            u32 sAB = TQ ? ((u32)vsc[SCI(2 * t)] | ((u32)vsc[SCI(2 * t + 1)] << 16)) : scale2<VB>(vsc[(2 * t) * G + gi], vsc[(2 * t + 1) * G + gi]);
            u32 sCD = TQ ? ((u32)vsc[SCI(2 * t + 8)] | ((u32)vsc[SCI(2 * t + 9)] << 16)) : scale2<VB>(vsc[(2 * t + 8) * G + gi], vsc[(2 * t + 9) * G + gi]);
            const u32 *pA = vA + gi * VB, *pB = vB + gi * VB, *pC = vC + gi * VB, *pD = vD + gi * VB;
            u32 a0, a1, a2, a3;
            a0 = vdq<VB, 0, 0>(pA, pB, dv, sAB, cbv_s); a1 = vdq<VB, 0, 1>(pA, pB, dv, sAB, cbv_s);
            a2 = vdq<VB, 0, 0>(pC, pD, dv, sCD, cbv_s); a3 = vdq<VB, 0, 1>(pC, pD, dv, sCD, cbv_s);
            #pragma unroll
            for (int j = 0; j < NT; j++) mma16816(O[gi * 2][j], a0, a1, a2, a3, plo[j], phi[j]);
            a0 = vdq<VB, 1, 0>(pA, pB, dv, sAB, cbv_s); a1 = vdq<VB, 1, 1>(pA, pB, dv, sAB, cbv_s);
            a2 = vdq<VB, 1, 0>(pC, pD, dv, sCD, cbv_s); a3 = vdq<VB, 1, 1>(pC, pD, dv, sCD, cbv_s);
            #pragma unroll
            for (int j = 0; j < NT; j++) mma16816(O[gi * 2 + 1][j], a0, a1, a2, a3, plo[j], phi[j]);
        }
#else
        #pragma unroll
        for (int gi = 0; gi < G; gi++) {
            u32 sAB = scale2<VB>(vsc[(2 * t) * G + gi], vsc[(2 * t + 1) * G + gi]);
            u32 sCD = scale2<VB>(vsc[(2 * t + 8) * G + gi], vsc[(2 * t + 9) * G + gi]);
            #pragma unroll
            for (int h = 0; h < 2; h++) {
                int p1 = 16 * h + g, p2 = p1 + 8, i = gi * 2 + h;
                u32 a0 = dequant2<VB>(raw_one<VB>(vA + gi * VB, p1) | (raw_one<VB>(vB + gi * VB, p1) << 16), sAB);
                u32 a1 = dequant2<VB>(raw_one<VB>(vA + gi * VB, p2) | (raw_one<VB>(vB + gi * VB, p2) << 16), sAB);
                u32 a2 = dequant2<VB>(raw_one<VB>(vC + gi * VB, p1) | (raw_one<VB>(vD + gi * VB, p1) << 16), sCD);
                u32 a3 = dequant2<VB>(raw_one<VB>(vC + gi * VB, p2) | (raw_one<VB>(vD + gi * VB, p2) << 16), sCD);
                #pragma unroll
                for (int j = 0; j < NT; j++) mma16816(O[i][j], a0, a1, a2, a3, plo[j], phi[j]);
            }
        }
#endif
    }

    // ---- row sums across the 8 token lanes
    #pragma unroll
    for (int j = 0; j < NT; j++)
        #pragma unroll
        for (int ri = 0; ri < 2; ri++) {
            float v = l[j][ri];
            v += qdec_shfl_xor_f32(v, 4);
            v += qdec_shfl_xor_f32(v, 8);
            v += qdec_shfl_xor_f32(v, 16);
            l[j][ri] = v;
        }

    // ---- merge warps through smem (ring is free: drain async copies first)
    asm volatile("cp.async.wait_all;");
    __syncthreads();
    float* Osm = (float*)ring;                          // [NW][NT*8][HD]
    float* Msm = Osm + NW * NT * 8 * HD;                // [NW][NT*8]
    float* Lsm = Msm + NW * NT * 8;
    #pragma unroll
    for (int j = 0; j < NT; j++) {
        #pragma unroll
        for (int i = 0; i < NSL; i++) {
            float* ob = Osm + ((size_t)warp * NT * 8 + 8 * j) * HD;
            ob[(2 * t) * HD + 16 * i + g] = O[i][j][0];
            ob[(2 * t + 1) * HD + 16 * i + g] = O[i][j][1];
            ob[(2 * t) * HD + 16 * i + g + 8] = O[i][j][2];
            ob[(2 * t + 1) * HD + 16 * i + g + 8] = O[i][j][3];
        }
        if (g == 0) {
            #pragma unroll
            for (int ri = 0; ri < 2; ri++) {
                Msm[warp * NT * 8 + 8 * j + 2 * t + ri] = m[j][ri];
                Lsm[warp * NT * 8 + 8 * j + 2 * t + ri] = l[j][ri];
            }
        }
    }
    __syncthreads();

#if TQHM
    // partials straight into the TurboQuant merge layout (backends/tq_triton.attn_tq_ext): [B*NKV, RTOT, P = split_len, HD], m in log2 units
    for (int idx = tid; idx < ROWS * HD; idx += NTHREADS) {
        const int r = idx / HD, d = idx % HD, rg = rb * RB + r;
        if (rg >= RTOT) continue;
        float M = -INFINITY, v = 0.f;
        #pragma unroll
        for (int w = 0; w < NW; w++) M = fmaxf(M, Msm[w * NT * 8 + r]);
        const float Ms = (M == -INFINITY) ? 0.f : M;
        float L = 0.f;
        #pragma unroll
        for (int w = 0; w < NW; w++) {
            const float mw = Msm[w * NT * 8 + r];
            const float f = (mw == -INFINITY) ? 0.f : exp2f(mw - Ms);
            v += Osm[((size_t)w * NT * 8 + r) * HD + d] * f;
            L += Lsm[w * NT * 8 + r] * f;
        }
        const size_t po = ((size_t)bh * RTOT + rg) * split_len + split;
        partial_o[po * HD + d] = v;
        if (d == 0) { partial_ml[po * 2] = M; partial_ml[po * 2 + 1] = L; }
    }
    return;
#endif
    const size_t pbase = (size_t)(pid * num_splits + split);
    float* po = partial_o + pbase * BLOCK_ROWS * HD_PAD;
    float* pml = partial_ml + pbase * BLOCK_ROWS * 2;
    for (int idx = tid; idx < BLOCK_ROWS * HD_PAD; idx += NTHREADS) {
        int r = idx / HD_PAD, d = idx % HD_PAD;
        float v = 0.f;
        if (r < NT * 8 && d < HD) {
            float M = -INFINITY;
            #pragma unroll
            for (int w = 0; w < NW; w++) M = fmaxf(M, Msm[w * NT * 8 + r]);
            float Ms = (M == -INFINITY) ? 0.f : M;
            #pragma unroll
            for (int w = 0; w < NW; w++) {
                float mw = Msm[w * NT * 8 + r];
                float f = (mw == -INFINITY) ? 0.f : exp2f(mw - Ms);
                v += Osm[((size_t)w * NT * 8 + r) * HD + d] * f;
            }
        }
        po[idx] = v;
    }
    for (int r = tid; r < BLOCK_ROWS; r += NTHREADS) {
        float M = -INFINITY, L = 0.f;
        if (r < NT * 8) {
            #pragma unroll
            for (int w = 0; w < NW; w++) M = fmaxf(M, Msm[w * NT * 8 + r]);
            float Ms = (M == -INFINITY) ? 0.f : M;
            #pragma unroll
            for (int w = 0; w < NW; w++) {
                float mw = Msm[w * NT * 8 + r];
                L += (mw == -INFINITY) ? 0.f : Lsm[w * NT * 8 + r] * exp2f(mw - Ms);
            }
        }
        pml[r * 2] = (M == -INFINITY) ? M : M * QDEC_LN2;   // back to natural-log units for the combine kernel
        pml[r * 2 + 1] = L;
    }
}
