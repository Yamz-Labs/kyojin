// Hyper-connection prefill down projection (gfx11.5 WMMA f16, wave32), ported from the Kyojin V1 gr_g1 kernel
// (exllamav3/modules/gr_fn/gr_mix.hip, same author). dm = normed (R x HS*DD) . proj^T (proj = [down; inject], RANK + HS rows),
// epilogue: n < RANK -> t = silu(fp16(dm) / HS) (fp16), RANK <= n < RANK + HS -> post = 2 sigmoid(fp16(dm) / HS) (fp32).
// Shapes come from -D defines (one hsaco per shape). Original header follows.
// Gated-residual mix chain (prefill), hand-written for gfx11.5 WMMA f16 (wave32). Replaces
//   dm = normed @ proj^T (fp16 out), t = silu(dm/H), post = 2 sigmoid(dm/H)     -> kernel gr_g1
//   g = t @ up^T (fp16), mixed = rne16(mean_h sigmoid(g) * normed)               -> kernel gr_g2 (g never written)
// Reduction order = one fp32 WMMA 16x16x16 chain per output element over k = 0, 16, 32, ... in order (no split-K),
// the order of the rocBLAS Tensile kernel the baseline uses (MT128x128x32 MI16x16x16, GSU1). Independent of R.
// Fragment layout (gfx1151): A: lane l, elem r -> A[l & 15][r]; B: lane l, elem r -> B[r][l & 15]; C: lane l, reg r -> C[2r + (l >> 4)][l & 15]
// MEMORY SAFETY: every global address comes from the IX_* macros with row clamps (RCL, NCL); every global store is guarded by
// the *_OK macros. check_gr_bounds.py parses these macros and replays all accesses over R = 1..4096 (it must fail when a clamp or guard is mutated).
#include <hip/hip_runtime.h>
#include <stdint.h>

typedef _Float16 half_t;
typedef uint32_t v4u __attribute__((ext_vector_type(4)));   // native vector (the uint4 struct made the compiler park the load registers in scratch)
typedef _Float16 v16h __attribute__((ext_vector_type(16)));
typedef float v8f __attribute__((ext_vector_type(8)));

#if !defined(DD) || !defined(HS) || !defined(RANK)
#error "hc_down.hip needs -DDD=<stream width> -DHS=<streams> -DRANK=<down rank>"
#endif
#define K1 (HS * DD)  // normed row length; K1 % 128 == 0 (even number of 64-wide K stages)
#define NTOT (RANK + HS)  // proj rows = down rank + inject rows
#ifndef BM1
#define BM1 32        // WG tile rows
#endif
#ifndef BN1
#define BN1 128       // WG tile columns; must divide 128 (the baseline's stagger is keyed on the 128-column Tensile tile index)
#endif
#ifndef KST
#define KST 64        // K per pipeline stage
#endif
#ifndef NBUF
#define NBUF 2        // LDS buffers: 2 = double buffer, 1 = single buffer with two barriers per stage
#endif
#define STAGH 128     // stagger step in K halves (Tensile StaggerUStride 256 B): column tile t starts its K loop at K = t * STAGH (wraps)
#define NS1 (K1 / KST)
#define WM (BM1 / 32)          // waves along m (32 rows each); 8 waves per WG
#define WN (8 / WM)            // waves along n
#define WNS (BN1 / WN)         // columns per wave
#define NNI (WNS / 16)         // n tiles per wave
#define CPR (KST / 8)          // 16 B chunks per tile row per stage
#define LAN (BM1 * CPR / 256)  // A chunks per thread per stage
#define LBN (BN1 * CPR / 256)  // B chunks per thread per stage
#define KSTEPS (KST / 16)
static_assert(WNS >= 16 && WNS % 16 == 0, "a wave owns whole 16-column tiles: BN1 * BM1 >= 4096");
static_assert(LAN >= 1 && LAN <= 4 && LBN >= 1 && LBN <= 4, "the loaders move 1 to 4 chunks per thread and stage");
#define KCH(s_, t_) (((s_) + (t_) * (STAGH / KST)) % NS1)   // K stage processed at loop step s_ by column tile t_
#define LDK (KST + 8) // LDS row stride in halves (pad)
#define SA_ELEMS (BM1 * LDK)
#if HS > 16
#error "hc_down.hip carries the HS inject rows in one 16-column tile: HS <= 16"
#endif
#define NGX ((RANK + BN1 - 1) / BN1)                 // column tiles of the down rows; the inject rows ride in the last one
#define NEED_INJ_TILE ((RANK + HS) > NGX * BN1)      // the inject rows fall past the down tiles (RANK % BN1 == 0 and HS > 0, or the gap < HS)
#define CTILE_INJ ((RANK + HS - 1) / 128)            // the 128-column tile of the [down; inject] grid the inject rows were in (whatever BN1: same K order)
#define INJ_I0 (((CTILE_INJ) * (STAGH / KST)) % NS1) // its K start stage = the accumulation order the inject rows keep
#define SB_ELEMS ((BN1 + 16) * LDK)                  // B tile + 16 appended rows for the inject proj rows
#ifndef PF
#define PF 2          // global-load prefetch depth in stages (2 needs NBUF 2)
#endif
#define BM2S 128      // gr_g2s tile rows; tile columns = 4 streams x 32 d
#define KS2 32
#define NS2 (RANK / KS2)
#define LDK2 (KS2 + 8)
#define SA2_ELEMS (BM2S * LDK2)
#define SB2_ELEMS (128 * LDK2)
#define LD2_R(idx_) ((idx_) >> 2)
#define LD2_C(idx_) (((idx_) & 3) * 8)
#define LAI2(row_, col_) ((row_) * LDK2 + (col_))
#define UROW(row_, db_) ((((row_) >> 5) * DD) + (db_) * 32 + ((row_) & 31))   // up row of B-tile row: stream (row / 32), d = db * 32 + row % 32
#ifndef G2ABL
#define G2ABL 0
#endif
#define BM2 64
#define BD2 32

#define RCL(r_, R_) min((r_), (R_) - 1)
#define NCL(n_) min((n_), NTOT - 1)
#define IX_X(r_, k_) (((int64_t) (r_)) * K1 + (k_))          // normed (R, K1) / proj (NTOT, K1)
#define IX_W(n_, k_) (((int64_t) (n_)) * K1 + (k_))
#define IX_T(r_, n_) (((int64_t) (r_)) * RANK + (n_))        // t (R, RANK) / up (K1, RANK)
#define IX_U(n_, k_) (((int64_t) (n_)) * RANK + (k_))
#define IX_PO(r_, j_) (((int64_t) (r_)) * HS + (j_))         // post (R, HS)
#define IX_XP(r_, k_, p_) (((int64_t) (r_)) * (p_) + (k_))     // normed rows at token pitch p_ (gr_g1 reads a padded buffer)
#define IX_NGP(r_, h_, d_, p_) ((((int64_t) (r_)) * (p_)) + (h_) * DD + (d_))   // normed (R, p_ >= HS*DD) at token pitch p_
#define IX_NG(r_, h_, d_) ((((int64_t) (r_)) * HS + (h_)) * DD + (d_))   // normed (R*HS, DD)
#define IX_MX(r_, d_) (((int64_t) (r_)) * DD + (d_))         // mixed (R, DD)
#define IX_MXP(r_, d_, p_) (((int64_t) (r_)) * (p_) + (d_))   // mixed at row pitch p_ (gr_g2s may write a padded buffer)
#define LD_R(idx_) ((idx_) / CPR)                             // loader: tile row of 16 B chunk idx
#define LD_C(idx_) (((idx_) % CPR) * 8)                       // loader: first half of the chunk in the KST-wide k stage
#define LAI(row_, col_) ((row_) * LDK + (col_))
#define T_OK(row_, n_, R_) (((row_) < (R_)) && ((n_) < RANK))
#define PO_OK(row_, n_, R_) (((row_) < (R_)) && ((n_) >= RANK) && ((n_) < NTOT))
#define MX_OK(row_, R_) ((row_) < (R_))

__device__ __forceinline__ v8f wmma(v16h a, v16h b, v8f c) { return __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(a, b, c); }

__device__ __forceinline__ v16h ld16(const half_t* base, int64_t off)   // 16 halves = 32 B, 32 B aligned
{
    const uint4* p = (const uint4*) (base + off);
    uint4 x = p[0], y = p[1];
    typedef uint32_t v8u __attribute__((ext_vector_type(8)));
    v8u r = {x.x, x.y, x.z, x.w, y.x, y.y, y.z, y.w};
    return __builtin_bit_cast(v16h, r);
}
__device__ __forceinline__ v16h ldl16(const half_t* base, int off)      // from LDS
{
    return ld16(base, off);
}

// ---- elementwise parts (same formulas as torch silu / sigmoid on fp16 / fp32 and the Triton gr_gate kernel)
__device__ __forceinline__ half_t silu_div(float dmf) { _Float16 d4 = (_Float16) (dmf / (float) HS); float x = (float) d4; if (dmf == 0.0f) return (_Float16) 0.0f; /* torch returns +0 for an exact -0 input */ return (_Float16) (x / (1.0f + expf(-x))); }
__device__ __forceinline__ float post_f(float dmf) { return 2.0f * (1.0f / (1.0f + expf(-(dmf / (float) HS)))); }
#ifdef FUSE_NORM
// FUSE_NORM: X is the raw fp16 stream [R, HS, DD] (pitch XP = HS * DD) and the normed operand is built in the A load path:
// y = fp16((float) x * rs * (1 + n_w)) -- the fp32 expression order and the two roundings (fp32, then round-to-nearest-even fp16)
// of the portable_hc_norm_core nf store it replaces (bit-identical operands; DD % 8 == 0 for a chunk, DD % 16 == 0 for the 16-wide wrap load).
// the barrier keeps the fp32 product: clang otherwise folds the cast into v_fma_mixlo_f16, which rounds once
__device__ __forceinline__ _Float16 narrow(float y) { asm("" : "+v"(y)); return (_Float16) y; }
__device__ __forceinline__ v4u norm8(v4u raw, int64_t k, const float* __restrict__ nw, float rs)
{
    v4u out;
    const uint32_t* u = (const uint32_t*) &raw;
    uint32_t* o = (uint32_t*) &out;
    #pragma unroll
    for (int i = 0; i < 4; ++i)
    {
        float lo = ((float) __builtin_bit_cast(_Float16, (uint16_t) (u[i] & 0xffffu)) * rs) * nw[k + 2 * i];
        float hi = ((float) __builtin_bit_cast(_Float16, (uint16_t) (u[i] >> 16)) * rs) * nw[k + 2 * i + 1];
        o[i] = ((uint32_t) __builtin_bit_cast(uint16_t, narrow(lo))) | (((uint32_t) __builtin_bit_cast(uint16_t, narrow(hi))) << 16);
    }
    return out;
}
__device__ __forceinline__ v16h norm16(v16h raw, int64_t k, const float* __restrict__ nw, float rs)
{
    typedef uint32_t v8u __attribute__((ext_vector_type(8)));
    v8u u = __builtin_bit_cast(v8u, raw), o;
    #pragma unroll
    for (int i = 0; i < 8; ++i)
    {
        float lo = ((float) __builtin_bit_cast(_Float16, (uint16_t) (u[i] & 0xffffu)) * rs) * nw[k + 2 * i];
        float hi = ((float) __builtin_bit_cast(_Float16, (uint16_t) (u[i] >> 16)) * rs) * nw[k + 2 * i + 1];
        o[i] = ((uint32_t) __builtin_bit_cast(uint16_t, narrow(lo))) | (((uint32_t) __builtin_bit_cast(uint16_t, narrow(hi))) << 16);
    }
    return __builtin_bit_cast(v16h, o);
}
#endif
// G1: dm = normed (R x K1) . proj^T (NTOT x K1). WG 8 waves = 4 (rows 32 each) x 2 (NNI n tiles each); tile 128 x BN1; grid (ceil(RANK / BN1), ceil(R / 128)).
// The HS inject rows ride in the last column tile as a 16-column inject tile (one wave), so the normed rows are read
// ceil(RANK / BN1) times, not ceil((RANK + HS) / BN1) (Qwen4: 2 tiles instead of 3, the 3rd was 98 pct padding), in the
// K order the [down; inject] grid's inject tile had (bit-identical outputs).
extern "C" __global__ __launch_bounds__(256) void hc_down(const half_t* __restrict__ X, const half_t* __restrict__ W,
                                                         half_t* __restrict__ T, float* __restrict__ PO, int R, int XP,
                                                         const float* __restrict__ RS, const float* __restrict__ NW)
{
#ifndef FUSE_NORM
    (void) RS; (void) NW;
#endif
    __shared__ __attribute__((aligned(16))) half_t sA[NBUF][SA_ELEMS];
    __shared__ __attribute__((aligned(16))) half_t sB[NBUF][SB_ELEMS];
    const int tid = threadIdx.x, wv = tid >> 5, lane = tid & 31, ll = lane & 15, half = lane >> 4;
    const int wm = wv % WM, wn = wv / WM;
    const int m0 = blockIdx.y * BM1, n0 = blockIdx.x * BN1, ctile = n0 / 128;
#if NEED_INJ_TILE
    const bool has_inj = blockIdx.x == NGX - 1;                          // the inject columns live in this block
#else
    const bool has_inj = false;                                          // the down tiles' column range already holds them
#endif
    const int ob = (ctile * (STAGH / KST)) % NS1;                        // K start stage of this block's column tile
    const int s0 = (INJ_I0 - ob + NS1) % NS1;                            // loop step where the inject rows' K order starts

    v8f acc[2][NNI];
    #pragma unroll
    for (int mi = 0; mi < 2; ++mi)
        #pragma unroll
        for (int ni = 0; ni < NNI; ++ni)
            acc[mi][ni] = (v8f) {0, 0, 0, 0, 0, 0, 0, 0};
    v8f acc_i[2];                                                        // inject tile (16 columns, HS valid), wave wn == 0
    #pragma unroll
    for (int mi = 0; mi < 2; ++mi) acc_i[mi] = (v8f) {0, 0, 0, 0, 0, 0, 0, 0};

    // load registers are named scalars (arrays of them were spilled to scratch by the compiler in the PF 2 loop)
    v4u ra0, ra1, ra2, ra3, rb0, rb1, rb2, rb3, ri;
#if PF == 2
    v4u qa0, qa1, qa2, qa3, qb0, qb1, qb2, qb3, qi;
#endif
#ifdef FUSE_NORM
    #define LCH(RA_, RB_, i_, k0_) \
        if (LAN > (i_)) { const int idx = tid + 256 * (i_); const int rr_ = RCL(m0 + LD_R(idx), R); const int kq_ = (k0_) + LD_C(idx); \
            RA_##i_ = norm8(*(const v4u*) (X + IX_XP(rr_, kq_, XP)), (int64_t) kq_, NW, RS[(int64_t) rr_ * HS + kq_ / DD]); } \
        if (LBN > (i_)) { const int idx = tid + 256 * (i_); RB_##i_ = *(const v4u*) (W + IX_W(NCL(n0 + LD_R(idx)), (k0_) + LD_C(idx))); }
#else
    #define LCH(RA_, RB_, i_, k0_) \
        if (LAN > (i_)) { const int idx = tid + 256 * (i_); RA_##i_ = *(const v4u*) (X + IX_XP(RCL(m0 + LD_R(idx), R), (k0_) + LD_C(idx), XP)); } \
        if (LBN > (i_)) { const int idx = tid + 256 * (i_); RB_##i_ = *(const v4u*) (W + IX_W(NCL(n0 + LD_R(idx)), (k0_) + LD_C(idx))); }
#endif
    #define GLOADR(RA_, RB_, s_) do { const int kk_ = KCH((s_), ctile) * KST; \
        LCH(RA_, RB_, 0, kk_) LCH(RA_, RB_, 1, kk_) LCH(RA_, RB_, 2, kk_) LCH(RA_, RB_, 3, kk_) } while (0)
    #define SCH(RA_, RB_, i_, buf_) \
        if (LAN > (i_)) { const int idx = tid + 256 * (i_); *(v4u*) (&sA[buf_][LAI(LD_R(idx), LD_C(idx))]) = RA_##i_; } \
        if (LBN > (i_)) { const int idx = tid + 256 * (i_); *(v4u*) (&sB[buf_][LAI(LD_R(idx), LD_C(idx))]) = RB_##i_; }
    #define LSTORER(RA_, RB_, buf_) do { SCH(RA_, RB_, 0, buf_) SCH(RA_, RB_, 1, buf_) SCH(RA_, RB_, 2, buf_) SCH(RA_, RB_, 3, buf_) } while (0)
    #define LCHJ(RJ_, k0_) if (has_inj && tid < 16 * CPR) { \
        RJ_ = *(const v4u*) (W + IX_W(NCL(RANK + tid / CPR), (k0_) + (tid % CPR) * 8)); }
    #define SCHJ(RJ_, buf_) if (has_inj && tid < 16 * CPR) { \
        *(v4u*) (&sB[buf_][LAI(BN1 + tid / CPR, (tid % CPR) * 8)]) = RJ_; }
    #define COMPUTE(cur_, st_) do { \
        _Pragma("unroll") for (int ks = 0; ks < KSTEPS; ++ks) { \
            v16h a[2]; \
            _Pragma("unroll") for (int mi = 0; mi < 2; ++mi) a[mi] = ldl16(sA[cur_], LAI(32 * wm + 16 * mi + ll, 16 * ks)); \
            _Pragma("unroll") for (int ni = 0; ni < NNI; ++ni) { \
                if (n0 + WNS * wn + 16 * ni < NTOT) {       /* wave-uniform: tile entirely past the last proj row */ \
                    v16h b = ldl16(sB[cur_], LAI(WNS * wn + 16 * ni + ll, 16 * ks)); \
                    _Pragma("unroll") for (int mi = 0; mi < 2; ++mi) acc[mi][ni] = wmma(a[mi], b, acc[mi][ni]); } } \
            if (has_inj && wn == 0 && (st_) >= s0) { \
                v16h bi = ldl16(sB[cur_], LAI(BN1 + ll, 16 * ks)); \
                _Pragma("unroll") for (int mi = 0; mi < 2; ++mi) acc_i[mi] = wmma(a[mi], bi, acc_i[mi]); } } } while (0)

#if PF == 2
    // two stages of global loads in flight; NS1 is even
    GLOADR(ra, rb, 0);
    GLOADR(qa, qb, 1);
    LCHJ(ri, KCH(0, ctile) * KST);
    LCHJ(qi, KCH(1, ctile) * KST);
    LSTORER(ra, rb, 0);
    SCHJ(ri, 0);
    __syncthreads();
    for (int s = 0; s < NS1; s += 2)
    {
        if (s + 2 < NS1) { GLOADR(ra, rb, s + 2); LCHJ(ri, KCH(s + 2, ctile) * KST); }
        COMPUTE(0, s);
        LSTORER(qa, qb, 1);
        SCHJ(qi, 1);
        __syncthreads();
        if (s + 3 < NS1) { GLOADR(qa, qb, s + 3); LCHJ(qi, KCH(s + 3, ctile) * KST); }
        COMPUTE(1, s + 1);
        if (s + 2 < NS1) { LSTORER(ra, rb, 0); SCHJ(ri, 0); }
        __syncthreads();
    }
#else
    GLOADR(ra, rb, 0);
    LCHJ(ri, KCH(0, ctile) * KST);
    LSTORER(ra, rb, 0);
    SCHJ(ri, 0);
    __syncthreads();
    for (int s = 0; s < NS1; ++s)
    {
        const int cur = NBUF == 2 ? (s & 1) : 0;
        if (s + 1 < NS1) { GLOADR(ra, rb, s + 1); LCHJ(ri, KCH(s + 1, ctile) * KST); }
        COMPUTE(cur, s);
#if NBUF == 2
        if (s + 1 < NS1) { LSTORER(ra, rb, cur ^ 1); SCHJ(ri, cur ^ 1); }
        __syncthreads();
#else
        __syncthreads();
        if (s + 1 < NS1) { LSTORER(ra, rb, 0); SCHJ(ri, 0); }
        __syncthreads();
#endif
    }
#endif
#if NEED_INJ_TILE
    // the inject rows keep the K order of the [down; inject] tile they came from: loop steps < s0 arrive after the loop
    if (has_inj && wn == 0 && s0 > 0)
    {
        for (int w = 0; w < s0; ++w)
        {
            const int k0 = ((ob + w) % NS1) * KST;
            #pragma unroll
            for (int ks = 0; ks < KSTEPS; ++ks)
            {
                v16h a2[2];
                #pragma unroll
                for (int mi = 0; mi < 2; ++mi)
                {
                    const int row = m0 + 32 * wm + 16 * mi + ll;
#ifdef FUSE_NORM
                    a2[mi] = norm16(ld16(X, IX_XP(RCL(row, R), k0 + 16 * ks, XP)), (int64_t) (k0 + 16 * ks), NW,
                                    RS[(int64_t) RCL(row, R) * HS + (k0 + 16 * ks) / DD]);
#else
                    a2[mi] = ld16(X, IX_XP(RCL(row, R), k0 + 16 * ks, XP));
#endif
                }
                v16h bi = ld16(W, IX_W(NCL(RANK + ll), k0 + 16 * ks));
                #pragma unroll
                for (int mi = 0; mi < 2; ++mi) acc_i[mi] = wmma(a2[mi], bi, acc_i[mi]);
            }
        }
    }
    // epilogue of the inject tile: column ll < HS -> post = 2 sigmoid(fp16(dm) / H)
    if (has_inj && wn == 0)
    {
        #pragma unroll
        for (int mi = 0; mi < 2; ++mi)
            #pragma unroll
            for (int r = 0; r < 8; ++r)
            {
                const int row = m0 + 32 * wm + 16 * mi + 2 * r + half;
                if (ll < HS && row < R) PO[IX_PO(row, ll)] = post_f((float) (_Float16) acc_i[mi][r]);
            }
    }
#endif
    // epilogue: dm = fp16(acc); n < RANK -> t = silu(dm / H); RANK <= n < NTOT -> post = 2 sigmoid(dm / H)
    #pragma unroll
    for (int mi = 0; mi < 2; ++mi)
        #pragma unroll
        for (int ni = 0; ni < NNI; ++ni)
        {
            const int n = n0 + WNS * wn + 16 * ni + ll;
            if (n0 + WNS * wn + 16 * ni < NTOT)
                #pragma unroll
                for (int r = 0; r < 8; ++r)
                {
                    const int row = m0 + 32 * wm + 16 * mi + 2 * r + half;
                    const float dmf = (float) (_Float16) acc[mi][ni][r];
                    if (T_OK(row, n, R)) T[IX_T(row, n)] = silu_div(dmf);
#if NEED_INJ_TILE
                    /* the inject rows are written by the appended 16-column tile */ (void) dmf;
#else
                    if (PO_OK(row, n, R)) PO[IX_PO(row, n - RANK)] = post_f(dmf);
#endif
                }
        }
}

// ---- G2: g = t (R x RANK) . up^T (K1 x RANK), gate in the epilogue. WG 8 waves = 4 (16 rows each) x 2 (16 d each); each wave owns
