// Grouped routed experts for PREFILL (many rows) on gfx1151: expert-grouped GEMM on the WMMA units, weights dequantised straight from the stored bytes
// (FMT 0 = GGUF NVFP4 type 40, FMT 1 = Q8_0, FMT 2 = ModelOpt NVFP4: nibbles [E, N, K/2] + e4m3 scales [E, N, K/16]) into fp16 LDS tiles, activations fp16, fp32 accumulation. Rows are the (token, slot) pairs sorted by expert and padded to TM-row tiles
// by the host plan (tile_expert[tile], rowmap[tile * TM + r] = pair index or -1).
// Design after the grouped expert-GEMM tiling of the Loom Inkling-2-Mini programs (row tiles per expert, gate and up weights of the same hidden unit staged
// together so SwiGLU is fused in the epilogue, fp16 operands): loom-fun/unsloth-Inkling-2-Mini-loom, Apache-2.0 (NOTICE: tiling idea only, kernels written here).
//   gate_up : grid (FF / (BNW / 2), tiles): tile TM rows x BNW / 2 hidden units (gate + up rows of the same units in each wave's columns), situ epilogue
//             from registers -> h [tile*TM + r, FF] fp16
//   down    : grid (D / BNW, tiles): tile TM rows x BNW outputs, epilogue y * s_dn[e] * router weight -> Y [pair, D] fp32 (host sums the K slots in slot order)
#include <hip/hip_runtime.h>
#include <hip/hip_fp16.h>
#include <stdint.h>

typedef _Float16 half16 __attribute__((ext_vector_type(16)));
typedef float float8 __attribute__((ext_vector_type(8)));
typedef unsigned int u32;

#ifndef NBUF_N
#define NBUF_N 1     // 1: single-buffered stage (half the LDS, one more barrier): more blocks per WGP
#endif
#ifndef LDS_PAD     // default: unpadded LDS rows with XOR-swizzled 16-byte chunks (lds_at); -DLDS_PAD = the former padded rows (LDK 72)
#define LDS_SWZ
#endif
#ifndef LDK_H
#ifdef LDS_SWZ
#define LDK_H 64
#else
#define LDK_H 72
#endif
#endif
// weight rows per block tile (BNW, template): 64 (wave tile 32 x 32) or 128 (wave tile 32 x 64: 8 WMMAs per 6 fragment reads, twice the WMMAs per staged
// x tile and per barrier); per-kernel default and kill switch at pf_bnw()
static constexpr int NBUF = NBUF_N;
// sizes (ext/build.SIZED_LIBS): row width, expert width, picks per row. The values here only serve a build nobody gave sizes to.
#ifndef SZ_D
#define SZ_D 1024
#define SZ_FF 512
#define SZ_K 8
#endif
static constexpr int D = SZ_D, FF = SZ_FF, K = SZ_K;
static constexpr int KS = 64, LDK = LDK_H;               // KS: columns per stage (one NVFP4 block, two Q8_0 blocks). LDK: padded LDS row (halves)
static_assert(D % KS == 0 && FF % KS == 0, "whole stages per row");
static constexpr float NV_FIN = 4194304.0f;                              // 2^22

__device__ __forceinline__ float8 wmma(half16 a, half16 b, float8 c) { return __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(a, b, c); }

__device__ __forceinline__ float sc_of(u32 s) { return (float)__builtin_bit_cast(_Float16, (unsigned short)((s & 0x7f) << 7)) * NV_FIN; }   // ue4m3 scale
__device__ __forceinline__ float e2m1(u32 n) { return (float)__builtin_bit_cast(_Float16, (unsigned short)(((n & 7) << 9) | ((n & 8) << 12))); }  // value * 2^-14

// 16 weights of one NVFP4 group (8 bytes w0, w1; scale byte s) -> 16 fp16 into dst (row of the LDS tile)
typedef _Float16 half2v __attribute__((ext_vector_type(2)));
typedef float float2v __attribute__((ext_vector_type(2)));
__device__ __forceinline__ u32 pk2(float a, float b) { return __builtin_bit_cast(u32, __builtin_convertvector(float2v{a, b}, half2v)); }   // RN pair conversion

// h holds two e2m1 values spread to fp16 bit patterns (value * 2^-14): x 2^10, then x scale * 2^12 (both exact in fp16)
__device__ __forceinline__ u32 scale2(u32 h, half2v k1, half2v k2)
{
    half2v v = __builtin_bit_cast(half2v, h);
    return __builtin_bit_cast(u32, (half2v)((v * k1) * k2));
}
#ifndef DEQ_OLD
// packed dequant: e2m1 nibbles are spread to fp16 bit patterns (value * 2^-14) with integer ops on two lanes at once, then two v_pk_mul_f16
// (x 2^10, then x scale * 2^12): every product is exact in fp16 (4-bit mantissa), result bit-identical to the scalar path.
__device__ __forceinline__ u32 spread_lo(u32 p) { return ((p << 9) & 0x0E000E00u) | ((p << 12) & 0x80008000u); }
__device__ __forceinline__ u32 spread_hi(u32 p) { return ((p << 5) & 0x0E000E00u) | ((p << 8) & 0x80008000u); }
__device__ __forceinline__ void dec_nv16(u32 w0, u32 w1, u32 s, _Float16* dst, _Float16* dst8)
{
    float sc = (float)__builtin_bit_cast(_Float16, (unsigned short)((s & 0x7f) << 7)) * 4096.0f;
    _Float16 sh = (_Float16)sc;
    half2v k1 = {(_Float16)1024.0f, (_Float16)1024.0f}, k2 = {sh, sh};
    u32 p[4] = {__builtin_amdgcn_perm(0u, w0, 0x0c010c00u), __builtin_amdgcn_perm(0u, w0, 0x0c030c02u),
                __builtin_amdgcn_perm(0u, w1, 0x0c010c00u), __builtin_amdgcn_perm(0u, w1, 0x0c030c02u)};
    u32 lo[4], hi[4];
    #pragma unroll
    for (int j = 0; j < 4; j++) { lo[j] = scale2(spread_lo(p[j]), k1, k2); hi[j] = scale2(spread_hi(p[j]), k1, k2); }
    *reinterpret_cast<uint4*>(dst) = make_uint4(lo[0], lo[1], lo[2], lo[3]);
    *reinterpret_cast<uint4*>(dst8) = make_uint4(hi[0], hi[1], hi[2], hi[3]);
}
#else
__device__ __forceinline__ void dec_nv16(u32 w0, u32 w1, u32 s, _Float16* dst, _Float16* dst8)
{
    float sc = sc_of(s);
    u32 lo[4], hi[4];                       // dst[0..7] = low nibbles of the 8 bytes, dst[8..15] = high nibbles: two 16-byte LDS stores instead of 16 x 2 bytes
    #pragma unroll
    for (int j = 0; j < 4; j++) {
        u32 wa = j < 2 ? w0 : w1;           // bytes 2j, 2j + 1 of the 8
        u32 b0 = (wa >> (16 * (j & 1))) & 0xff, b1 = (wa >> (16 * (j & 1) + 8)) & 0xff;
        lo[j] = pk2(e2m1(b0 & 15) * sc, e2m1(b1 & 15) * sc);
        hi[j] = pk2(e2m1(b0 >> 4) * sc, e2m1(b1 >> 4) * sc);
    }
    *reinterpret_cast<uint4*>(dst) = make_uint4(lo[0], lo[1], lo[2], lo[3]);
    *reinterpret_cast<uint4*>(dst8) = make_uint4(hi[0], hi[1], hi[2], hi[3]);
}

#endif

// ModelOpt NVFP4 group: byte j holds values 2j (low nibble) and 2j + 1 (high nibble), scale = e4m3fn byte (positive). Same exact fp16 products as dec_nv16.
// Bytes (2i, 2i + 1) go to the two 16-bit lanes, so one packed spread gives the low nibbles (values 4i, 4i + 2) and one the high nibbles (4i + 1, 4i + 3);
// a byte perm per output pair restores (4i, 4i + 1), (4i + 2, 4i + 3): the dec_nv16 op count plus 8 perms
#if !defined(DEQ_MO_OLD) && !defined(DEQ_OLD)
__device__ __forceinline__ void dec_mo16(u32 w0, u32 w1, u32 s, _Float16* dst, _Float16* dst8)
{
    float sc = (float)__builtin_bit_cast(_Float16, (unsigned short)((s & 0x7f) << 7)) * 4096.0f;
    _Float16 sh = (_Float16)sc;
    half2v k1 = {(_Float16)1024.0f, (_Float16)1024.0f}, k2 = {sh, sh};
    u32 p[4] = {__builtin_amdgcn_perm(0u, w0, 0x0c010c00u), __builtin_amdgcn_perm(0u, w0, 0x0c030c02u),
                __builtin_amdgcn_perm(0u, w1, 0x0c010c00u), __builtin_amdgcn_perm(0u, w1, 0x0c030c02u)};
    u32 o[8];
    #pragma unroll
    for (int j = 0; j < 4; j++) {
        u32 lo = scale2(spread_lo(p[j]), k1, k2), hi = scale2(spread_hi(p[j]), k1, k2);
        o[2 * j] = __builtin_amdgcn_perm(hi, lo, 0x05040100u);           // (lo.h0, hi.h0) = values 4j, 4j + 1
        o[2 * j + 1] = __builtin_amdgcn_perm(hi, lo, 0x07060302u);       // (lo.h1, hi.h1) = values 4j + 2, 4j + 3
    }
    *reinterpret_cast<uint4*>(dst) = make_uint4(o[0], o[1], o[2], o[3]);
    *reinterpret_cast<uint4*>(dst8) = make_uint4(o[4], o[5], o[6], o[7]);
}
#else
__device__ __forceinline__ void dec_mo16(u32 w0, u32 w1, u32 s, _Float16* dst, _Float16* dst8)
{
    float sc = (float)__builtin_bit_cast(_Float16, (unsigned short)((s & 0x7f) << 7)) * 4096.0f;
    _Float16 sh = (_Float16)sc;
    half2v k1 = {(_Float16)1024.0f, (_Float16)1024.0f}, k2 = {sh, sh};
    u32 o[8];
    #pragma unroll
    for (int j = 0; j < 8; j++) {
        u32 q = __builtin_amdgcn_perm(0u, j < 4 ? w0 : w1, 0x0c000c00u | (u32)(j & 3) | ((u32)(j & 3) << 16));   // byte j in both halves
        u32 h = ((q << 9) & 0x00000E00u) | ((q << 12) & 0x00008000u) | ((q << 5) & 0x0E000000u) | ((q << 8) & 0x80000000u);
        o[j] = scale2(h, k1, k2);
    }
    *reinterpret_cast<uint4*>(dst) = make_uint4(o[0], o[1], o[2], o[3]);
    *reinterpret_cast<uint4*>(dst8) = make_uint4(o[4], o[5], o[6], o[7]);
}
#endif

// table dequant (-DDEQ_PK = the packed spread above everywhere): the fp16 of an e2m1 magnitude m (0..7) times 2^8 has a zero low byte and its high byte
// is entry m of an 8-byte table, so one v_perm_b32 looks up 4 values at once (selectors = the 4 magnitude nibbles of a word), one v_and_or adds their
// signs, one v_perm per output pair places the bytes, one v_pk_mul by the fp16 bits of the e4m3 scale (= scale * 2^-8) finishes: products are exact
// (5 significant bits, >= 2^-10), so bit-identical to the packed path at ~2.2 instead of ~3.5 VALU per weight (the two paths share the SIMD with the WMMAs)
static constexpr u32 LUT_LO = 0x5E5C5800u, LUT_HI = 0x66646260u;   // m 0..3: 0, 0.5, 1, 1.5 (x 256); m 4..7: 2, 3, 4, 6 (x 256)
__device__ __forceinline__ u32 lut_lo(u32 w) { return __builtin_amdgcn_perm(LUT_HI, LUT_LO, w & 0x07070707u) | ((w << 4) & 0x80808080u); }   // low nibbles
__device__ __forceinline__ u32 lut_hi(u32 w) { return __builtin_amdgcn_perm(LUT_HI, LUT_LO, (w >> 4) & 0x07070707u) | (w & 0x80808080u); }  // high nibbles
__device__ __forceinline__ u32 lut_mul(u32 hb, u32 sel, half2v k) { return __builtin_bit_cast(u32, (half2v)(__builtin_bit_cast(half2v, __builtin_amdgcn_perm(0u, hb, sel)) * k)); }
__device__ __forceinline__ half2v lut_k(u32 s) { u32 kb = (s & 0x7f) << 7; return __builtin_bit_cast(half2v, kb | (kb << 16)); }
// GGUF NVFP4: dst = low nibbles of bytes 0..7, dst8 = high nibbles
__device__ __forceinline__ void dec_nv16_lut(u32 w0, u32 w1, u32 s, _Float16* dst, _Float16* dst8)
{
    const half2v k = lut_k(s);
    const u32 a = lut_lo(w0), b = lut_lo(w1), c = lut_hi(w0), d = lut_hi(w1);
    *reinterpret_cast<uint4*>(dst) = make_uint4(lut_mul(a, 0x010c000cu, k), lut_mul(a, 0x030c020cu, k), lut_mul(b, 0x010c000cu, k), lut_mul(b, 0x030c020cu, k));
    *reinterpret_cast<uint4*>(dst8) = make_uint4(lut_mul(c, 0x010c000cu, k), lut_mul(c, 0x030c020cu, k), lut_mul(d, 0x010c000cu, k), lut_mul(d, 0x030c020cu, k));
}
// ModelOpt NVFP4: byte j = values 2j (low nibble), 2j + 1 (high nibble); pair m of a word = (low byte m, high byte m)
__device__ __forceinline__ u32 lut_mul2(u32 lo, u32 hi, u32 sel, half2v k) { return __builtin_bit_cast(u32, (half2v)(__builtin_bit_cast(half2v, __builtin_amdgcn_perm(hi, lo, sel)) * k)); }
__device__ __forceinline__ void dec_mo16_lut(u32 w0, u32 w1, u32 s, _Float16* dst, _Float16* dst8)
{
    const half2v k = lut_k(s);
    const u32 a = lut_lo(w0), c = lut_hi(w0), b = lut_lo(w1), d = lut_hi(w1);
    *reinterpret_cast<uint4*>(dst) = make_uint4(lut_mul2(a, c, 0x040c000cu, k), lut_mul2(a, c, 0x050c010cu, k), lut_mul2(a, c, 0x060c020cu, k), lut_mul2(a, c, 0x070c030cu, k));
    *reinterpret_cast<uint4*>(dst8) = make_uint4(lut_mul2(b, d, 0x040c000cu, k), lut_mul2(b, d, 0x050c010cu, k), lut_mul2(b, d, 0x060c020cu, k), lut_mul2(b, d, 0x070c030cu, k));
}
#if defined(DEQ_PK) || defined(DEQ_OLD)
static constexpr bool LUT_ON = false;
#else
static constexpr bool LUT_ON = true;
#endif

// stage one K-step (64) of `NR` weight rows: row r -> byte pointer rowp(r); NVFP4: 4 groups per row, Q8_0: 2 blocks per row
template <bool Q8>
__device__ __forceinline__ void stage_w(const uint8_t* rowp, int kstep, int sub, _Float16* dst)
{
    if (!Q8) {   // sub = group 0..3 of the 64-value block (36 bytes)
        const u32* b = reinterpret_cast<const u32*>(rowp + (size_t)kstep * 36);
        dec_nv16(b[1 + 2 * sub], b[2 + 2 * sub], (b[0] >> (8 * sub)) & 0xff, dst + sub * 16, dst + sub * 16 + 8);
    } else {     // sub = 0..3: block (sub >> 1) of the two 32-blocks, half (sub & 1) of its 32 values
        const uint8_t* blk = rowp + (size_t)(kstep * 2 + (sub >> 1)) * 34;
        float d = (float)__builtin_bit_cast(_Float16, *reinterpret_cast<const unsigned short*>(blk));
        const unsigned short* q = reinterpret_cast<const unsigned short*>(blk + 2 + 16 * (sub & 1));
        #pragma unroll
        for (int i = 0; i < 8; i++) {
            unsigned short v = q[i];
            dst[(sub >> 1) * 32 + (sub & 1) * 16 + 2 * i] = (_Float16)(d * (float)(int8_t)(v & 0xff));
            dst[(sub >> 1) * 32 + (sub & 1) * 16 + 2 * i + 1] = (_Float16)(d * (float)(int8_t)(v >> 8));
        }
    }
}

// ------------------------------------------------------------------------------------------------------------------ pipelined tile stages
// 128 threads = 4 waves; wave (wm = w & 1, wn = w >> 1) owns 32 rows x BNW / 2 weight rows of the 64 x BNW tile: 2 x NSUB WMMAs per 2 + NSUB fragment reads.
// A stage = x tile [64 rows x 64 k] fp16 + weight tile [BNW weight rows x 64 k] fp16 in LDS. Raw bytes of stage ks + 1 are loaded into registers before the WMMAs of stage ks and
// dequantised into the other LDS buffer after them: one barrier per stage.
// LDS tile address of 16-byte chunk c (8 halves) of row r. LDS_SWZ: unpadded rows (LDK 64) with the chunk XOR-swizzled by r & 7 (conflict-free
// fragment reads, 24 KB per stage instead of 27: 5 blocks per WGP); else padded rows (LDK 72)
#ifdef LDS_SWZ
static_assert(LDK_H == 64, "LDS_SWZ needs LDK_H 64");
__device__ __forceinline__ int lds_at(int r, int c) { return r * LDK + ((c ^ (r & 7)) << 3); }
#else
__device__ __forceinline__ int lds_at(int r, int c) { return r * LDK + (c << 3); }
#endif
// WMMA operand: halves 16 kk .. 16 kk + 15 of tile row r (two 16-byte chunks)
__device__ __forceinline__ half16 frag(const _Float16* t, int r, int kk)
{
    struct { uint4 a, b; } v = {*reinterpret_cast<const uint4*>(t + lds_at(r, 2 * kk)), *reinterpret_cast<const uint4*>(t + lds_at(r, 2 * kk + 1))};
    return __builtin_bit_cast(half16, v);
}
// TM (template): rows per tile, 64 or 128 (host choice by routed rows per expert: pf_tm_for); WM = TM / 32 wave rows of 32.
// Threads: TM / 16 waves (2 wave columns), or TM / 8 for BNW 256 (one staged x tile feeds twice the weight columns: half the x traffic per WMMA)
template <int BNW, int TM_> struct Cfg {
    static constexpr int TM = TM_, WM = TM / 32, XS_H = TM * LDK;           // halves of the x tile
    static constexpr int NT = BNW >= 256 ? 4 * TM : 2 * TM, XQ = TM * 8 / NT;                 // threads, x 16-byte chunks per thread
    static constexpr int WQ = 4 * BNW / NT;                                 // weight items (row, 16-group) per thread
    static constexpr int WN = NT / 32 / WM, WEXT = BNW / WN, NSUB = WEXT / 16;   // wave columns, weight rows per wave, 16-wide WMMA columns per wave
    static constexpr int WS_H = BNW * LDK, BUF_H = XS_H + WS_H;            // halves of the weight tile / one stage buffer
    static_assert(WEXT % 32 == 0 && NSUB >= 2, "wave tile: gate_up pairs WEXT / 2 gate and WEXT / 2 up columns per wave");
};
static constexpr int NQS = ((D > FF ? D : FF) / KS + 3) / 4;               // FMT 2: scale words per row held in registers (4 K-steps each)
static constexpr int NK_SQ = 36;                                          // most K-steps whose scale bytes fit the register budget of init_sq
template <int FMT, int WQ, int XQ> struct Raw { u32 w0[WQ], w1[WQ], s[WQ]; u32 cur[FMT == 2 ? WQ : 1], sq[FMT == 2 ? WQ : 1][NQS]; unsigned short q[WQ][8]; unsigned short d[WQ]; uint4 x[XQ]; };

// SG (FMT 2): 0 = every scale byte of the thread's rows loaded once before the K loop (init_sq) and consumed from registers, 1 = a byte load per K-step.
// gfx1151 box, gate_up T 512 (64-row tiles, memory-bound): a scale-plane byte per step costs ~1/3 of the launch (3.89 -> 2.64 ms with SG 0; same with no
// scale load at all). SG 0 takes 256 VGPRs: 128-row tiles drop 6 -> 5 waves / SIMD (T 2048 +9%), 64-row tiles stay at 5 (LDS-bound): SG 0 for 64-row tiles.
// A 16-byte load per 4 K-steps measured worse (its conditional load is merged with s_waitcnt vmcnt(0) ahead of the stage's WMMAs).
template <int FMT, int WQ, int NT, int XQ, int NK>
__device__ __forceinline__ void init_sq(Raw<FMT, WQ, XQ>& r, const uint8_t* const* sp, int t)
{
    constexpr int NW = (NK + 3) / 4;                                     // scale words of the thread's group (one byte per K-step)
    static_assert(NW <= NQS, "scale queue");
    #pragma unroll
    for (int q = 0; q < WQ; q++) {
        const u32 sub = (t + q * NT) & 3, sel = 0x0c0c0000u | ((4u + sub) << 8) | sub;   // byte `sub` of two dwords -> bytes 0, 1
        u32 w[NW];
        #pragma unroll
        for (int j = 0; j < NW; j++) {      // 16 bytes = the 4 scale bytes of K-steps 4j .. 4j + 3; this thread's group is byte `sub` of each
            if constexpr (NK % 4 == 0) {    // 16-byte aligned rows (gate_up: 144 B)
                const uint4 u = *reinterpret_cast<const uint4*>(sp[q] + 16 * j);
                w[j] = __builtin_amdgcn_perm(__builtin_amdgcn_perm(u.w, u.z, sel), __builtin_amdgcn_perm(u.y, u.x, sel), 0x05040100u);
            } else {                        // 8-byte aligned rows (down: 72 B): two 8-byte loads, the second only inside the row
                const uint2 a = *reinterpret_cast<const uint2*>(sp[q] + 16 * j);
                const uint2 b = 4 * j + 2 < NK ? *reinterpret_cast<const uint2*>(sp[q] + 16 * j + 8) : make_uint2(0, 0);
                w[j] = __builtin_amdgcn_perm(__builtin_amdgcn_perm(b.y, b.x, sel), __builtin_amdgcn_perm(a.y, a.x, sel), 0x05040100u);
            }
        }
        r.cur[q] = w[0];
        #pragma unroll
        for (int j = 0; j + 1 < NW; j++) r.sq[q][j] = w[j + 1];
    }
}
template <int FMT, int WQ, int NT, int XQ, int SG = 1, int NW = NQS>
__device__ __forceinline__ void load_raw(Raw<FMT, WQ, XQ>& r, const uint8_t* const* wp, const uint8_t* const* sp, const _Float16* const* xrow, const bool* xv, int ks, int t)
{
    #pragma unroll
    for (int q = 0; q < XQ; q++) {
        int c = (t + q * NT) & 7;
#ifdef CEIL_NOXLOAD
        r.x[q] = make_uint4(c, ks, 0, 0);                                    // ceiling probe: activations not read (timing only)
#else
        r.x[q] = *reinterpret_cast<const uint4*>(xrow[q] + ks * KS + c * 8);   // padding rows read a valid row: zeroed at the LDS store, so nothing
#endif                                                                       // consumes the loaded registers before the WMMAs of the stage
    }
#ifdef CEIL_NOWLOAD
    #pragma unroll
    for (int q = 0; q < WQ; q++) { r.w0[q] = t + ks; r.w1[q] = q ^ ks; r.s[q] = 0x38; r.d[q] = 0x2000; for (int i = 0; i < 8; i++) r.q[q][i] = (unsigned short)(t + i); }
    return;                                                                  // ceiling probe: weights not read (timing only)
#endif
    #pragma unroll
    for (int q = 0; q < WQ; q++) {
        int sub = (t + q * NT) & 3;
        if (FMT == 0) {
            const u32* b = reinterpret_cast<const u32*>(wp[q] + (size_t)ks * 36);
            r.w0[q] = b[1 + 2 * sub]; r.w1[q] = b[2 + 2 * sub]; r.s[q] = b[0];   // the 4 scale bytes: byte `sub` taken at the store
        } else if (FMT == 2) {   // 64 values = 32 nibble bytes + 4 scale bytes of the row
            const uint2 b = *reinterpret_cast<const uint2*>(wp[q] + (size_t)ks * 32 + sub * 8);
            r.w0[q] = b.x; r.w1[q] = b.y;
#if defined(PROBE_SNONE)
            r.s[q] = 0x38u ^ (u32)ks;                                        // probe: no scale load (timing only)
#else
            if constexpr (SG == 0) {   // K-step ks: low byte of cur; next step: the next byte, or the next queued word after every 4th
                r.s[q] = r.cur[q];
                if ((ks & 3) == 3) {
                    r.cur[q] = r.sq[q][0];
                    #pragma unroll
                    for (int j = 0; j + 2 < NW; j++) r.sq[q][j] = r.sq[q][j + 1];
                } else {
                    r.cur[q] >>= 8;
                }
            } else {
                r.s[q] = sp[q][ks * 4 + sub];
            }
#endif
        } else {
            const uint8_t* blk = wp[q] + (size_t)(ks * 2 + (sub >> 1)) * 34;
            r.d[q] = *reinterpret_cast<const unsigned short*>(blk);
            const unsigned short* qq = reinterpret_cast<const unsigned short*>(blk + 2 + 16 * (sub & 1));
            #pragma unroll
            for (int i = 0; i < 8; i++) r.q[q][i] = qq[i];
        }
    }
}

// LQ: table dequant (dec_*_lut) for this kernel, else the packed spread
template <int FMT, int WQ, int NT, int XQ, bool LQ>
__device__ __forceinline__ void store_stage(const Raw<FMT, WQ, XQ>& r, const bool* xv, _Float16* xs, _Float16* ws, int t)
{
    #pragma unroll
    for (int q = 0; q < XQ; q++) {
        int xi = t + q * NT;
        *reinterpret_cast<uint4*>(xs + lds_at(xi >> 3, xi & 7)) = xv[q] ? r.x[q] : make_uint4(0, 0, 0, 0);
    }
#ifdef CEIL_NODEQ
    return;
#endif
    #pragma unroll
    for (int q = 0; q < WQ; q++) {
        int it = t + q * NT, wr = it >> 2, sub = it & 3;
        _Float16* dst = ws;
        if (FMT == 0) {
            if constexpr (LQ && LUT_ON) dec_nv16_lut(r.w0[q], r.w1[q], (r.s[q] >> (8 * sub)) & 0xff, dst + lds_at(wr, 2 * sub), dst + lds_at(wr, 2 * sub + 1));
            else dec_nv16(r.w0[q], r.w1[q], (r.s[q] >> (8 * sub)) & 0xff, dst + lds_at(wr, 2 * sub), dst + lds_at(wr, 2 * sub + 1));
        } else if (FMT == 2) {
            if constexpr (LQ && LUT_ON) dec_mo16_lut(r.w0[q], r.w1[q], r.s[q], dst + lds_at(wr, 2 * sub), dst + lds_at(wr, 2 * sub + 1));
            else dec_mo16(r.w0[q], r.w1[q], r.s[q], dst + lds_at(wr, 2 * sub), dst + lds_at(wr, 2 * sub + 1));
        } else {
            float d = (float)__builtin_bit_cast(_Float16, r.d[q]);
            const int c0 = (sub >> 1) * 4 + (sub & 1) * 2;                  // first 16-byte chunk of the 16 values
            u32 pk[8];
#ifndef DEQ_OLD
            {   // int8 pair -> fp16: (b ^ 0x80) | 0x6400 = 1024 + b + 128 exactly, minus 1152, times d (one rounding, same as the fp32 path)
                half2v dd = {(_Float16)d, (_Float16)d}, off = {(_Float16)1152.0f, (_Float16)1152.0f};
                #pragma unroll
                for (int i = 0; i < 8; i++) {
                    u32 t = __builtin_amdgcn_perm(0x64006400u, (u32)r.q[q][i] ^ 0x8080u, 0x05010500u);
                    pk[i] = __builtin_bit_cast(u32, (half2v)((__builtin_bit_cast(half2v, t) - off) * dd));
                }
            }
#else
            #pragma unroll
            for (int i = 0; i < 8; i++) pk[i] = pk2(d * (float)(int8_t)(r.q[q][i] & 0xff), d * (float)(int8_t)(r.q[q][i] >> 8));
#endif
            *reinterpret_cast<uint4*>(dst + lds_at(wr, c0)) = make_uint4(pk[0], pk[1], pk[2], pk[3]);
            *reinterpret_cast<uint4*>(dst + lds_at(wr, c0 + 1)) = make_uint4(pk[4], pk[5], pk[6], pk[7]);
        }
    }
}

// MT = 16-row sub-tiles of the wave that hold routed rows (2, or 1 when rows 16..31 of the wave are all padding): padding sub-tiles skip their WMMAs
// (their accumulators stay 0, exactly what the zero padding rows give)
template <class C, int MT>
__device__ __forceinline__ void mma_stage(const _Float16* xs, const _Float16* ws, int wm, int wn, int lane, float8 (&acc)[2][C::NSUB])
{
    constexpr int NSUB = C::NSUB, WEXT = C::WEXT;
    #pragma unroll
    for (int kk_ = 0; kk_ < 4; kk_++) {
#ifdef CEIL_FRAGREUSE
        const int kk = 0;                                                    // ceiling probe: one fragment set per stage (timing only)
#else
        const int kk = kk_;
#endif
        half16 a0 = frag(xs, wm * 32 + (lane & 15), kk);
        half16 a1;
        if (MT == 2) a1 = frag(xs, wm * 32 + 16 + (lane & 15), kk);
        #pragma unroll
        for (int nt = 0; nt < NSUB; nt++) {
            half16 b = frag(ws, wn * WEXT + nt * 16 + (lane & 15), kk);
            acc[0][nt] = wmma(a0, b, acc[0][nt]);
            if (MT == 2) acc[1][nt] = wmma(a1, b, acc[1][nt]);
        }
    }
}

// routed rows of the wave (rows of a tile are a prefix: the plan fills each expert's tiles in order) -> WMMAs of the 16-row sub-tiles that hold any
template <class C>
__device__ __forceinline__ void mma_rows(const _Float16* xs, const _Float16* ws, int wm, int wn, int lane, int nr, float8 (&acc)[2][C::NSUB])
{
    if (nr > 16) mma_stage<C, 2>(xs, ws, wm, wn, lane, acc);
    else if (nr > 0) mma_stage<C, 1>(xs, ws, wm, wn, lane, acc);
}


// ------------------------------------------------------------------------------------------------------------------ gate_up + situ
// FMT 2: gsc = the e4m3 scales [E, 2 FF, D / 16]; inter = gate / up rows interleaved (row 2j gate j, 2j + 1 up j) instead of [gate; up]
template <int FMT, int BNW, int TM>
__global__ void __launch_bounds__((Cfg<BNW, TM>::NT)) pf_gu(const _Float16* __restrict__ x, const int* __restrict__ tile_expert, const int* __restrict__ rowmap,
                                            const uint8_t* __restrict__ gu, const uint8_t* __restrict__ gsc, const float* __restrict__ s_gu, _Float16* __restrict__ hs,
                                            float beta, float lb, int inter)
{
    constexpr int RB = FMT == 1 ? D / 32 * 34 : FMT == 2 ? D / 2 : D / 64 * 36, SB = D / 16;
    constexpr int NK = D / KS;
#if defined(MO_S1)
    constexpr int SG = 1;
#else
    constexpr int SG = (FMT == 2 && NK % 4 == 0 && NK <= NK_SQ && TM == 64) ? 0 : 1;   // see init_sq
#endif
    using C = Cfg<BNW, TM>;
    constexpr int WQ = C::WQ, NSUB = C::NSUB, WEXT = C::WEXT, BUF_H = C::BUF_H, NT = C::NT, XQ = C::XQ, WM = C::WM, XS_H = C::XS_H;
    constexpr int HB = BNW / 2, HW = WEXT / 2;                          // hidden units per block / per wave: wave column group wn holds the gate rows of its
                                                                        // HW units, then their up rows -> SwiGLU from registers, no C tile in LDS
    int tile = blockIdx.y, j0 = blockIdx.x * HB;
    int e = tile_expert[tile];
    if (e < 0) return;
    __shared__ __attribute__((aligned(16))) _Float16 sm[NBUF * BUF_H];         // [x0 w0 x1 w1]
    __shared__ int tok[TM];
    int t = threadIdx.x, wave = t >> 5, lane = t & 31;
    for (int i = t; i < TM; i += NT) { int p = rowmap[tile * TM + i]; tok[i] = p < 0 ? -1 : p / K; }
    __syncthreads();
    const int nv = __syncthreads_count(t < TM && tok[t] >= 0);   // routed rows of the tile
    const uint8_t* eb = gu + (size_t)e * (2 * FF) * RB;
    const uint8_t* wp[WQ]; const uint8_t* sp[WQ]; const _Float16* xr[XQ]; bool xv[XQ];
    #pragma unroll
    for (int q = 0; q < WQ; q++) {
        int wr = (t + q * NT) >> 2, wi = wr % WEXT;
        int u = j0 + (wr / WEXT) * HW + wi % HW;                        // hidden unit of tile row wr
        int wrow = wi < HW ? (inter ? 2 * u : u) : (inter ? 2 * u + 1 : FF + u);
        wp[q] = eb + (size_t)wrow * RB;
        sp[q] = FMT == 2 ? gsc + ((size_t)e * (2 * FF) + wrow) * SB : nullptr;
    }
    #pragma unroll
    for (int q = 0; q < XQ; q++) { int tk = tok[(t + q * NT) >> 3]; xv[q] = tk >= 0; xr[q] = x + (size_t)(tk < 0 ? 0 : tk) * D; }
    int wm = wave / C::WN, wn = wave % C::WN;                            // row-major waves: a partly routed tile still spreads its WMMAs over every SIMD
    const int nr = nv - wm * 32;                                         // routed rows of this wave's 32 (wave-uniform)
    float8 acc[2][NSUB] = {};
    Raw<FMT, WQ, XQ> r;
    if constexpr (SG == 0) init_sq<FMT, WQ, NT, XQ, NK>(r, sp, t);
    load_raw<FMT, WQ, NT, XQ, SG, (NK + 3) / 4>(r, wp, sp, xr, xv, 0, t);
    store_stage<FMT, WQ, NT, XQ, true>(r, xv, sm, sm + XS_H, t);
    __syncthreads();
    for (int ks = 0; ks < NK; ks++) {
        int cur = NBUF == 1 ? 0 : (ks & 1) * BUF_H;
        bool more = ks + 1 < NK;
#ifdef CEIL_NOLOAD
        if (false) load_raw<FMT, WQ, NT, XQ, SG, (NK + 3) / 4>(r, wp, sp, xr, xv, ks + 1, t);      // ceiling probe: results are garbage, timing only
#else
        if (more) load_raw<FMT, WQ, NT, XQ, SG, (NK + 3) / 4>(r, wp, sp, xr, xv, ks + 1, t);
#endif
#ifndef CEIL_NOMMA
        mma_rows<C>(sm + cur, sm + cur + XS_H, wm, wn, lane, nr, acc);
#endif
#ifndef CEIL_NOSTORE
        if (more) { if (NBUF == 1) __syncthreads(); int nx = NBUF == 1 ? 0 : ((ks + 1) & 1) * BUF_H; store_stage<FMT, WQ, NT, XQ, true>(r, xv, sm + nx, sm + nx + XS_H, t); }
#endif
#ifndef CEIL_NOBAR
        __syncthreads();
#endif
    }
    float sg = s_gu ? s_gu[e] : 1.0f;
    #pragma unroll
    for (int mt = 0; mt < 2; mt++)
        #pragma unroll
        for (int nt = 0; nt < NSUB / 2; nt++)
            #pragma unroll
            for (int i = 0; i < 8; i++) {
                int rr = wm * 32 + mt * 16 + 2 * i + (lane >> 4);
                float gg = acc[mt][nt][i] * sg, uu = acc[mt][nt + NSUB / 2][i] * sg;
                float act = beta * tanhf(gg / beta) * (1.0f / (1.0f + expf(-gg)));
                float upv = lb > 0.0f ? lb * tanhf(uu / lb) : uu;
                float h = fminf(fmaxf(act * upv, -65504.0f), 65504.0f);
                hs[(size_t)(tile * TM + rr) * FF + j0 + wn * HW + nt * 16 + (lane & 15)] = (_Float16)h;
            }
}

// ------------------------------------------------------------------------------------------------------------------ down
template <int FMT, bool YH, int BNW, int TM>
__global__ void __launch_bounds__((Cfg<BNW, TM>::NT)) pf_dn(const _Float16* __restrict__ hs, const int* __restrict__ tile_expert, const int* __restrict__ rowmap, const float* __restrict__ wt,
                                            const uint8_t* __restrict__ dn, const uint8_t* __restrict__ dsc, const float* __restrict__ s_dn, void* __restrict__ Yv)
{
    constexpr int RB = FMT == 1 ? FF / 32 * 34 : FMT == 2 ? FF / 2 : FF / 64 * 36, SB = FF / 16;
    constexpr int NK = FF / KS;
#if defined(MO_DS1)
    constexpr int SG = 1;
#else
    constexpr int SG = (FMT == 2 && NK % 2 == 0 && NK <= NK_SQ && TM == 64) ? 0 : 1;   // scale bytes from registers (see init_sq), 64-row tiles: T 512 -3.5%; 128-row tiles +6%
#endif
    constexpr int NW = (NK + 3) / 4;
    constexpr bool DLQ = TM == 64;   // 128-row tiles: the table dequant takes ~250 VGPRs here (6 -> 5 waves / SIMD, T 8192 +1.5%): packed spread
    using C = Cfg<BNW, TM>;
    constexpr int WQ = C::WQ, NSUB = C::NSUB, WEXT = C::WEXT, BUF_H = C::BUF_H, NT = C::NT, XQ = C::XQ, WM = C::WM, XS_H = C::XS_H;
    int tile = blockIdx.y, n0 = blockIdx.x * BNW;
    int e = tile_expert[tile];
    if (e < 0) return;
    __shared__ __attribute__((aligned(16))) _Float16 sm[NBUF * BUF_H];
    int t = threadIdx.x, wave = t >> 5, lane = t & 31;
    const int nv = __syncthreads_count(t < TM && rowmap[tile * TM + t] >= 0);   // routed rows of the tile
    const uint8_t* wp[WQ]; const uint8_t* sp[WQ]; const _Float16* xr[XQ]; bool xv[XQ];
    #pragma unroll
    for (int q = 0; q < WQ; q++) {
        size_t row = (size_t)e * D + n0 + ((t + q * NT) >> 2);
        wp[q] = dn + row * RB;
        sp[q] = FMT == 2 ? dsc + row * SB : nullptr;
    }
    #pragma unroll
    for (int q = 0; q < XQ; q++) { xv[q] = true; xr[q] = hs + (size_t)(tile * TM + ((t + q * NT) >> 3)) * FF; }
    int wm = wave / C::WN, wn = wave % C::WN;                            // row-major waves: a partly routed tile still spreads its WMMAs over every SIMD
    const int nr = nv - wm * 32;                                         // routed rows of this wave's 32 (wave-uniform)
    float8 acc[2][NSUB] = {};
    Raw<FMT, WQ, XQ> r;
    if constexpr (SG == 0) init_sq<FMT, WQ, NT, XQ, NK>(r, sp, t);
    load_raw<FMT, WQ, NT, XQ, SG, NW>(r, wp, sp, xr, xv, 0, t);
    store_stage<FMT, WQ, NT, XQ, DLQ>(r, xv, sm, sm + XS_H, t);
    __syncthreads();
    for (int ks = 0; ks < NK; ks++) {
        int cur = NBUF == 1 ? 0 : (ks & 1) * BUF_H;
        bool more = ks + 1 < NK;
#ifdef CEIL_NOLOAD
        if (false) load_raw<FMT, WQ, NT, XQ, SG, NW>(r, wp, sp, xr, xv, ks + 1, t);      // ceiling probe: results are garbage, timing only
#else
        if (more) load_raw<FMT, WQ, NT, XQ, SG, NW>(r, wp, sp, xr, xv, ks + 1, t);
#endif
#ifndef CEIL_NOMMA
        mma_rows<C>(sm + cur, sm + cur + XS_H, wm, wn, lane, nr, acc);
#endif
#ifndef CEIL_NOSTORE
        if (more) { if (NBUF == 1) __syncthreads(); int nx = NBUF == 1 ? 0 : ((ks + 1) & 1) * BUF_H; store_stage<FMT, WQ, NT, XQ, DLQ>(r, xv, sm + nx, sm + nx + XS_H, t); }
#endif
#ifndef CEIL_NOBAR
        __syncthreads();
#endif
    }
    float sd = s_dn ? s_dn[e] : 1.0f;
    #pragma unroll
    for (int mt = 0; mt < 2; mt++)
        #pragma unroll
        for (int i = 0; i < 8; i++) {
            int rr = wm * 32 + mt * 16 + 2 * i + (lane >> 4);
            int p = rowmap[tile * TM + rr];
            if (p < 0) continue;
            float f = sd * wt[p];
            const size_t o = (size_t)p * D + n0 + wn * WEXT + (lane & 15);
            #pragma unroll
            for (int nt = 0; nt < NSUB; nt++) {
                if constexpr (YH) {    // fp16 pair rows (Loom writes f16 y): half the bytes of the Y write and of the slot-sum read; saturate instead of inf
                    ((_Float16*)Yv)[o + nt * 16] = (_Float16)fminf(fmaxf(acc[mt][nt][i] * f, -65504.f), 65504.f);
                } else {
                    ((float*)Yv)[o + nt * 16] = acc[mt][nt][i] * f;
                }
            }
        }
}

#include <stdlib.h>
// weight rows per block tile. gfx1151 T 2048 (two alternating runs, ms, 64 -> 128): down NVFP4 4.10 / 3.95 -> 3.64 / 3.67, down Q8_0 4.68 / 4.56 -> 4.14 / 4.30,
// gate_up NVFP4 8.06 / 8.87 -> 7.93 / 7.98, gate_up Q8_0 8.93 / 9.63 -> 9.15 / 9.73 (no gain: keeps 64).
// 256 (8 waves) only with 64-row tiles (16 waves otherwise); a grid of n weight rows (gate_up: 2 FF) that the tile does not divide takes the half tile.
static constexpr int pf_bnw(bool gate_up, int fmt, int tm, int n)
{
    int w = fmt == 0 && tm == 64 ? 256 : (gate_up && fmt == 1) ? 64 : 128;
    while (w > 64 && n % w) w /= 2;
    return w;
}

template <int FMT, int BNW, int TM>
static void gu_go(int ntiles, const void* x, const int* te, const int* rm, const uint8_t* gu, const uint8_t* gsc, const float* s_gu, void* hs, float beta, float lb, int inter, hipStream_t st)
{
    dim3 g(FF / (BNW / 2), ntiles);
    pf_gu<FMT, BNW, TM><<<g, Cfg<BNW, TM>::NT, 0, st>>>((const _Float16*)x, te, rm, gu, gsc, s_gu, (_Float16*)hs, beta, lb, inter);
}

template <int FMT, int BNW, int TM>
static void dn_go(int ntiles, const void* hs, const int* te, const int* rm, const float* wt, const uint8_t* dn, const uint8_t* dsc, const float* s_dn, void* Y, int yh, hipStream_t st)
{
    dim3 g(D / BNW, ntiles);
    if (yh) pf_dn<FMT, true, BNW, TM><<<g, Cfg<BNW, TM>::NT, 0, st>>>((const _Float16*)hs, te, rm, wt, dn, dsc, s_dn, Y);
    else pf_dn<FMT, false, BNW, TM><<<g, Cfg<BNW, TM>::NT, 0, st>>>((const _Float16*)hs, te, rm, wt, dn, dsc, s_dn, Y);
}

// Rows per tile from the mean routed rows per expert: 128-row tiles halve the weight dequant per row once experts hold enough rows
// (gfx1151, Ink2 shapes, box, ms gu + dn fmt0 / fmt2, 64 -> 128: T 8192 30.2 / 32.0 -> 28.4 / 29.1, T 2048 8.41 / 8.93 -> 8.09 / 8.38,
// T 1024 4.95 / 5.26 -> 4.74 / 4.93, T 512 (32 rows per expert) 3.6 -> 4.2).
static constexpr int PF_TM128_ROWS = 64;
extern "C" {
int pf_tm_for(int pairs, int experts)
{
    return pairs >= PF_TM128_ROWS * experts ? 128 : 64;
}
int pf_size(int i) { return i == 0 ? D : i == 1 ? FF : K; }
// fmt 0 = GGUF NVFP4, 1 = Q8_0, 2 = ModelOpt NVFP4 (gsc / dsc = e4m3 scale planes); s_gu / s_dn = fp32 per-expert factors or null; tm = rows per tile of the plan (64 | 128)
int pf_gu_launch4(int tm, int ntiles, int fmt, const void* x, const int* te, const int* rm, const uint8_t* gu, const uint8_t* gsc, const float* s_gu, void* hs, float beta,
                  float lb, int inter, void* st)
{
    hipStream_t s = (hipStream_t)st;
    if (tm != 64 && tm != 128) return 3;
    if (fmt == 2 && !gsc) return 2;
    if (fmt < 0 || fmt > 2) return 1;
#define PF_GU(F, M) gu_go<F, pf_bnw(true, F, M, 2 * FF), M>(ntiles, x, te, rm, gu, gsc, s_gu, hs, beta, lb, inter, s)
    if (tm == 64) { if (fmt == 0) PF_GU(0, 64); else if (fmt == 1) PF_GU(1, 64); else PF_GU(2, 64); }
    else { if (fmt == 0) PF_GU(0, 128); else if (fmt == 1) PF_GU(1, 128); else PF_GU(2, 128); }
#undef PF_GU
    return 0;
}
int pf_dn_launch4(int tm, int ntiles, int fmt, const void* hs, const int* te, const int* rm, const float* wt, const uint8_t* dn, const uint8_t* dsc, const float* s_dn, void* Y,
                  int yh, void* st)
{
    hipStream_t s = (hipStream_t)st;
    if (tm != 64 && tm != 128) return 3;
    if (fmt == 2 && !dsc) return 2;
    if (fmt < 0 || fmt > 2) return 1;
#define PF_DN(F, M) dn_go<F, pf_bnw(false, F, M, D), M>(ntiles, hs, te, rm, wt, dn, dsc, s_dn, Y, yh, s)
    if (tm == 64) { if (fmt == 0) PF_DN(0, 64); else if (fmt == 1) PF_DN(1, 64); else PF_DN(2, 64); }
    else { if (fmt == 0) PF_DN(0, 128); else if (fmt == 1) PF_DN(1, 128); else PF_DN(2, 128); }
#undef PF_DN
    return 0;
}
}
