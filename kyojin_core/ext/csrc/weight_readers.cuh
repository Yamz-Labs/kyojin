// SPDX-License-Identifier: MIT
// Readers of the stored weight formats, one small struct each, for every kernel that decodes weights straight into the operand of a matrix instruction
// (few-row product, routed experts). One source for nvcc and hipcc.
//
// The k axis is cut into CHUNKS of 32 values: chunk q is what one lane reads of one weight row at once, as whole stored words. A chunk is 4 RUNS of 8
// consecutive values; run i of chunk q starts at value pos(q, i). Formats that spread the bits of a value over planes put the runs of a chunk 32 values apart:
// the activations are read in the same order, so nothing is ever permuted.
//   Reader<F>::K_ALIGN, ALIGN          values a row must be a multiple of, bytes the rows must be aligned to
//   row_bytes(K), pos(q, i)            a reader whose runs are not 8 values in a row gives gather(x, q, i) and scatter(w, q, i, o) instead of pos
//   load(W, n, q)                      the stored words of chunk q of row n into registers, no arithmetic on them: they arrive while other work runs
//   run(W, q, i, o)                    values of run i as 4 fp16 pairs: the bits of the dequantized fp16 matrix (one rounding of the exact value)
#pragma once
#include <math.h>
#include <stdint.h>
#include <string.h>
#include "port.cuh"
#include "foreign_quant/fq_tables.cuh"
#include "foreign_quant/fq_tables_iq.cuh"
#include "q4_rows.cuh"

namespace rd {

typedef uint32_t u32;
typedef uint16_t u16;
#define RD_FN __device__ __forceinline__
#define RD_HD __host__ __device__ __forceinline__
#define RD_ALL PORT_UNROLL(16)

enum Fmt { NV4 = 0, MX4, Q2K, Q3K, Q4K, Q5K, Q6K, IQ4XS, IQ4NL, IQ2XXS, IQ2XS, IQ2S, IQ3XXS, IQ3S, IQ1M, IQ1S, Q80, Q40, Q41, Q50, Q51, E8R, E8B, EX3, Q4U, NVG, FMT_COUNT };

struct Mat { const uint8_t* qs; const uint8_t* meta; float gs; int base, N, K, rq, rm; };      // rq, rm: bytes from one weight row to the next

// ---------------------------------------------------------------------------------------------------------------- words, bytes and fp16 pairs
RD_FN float as_f32(u32 u) { float f; memcpy(&f, &u, 4); return f; }
RD_FN float h2f(u32 h) { return PORT_F16_BITS_TO_F32(h & 0xffffu); }

#if defined(USE_ROCM)
typedef _Float16 h2 __attribute__((ext_vector_type(2)));
typedef u32 u32x4 __attribute__((ext_vector_type(4), aligned(4)));
typedef u32 u32x4a2 __attribute__((ext_vector_type(4), aligned(2)));
typedef u32 u32x2a2 __attribute__((ext_vector_type(2), aligned(2)));
typedef u32 u32a2 __attribute__((aligned(2)));
RD_FN uint4 load16(const uint8_t* p) { const u32x4 v = port_read<u32x4>(p); return make_uint4(v.x, v.y, v.z, v.w); }
RD_FN u32 mul2(u32 a, u32 s) { return __builtin_bit_cast(u32, __builtin_bit_cast(h2, a) * __builtin_bit_cast(h2, s)); }
RD_FN u32 add2(u32 a, u32 b) { return __builtin_bit_cast(u32, __builtin_bit_cast(h2, a) + __builtin_bit_cast(h2, b)); }
RD_FN u32 fma2(u32 a, u32 b, u32 c) { return __builtin_bit_cast(u32, __builtin_elementwise_fma(__builtin_bit_cast(h2, a), __builtin_bit_cast(h2, b), __builtin_bit_cast(h2, c))); }
// the fp32 values are rounded before the conversion: left alone, the compiler joins an fma and its conversion into one rounding (fma_mixlo), one fp16 ulp away
// from the reference where the fp32 value is a tie
RD_FN u32 pack2(float a, float b)
{
    __asm__("" : "+v"(a), "+v"(b));
    return __builtin_bit_cast(u32, h2{(_Float16)a, (_Float16)b});
}
RD_FN u32 dup_f16(float f) { const _Float16 h = (_Float16)f; return __builtin_bit_cast(u32, h2{h, h}); }      // exact values only
RD_FN u32 parity(u32 x) { return __builtin_popcount(x) & 1u; }
// bytes i of the selector pick from {a = 0..3, b = 4..7}, one selector byte (0..7) per result byte
RD_FN u32 pick4(u32 a, u32 b, u32 sel) { return __builtin_amdgcn_perm(b, a, sel); }
#else
RD_FN uint4 load16(const uint8_t* p) { return *reinterpret_cast<const uint4*>(p); }
RD_FN u32 bits2(half2 h) { u32 u; memcpy(&u, &h, 4); return u; }
RD_FN half2 half2_of(u32 u) { half2 h; memcpy(&h, &u, 4); return h; }
RD_FN u32 mul2(u32 a, u32 s) { return bits2(__hmul2(half2_of(a), half2_of(s))); }
RD_FN u32 add2(u32 a, u32 b) { return bits2(__hadd2(half2_of(a), half2_of(b))); }
RD_FN u32 fma2(u32 a, u32 b, u32 c) { return bits2(__hfma2(half2_of(a), half2_of(b), half2_of(c))); }
RD_FN u32 pack2(float a, float b) { return bits2(__floats2half2_rn(a, b)); }
RD_FN u32 dup_f16(float f) { return bits2(__float2half2_rn(f)); }
RD_FN u32 parity(u32 x) { return __popc(x) & 1u; }
RD_FN u32 pick4(u32 a, u32 b, u32 sel) { sel |= sel >> 4; return __byte_perm(a, b, (sel & 0xffu) | ((sel >> 8) & 0xff00u)); }
#endif
RD_FN u32 dup16(u32 h) { return (h & 0xffffu) * 0x10001u; }

// 4 code bytes -> 2 fp16 pairs holding 1024 + code, exact
RD_FN void lift(u32 w, u32* o) { o[0] = port_perm_bytes(w, 0x64u, 0x4140u); o[1] = port_perm_bytes(w, 0x64u, 0x4342u); }
constexpr u32 MINUS_1024 = 0xe400e400u, MINUS_1028 = 0xe404e404u, MINUS_1152 = 0xe480e480u;

// 4 code bytes c -> c * s - m in fp32, rounded once to fp16
RD_FN void scaled(u32 w, float s, float m, u32* o)
{
#if defined(USE_ROCM)
    o[0] = pack2(fmaf((float)(w & 255u), s, -m), fmaf((float)((w >> 8) & 255u), s, -m));
    o[1] = pack2(fmaf((float)((w >> 16) & 255u), s, -m), fmaf((float)(w >> 24), s, -m));
#else                                                     // int -> float runs at a quarter of the rate, half -> float does not
    u32 h[2];
    lift(w, h);
    RD_ALL
    for (int i = 0; i < 2; i++) {
        const float2 f = __half22float2(half2_of(add2(h[i], MINUS_1024)));
        o[i] = pack2(fmaf(f.x, s, -m), fmaf(f.y, s, -m));
    }
#endif
}

// N stored dwords at p, aligned to A bytes (2, 4, 8 or 16). A == 2: CUDA reads the dwords around them, at() shifts them into place with the Shift of p.
#if defined(USE_ROCM)                                     // the hardware takes any alignment
struct Shift { RD_FN void set(const uint8_t*) {} };
template <int N, int A> struct Raw
{
    u32 v[N];
    RD_FN void load(const uint8_t* p)
    {
        int i = 0;
        for (; i + 4 <= N; i += 4) *reinterpret_cast<u32x4a2*>(v + i) = port_read<u32x4a2>(p + 4 * i);
        for (; i + 2 <= N; i += 2) *reinterpret_cast<u32x2a2*>(v + i) = port_read<u32x2a2>(p + 4 * i);
        if (i < N) v[i] = port_read<u32a2>(p + 4 * i);
    }
    RD_FN u32 at(int i, const Shift& = Shift()) const { return v[i]; }
};
// N dwords at p behind a 16-bit head at p - 2
template <int N> struct Headed
{
    Raw<N, 2> r;
    u32 h;
    RD_FN void load(const uint8_t* p) { r.load(p); h = port_read<u16>(p - 2); }
    RD_FN u32 at(int i) const { return r.v[i]; }
    RD_FN u32 head() const { return h; }
};
#else
struct Shift { u32 sh; RD_FN void set(const uint8_t* p) { sh = 8 * (u32)((uintptr_t)p & 2); } };
template <int N, int A> struct Raw
{
    u32 v[N + (A == 2)];
    RD_FN void load(const uint8_t* p)
    {
        if (A == 2) {
            const u32* q = reinterpret_cast<const u32*>((uintptr_t)p & ~(uintptr_t)3);
            RD_ALL
            for (int i = 0; i < N; i++) v[i] = q[i];
            v[N + (A == 2) - 1] = *reinterpret_cast<const u32*>(((uintptr_t)p + 4 * N - 1) & ~(uintptr_t)3);       // never past the dword of the last byte
        } else if (A >= 16 && N % 4 == 0) {
            RD_ALL
            for (int i = 0; i < N; i += 4) { const uint4 x = *reinterpret_cast<const uint4*>(p + 4 * i); v[i] = x.x; v[i + 1] = x.y; v[i + 2] = x.z; v[i + 3] = x.w; }
        } else if (A >= 8 && N % 2 == 0) {
            RD_ALL
            for (int i = 0; i < N; i += 2) { const uint2 x = *reinterpret_cast<const uint2*>(p + 4 * i); v[i] = x.x; v[i + 1] = x.y; }
        } else {
            RD_ALL
            for (int i = 0; i < N; i++) v[i] = reinterpret_cast<const u32*>(p)[i];
        }
    }
    RD_FN u32 at(int i) const { return v[i]; }
    RD_FN u32 at(int i, const Shift& s) const { return __funnelshift_r(v[i], v[i + 1], s.sh); }
};
// N dwords at p behind a 16-bit head at p - 2: exactly N + 1 aligned dwords hold both
template <int N> struct Headed
{
    u32 v[N + 1];
    u32 sh;
    RD_FN void load(const uint8_t* p)
    {
        const uintptr_t a = (uintptr_t)p - 2;
        const u32* q = reinterpret_cast<const u32*>(a & ~(uintptr_t)3);
        sh = 8 * (u32)(a & 2);
        RD_ALL
        for (int i = 0; i <= N; i++) v[i] = q[i];
    }
    RD_FN u32 at(int i) const { return __funnelshift_rc(v[i], v[i + 1], sh + 16); }
    RD_FN u32 head() const { return (v[0] >> sh) & 0xffffu; }
};
#endif
RD_FN u32 half_at(const uint8_t* p) { return port_read<u16>(p); }
RD_FN u32 byte_at(const uint8_t* p) { return port_read<uint8_t>(p); }

template <int F> struct Reader;
// run i of chunk q: 8 fp16 values of a row of activations, or into a row of a decoded matrix
template <class R> RD_FN auto gather(const u16* x, int q, int i, int) -> decltype(R::pos(q, i), uint4()) { return *reinterpret_cast<const uint4*>(x + R::pos(q, i)); }
template <class R> RD_FN auto gather(const u16* x, int q, int i, long) -> decltype(R::gather(x, q, i)) { return R::gather(x, q, i); }
template <class R> RD_FN auto scatter(u16* w, int q, int i, const u32* o, int) -> decltype(R::pos(q, i), void()) { *reinterpret_cast<uint4*>(w + R::pos(q, i)) = make_uint4(o[0], o[1], o[2], o[3]); }
template <class R> RD_FN auto scatter(u16* w, int q, int i, const u32* o, long) -> decltype(R::scatter(w, q, i, o)) { return R::scatter(w, q, i, o); }

// ---------------------------------------------------------------------------------------------------------------- 8-bit floats
// e4m3 bytes [N][K], fp16 scales: E8R one per row [N], E8B one per 32 values [N][K / 32]. The bits of a byte moved into an fp16 are 2^-8 of its value,
// subnormals included; the 2^8 goes to the scale, which must stay below 256 (the loader puts the largest one in [64, 128)).
template <int F> struct Fp8
{
#if defined(USE_ROCM)
    static constexpr int ALIGN = 4;
#else
    static constexpr int ALIGN = 16;
#endif
    static constexpr int K_ALIGN = 32;
    static RD_HD constexpr int row_bytes(int K) { return K; }
    static RD_HD int pos(int q, int i) { return 32 * q + 8 * i; }
    uint4 c[2];
    u32 s;
    RD_FN void load(const Mat& W, int n, int q)
    {
        const uint8_t* p = W.qs + (size_t)n * W.rq + 32 * q;
        c[0] = load16(p);
        c[1] = load16(p + 16);
        s = half_at(W.meta + (size_t)n * W.rm + (F == E8B ? 2 * q : 0));
    }
    static RD_FN u32 pair(u32 b) { return ((b & 0x007f007fu) << 7) | ((b & 0x00800080u) << 8); }
    RD_FN void run(const Mat&, int, int i, u32* o) const
    {
        const uint4 v = c[i >> 1];
        const u32 a = i & 1 ? v.z : v.x, b = i & 1 ? v.w : v.y, scale = dup_f16(h2f(s) * 256.f);
        o[0] = mul2(pair(port_perm_bytes(a, 0u, 0x4140u)), scale);
        o[1] = mul2(pair(port_perm_bytes(a, 0u, 0x4342u)), scale);
        o[2] = mul2(pair(port_perm_bytes(b, 0u, 0x4140u)), scale);
        o[3] = mul2(pair(port_perm_bytes(b, 0u, 0x4342u)), scale);
    }
};
template <> struct Reader<E8R> : Fp8<E8R> {};
template <> struct Reader<E8B> : Fp8<E8B> {};
// bytes of the separate scales of one row of format F
template <int F> RD_HD int meta_bytes(int K) { return F == E8R ? 2 : F == MX4 ? K >> 5 : K >> 4; }
// the matrix of format F at qs / meta. FP8 without meta: joined rows [K bytes | K / 16 bytes that start with the row's scales]. K bytes a row alone put every
// row of a K = 2^n matrix on the same memory channels: gfx1151, 1 row, K x N 4096 x 3072 258 us, 3840 x 3072 74
template <int F, class R> inline Mat mat_of(const void* qs, const void* meta, float gs, int base, int N, int K)
{
    const uint8_t* q = (const uint8_t*)qs;
    if ((F == E8R || F == E8B) && !meta) return {q, q + K, gs, base, N, K, K + (K >> 4), K + (K >> 4)};
    return {q, (const uint8_t*)meta, gs, base, N, K, R::row_bytes(K), meta_bytes<F>(K)};
}

// ---------------------------------------------------------------------------------------------------------------- block-scaled 4-bit floats
// NV4  NVFP4: e2m1 nibbles [N][K / 2], e4m3 scale u8 [N][K / 16]     MX4  MXFP4: the same nibbles, e8m0 scale u8 [N][K / 32], 2^(scale - base) here
constexpr u32 MAG_LO = 0x3e3c3800u, MAG_HI = 0x46444240u;             // fp16 of an e2m1 magnitude has a zero low byte; the high bytes of codes 0..7

#if defined(USE_ROCM)
// 8 values from their codes, one a byte: e the even ones, d the odd ones
RD_FN void fp4_pairs(u32 e, u32 d, u32 scale, u32* o)
{
    const u32 E = __builtin_amdgcn_perm(MAG_HI, MAG_LO, e & 0x07070707u) | ((e & 0x08080808u) << 4);
    const u32 D = __builtin_amdgcn_perm(MAG_HI, MAG_LO, d & 0x07070707u) | ((d & 0x08080808u) << 4);
    o[0] = mul2(__builtin_amdgcn_perm(D, E, 0x040c000cu), scale);
    o[1] = mul2(__builtin_amdgcn_perm(D, E, 0x050c010cu), scale);
    o[2] = mul2(__builtin_amdgcn_perm(D, E, 0x060c020cu), scale);
    o[3] = mul2(__builtin_amdgcn_perm(D, E, 0x070c030cu), scale);
}
#endif

template <int F> struct Fp4
{
#if defined(USE_ROCM)
    static constexpr int ALIGN = 4;                                  // joined rows [nibbles | scales] start on any dword
#else
    static constexpr int ALIGN = 16;
#endif
    static constexpr int K_ALIGN = 32;
    static RD_HD constexpr int row_bytes(int K) { return K >> 1; }
    static RD_HD int pos(int q, int i) { return 32 * q + 8 * i; }
    uint4 c;
    u32 s;
    RD_FN void load(const Mat& W, int n, int q)
    {
        c = load16(W.qs + (size_t)n * W.rq + 16 * q);
        const uint8_t* m = W.meta + (size_t)n * W.rm;
        s = F == MX4 ? byte_at(m + q) : half_at(m + 2 * q);
    }
    RD_FN void run(const Mat& W, int, int i, u32* o) const
    {
        const u32 u = i == 0 ? c.x : i == 1 ? c.y : i == 2 ? c.z : c.w, x = F == MX4 ? s : (s >> (8 * (i >> 1))) & 255u;
        const u32 scale = dup_f16(F == MX4 ? as_f32((u32)((int)x - W.base + 127) << 23)
                                           : as_f32((x & 127u) << 20) * ((x & 128u) ? -0x1p120f : 0x1p120f));      // fp32 denormals are on: subnormal scales come out right
#if defined(USE_ROCM)
        fp4_pairs(u & 0x0f0f0f0fu, (u >> 4) & 0x0f0f0f0fu, scale, o);
#else
        RD_ALL
        for (int j = 0; j < 2; j++) {
            const u32 v = u >> (16 * j);
            const u32 b = __byte_perm(MAG_LO, MAG_HI, v & 0x7777u) | __byte_perm(0x00008000u, 0u, (v >> 3) & 0x1111u);
            o[2 * j] = mul2(__byte_perm(b, 0u, 0x1404u), scale);
            o[2 * j + 1] = mul2(__byte_perm(b, 0u, 0x3424u), scale);
        }
#endif
    }
};
template <> struct Reader<NV4> : Fp4<NV4> {};
template <> struct Reader<MX4> : Fp4<MX4> {};

// ---------------------------------------------------------------------------------------------------------------- ggml blocks: BE values in BB bytes
template <int BE, int BB> struct Ggml
{
    static constexpr int K_ALIGN = BE, ALIGN = BB % 16 == 0 ? 16 : BB % 8 == 0 ? 8 : BB % 4 == 0 ? 4 : 2, PER = BE / 32;
    static RD_HD constexpr int row_bytes(int K) { return K / BE * BB; }
    static RD_HD int pos(int q, int i) { return 32 * q + 8 * i; }
    static RD_FN const uint8_t* block(const Mat& W, int n, int q) { return W.qs + (size_t)n * W.rq + (size_t)(q / PER) * BB; }
};
// K blocks with 2-bit planes: a chunk is 8 byte columns of a 128-value half, run i = its 32-unit i
template <int BB> struct Planes : Ggml<256, BB>
{
    static RD_HD int pos(int q, int i) { return 128 * (q >> 2) + 32 * i + 8 * (q & 3); }
    static RD_FN int half(int q) { return (q >> 2) & 1; }
};

template <> struct Reader<Q2K> : Planes<84>        // scales[16] (scale | min << 4), codes[64], d, dmin
{
    Raw<2, 4> c, s;
    Raw<1, 4> d;
    RD_FN void load(const Mat& W, int n, int q)
    {
        const uint8_t* b = block(W, n, q);
        c.load(b + 16 + 32 * half(q) + 8 * (q & 3));
        s.load(b + 8 * half(q));
        d.load(b + 80);
    }
    RD_FN void run(const Mat&, int q, int i, u32* o) const       // 4 values per scale: their fp16 bytes are a table in two registers
    {
        const u32 x = s.at(i >> 1) >> (16 * (i & 1) + 8 * ((q >> 1) & 1));
        const float ds = h2f(d.at(0)) * (float)(x & 15u), dm = h2f(d.at(0) >> 16) * (float)((x >> 4) & 15u);
        const u32 a = pack2(-dm, ds - dm), b = pack2(fmaf(2.f, ds, -dm), fmaf(3.f, ds, -dm));
        const u32 lo = port_perm_bytes(a, b, 0x6420u), hi = port_perm_bytes(a, b, 0x7531u);
        RD_ALL
        for (int j = 0; j < 2; j++) {
            const u32 w = (c.at(j) >> (2 * i)) & 0x03030303u;
#if defined(USE_ROCM)
            const u32 l = __builtin_amdgcn_perm(0u, lo, w), h = __builtin_amdgcn_perm(0u, hi, w);
            o[2 * j] = __builtin_amdgcn_perm(h, l, 0x05010400u);
            o[2 * j + 1] = __builtin_amdgcn_perm(h, l, 0x07030602u);
#else
            o[2 * j] = __byte_perm(lo, hi, (w * 17u) | 0x4040u);         // the selector is the low half: codes 0, 1
            o[2 * j + 1] = __byte_perm(lo, hi, ((w >> 16) * 17u) | 0x4040u);
#endif
        }
    }
};

template <> struct Reader<Q3K> : Planes<110>       // high bits[32], codes[64], scales[12] (6 bits), d
{
    Raw<2, 2> c, m;
    Raw<3, 2> s;
    u32 d;
    Shift sh;
    RD_FN void load(const Mat& W, int n, int q)
    {
        const uint8_t* b = block(W, n, q);
        sh.set(b);
        c.load(b + 32 + 32 * half(q) + 8 * (q & 3));
        m.load(b + 8 * (q & 3));
        s.load(b + 96);
        d = half_at(b + 108);
    }
    RD_FN void run(const Mat&, int q, int i, u32* o) const       // (code - 4) * scale is an integer below 2^8, exact in fp16: one rounding, by d
    {
        const int sub = 2 * i + ((q >> 1) & 1), h = half(q);
        const u32 lo = (s.at(sub >> 2, sh) >> (8 * (sub & 3) + 4 * h)) & 15u, hi = (s.at(2, sh) >> (8 * (sub & 3) + 2 * (2 * h + (sub >> 2)))) & 3u;
        const u32 sc = dup_f16((float)((int)(lo | (hi << 4)) - 32)), dd = dup16(d);
        RD_ALL
        for (int j = 0; j < 2; j++) {
            lift(((c.at(j, sh) >> (2 * i)) & 0x03030303u) | (((m.at(j, sh) >> (4 * h + i)) & 0x01010101u) << 2), o + 2 * j);
            RD_ALL
            for (int k = 0; k < 2; k++) o[2 * j + k] = mul2(mul2(add2(o[2 * j + k], MINUS_1028), sc), dd);
        }
    }
};

template <> struct Reader<Q6K> : Planes<210>       // low nibbles[128], high bits[64], int8 scales[16], d
{
    Raw<2, 2> l0, l1, m, s;
    u32 d;
    Shift sh;
    RD_FN void load(const Mat& W, int n, int q)
    {
        const uint8_t* b = block(W, n, q);
        sh.set(b);
        const int h = half(q), e = 8 * (q & 3);
        l0.load(b + 64 * h + e);
        l1.load(b + 64 * h + 32 + e);
        m.load(b + 128 + 32 * h + e);
        s.load(b + 192 + 8 * h);
        d = half_at(b + 208);
    }
    RD_FN void run(const Mat&, int q, int i, u32* o) const
    {
        const u32 x = s.at(i >> 1, sh) >> (16 * (i & 1) + 8 * ((q >> 1) & 1));
        const float ds = h2f(d) * (float)(int)(int8_t)(x & 255u);
        RD_ALL
        for (int j = 0; j < 2; j++)
            scaled((((i & 1 ? l1.at(j, sh) : l0.at(j, sh)) >> (4 * (i >> 1))) & 0x0f0f0f0fu) | (((m.at(j, sh) >> (2 * i)) & 0x03030303u) << 4), ds, 32.f * ds, o + 2 * j);
    }
};

// Q4_K / Q5_K: a chunk is 16 byte columns of a 64-value group, runs 0, 1 in the low nibbles and 2, 3 in the high ones
template <int BB> struct Nibbles64 : Ggml<256, BB>
{
    static RD_HD int pos(int q, int i) { return 64 * (q >> 1) + 32 * (i >> 1) + 16 * (q & 1) + 8 * (i & 1); }
    static RD_FN int sub(int q, int i) { return 2 * ((q >> 1) & 3) + (i >> 1); }
    static RD_FN void scales(const Raw<4, 16>& a, int k, float& s, float& m)      // d, dmin, 8 scales and 8 mins of 6 bits in 12 bytes
    {
        const int sh = 8 * (k & 3);
        const u32 b0 = (a.at(1) >> sh) & 255u, b1 = (a.at(2) >> sh) & 255u, b2 = (a.at(3) >> sh) & 255u;
        s = h2f(a.at(0)) * (float)(k < 4 ? b0 & 63u : (b2 & 15u) | ((b0 >> 6) << 4));
        m = h2f(a.at(0) >> 16) * (float)(k < 4 ? b1 & 63u : (b2 >> 4) | ((b1 >> 6) << 4));
    }
};
template <> struct Reader<Q4K> : Nibbles64<144>
{
    Raw<4, 16> a, c;
    RD_FN void load(const Mat& W, int n, int q)
    {
        const uint8_t* b = block(W, n, q);
        a.load(b);
        c.load(b + 16 + 16 * (q & 7));
    }
    RD_FN void run(const Mat&, int q, int i, u32* o) const
    {
        float s, m;
        scales(a, sub(q, i), s, m);
        RD_ALL
        for (int j = 0; j < 2; j++) scaled((c.at(2 * (i & 1) + j) >> (4 * (i >> 1))) & 0x0f0f0f0fu, s, m, o + 2 * j);
    }
};
// Q4_K rows in the one-scale form (q4_rows.cuh): the codes of all blocks, then one scale | dmin and one min multiplier per block. The same weights, bit for bit
template <> struct Reader<Q4U> : Nibbles64<144>
{
    static RD_HD constexpr int row_bytes(int K) { return (int)q4_one_stride(K); }
    Raw<4, 16> c;
    u32 sc, mn;
    RD_FN void load(const Mat& W, int n, int q)
    {
        const uint8_t* r = W.qs + (size_t)n * W.rq;
        const int b = q >> 3, nb = W.K >> 8;
        c.load(r + 16 * (size_t)q);
        sc = q4_one_scales(r, nb, b);
        mn = q4_one_min(r, nb, b);
    }
    RD_FN void run(const Mat&, int, int i, u32* o) const
    {
        const float s = h2f(sc), m = h2f(sc >> 16) * (float)mn;
        RD_ALL
        for (int j = 0; j < 2; j++) scaled((c.at(2 * (i & 1) + j) >> (4 * (i >> 1))) & 0x0f0f0f0fu, s, m, o + 2 * j);
    }
};
template <> struct Reader<Q5K> : Nibbles64<176>
{
    Raw<4, 16> a, c, hb;
    RD_FN void load(const Mat& W, int n, int q)
    {
        const uint8_t* b = block(W, n, q);
        a.load(b);
        hb.load(b + 16 + 16 * (q & 1));
        c.load(b + 48 + 16 * (q & 7));
    }
    RD_FN void run(const Mat&, int q, int i, u32* o) const
    {
        float s, m;
        const int k = sub(q, i);
        scales(a, k, s, m);
        RD_ALL
        for (int j = 0; j < 2; j++) {
            const int w = 2 * (i & 1) + j;
            scaled(((c.at(w) >> (4 * (i >> 1))) & 0x0f0f0f0fu) | (((hb.at(w) >> k) & 0x01010101u) << 4), s, m, o + 2 * j);
        }
    }
};

// 16 nibble bytes per 32 values: value j in the low nibble of byte j, value 16 + j in the high one
RD_FN u32 nib(const u32 w, int i) { return (w >> (4 * (i >> 1))) & 0x0f0f0f0fu; }
// the ggml non-linear 4-bit values + 128, as bytes
RD_FN u32 nl_bytes(u32 w)
{
    const u32 lo = pick4(0x3f2d1801u, 0x766a5d4fu, w & 0x07070707u), hi = pick4(0xa6998d81u, 0xf1d9c5b5u, w & 0x07070707u), m = ((w >> 3) & 0x01010101u) * 255u;
    return (hi & m) | (lo & ~m);
}
template <> struct Reader<IQ4XS> : Ggml<256, 136>  // d, high scale bits u16, low scale nibbles[4], codes[128]
{
    Raw<2, 8> a;
    Raw<4, 8> c;
    RD_FN void load(const Mat& W, int n, int q)
    {
        const uint8_t* b = block(W, n, q);
        a.load(b);
        c.load(b + 8 + 16 * (q & 7));
    }
    RD_FN void run(const Mat&, int q, int i, u32* o) const
    {
        const int k = q & 7;
        const float ds = h2f(a.at(0)) * (float)((int)(((a.at(1) >> (4 * k)) & 15u) | (((a.at(0) >> (16 + 2 * k)) & 3u) << 4)) - 32);
        RD_ALL
        for (int j = 0; j < 2; j++) scaled(nl_bytes(nib(c.at(2 * (i & 1) + j), i)), ds, 128.f * ds, o + 2 * j);
    }
};

// integer code (below 2^11 in magnitude, exact in fp16) * d: one rounding. LIFT = what lift() adds to the code, negated
RD_FN void times_d(u32 w, u32 lift_off, u32 d, u32* o)
{
    lift(w, o);
    o[0] = mul2(add2(o[0], lift_off), d);
    o[1] = mul2(add2(o[1], lift_off), d);
}
template <> struct Reader<IQ4NL> : Ggml<32, 18>
{
    Headed<4> c;
    RD_FN void load(const Mat& W, int n, int q) { c.load(block(W, n, q) + 2); }
    RD_FN void run(const Mat&, int, int i, u32* o) const
    {
        RD_ALL
        for (int j = 0; j < 2; j++) times_d(nl_bytes(nib(c.at(2 * (i & 1) + j), i)), MINUS_1152, dup16(c.head()), o + 2 * j);
    }
};
// NVFP4 in ggml blocks (type 40): 4 e4m3 scales (bit 7 unused), then per 16 values 8 bytes, value j in the low nibble of byte j and value j + 8 in the high one
template <> struct Reader<NVG> : Ggml<64, 36>
{
    Raw<4, 4> c;
    u32 s;
    RD_FN void load(const Mat& W, int n, int q)
    {
        const uint8_t* b = block(W, n, q);
        c.load(b + 4 + 16 * (q & 1));
        s = half_at(b + 2 * (q & 1));
    }
    RD_FN void run(const Mat&, int, int i, u32* o) const
    {
        const u32 scale = dup_f16(as_f32(((s >> (8 * (i >> 1))) & 127u) << 20) * 0x1p120f);
        RD_ALL
        for (int j = 0; j < 2; j++) {
            const u32 v = c.at(2 * (i >> 1) + j) >> (4 * (i & 1)), b = pick4(MAG_LO, MAG_HI, v & 0x07070707u) | ((v & 0x08080808u) << 4);
            o[2 * j] = mul2(port_perm_bytes(b, 0u, 0x1404u), scale);
            o[2 * j + 1] = mul2(port_perm_bytes(b, 0u, 0x3424u), scale);
        }
    }
};
template <> struct Reader<Q40> : Ggml<32, 18>
{
    Headed<4> c;
    RD_FN void load(const Mat& W, int n, int q) { c.load(block(W, n, q) + 2); }
    RD_FN void run(const Mat&, int, int i, u32* o) const
    {
        RD_ALL
        for (int j = 0; j < 2; j++) times_d(nib(c.at(2 * (i & 1) + j), i), 0xe408e408u, dup16(c.head()), o + 2 * j);      // - 1032
    }
};
template <> struct Reader<Q80> : Ggml<32, 34>
{
    Headed<8> c;
    RD_FN void load(const Mat& W, int n, int q) { c.load(block(W, n, q) + 2); }
    RD_FN void run(const Mat&, int, int i, u32* o) const
    {
        RD_ALL
        for (int j = 0; j < 2; j++) times_d(c.at(2 * i + j) ^ 0x80808080u, MINUS_1152, dup16(c.head()), o + 2 * j);
    }
};
// fifth bits: bit j of a u32 = value j
RD_FN u32 bit4(u32 h, int i, int j) { const u32 b = h >> (8 * i + 4 * j); return ((b & 1u) << 4) | ((b & 2u) << 11) | ((b & 4u) << 18) | ((b & 8u) << 25); }
template <> struct Reader<Q50> : Ggml<32, 22>
{
    Headed<5> c;
    RD_FN void load(const Mat& W, int n, int q) { c.load(block(W, n, q) + 2); }
    RD_FN void run(const Mat&, int, int i, u32* o) const
    {
        RD_ALL
        for (int j = 0; j < 2; j++) times_d(nib(c.at(1 + 2 * (i & 1) + j), i) | bit4(c.at(0), i, j), 0xe410e410u, dup16(c.head()), o + 2 * j);      // - 1040
    }
};
// code * d + min
template <> struct Reader<Q41> : Ggml<32, 20>
{
    Raw<5, 4> c;
    RD_FN void load(const Mat& W, int n, int q) { c.load(block(W, n, q)); }
    RD_FN void run(const Mat&, int, int i, u32* o) const
    {
        RD_ALL
        for (int j = 0; j < 2; j++) scaled(nib(c.at(1 + 2 * (i & 1) + j), i), h2f(c.at(0)), -h2f(c.at(0) >> 16), o + 2 * j);
    }
};
template <> struct Reader<Q51> : Ggml<32, 24>
{
    Raw<6, 8> c;
    RD_FN void load(const Mat& W, int n, int q) { c.load(block(W, n, q)); }
    RD_FN void run(const Mat&, int, int i, u32* o) const
    {
        RD_ALL
        for (int j = 0; j < 2; j++) scaled(nib(c.at(2 + 2 * (i & 1) + j), i) | bit4(c.at(1), i, j), h2f(c.at(0)), -h2f(c.at(0) >> 16), o + 2 * j);
    }
};

// ---------------------------------------------------------------------------------------------------------------- ggml grids: a run = one or two grid entries
// magnitudes g (bytes) * s * d with a sign bit each; g * s is exact in fp16, so is 1024 * s
RD_FN void signed_grid(u32 g0, u32 g1, u32 sg, float s, u32 d, u32* o)
{
    const u32 sc = dup_f16(s), off = dup_f16(-1024.f * s);
    lift(g0, o);
    lift(g1, o + 2);
    RD_ALL
    for (int p = 0; p < 4; p++) o[p] = mul2(fma2(o[p], sc, off), d) ^ (((sg << (15 - 2 * p)) & 0x8000u) | ((sg << (30 - 2 * p)) & 0x80000000u));
}
RD_FN u32 sign8(u32 s7) { s7 &= 127u; return s7 | (parity(s7) << 7); }        // ksigns: the eighth sign makes the count even
RD_FN uint2 entry(uint64_t g) { return make_uint2((u32)g, (u32)(g >> 32)); }

template <> struct Reader<IQ2XXS> : Ggml<256, 66>  // d, per 32 values: 4 grid bytes, 4 x 7 signs + a 4-bit scale
{
    Raw<2, 2> c;
    u32 d;
    Shift sh;
    RD_FN void load(const Mat& W, int n, int q)
    {
        const uint8_t* b = block(W, n, q);
        sh.set(b + 2);
        c.load(b + 2 + 8 * (q & 7));
        d = half_at(b);
    }
    RD_FN void run(const Mat&, int, int i, u32* o) const
    {
        const u32 a = c.at(1, sh);
        const uint2 g = entry(FQ_IQ2XXS_GRID[(c.at(0, sh) >> (8 * i)) & 255u]);
        signed_grid(g.x, g.y, sign8(a >> (7 * i)), (float)(2 * (a >> 28) + 1) * 0.125f, dup16(d), o);
    }
};
template <> struct Reader<IQ2XS> : Ggml<256, 74>   // d, 32 x u16 (9-bit grid index, 7 signs), scale nibbles[16]
{
    Raw<2, 2> c;
    u32 d, s;
    Shift sh;
    RD_FN void load(const Mat& W, int n, int q)
    {
        const uint8_t* b = block(W, n, q);
        sh.set(b + 2);
        c.load(b + 2 + 8 * (q & 7));
        d = half_at(b);
        s = byte_at(b + 66 + (q & 7));
    }
    RD_FN void run(const Mat&, int, int i, u32* o) const
    {
        const u32 x = (c.at(i >> 1, sh) >> (16 * (i & 1))) & 0xffffu;
        const uint2 g = entry(FQ_IQ2XS_GRID[x & 511u]);
        signed_grid(g.x, g.y, sign8(x >> 9), (float)(2 * ((s >> (4 * (i >> 1))) & 15u) + 1) * 0.125f, dup16(d), o);
    }
};
template <> struct Reader<IQ2S> : Ggml<256, 82>    // d, grid bytes[32], signs[32], grid high bits[8], scale nibbles[16]
{
    Raw<1, 2> c, g8;
    u32 d, s, h;
    Shift sh;
    RD_FN void load(const Mat& W, int n, int q)
    {
        const uint8_t* b = block(W, n, q);
        sh.set(b + 2);
        const int k = q & 7;
        c.load(b + 2 + 4 * k);
        g8.load(b + 34 + 4 * k);
        d = half_at(b);
        h = byte_at(b + 66 + k);
        s = byte_at(b + 74 + k);
    }
    RD_FN void run(const Mat&, int, int i, u32* o) const
    {
        const uint2 g = entry(FQ_IQ2S_GRID[((c.at(0, sh) >> (8 * i)) & 255u) | ((h << (8 - 2 * i)) & 0x300u)]);
        signed_grid(g.x, g.y, (g8.at(0, sh) >> (8 * i)) & 255u, (float)(2 * ((s >> (4 * (i >> 1))) & 15u) + 1) * 0.125f, dup16(d), o);
    }
};
template <> struct Reader<IQ3XXS> : Ggml<256, 98>  // d, grid bytes[64], per 32 values 4 x 7 signs + a 4-bit scale
{
    Raw<2, 2> c;
    Raw<1, 2> a;
    u32 d;
    Shift sh;
    RD_FN void load(const Mat& W, int n, int q)
    {
        const uint8_t* b = block(W, n, q);
        sh.set(b + 2);
        c.load(b + 2 + 8 * (q & 7));
        a.load(b + 66 + 4 * (q & 7));
        d = half_at(b);
    }
    RD_FN void run(const Mat&, int, int i, u32* o) const
    {
        const u32 x = c.at(i >> 1, sh) >> (16 * (i & 1)), w = a.at(0, sh);
        signed_grid(FQ_IQ3XXS_GRID[x & 255u], FQ_IQ3XXS_GRID[(x >> 8) & 255u], sign8(w >> (7 * i)), (float)(2 * (w >> 28) + 1) * 0.25f, dup16(d), o);
    }
};
template <> struct Reader<IQ3S> : Ggml<256, 110>   // d, grid bytes[64], grid high bits[8], signs[32], scale nibbles[8]
{
    Raw<2, 2> c;
    Raw<1, 2> g8;
    u32 d, s, h;
    Shift sh;
    RD_FN void load(const Mat& W, int n, int q)
    {
        const uint8_t* b = block(W, n, q);
        sh.set(b + 2);
        const int k = q & 7;
        c.load(b + 2 + 8 * k);
        g8.load(b + 74 + 4 * k);
        d = half_at(b);
        h = byte_at(b + 66 + k);
        s = byte_at(b + 106 + (k >> 1));
    }
    RD_FN void run(const Mat&, int q, int i, u32* o) const
    {
        const u32 x = c.at(i >> 1, sh) >> (16 * (i & 1));
        signed_grid(FQ_IQ3S_GRID[(x & 255u) | ((h << (8 - 2 * i)) & 256u)], FQ_IQ3S_GRID[((x >> 8) & 255u) | ((h << (7 - 2 * i)) & 256u)], (g8.at(0, sh) >> (8 * i)) & 255u,
                    (float)(2 * ((s >> (4 * (q & 1))) & 15u) + 1), dup16(d), o);
    }
};
// ternary grids, value = (g +- 1/8) * (2 s + 1) * d
RD_FN void ternary_grid(uint2 g, bool neg, float s, u32 d, u32* o)
{
    const u32 sc = dup_f16(s), off = dup_f16(neg ? -0.125f * s : 0.125f * s);
    lift(g.x ^ 0x80808080u, o);
    lift(g.y ^ 0x80808080u, o + 2);
    RD_ALL
    for (int p = 0; p < 4; p++) o[p] = mul2(fma2(add2(o[p], MINUS_1152), sc, off), d);
}
template <> struct Reader<IQ1M> : Ggml<256, 56>    // grid bytes[32], per 8 values a nibble (3 high index bits, shift sign), 4 x u16 (4 scales of 3 bits, 4 bits of d)
{
    Raw<1, 8> c;
    Raw<2, 8> s;
    u32 h;
    RD_FN void load(const Mat& W, int n, int q)
    {
        const uint8_t* b = block(W, n, q);
        const int k = q & 7;
        c.load(b + 4 * k);
        h = half_at(b + 32 + 2 * k);
        s.load(b + 48);
    }
    RD_FN void run(const Mat&, int q, int i, u32* o) const
    {
        const int k = q & 7;
        const u32 x = h >> (4 * i), sw = s.at(k >> 2) >> (16 * ((k >> 1) & 1));
        const u32 d = ((s.at(0) >> 12) & 15u) | ((s.at(0) >> 24) & 0xf0u) | ((s.at(1) >> 4) & 0xf00u) | ((s.at(1) >> 16) & 0xf000u);
        ternary_grid(entry(FQ_IQ1M_GRID[((c.at(0) >> (8 * i)) & 255u) | ((x & 7u) << 8)]), x & 8u, (float)(2 * ((sw >> (6 * (k & 1) + 3 * (i >> 1))) & 7u) + 1), dup16(d), o);
    }
};
template <> struct Reader<IQ1S> : Ggml<256, 50>    // d, grid bytes[32], per 32 values 4 x 3 high index bits, a 3-bit scale, the shift sign
{
    Raw<1, 2> c;
    u32 d, h;
    Shift sh;
    RD_FN void load(const Mat& W, int n, int q)
    {
        const uint8_t* b = block(W, n, q);
        sh.set(b + 2);
        c.load(b + 2 + 4 * (q & 7));
        h = half_at(b + 34 + 2 * (q & 7));
        d = half_at(b);
    }
    RD_FN void run(const Mat&, int, int i, u32* o) const
    {
        ternary_grid(entry(FQ_IQ1M_GRID[((c.at(0, sh) >> (8 * i)) & 255u) | (((h >> (3 * i)) & 7u) << 8)]), h & 0x8000u, (float)(2 * ((h >> 12) & 7u) + 1), dup16(d), o);
    }
};

}  // namespace rd
