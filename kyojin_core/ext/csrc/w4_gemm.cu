// SPDX-License-Identifier: MIT
// Many-row GEMM on packed 4-bit weights: C [M, N] = A [M, K] @ W [N, K]^T, C fp16 (saturated), one source for nvcc (sm_80+ tensor cores) and
// hipcc (gfx11 WMMA, wave32). The weights never exist as an fp16 matrix: every warp / wave decodes its own columns from the packed bytes into the
// operand registers of the matrix instruction, so there is no dequant pass and no weight traffic beyond the stored bytes.
//
//   format readers (Reader<F>)  Q4K  GGUF Q4_K blocks [N][K / 256][144]
//                               Q4U  the same values in the one-scale form of q4_rows.cuh (133 bytes per block)
//                               NV4  NVFP4: e2m1 nibbles [N][K / 2], e4m3 scale u8 [N][K / 16], one global scale
//   routes (ACT)                F16  fp16 activations x the fp16 weights of the dequant kernels (bit-equal values), fp32 sums
//                               I8   int8 activations (one scale per row and 256 values, w4_gemm_quant) x the 4-bit codes, exact int32 sums per
//                                    256 block. An approximation of the activations: opt-in. One weight scale per 256 values: Q4U
//   inner tiles (Tile<ACT>)     sm_80+  mma.sync m16n8k16 fp16 (fp32 sums) / m16n8k32 s8 (s32 sums)
//                               gfx11   v_wmma_f32_16x16x16_f16 (fp32 sums) / v_wmma_i32_16x16x16_iu8
//
// Block = WARPS warps on NCOL columns each, all of them on the same BM activation rows. Activation rows and the packed bytes of the columns are
// staged in shared memory, two windows of 128 activation bytes per row: one in use, one arriving. K advances one window per barrier.
//
// Few blocks on a wide card (w4_gemm_splits): the grid gets S slabs of K (blockIdx.z), each writes fp32 partial sums to its own plane, w4_sum_k adds
// the planes in slab order (same bits on every run) and saturates.
#if defined(USE_ROCM) || defined(__HIP_PLATFORM_AMD__) || defined(__HIPCC__)
#include <hip/hip_runtime.h>
#include <hip/hip_fp16.h>
#else
#include <cuda_runtime.h>
#include <cuda_fp16.h>
#endif
#include <math.h>
#include <stdint.h>
#include <string.h>
#include "port.cuh"
#include "q4_rows.cuh"

// block geometry of a route: warps, row tiles of 16, column tiles per warp, blocks per SM the register budget is cut for (CUDA)
#if defined(USE_ROCM)
#ifndef W4_GEO_F16
#define W4_GEO_F16 8, 8, 2, 1
#endif
#ifndef W4_GEO_I8
#define W4_GEO_I8 8, 4, 1, 1
#endif
#else
#ifndef W4_GEO_F16
#define W4_GEO_F16 8, 8, 2, 2
#endif
// one short scale per 16 values leaves the registers for 32 columns a warp, half the reads of the staged rows: NVFP4 / sm_86, 256 to 2048 rows 1.06-1.12x;
// the two scales of Q4_K do not fit beside them (0.92)
#define W4_GEO_NV4 4, 8, 4, 2
#ifndef W4_GEO_I8
#define W4_GEO_I8 8, 4, 2, 2
#endif
#endif

namespace {

typedef uint32_t u32;
typedef uint16_t u16;
#define W4_FN __device__ __forceinline__

enum { Q4K = 0, Q4U = 1, NV4 = 2 };
enum { F16 = 0, I8 = 1 };
constexpr int ROW = 128;           // staged activation bytes per row and window: the full width of the shared memory banks
constexpr int GROUP_M = 16;        // row tiles launched side by side: neighbours in the launch order read the same weights

template <int W_, int MT_, int NT_, int B_> struct Geo { static constexpr int WARPS = W_, MT = MT_, NT = NT_, PER_SM = B_; };
template <int F, int ACT> struct GeoOf : Geo<W4_GEO_F16> { static constexpr int WIN = ROW / 2; };     // WIN = K values per window
template <int F> struct GeoOf<F, I8> : Geo<W4_GEO_I8> { static constexpr int WIN = ROW; };
#if defined(W4_GEO_NV4)
template <> struct GeoOf<NV4, F16> : Geo<W4_GEO_NV4> { static constexpr int WIN = ROW / 2; };
#endif

struct Weights { const uint8_t* qs; const uint8_t* meta; float gs; };

W4_FN float as_f32(u32 u) { float f; memcpy(&f, &u, 4); return f; }

#if defined(USE_ROCM)
W4_FN u32 pack_f16(float a, float b)
{
    typedef _Float16 h2 __attribute__((ext_vector_type(2)));
    return __builtin_bit_cast(u32, h2{(_Float16)a, (_Float16)b});
}
#else
W4_FN u32 pack_f16(float a, float b)
{
    const half2 h = __floats2half2_rn(a, b);
    u32 u;
    memcpy(&u, &h, 4);
    return u;
}
#endif

W4_FN u32 sat_f16x2(float a, float b)
{
    return pack_f16(fminf(fmaxf(a, -65504.f), 65504.f), fminf(fmaxf(b, -65504.f), 65504.f));
}

// ---------------------------------------------------------------------------------------------------------------- format readers
// Where the packed bytes of row n from value k on are (codes; head pointer i of HEAD bytes), and the fp16 values of one window of 64 from their
// staged copy: open(ks) reads the scales of K step ks (16 values), pair(c, p) = values 8 c + 2 p, + 1, run8(c) = the 8 values of chunk c (0..7).
template <int F> struct Reader;
constexpr int HEADS = 16;      // staged header bytes per column and window; size-ok: block header bytes

struct ReaderQ4               // element l + 32 h of a window: byte l, nibble h
{
    float s, m;
    W4_FN u32 two(u32 v) const      // d * code is exact in fp32 (21 bits), so the fused form rounds like the dequant kernel's mul + sub
    {
        return pack_f16(fmaf(s, (float)(v & 15u), -m), fmaf(s, (float)((v >> 8) & 15u), -m));
    }
    W4_FN u32 pair(const uint8_t* q, int c, int p) const
    {
        return two((u32)*reinterpret_cast<const u16*>(q + 8 * (c & 3) + 2 * p) >> (4 * (c >> 2)));
    }
    W4_FN void run8(const uint8_t* q, int c, u32* o) const
    {
        const uint2 a = *reinterpret_cast<const uint2*>(q + 8 * (c & 3));
        const u32 x = a.x >> (4 * (c >> 2)), y = a.y >> (4 * (c >> 2));
        o[0] = two(x); o[1] = two(x >> 16); o[2] = two(y); o[3] = two(y >> 16);
    }
};

template <> struct Reader<Q4K> : ReaderQ4
{
    static constexpr int K_ALIGN = 256, HEAD = 16;         // K_ALIGN = the values one header covers; size-ok: values one block header covers
    static W4_FN const uint8_t* head(const Weights& W, int n, int k, int K, int) { return W.qs + ((size_t)n * (K >> 8) + (k >> 8)) * 144; }
    static W4_FN const uint8_t* codes(const Weights& W, int n, int k, int K) { return head(W, n, k, K, 0) + 16 + ((k & 255) >> 1); }
    W4_FN void open(const Weights&, const u32* h, int, int k, int, int ks)
    {
        const int sb = 2 * ((k >> 6) & 3) + (ks >> 1), sh = 8 * (sb & 3);
        const u32 b0 = (h[1] >> sh) & 255u, b1 = (h[2] >> sh) & 255u, b2 = (h[3] >> sh) & 255u;
        const u32 sc = sb < 4 ? (b0 & 63u) : ((b2 & 15u) | ((b0 >> 6) << 4)), mn = sb < 4 ? (b1 & 63u) : ((b2 >> 4) | ((b1 >> 6) << 4));
        s = PORT_F16_BITS_TO_F32(h[0] & 0xffffu) * (float)sc;
        m = PORT_F16_BITS_TO_F32(h[0] >> 16) * (float)mn;
    }
};

template <> struct Reader<Q4U> : ReaderQ4
{
    static constexpr int K_ALIGN = 256, HEAD = 8;       // two words: scale | dmin, and the word holding the min multiplier's byte
    static W4_FN const uint8_t* codes(const Weights& W, int n, int k, int K) { return W.qs + n * q4_one_stride(K) + (k >> 1); }
    static W4_FN const uint8_t* head(const Weights& W, int n, int k, int K, int i)
    {
        const int b = k >> 8;
        return codes(W, n, K, K) + (i ? 4 * (K >> 8) + (b & ~3) : 4 * b);
    }
    W4_FN void open(const Weights&, const u32* h, int, int k, int, int)
    {
        s = PORT_F16_BITS_TO_F32(h[0] & 0xffffu);
        m = PORT_F16_BITS_TO_F32(h[0] >> 16) * (float)((h[1] >> (8 * ((k >> 8) & 3))) & 255u);
    }
};

template <> struct Reader<NV4>       // element i of a window: byte i / 2, nibble i & 1; one scale per 16 values
{
    static constexpr int K_ALIGN = 64, HEAD = 4;
    float s, g;
    static W4_FN const uint8_t* codes(const Weights& W, int n, int k, int K) { return W.qs + (size_t)n * (K >> 1) + (k >> 1); }
    static W4_FN const uint8_t* head(const Weights& W, int n, int k, int K, int) { return W.meta + (size_t)n * (K >> 4) + (k >> 4); }
    // e4m3 / e2m1 fields dropped into the fp32 exponent + mantissa, then an exact power of two: subnormal codes come out right (fp32 denormals are
    // on). 2^100 of the 2^126 of the e2m1 step sits in the scale, 2^26 in the global one: code * scale stays exact, one rounding with the global.
    W4_FN void open(const Weights& W, const u32* h, int, int, int, int ks)
    {
        const u32 x = (h[0] >> (8 * ks)) & 255u;
        s = as_f32((x & 127u) << 20) * 0x1p110f * ((x & 128u) ? -0x1p110f : 0x1p110f);
        g = W.gs * 0x1p26f;
    }
    W4_FN float val(u32 x) const { return as_f32(((x & 7u) << 22) | ((x & 8u) << 28)) * s * g; }
    W4_FN u32 two(u32 v) const { return pack_f16(val(v), val(v >> 4)); }
    W4_FN u32 pair(const uint8_t* q, int c, int p) const { return two(q[4 * c + p]); }
    W4_FN void run8(const uint8_t* q, int c, u32* o) const
    {
        const u32 a = *reinterpret_cast<const u32*>(q + 4 * c);
        PORT_UNROLL(4)
        for (int p = 0; p < 4; p++) o[p] = two(a >> (8 * p));
    }
};

// ---------------------------------------------------------------------------------------------------------------- inner tiles
// A staged row fills the banks: its 16-byte chunk c sits at chunk c ^ (r & 7), so the 8 rows of one fragment read come from 8 different bank groups
// (unswizzled: every row in the same banks, 4-5 x slower on both cards)
W4_FN int spot(int row, int c) { return row * ROW + ((c ^ (row & 7)) << 4); }

// Tile<ACT>: one matrix instruction of 16 rows x TN columns x KV values, STEPS of them per window. A lane holds EL sums: element e is row
// el_row(e), column el_col(e) of the tile; PAIR neighbours in a row are stored together. col(lane): the column whose weights the lane feeds. Copy: global -> shared memory; issue() starts it,
// land() puts it in place after the window's matrix work, settle() waits for all of them.
#if defined(USE_ROCM)
typedef _Float16 half16v __attribute__((ext_vector_type(16)));
typedef float float8v __attribute__((ext_vector_type(8)));
typedef int int8v __attribute__((ext_vector_type(8)));
typedef int int4v __attribute__((ext_vector_type(4)));

struct TileBase
{
    static constexpr int TN = 16, EL = 8, PAIR = 1;
    static W4_FN int col(int lane) { return lane & 15; }
    static W4_FN int el_row(int e, int lane) { return 2 * e + (lane >> 4); }
    static W4_FN int el_col(int, int lane) { return lane & 15; }
    template <int BYTES> struct Copy
    {
        u32 r[BYTES / 4];
        W4_FN void issue(void*, const void* src, bool ok)
        {
            PORT_UNROLL(4)
            for (int i = 0; i < BYTES / 4; i++) r[i] = 0u;
            if (ok) memcpy(r, __builtin_assume_aligned(src, BYTES), BYTES);
        }
        W4_FN void land(void* dst) const { memcpy(__builtin_assume_aligned(dst, BYTES), r, BYTES); }
    };
    static W4_FN void issued() {}
    static W4_FN void settle() {}
    static W4_FN uint4 load16(const void* p) { return *reinterpret_cast<const uint4*>(p); }
};

// mma(): the empty asm keeps the program order: free to move, the compiler sinks a window's instructions past the barrier with every operand live
template <int ACT> struct Tile;
template <> struct Tile<F16> : TileBase
{
    static constexpr int STEPS = 4;
    typedef half16v A;
    typedef half16v B;
    typedef float8v S;
    static W4_FN A a_frag(const uint8_t* as, int i, int ks, int lane)
    {
        const int row = i * 16 + (lane & 15);
        const uint4 v[2] = {load16(as + spot(row, 2 * ks)), load16(as + spot(row, 2 * ks + 1))};
        return *reinterpret_cast<const half16v*>(v);
    }
    // lanes l and l + 16 hold the same column: each decodes one half of the 16 values, then they trade halves
    template <class R> static W4_FN B b_frag(const R& r, const uint8_t* q, int ks, int lane)
    {
        const bool up = lane >= 16;
        u32 v[4], x[8];
        r.run8(q, 2 * ks + (lane >> 4), v);
        PORT_UNROLL(4)
        for (int p = 0; p < 4; p++) {
            const u32 y = __builtin_amdgcn_permlanex16(v[p], v[p], 0x76543210u, 0xfedcba98u, false, false);
            x[p] = up ? y : v[p];
            x[p + 4] = up ? v[p] : y;
        }
        return *reinterpret_cast<half16v*>(x);
    }
    static W4_FN void mma(S& c, const A& a, const B& b)
    {
        c = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(a, b, c);
        asm volatile("" : "+v"(c) :: "memory");
    }
};
template <> struct Tile<I8> : TileBase
{
    static constexpr int STEPS = 8;
    typedef int4v A;
    typedef int4v B;
    typedef int8v S;
    static W4_FN int4v v4(uint4 u) { return int4v{(int)u.x, (int)u.y, (int)u.z, (int)u.w}; }
    static W4_FN A a_frag(const uint8_t* as, int i, int ks, int lane) { return v4(load16(as + spot(i * 16 + (lane & 15), ks))); }
    static W4_FN B codes(const uint8_t* q, int ks, int)
    {
        const uint4 u = load16(q + 32 * (ks >> 2) + 16 * (ks & 1));
        const int sh = 4 * ((ks >> 1) & 1);
        return v4(make_uint4((u.x >> sh) & 0x0f0f0f0fu, (u.y >> sh) & 0x0f0f0f0fu, (u.z >> sh) & 0x0f0f0f0fu, (u.w >> sh) & 0x0f0f0f0fu));
    }
    static W4_FN void mma(S& c, const A& a, const B& b)
    {
        c = __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32(true, a, true, b, c, false);
        asm volatile("" : "+v"(c) :: "memory");
    }
};
#else
struct Regs4 { u32 r[4]; };
struct Regs2 { u32 r[2]; };
template <class T> struct Sum4 { T v[4]; __device__ __forceinline__ T& operator[](int i) { return v[i]; } };

struct TileBase
{
    static constexpr int TN = 8, EL = 4, PAIR = 2, STEPS = 4;
    typedef Regs4 A;
    typedef Regs2 B;
    static W4_FN u32 sm(const void* p) { return (u32)__cvta_generic_to_shared(p); }
    static W4_FN int col(int lane) { return lane >> 2; }
    static W4_FN int el_row(int e, int lane) { return (lane >> 2) + 8 * (e >> 1); }
    static W4_FN int el_col(int e, int lane) { return 2 * (lane & 3) + (e & 1); }
    template <int BYTES> struct Copy
    {
        W4_FN void issue(void* dst, const void* src, bool ok)       // bytes 0: zero fill, no global read
        {
            const int n = ok ? BYTES : 0;
            if constexpr (BYTES == 16) asm volatile("cp.async.cg.shared.global [%0], [%1], 16, %2;\n" :: "r"(sm(dst)), "l"(src), "r"(n));
            else if constexpr (BYTES == 8) asm volatile("cp.async.ca.shared.global [%0], [%1], 8, %2;\n" :: "r"(sm(dst)), "l"(src), "r"(n));
            else asm volatile("cp.async.ca.shared.global [%0], [%1], 4, %2;\n" :: "r"(sm(dst)), "l"(src), "r"(n));
        }
        W4_FN void land(void*) const {}
    };
    static W4_FN void issued() { asm volatile("cp.async.commit_group;\n" ::); }
    static W4_FN void settle() { asm volatile("cp.async.wait_group 0;\n" ::); }
    // 32 bytes of 16 rows: the operand layout is the same for 16 fp16 and for 32 int8 values
    static W4_FN A a_frag(const uint8_t* as, int i, int ks, int lane)
    {
        A a;
        asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];\n"
                     : "=r"(a.r[0]), "=r"(a.r[1]), "=r"(a.r[2]), "=r"(a.r[3]) : "r"(sm(as + spot(i * 16 + (lane & 15), 2 * ks + (lane >> 4)))));
        return a;
    }
};

template <int ACT> struct Tile;
template <> struct Tile<F16> : TileBase
{
    typedef Sum4<float> S;
    template <class R> static W4_FN B b_frag(const R& r, const uint8_t* q, int ks, int lane)
    {
        B b;
        b.r[0] = r.pair(q, 2 * ks, lane & 3);
        b.r[1] = r.pair(q, 2 * ks + 1, lane & 3);
        return b;
    }
    // fp32 sums in the instruction: the same rate as the fp16 form on sm_86 (161 TFLOP/s each, register-resident chains, RTX 3090)
    static W4_FN void mma(S& c, const A& a, const B& b)
    {
        asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n"
                     : "+f"(c.v[0]), "+f"(c.v[1]), "+f"(c.v[2]), "+f"(c.v[3])
                     : "r"(a.r[0]), "r"(a.r[1]), "r"(a.r[2]), "r"(a.r[3]), "r"(b.r[0]), "r"(b.r[1]));
    }
};
template <> struct Tile<I8> : TileBase
{
    typedef Sum4<int> S;
    static W4_FN B codes(const uint8_t* q, int ks, int lane)
    {
        const uint8_t* p = q + 32 * (ks >> 1) + 4 * (lane & 3);
        B b;
        b.r[0] = (*reinterpret_cast<const u32*>(p) >> (4 * (ks & 1))) & 0x0f0f0f0fu;
        b.r[1] = (*reinterpret_cast<const u32*>(p + 16) >> (4 * (ks & 1))) & 0x0f0f0f0fu;
        return b;
    }
    static W4_FN void mma(S& c, const A& a, const B& b)
    {
        asm volatile("mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n"
                     : "+r"(c.v[0]), "+r"(c.v[1]), "+r"(c.v[2]), "+r"(c.v[3])
                     : "r"(a.r[0]), "r"(a.r[1]), "r"(a.r[2]), "r"(a.r[3]), "r"(b.r[0]), "r"(b.r[1]));
    }
};
#endif

template <int F, int ACT> struct Block : GeoOf<F, ACT>
{
    typedef GeoOf<F, ACT> G;
    static constexpr int BM = G::MT * 16, NCOL = G::NT * TileBase::TN, BN = G::WARPS * NCOL, THREADS = G::WARPS * 32, CODES = G::WIN / 2;
};

// block -> (row tile, column tile): GROUP_M row tiles of one column tile are neighbours in the launch order
W4_FN void place(int M, int BM, int BN, int& bm, int& bn)
{
    const int gn = gridDim.x, gm = (M + BM - 1) / BM, b = blockIdx.x + blockIdx.y * gn;
    const int size = GROUP_M * gn, g = b / size, first = g * GROUP_M, eff = min(GROUP_M, gm - first), i = b - g * size;
    bm = (first + i % eff) * BM;
    bn = (i / eff) * BN;
}

// ---------------------------------------------------------------------------------------------------------------- the kernel body
#if !defined(USE_ROCM)
extern __shared__ __attribute__((aligned(16))) uint8_t pool[];         // the staged windows: more than the 48 KB of a static array
#endif
template <int F, int ACT> constexpr int shared_bytes()
{
    typedef Block<F, ACT> P;
    return 2 * (P::BM * ROW + P::BN * (P::CODES + HEADS) + (ACT == I8 ? P::BM : 1) * (int)sizeof(float2));
}
// A: activation rows of lda BYTES. S (I8 only): (scale, scale * sum of the codes) per row and 256 values
// SLABS: a slab of K with partials to `part` (grid.z of them); false: the whole walk into C, no branch of the other form left in it
template <int F, int ACT, bool SLABS>
__global__ void __launch_bounds__((Block<F, ACT>::THREADS), (Block<F, ACT>::PER_SM))
w4_gemm_k(const uint8_t* __restrict__ A, const float2* __restrict__ S, Weights W, u16* __restrict__ C, float* __restrict__ part, int M, int N, int K,
          int lda, int ldc)
{
    typedef Reader<F> R;
    typedef Tile<ACT> T;
    typedef Block<F, ACT> P;
    constexpr int MT = P::MT, NT = P::NT, BM = P::BM, BN = P::BN, THREADS = P::THREADS, WIN = P::WIN, CODES = P::CODES;
    constexpr int CP = CODES / 16, NA = BM * (ROW / 16) / THREADS, NQ = (BN * CP + THREADS - 1) / THREADS, HB = R::HEAD == 16 ? 16 : 4, NH = R::HEAD / HB;    // size-ok: block header bytes
    constexpr int HV = R::K_ALIGN;         // values per header: headers and activation scales are staged once for all the windows they cover
    static_assert(NA * THREADS == BM * (ROW / 16) && BN <= THREADS && BM <= THREADS, "one block stages one window");
    static_assert(ACT == F16 || F == Q4U, "int8 activations need one weight scale per 256 values");
#if defined(USE_ROCM)
    __shared__ __attribute__((aligned(16))) uint8_t as[2][BM * ROW], qs[2][BN * CODES], hs[2][BN * HEADS];
    __shared__ float2 ss[2][ACT == I8 ? BM : 1];
#else
    auto as = reinterpret_cast<uint8_t (*)[BM * ROW]>(pool);
    auto qs = reinterpret_cast<uint8_t (*)[BN * CODES]>(pool + 2 * BM * ROW);
    auto hs = reinterpret_cast<uint8_t (*)[BN * HEADS]>(pool + 2 * (BM * ROW + BN * CODES));
    auto ss = reinterpret_cast<float2 (*)[ACT == I8 ? BM : 1]>(pool + 2 * (BM * ROW + BN * (CODES + HEADS)));
#endif
    int bm, bn;
    place(M, BM, BN, bm, bn);
    const int tid = threadIdx.x, lane = tid & 31, c0 = (tid >> 5) * P::NCOL;
    // the windows of this slab: whole header spans, so a slab starts where its headers do
    const int span = HV / WIN > 0 ? HV / WIN : 1, spans = K / WIN / span, slabs = SLABS ? (int)gridDim.z : 1, z0 = SLABS ? (int)blockIdx.z : 0;
    const int w0 = SLABS ? spans * z0 / slabs * span : 0, w1 = SLABS ? spans * (z0 + 1) / slabs * span : K / WIN;

    typename T::template Copy<16> ca[NA], cc[NQ];
    typename T::template Copy<HB> ch[NH];
    typename T::template Copy<8> cs;
    auto issue = [&](int w) {
        const int z = w & 1, k = w * WIN;
        PORT_UNROLL(8)
        for (int q = 0; q < NA; q++) {
            const int it = tid + q * THREADS, row = it >> 3, c = it & 7;
            const bool ok = bm + row < M;
            ca[q].issue(as[z] + spot(row, c), A + (size_t)(ok ? bm + row : 0) * lda + w * ROW + c * 16, ok);
        }
        PORT_UNROLL(4)
        for (int q = 0; q < NQ; q++) {
            const int it = tid + q * THREADS;
            if (it < BN * CP) cc[q].issue(qs[z] + it * 16, R::codes(W, min(bn + (int)((u32)it / CP), N - 1), k, K) + 16 * ((u32)it % CP), true);
        }
        if (k % HV == 0) {
            const int y = (k / HV) & 1;
            if (tid < BN)
                PORT_UNROLL(2)
                for (int i = 0; i < NH; i++) ch[i].issue(hs[y] + tid * HEADS + 4 * i, R::head(W, min(bn + tid, N - 1), k, K, i), true);
            if (ACT == I8 && tid < BM) cs.issue(&ss[y][ACT == I8 ? tid : 0], S + (size_t)min(bm + tid, M - 1) * (K >> 8) + (k >> 8), true);
        }
        T::issued();
    };
    auto land = [&](int w) {
        const int z = w & 1, k = w * WIN;
        PORT_UNROLL(8)
        for (int q = 0; q < NA; q++) { const int it = tid + q * THREADS; ca[q].land(as[z] + spot(it >> 3, it & 7)); }
        PORT_UNROLL(4)
        for (int q = 0; q < NQ; q++) { const int it = tid + q * THREADS; if (it < BN * CP) cc[q].land(qs[z] + it * 16); }
        if (k % HV == 0) {
            const int y = (k / HV) & 1;
            if (tid < BN)
                PORT_UNROLL(2)
                for (int i = 0; i < NH; i++) ch[i].land(hs[y] + tid * HEADS + 4 * i);
            if (ACT == I8 && tid < BM) cs.land(&ss[y][ACT == I8 ? tid : 0]);
        }
        T::settle();
        __syncthreads();
    };

    typename T::S sum[MT][NT];
    float out[ACT == I8 ? MT : 1][NT][T::EL];          // I8: the finished 256 blocks
    PORT_UNROLL(8)
    for (int i = 0; i < MT; i++)
        PORT_UNROLL(4)
        for (int j = 0; j < NT; j++)
            PORT_UNROLL(8)
            for (int e = 0; e < T::EL; e++) { sum[i][j][e] = 0; if (ACT == I8) out[ACT == I8 ? i : 0][j][e] = 0.f; }

    issue(w0);
    land(w0);
    for (int w = w0; w < w1; w++) {
        if (w + 1 < w1) issue(w + 1);
        const int z = w & 1, k = w * WIN, y = (k / HV) & 1;
        typename T::A next = T::a_frag(as[z], 0, 0, lane);
        PORT_UNROLL(8)
        for (int ks = 0; ks < T::STEPS; ks++) {
            typename T::B b[NT];
            PORT_UNROLL(4)
            for (int j = 0; j < NT; j++) {
                const int c = c0 + j * T::TN + T::col(lane);
                if constexpr (ACT == I8) b[j] = T::codes(qs[z] + c * CODES, ks, lane);
                else {
                    R r;
                    r.open(W, reinterpret_cast<const u32*>(hs[y] + c * HEADS), min(bn + c, N - 1), k, K, ks);
                    b[j] = T::b_frag(r, qs[z] + c * CODES, ks, lane);
                }
            }
            PORT_UNROLL(8)
            for (int i = 0; i < MT; i++) {         // the next fragment is on its way while the matrix unit works on this one
                const typename T::A f = next;
                const int n = ks * MT + i + 1;
                if (n < T::STEPS * MT) next = T::a_frag(as[z], n % MT, n / MT, lane);
                PORT_UNROLL(4)
                for (int j = 0; j < NT; j++) T::mma(sum[i][j], f, b[j]);
            }
        }
        if constexpr (ACT == I8) {
            if (z) {        // a 256 block is complete: d * sum(code * a) - min * sum(a), times the row's activation scale
                PORT_UNROLL(4)
                for (int j = 0; j < NT; j++)
                    PORT_UNROLL(8)
                    for (int e = 0; e < T::EL; e++) {
                        const int c = c0 + j * T::TN + T::el_col(e, lane);
                        R r;
                        r.open(W, reinterpret_cast<const u32*>(hs[y] + c * HEADS), min(bn + c, N - 1), k, K, 0);
                        PORT_UNROLL(8)
                        for (int i = 0; i < MT; i++) {
                            const float2 a = ss[y][i * 16 + T::el_row(e, lane)];
                            out[i][j][e] = fmaf(a.x * r.s, (float)sum[i][j][e], fmaf(-r.m, a.y, out[i][j][e]));
                            sum[i][j][e] = 0;
                        }
                    }
            }
        }
        if (w + 1 < w1) land(w + 1);
    }
    PORT_UNROLL(8)
    for (int i = 0; i < MT; i++)
        PORT_UNROLL(4)
        for (int j = 0; j < NT; j++)
            PORT_UNROLL(8)
            for (int e = 0; e < T::EL; e += T::PAIR) {
                const int r = bm + i * 16 + T::el_row(e, lane), n = bn + c0 + j * T::TN + T::el_col(e, lane);
                if (r >= M || n >= N) continue;
                const float x = ACT == I8 ? out[ACT == I8 ? i : 0][j][e] : (float)sum[i][j][e];
                const float y = T::PAIR == 1 ? 0.f : ACT == I8 ? out[ACT == I8 ? i : 0][j][e + T::PAIR - 1] : (float)sum[i][j][e + T::PAIR - 1];
                if constexpr (SLABS) {
                    float* q = part + ((size_t)z0 * M + r) * ldc + n;
                    q[0] = x;
                    if (T::PAIR == 2 && n + 1 < N) q[1] = y;
                    continue;
                }
                const u32 h = sat_f16x2(x, y);
                u16* o = C + (size_t)r * ldc + n;
                if (T::PAIR == 2 && n + 1 < N) *reinterpret_cast<u32*>(o) = h;
                else *o = (u16)h;
            }
}

// C [M][ldc] = sum of the S planes of fp32 partials, in slab order, saturated; ldc even
__global__ void __launch_bounds__(256) w4_sum_k(const float* __restrict__ part, u16* __restrict__ C, int M, int N, int S, int ldc)
{
    const size_t i = (size_t)blockIdx.x * 256 + threadIdx.x, pairs = (size_t)M * (ldc >> 1);
    if (i >= pairs) return;
    const size_t at = 2 * i, plane = (size_t)M * ldc;
    const bool two = (int)(at % ldc) + 1 < N;
    float x = 0.f, y = 0.f;
    for (int s = 0; s < S; s++) {
        x += part[s * plane + at];
        if (two) y += part[s * plane + at + 1];
    }
    *reinterpret_cast<u32*>(C + at) = sat_f16x2(x, y);
}

// fp16 rows -> int8 codes [M][K], (scale, scale * sum of the codes) [M][K / 256]: symmetric, one scale per 256 values. One warp per 256 values
__global__ void __launch_bounds__(256) w4_quant_k(const u16* __restrict__ A, uint8_t* __restrict__ Q, float2* __restrict__ S, int M, int K, int lda)
{
    const int lane = threadIdx.x & 31, nb = K >> 8;
    const size_t seg = (size_t)blockIdx.x * 8 + (threadIdx.x >> 5);
    if (seg >= (size_t)M * nb) return;
    const size_t row = seg / nb, k = (seg % nb) * 256 + lane * 8;
    const uint4 u = *reinterpret_cast<const uint4*>(A + row * lda + k);
    const u32 h[4] = {u.x, u.y, u.z, u.w};
    float v[8], top = 0.f;
    PORT_UNROLL(8)
    for (int i = 0; i < 8; i++) { v[i] = fminf(fmaxf(PORT_F16_BITS_TO_F32((h[i >> 1] >> (16 * (i & 1))) & 0xffffu), -65504.f), 65504.f); top = fmaxf(top, fabsf(v[i])); }
    PORT_UNROLL(5)
    for (int m = 16; m; m >>= 1) top = fmaxf(top, PORT_SHFL_XOR(top, m));
    const float inv = top > 0.f ? 127.f / top : 0.f, scale = top / 127.f;
    u32 q[2] = {0u, 0u};
    int sum = 0;
    PORT_UNROLL(8)
    for (int i = 0; i < 8; i++) { const int c = (int)rintf(v[i] * inv); sum += c; q[i >> 2] |= (u32)(c & 255) << (8 * (i & 3)); }
    PORT_UNROLL(5)
    for (int m = 16; m; m >>= 1) sum += PORT_SHFL_XOR(sum, m);
    *reinterpret_cast<uint2*>(Q + row * K + k) = make_uint2(q[0], q[1]);
    if (lane == 0) S[seg] = make_float2(scale, scale * (float)sum);
}

template <int F, int ACT>
int go(const void* a, const void* s, Weights W, void* c, float* part, int S, int M, int N, int K, int lda, int ldc, PORT_STREAM_T st)
{
    typedef Block<F, ACT> P;
    if (K % Reader<F>::K_ALIGN) return -2;
    const dim3 g((N + P::BN - 1) / P::BN, (M + P::BM - 1) / P::BM, S);
    if (g.y > 65535) return -3;
    if (S > 1 && (!part || ACT == I8 || ldc % 2 || S > K / Reader<F>::K_ALIGN)) return -5;
    const auto kernel = S > 1 ? w4_gemm_k<F, ACT, ACT == F16> : w4_gemm_k<F, ACT, false>;     // I8: S == 1
#if defined(USE_ROCM)
    constexpr int bytes = 0;
#else
    constexpr int bytes = shared_bytes<F, ACT>();
    static const bool once = (cudaFuncSetAttribute(w4_gemm_k<F, ACT, false>, cudaFuncAttributeMaxDynamicSharedMemorySize, bytes),
                              cudaFuncSetAttribute(w4_gemm_k<F, ACT, ACT == F16>, cudaFuncAttributeMaxDynamicSharedMemorySize, bytes), true);
    (void)once;
#endif
    kernel<<<g, P::THREADS, bytes, st>>>((const uint8_t*)a, (const float2*)s, W, (u16*)c, part, M, N, K, lda, ldc);
    if (S > 1) w4_sum_k<<<(unsigned)(((size_t)M * (ldc / 2) + 255) / 256), 256, 0, st>>>(part, (u16*)c, M, N, S, ldc);
    return PORT_LAST_ERROR_OK() ? 0 : -4;
}

bool bad(const void* a, const void* qs, const void* c, int M, int N, int K, int ldc)
{
    return M < 1 || N < 1 || K < 64 || ldc < N || ((uintptr_t)a & 15) || ((uintptr_t)qs & 15) || ((uintptr_t)c & 3) || ldc % 2;
}

// slabs of K for `blocks` blocks on `units` SMs / CUs. One block keeps its unit's matrix pipes busy, so a grid takes ceil(blocks x S / units) rounds
// of 1 / S of the K walk each: more slabs only for a walk SPLIT_STEP shorter, none under SPLIT_GAIN (the planes and their sum are not free). From two
// blocks a unit on there is nothing to win, and the planes stay small. The drafter's products (NVFP4, K 4096 to 19968), one slab / S = 3, time:
//   82 SMs, 48 and 52 blocks   1 to 128 rows 1.2-1.6 x; 156 blocks and more: S = 1
//   40 CUs, 24 and 26 blocks   1 to 128 rows 1.0-1.45 x (S = 2 and 4 lose or win less); 78 blocks and more: S = 1
constexpr int SPLIT_MAX = 8;
// BACKEND-ONLY: no slabs for the one-scale Q4 rows on gfx11. Their slab kernel writes wrong 16-column tiles into its planes, from run to run (gfx1151,
// K 2048, 250 columns, 2 slabs: 2 of 499 repeats differ at 17 rows, 4 of 99 at 2048; one slab: none). NVFP4 and the 144-byte blocks: none, and they
// keep the slabs (NVFP4 6656 x 19968, 16 to 128 rows: 1.28 to 1.43x slower without them). Cause not found.
#if defined(USE_ROCM)
constexpr bool slabbed(int fmt) { return fmt != Q4U; }
#else
constexpr bool slabbed(int) { return true; }
#endif
constexpr int SPLIT_MIN_K = 1024;          // values of K a slab keeps at least
constexpr float SPLIT_GAIN = 1.2f, SPLIT_STEP = 1.15f;

int splits(int blocks, int units, int K)
{
    if (blocks < 1 || units < 1 || blocks >= 2 * units) return 1;
    const auto walk = [&](int s) { return (float)(((long long)blocks * s + units - 1) / units) / (float)s; };
    int best = 1;
    for (int s = 2; s <= SPLIT_MAX && K / s >= SPLIT_MIN_K; s++)
        if (walk(s) * SPLIT_STEP <= walk(best)) best = s;
    return walk(1) >= SPLIT_GAIN * walk(best) ? best : 1;
}

// the units one block fills: SMs; on gfx11 compute units, where HIP counts work-group processors of two (20 on a 40 CU part)
int units_here()
{
#if defined(USE_ROCM)
    int d = 0, n = 0;
    hipGetDevice(&d);
    hipDeviceGetAttribute(&n, hipDeviceAttributeMultiprocessorCount, d);
    n *= 2;
#else
    int d = 0, n = 0;
    cudaGetDevice(&d);
    cudaDeviceGetAttribute(&n, cudaDevAttrMultiProcessorCount, d);
#endif
    return n;
}

template <int F> int blocks_of(int M, int N)
{
    typedef Block<F, F16> P;
    return (int)(((long long)(N + P::BN - 1) / P::BN) * ((M + P::BM - 1) / P::BM));
}

}  // namespace

extern "C" {
int w4_gemm_api() { return 3; }
// slabs of K that w4_gemm_f16 should get for this shape on the current device (1 = none: no scratch needed)
int w4_gemm_splits(int fmt, int M, int N, int K)
{
    if (M < 1 || N < 1 || !slabbed(fmt)) return 1;
    const int blocks = fmt == Q4K ? blocks_of<Q4K>(M, N) : fmt == Q4U ? blocks_of<Q4U>(M, N) : blocks_of<NV4>(M, N);
    return splits(blocks, units_here(), K);
}
// fmt: 0 Q4_K blocks, 1 one-scale Q4 rows of w4_gemm_stride(K) bytes, 2 NVFP4 (meta = e4m3 scales, gs = the global one)
long long w4_gemm_stride(int K) { return (long long)q4_one_stride(K); }
// 0 = launched, < 0 = refused (nothing launched). a: fp16 [M][lda], lda % 8 == 0, 16-byte aligned like qs; c: fp16 [M][ldc], ldc even;
// splits > 1 (any count up to K / the header span): part = fp32 scratch of splits x M x ldc values, else unread
int w4_gemm_f16(int fmt, const void* a, const void* qs, const void* meta, float gs, void* c, int M, int N, int K, int lda, int ldc, void* part, int splits,
                void* stream)
{
    if (bad(a, qs, c, M, N, K, ldc) || lda < K || lda % 8) return -1;
    const Weights W = {(const uint8_t*)qs, (const uint8_t*)meta, gs};
    PORT_STREAM_T st = (PORT_STREAM_T)stream;
    const int S = splits > 1 && slabbed(fmt) ? splits : 1;
    float* p = (float*)part;
    switch (fmt) {
    case Q4K: return go<Q4K, F16>(a, nullptr, W, c, p, S, M, N, K, 2 * lda, ldc, st);
    case Q4U: return go<Q4U, F16>(a, nullptr, W, c, p, S, M, N, K, 2 * lda, ldc, st);
    case NV4: return go<NV4, F16>(a, nullptr, W, c, p, S, M, N, K, 2 * lda, ldc, st);
    }
    return -1;
}
// fp16 rows -> q int8 [M][K] (16-byte aligned), s float2 [M][K / 256]
int w4_gemm_quant(const void* a, void* q, void* s, int M, int K, int lda, void* stream)
{
    if (M < 1 || K < 256 || K % 256 || lda < K || lda % 8 || ((uintptr_t)a & 15) || ((uintptr_t)q & 15) || ((uintptr_t)s & 7)) return -1;
    w4_quant_k<<<(unsigned)(((size_t)M * (K >> 8) + 7) / 8), 256, 0, (PORT_STREAM_T)stream>>>((const u16*)a, (uint8_t*)q, (float2*)s, M, K, lda);
    return PORT_LAST_ERROR_OK() ? 0 : -4;
}
// the int8 route on one-scale rows; q, s from w4_gemm_quant
int w4_gemm_i8(const void* q, const void* s, const void* qs, void* c, int M, int N, int K, int ldc, void* stream)
{
    if (bad(q, qs, c, M, N, K, ldc) || ((uintptr_t)s & 7)) return -1;
    const Weights W = {(const uint8_t*)qs, nullptr, 1.f};
    return go<Q4U, I8>(q, s, W, c, nullptr, 1, M, N, K, K, ldc, (PORT_STREAM_T)stream);
}
}
