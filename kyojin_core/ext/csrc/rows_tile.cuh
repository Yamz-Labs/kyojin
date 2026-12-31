// SPDX-License-Identifier: MIT
// 16 stored weight rows against rows of fp16 activations on one matrix instruction (sm_80+ tensor cores, gfx11 WMMA, wave32): what the few-row product
// (fp4_rows.cu) and the prompt product (prompt_rows.cu) share. The weight format is ROWS_FMT, a reader of weight_readers.cuh (one library per format).
#pragma once
#if defined(USE_ROCM) || defined(__HIP_PLATFORM_AMD__) || defined(__HIPCC__)
#include <hip/hip_runtime.h>
#include <hip/hip_fp16.h>
#else
#include <cuda_runtime.h>
#include <cuda_fp16.h>
#endif
#include <type_traits>
#include "weight_readers.cuh"
#ifdef EX_K2
#include "trellis_reader.cuh"
#endif

#ifndef ROWS_FMT
#define ROWS_FMT NV4
#endif

namespace {
using namespace rd;

#define FR_FN __device__ __forceinline__
#define FR_ALL PORT_UNROLL(16)
typedef Reader<ROWS_FMT> Rd;

#if defined(USE_ROCM)
constexpr int WIN = 64;                       // k values per window
FR_FN u16 to_f16(float f) { return __builtin_bit_cast(u16, (_Float16)fminf(fmaxf(f, -65504.f), 65504.f)); }
#else
constexpr int WIN = 128;                      // 64 contiguous code bytes per NVFP4 row: 32-byte sectors alone read at half the DRAM rate
FR_FN u16 to_f16(float f) { return (u16)(bits2(__float2half2_rn(fminf(fmaxf(f, -65504.f), 65504.f))) & 0xffffu); }
#endif
constexpr int CH = WIN / 32;                  // chunks per window
static_assert(CH * 32 == WIN, "whole chunks");

struct Out                                    // fp16 (saturated) or fp32
{
    void* p;
    int f32;
    FR_FN void put(size_t i, float v) const { if (f32) ((float*)p)[i] = v; else ((u16*)p)[i] = to_f16(v); }
};

// ---------------------------------------------------------------------------------------------------------------- matrix tiles: 16 weight rows x XR rows of x
#if defined(USE_ROCM)
typedef _Float16 half16v __attribute__((ext_vector_type(16)));
typedef float float8v __attribute__((ext_vector_type(8)));

FR_FN void trade(const u32* mine, bool up, half16v& out)      // lanes l and l + 16 each hold one half of the 16 values of a step
{
    u32 r[8];
    FR_ALL
    for (int p = 0; p < 4; p++) {
        const u32 y = __builtin_amdgcn_permlanex16(mine[p], mine[p], 0x76543210u, 0xfedcba98u, false, false);
        r[p] = up ? y : mine[p];
        r[p + 4] = up ? mine[p] : y;
    }
    out = *reinterpret_cast<half16v*>(r);
}

struct Tile
{
    static constexpr int XR = 16, BM = 64;
    struct Wt
    {
        Rd r;
        FR_FN void load(const Mat& W, int n0, int w, int lane) { r.load(W, min(n0 + (lane & 15), W.N - 1), CH * w + (lane >> 4)); }
        FR_FN void step(const Mat& W, int w, int t, int lane, half16v& a) const
        {
            u32 o[4];
            r.run(W, CH * w + (lane >> 4), t, o);
            trade(o, lane >= 16, a);
        }
    };
    struct Xt
    {
        uint4 v[4];
        FR_FN void load(const u16* x, int w, int lane) { FR_ALL for (int i = 0; i < 4; i++) v[i] = gather<Rd>(x, CH * w + (lane >> 4), i, 0); }
        static FR_FN int row(int lane) { return lane & 15; }
        FR_FN void step(int t, int lane, half16v& b) const { trade(reinterpret_cast<const u32*>(&v[t]), lane >= 16, b); }
    };
    typedef half16v Wf;
    typedef half16v Xf;
    struct Acc
    {
        float8v f;
        FR_FN void zero() { f = float8v{0, 0, 0, 0, 0, 0, 0, 0}; }
        FR_FN void mma(const Wf& a, const Xf& b) { f = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(a, b, f); }
        FR_FN void put(float* red, int stride, int lane) const { FR_ALL for (int i = 0; i < 8; i++) red[(2 * i + (lane >> 4)) * stride + (lane & 15)] = f[i]; }
    };
};
#else
struct Tile
{
    static constexpr int XR = 8, BM = 32;
    struct Wf { u32 r[4]; };
    struct Xf { u32 r[2]; };
    template <class R, class = void> struct Rows      // lane: weight rows l / 4 and l / 4 + 8, chunk l % 4 of the window; a step takes 4 values of it, half a run
    {
        R r[2];
        FR_FN void load(const Mat& W, int n0, int w, int lane)
        {
            FR_ALL
            for (int h = 0; h < 2; h++) r[h].load(W, min(n0 + (lane >> 2) + 8 * h, W.N - 1), CH * w + (lane & 3));
        }
        FR_FN void run(const Mat& W, int w, int i, int lane, u32 (&d)[2][4]) const      // steps 2 i and 2 i + 1
        {
            FR_ALL
            for (int h = 0; h < 2; h++) r[h].run(W, CH * w + (lane & 3), i, d[h]);
        }
    };
    template <class R> struct Rows<R, std::void_t<typename R::Pair>> : R::Pair {};      // a reader that has both rows in the same words reads them once
    typedef Rows<Rd> Wt;
    struct Xt
    {
        uint4 v[4];
        FR_FN void load(const u16* x, int w, int lane) { FR_ALL for (int i = 0; i < 4; i++) v[i] = gather<Rd>(x, CH * w + (lane & 3), i, 0); }
        static FR_FN int row(int lane) { return lane >> 2; }
        FR_FN Xf step(int t) const { const u32* p = reinterpret_cast<const u32*>(&v[t >> 1]) + 2 * (t & 1); return Xf{{p[0], p[1]}}; }
    };
    struct Acc      // fp32 sums in the instruction: fp16 sums flushed every 64 k run at the same speed here (RTX 3090, 8-64 rows: +-3 %) with twice the error
    {
        float f[4];
        FR_FN void zero() { f[0] = f[1] = f[2] = f[3] = 0.f; }
        FR_FN void mma(const Wf& a, const Xf& b)
        {
            asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n"
                         : "+f"(f[0]), "+f"(f[1]), "+f"(f[2]), "+f"(f[3]) : "r"(a.r[0]), "r"(a.r[1]), "r"(a.r[2]), "r"(a.r[3]), "r"(b.r[0]), "r"(b.r[1]));
        }
        FR_FN void put(float* red, int stride, int lane) const
        {
            FR_ALL
            for (int i = 0; i < 4; i++) red[((lane >> 2) + 8 * (i >> 1)) * stride + 2 * (lane & 3) + (i & 1)] = f[i];
        }
    };
};
#endif

}  // namespace
