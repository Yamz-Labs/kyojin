// SPDX-License-Identifier: MIT
// EXL3 weights for weight_readers.cuh: trellis words [K / 16][N / 16][16 * bits] int16, a tile = 16 x 16 values, value v = the codebook entry of the 16 stream bits that
// end at bit end(v), the tile's stream being a ring. The order of the values in a tile is the operand layout of the m16n8k16 instruction: 8 values in a row are, for
// lane l, rows l / 4 and l / 4 + 8 at k = 2 (l % 4) + {0, 1, 8, 9}. So nothing moves between lanes: only the activations are read at those k.
// These are the values before the rotations (suh, svh and the Hadamard transforms around the product are the caller's).
#pragma once
#include "half_bits.cuh"
#include "quant/codebook.cuh"

namespace rd {

template <int K2, int CB> struct Trellis      // K2 = 2 x bits (odd: a half bit), CB = codebook (0 3inst, 1 mcg, 2 mul1)
{
    static constexpr int BYTES = 16 * K2, WORDS = 4 * K2;
    static constexpr int G = K2 & 1 ? 4 : K2 <= 8 ? 8 : K2 == 14 ? 2 : 4;                    // values whose windows always lie in two words
    static RD_HD constexpr int end(int v) { return K2 & 1 ? ((v + 1) >> 1) * K2 + ((v + 1) & 1) * (K2 >> 1) : (v + 1) * (K2 >> 1); }
    static RD_FN const u32* tile(const Mat& W, int k16, int n16) { return reinterpret_cast<const u32*>(W.qs + ((size_t)k16 * (W.N >> 4) + n16) * BYTES); }

    template <int GN> struct Group             // values v .. v + GN - 1, v a multiple of GN
    {
        u32 a, b;
        static RD_FN u32 shift(int v) { return end(GN - 1) % 32 == 0 ? 0u : (0u - (u32)end(v + GN - 1)) & 31u; }
        RD_FN void load(const u32* t, int v)
        {
            const int hi = (end(v + GN - 1) - 1) >> 5;
            b = t[hi];
            a = t[hi ? hi - 1 : WORDS - 1];
        }
        RD_FN u32 pair(int v, int j) const     // values v + 2 j and v + 2 j + 1
        {
            const uint64_t m = ((uint64_t)a << 32 | b) >> shift(v);
            const half2 h = decode_3inst_2_w16<CB>((u32)(m >> (end(GN - 1) - end(2 * j))) & 0xffffu, (u32)(m >> (end(GN - 1) - end(2 * j + 1))) & 0xffffu);
            u32 u;
            memcpy(&u, &h, 4);
            return u;
        }
    };
};

#ifndef EX_K2
#define EX_K2 8
#define EX_CB 2
#endif
// chunk q = one row at 4 consecutive runs, a run = 8 values: CUDA two tiles of one lane (l % 4 = q % 4), gfx11 the half q % 2 of one tile
template <> struct Reader<EX3>
{
    typedef Trellis<EX_K2, EX_CB> T;
    static constexpr int GN = T::G < 4 ? T::G : 4, GS = 4 / GN, ALIGN = 4, K_ALIGN = 128;
    static RD_HD constexpr int row_bytes(int) { return 0; }
#if defined(USE_ROCM)
    static RD_FN int tile_of(int q, int i, int) { return 4 * (q >> 1) + i; }
    static RD_FN int pair_of(int q, int g) { return 2 * (q & 1) + g; }
#else
    static RD_FN int tile_of(int q, int i, int g) { return 8 * (q >> 2) + 2 * i + g; }
    static RD_FN int pair_of(int q, int) { return q & 3; }
#endif
    static RD_FN int value_of(int n, int q, int g) { return 8 * (4 * (n & 7) + pair_of(q, g)) + ((n >> 1) & 4); }
    static RD_FN int at(int q, int i, int p) { return 16 * tile_of(q, i, p >> 1) + 2 * pair_of(q, p >> 1) + 8 * (p & 1); }      // k of pair p of run i
    static RD_FN uint4 gather(const u16* x, int q, int i)
    {
        return make_uint4(*reinterpret_cast<const u32*>(x + at(q, i, 0)), *reinterpret_cast<const u32*>(x + at(q, i, 1)), *reinterpret_cast<const u32*>(x + at(q, i, 2)),
                          *reinterpret_cast<const u32*>(x + at(q, i, 3)));
    }
    static RD_FN void scatter(u16* w, int q, int i, const u32* o)
    {
        RD_ALL
        for (int p = 0; p < 4; p++) *reinterpret_cast<u32*>(w + at(q, i, p)) = o[p];
    }

    typename T::template Group<GN> c[4][2][GS];
    int n;
    RD_FN void load(const Mat& W, int row, int q)
    {
        n = row & 15;
        RD_ALL
        for (int i = 0; i < 4; i++)
            RD_ALL
            for (int g = 0; g < 2; g++)
                RD_ALL
                for (int s = 0; s < GS; s++) c[i][g][s].load(T::tile(W, tile_of(q, i, g), row >> 4), value_of(n, q, g) + GN * s);
    }
    RD_FN void run(const Mat&, int q, int i, u32* o) const
    {
        RD_ALL
        for (int p = 0; p < 4; p++) o[p] = c[i][p >> 1][GS == 1 ? 0 : p & 1].pair(value_of(n, q, p >> 1) + (GS == 1 ? 0 : 2 * (p & 1)), GS == 1 ? p & 1 : 0);
    }
#if !defined(USE_ROCM)
    struct Pair      // both rows of a lane: the 8 values at 8 l of the 8 tiles of a window
    {
        static constexpr int GN = T::G, GS = 8 / GN;
        typename T::template Group<GN> c[8][GS];
        RD_FN void load(const Mat& W, int n0, int w, int lane)
        {
            const int col = min(n0 >> 4, (W.N >> 4) - 1);
            RD_ALL
            for (int t = 0; t < 8; t++)
                RD_ALL
                for (int g = 0; g < GS; g++) c[t][g].load(T::tile(W, 8 * w + t, col), 8 * lane + GN * g);
        }
        RD_FN void run(const Mat&, int, int i, int lane, u32 (&d)[2][4]) const
        {
            RD_ALL
            for (int p = 0; p < 8; p++) {                    // pair p % 4 of tile 2 i + p / 4
                const int j = p & 3, g = 2 * j / GN;
                d[j >> 1][2 * (p >> 2) + (j & 1)] = c[2 * i + (p >> 2)][g].pair(8 * lane + GN * g, j - g * GN / 2);
            }
        }
    };
#endif
};

}  // namespace rd
