#pragma once

#include "codebook.cuh"
#if defined(EXL3_DQ_QUAD)
#include "exl3_quad.cuh"
#endif

// Eight states (the upper halves are ignored) -> the four weight pairs of a tile's lane
template <int cb>
__device__ __forceinline__ void decode_w8(uint32_t w0, uint32_t w1, uint32_t w2, uint32_t w3, uint32_t w4, uint32_t w5, uint32_t w6, uint32_t w7, FragB& frag0, FragB& frag1)
{
#if defined(EXL3_DQ_QUAD)
    uint32_t w[8] = { w0, w1, w2, w3, w4, w5, w6, w7 }, h[4];
    // plain constants: the compiler keeps them in scalar registers across the k loop
    const exl3dec::DecConst c = cb == 2 ? exl3dec::DecConst{ 0x83DCD12Du, 0x64006400u, 0, 0, 0x83DC0000u }
        : cb == 1 ? exl3dec::DecConst{ 0xCBAC1FEDu, 0u, 0x8fff8fffu, 0x3b603b60u, 0xCBAC0000u } : exl3dec::DecConst{ 89226354u, 64248484u, 0x8fff8fffu, 0x3b603b60u, 0x05510000u };
    exl3dec::quad_decode<cb>(w, h, c);
    #pragma unroll
    for (int i = 0; i < 4; i++)
    {
        half2 v = half2_uint32(h[i]).as_half2;
        if constexpr (cb == 2) v = __hfma2(v, half2_uint32(0x1eee1eeeu).as_half2, half2_uint32(0xc931c931u).as_half2);
        (i < 2 ? frag0 : frag1)[i & 1] = v;
    }
#else
    frag0[0] = decode_3inst_2_w16<cb>(w0 & 0xffff, w1 & 0xffff);
    frag0[1] = decode_3inst_2_w16<cb>(w2 & 0xffff, w3 & 0xffff);
    frag1[0] = decode_3inst_2_w16<cb>(w4 & 0xffff, w5 & 0xffff);
    frag1[1] = decode_3inst_2_w16<cb>(w6 & 0xffff, w7 & 0xffff);
#endif
}

__device__ __forceinline__ uint32_t fshift(const uint32_t b, const uint32_t a, int shift)
{
     uint64_t merged = ((uint64_t)a << 32) | (uint64_t) b;
     return (uint32_t)(merged >> shift);

    // Conditional funnel shift is somehow no longer faster
    // if (shift < 32) return __funnelshift_r(b, a, shift);
    // return a >> (shift - 32);
}

template <int bits, int cb>
__device__ __forceinline__ half dq(const uint32_t* ptr, int t_offset)
{
    int b0 = t_offset * bits + bits - 16 + 256 * bits;  // bit index, start of word0
    int b1 = b0 + 16;                                   // bit index, end of word0
    int i0 = b0 / 32;                                   // uint32 containing first bit of word0
    int i1 = (b1 - 1) / 32;                             // uint32 containing last bit of word0, may be == i0
    int s0 = (i1 + 1) * 32 - b1;                        // shift value to align word1 to 32-bit boundary

    // Load 32 or 64 bits containing word0
    uint32_t a = ptr[i0 % (bits * 256 / 32)];
    uint32_t b = ptr[i1 % (bits * 256 / 32)];

    // Shift into place
    uint32_t w0 = __funnelshift_r(b, a, s0) & 0xffff;
    return decode_3inst<cb>(w0);
}

template <int bits, int cb>
__device__ __forceinline__ half2 dq2(const uint32_t* ptr, int t_offset)
{
    int b0 = t_offset * bits + bits - 16 + 256 * bits;  // bit index, start of word0
    int b1 = b0 + 16;                                   // bit index, end of word0
    int i0 = b0 / 32;                                   // uint32 containing first bit of word0
    int i1 = (b1 - 1) / 32;                             // uint32 containing last bit of word0, may be == i0
    int s0 = (i1 + 1) * 32 - b1;                        // shift value to align word1 to 32-bit boundary

    // Load 32 or 64 bits containing word0
    uint32_t a = ptr[i0 % (bits * 256 / 32)];
    uint32_t b = ptr[i1 % (bits * 256 / 32)];

    // Shift into place
    uint32_t w1 = __funnelshift_r(b, a, s0)        & 0xffff;
    uint32_t w0 = __funnelshift_r(b, a, s0 + bits) & 0xffff;
    return decode_3inst_2_w16<cb>(w0, w1);
}

template <int bits>
__device__ __forceinline__ void dq4_words(const uint32_t* ptr, int t_offset, uint32_t* w)
{
    int b0 = (t_offset + 257) * bits - 16;      // start of first word
    int b1 = b0 + 3 * bits;                     // start of last word
    int b2 = b1 + 16;                           // end of last word
    int i0 = b0 / 32;                           // uint32 containing first bit of first word
    int i2 = (b2 - 1) / 32;                     // uint32 containing last bit of last word, may be == i0
    int s2 = (i2 + 1) * 32 - b2;                // shift value to align last word to 32-bit boundary

    uint32_t a = ptr[i0 % (bits * 256 / 32)];
    uint32_t b = ptr[i2 % (bits * 256 / 32)];
    w[3] = fshift(b, a, s2) & 0xffff;
    w[2] = fshift(b, a, s2 + bits) & 0xffff;
    w[1] = fshift(b, a, s2 + bits * 2) & 0xffff;
    w[0] = fshift(b, a, s2 + bits * 3) & 0xffff;
}

template <int bits, int cb>
__device__ __forceinline__ void dq4(const uint32_t* ptr, int t_offset, FragB& frag)
{
    uint32_t w[4];
    dq4_words<bits>(ptr, t_offset, w);
    frag[0] = decode_3inst_2_w16<cb>(w[0], w[1]);
    frag[1] = decode_3inst_2_w16<cb>(w[2], w[3]);
}

template <int bits, int cb>
__device__ __forceinline__ void dq2x2(const uint32_t* ptr, int t_offset, FragB& frag)
{
    #pragma unroll
    for (int i = 0; i < 2; ++i)
    {
        int b0 = (t_offset + 2 * i + 257) * bits - 16;  // start of first word
        int b1 = b0 + 1 * bits;                         // start of last word
        int b2 = b1 + 16;                               // end of last word
        int i0 = b0 / 32;                               // uint32 containing first bit of first word
        int i2 = (b2 - 1) / 32;                         // uint32 containing last bit of last word, may be == i0
        int s2 = (i2 + 1) * 32 - b2;                    // shift value to align last word to 32-bit boundary

        uint32_t a = ptr[i0 % (bits * 256 / 32)];
        uint32_t b = ptr[i2 % (bits * 256 / 32)];
        uint32_t w1 = fshift(b, a, s2)        & 0xffff;
        uint32_t w0 = fshift(b, a, s2 + bits) & 0xffff;
        half2 d0d1 = decode_3inst_2_w16<cb>(w0, w1);
        frag[i] = d0d1;
    }
}

template <int bits, int cb, int align>
__device__ __forceinline__ void dq8(const uint32_t* ptr, int t_offset, FragB& frag0, FragB& frag1)
{
    int b1 = (t_offset + 257) * bits;               // end of first word
    int b0 = b1 - 16;                               // start of first word
    int b2 = b1 + bits * 7;
    int i0 = b0 / 32;                               // uint32 containing first bit of word0
    int i2 = (b2 - 1) / 32;                         // uint32 containing last bit of word0, may be == i0
    int s2 = (i2 + 1) * 32 - b2;                    // shift value to align last word to 32-bit boundary

    uint32_t a = ptr[i0 % (bits * 256 / 32)];
    uint32_t b = ptr[i2 % (bits * 256 / 32)];
    uint32_t w0, w1, w2, w3, w4, w5, w6, w7;
    if constexpr (align == 1)
    {
        w7 = fshift(b, a, s2);
        w6 = fshift(b, a, s2 + bits);
        w5 = fshift(b, a, s2 + bits * 2);
        w4 = fshift(b, a, s2 + bits * 3);
        w3 = fshift(b, a, s2 + bits * 4);
        w2 = fshift(b, a, s2 + bits * 5);
        w1 = fshift(b, a, s2 + bits * 6);
        w0 = fshift(b, a, s2 + bits * 7);
    }
    if constexpr (align == 2)
    {
        w7 = fshift(b, a, s2);
        w6 = w7 >> bits;
        w5 = fshift(b, a, s2 + bits * 2);
        w4 = w5 >> bits;
        w3 = fshift(b, a, s2 + bits * 4);
        w2 = w3 >> bits;
        w1 = fshift(b, a, s2 + bits * 6);
        w0 = w1 >> bits;
    }
    if constexpr (align == 4)
    {
        w7 = fshift(b, a, s2);
        w6 = w7 >> bits;
        w5 = w6 >> bits;
        w4 = w5 >> bits;
        w3 = fshift(b, a, s2 + bits * 4);
        w2 = w3 >> bits;
        w1 = w2 >> bits;
        w0 = w1 >> bits;
    }
    if constexpr (align == 8)
    {
        w7 = fshift(b, a, s2);
        w6 = w7 >> bits;
        w5 = w6 >> bits;
        w4 = w5 >> bits;
        w3 = w4 >> bits;
        w2 = w3 >> bits;
        w1 = w2 >> bits;
        w0 = w1 >> bits;
    }
    decode_w8<cb>(w0, w1, w2, w3, w4, w5, w6, w7, frag0, frag1);
}

template <int cb>
__device__ __forceinline__ void dq8_aligned_4bits(const uint32_t* ptr, int t_offset, FragB& frag0, FragB& frag1)
{
    uint32_t i0, i1, a, b, s, w0, w1, w2, w3, w4, w5, w6, w7;
    i1 = t_offset >> 3;
    i0 = (i1 + 31) & 31;
    a = ptr[i0];
    b = ptr[i1];
    FSHF_IMM(s, b, a, 20);
    w7 = b & 0xffff;
    BFE16_IMM(w6, b, 4);
    BFE16_IMM(w5, b, 8);
    BFE16_IMM(w4, b, 12);
    BFE16_IMM(w3, b, 16);
    w2 = s & 0xffff;
    BFE16_IMM(w1, s, 4);
    BFE16_IMM(w0, s, 8);
    decode_w8<cb>(w0, w1, w2, w3, w4, w5, w6, w7, frag0, frag1);
}

template <int cb>
__device__ __forceinline__ void dq8_aligned_2bits(const uint32_t* ptr, int t_offset, FragB& frag0, FragB& frag1)
{
    uint32_t i0, i1, a, b, w0, w1, w2, w3, w4, w5, w6, w7;
    i1 = t_offset >> 4;
    i0 = (i1 + 15) & 15;
    a = ptr[i0];
    b = ptr[i1];
    b = fshift(b, a, ((~t_offset) & 8) << 1);
    w7 = b & 0xffff;
    BFE16_IMM(w6, b, 2);
    BFE16_IMM(w5, b, 4);
    BFE16_IMM(w4, b, 6);
    BFE16_IMM(w3, b, 8);
    BFE16_IMM(w2, b, 10);
    BFE16_IMM(w1, b, 12);
    BFE16_IMM(w0, b, 14);
    decode_w8<cb>(w0, w1, w2, w3, w4, w5, w6, w7, frag0, frag1);
}

template <int cb>
__device__ __forceinline__ void dq8_aligned_1bit(const uint32_t* ptr, int t_offset, FragB& frag0, FragB& frag1)
{
    uint32_t i0, i1, a, b, w0, w1, w2, w3, w4, w5, w6, w7;
    i1 = t_offset >> 5;
    i0 = (i1 + 7) & 7;
    a = ptr[i0];
    b = ptr[i1];
    b = fshift(b, a, ((~t_offset) & 24));
    w7 = b & 0xffff;
    BFE16_IMM(w6, b, 1);
    BFE16_IMM(w5, b, 2);
    BFE16_IMM(w4, b, 3);
    BFE16_IMM(w3, b, 4);
    BFE16_IMM(w2, b, 5);
    BFE16_IMM(w1, b, 6);
    BFE16_IMM(w0, b, 7);
    decode_w8<cb>(w0, w1, w2, w3, w4, w5, w6, w7, frag0, frag1);
}


template <int cb>
__device__ __forceinline__ void dq8_aligned_4bits_bfe64(const uint32_t* ptr, int t_offset, FragB& frag0, FragB& frag1)
{
    int i1 = t_offset / 8;
    int i0 = (i1 + 31) % 32;
    uint32_t a = ptr[i0];
    uint32_t b = ptr[i1];
    uint32_t w7 = bfe64(b, a, 0, 16);
    uint32_t w6 = bfe64(b, a, 4, 16);
    uint32_t w5 = bfe64(b, a, 8, 16);
    uint32_t w4 = bfe64(b, a, 12, 16);
    uint32_t w3 = bfe64(b, a, 16, 16);
    uint32_t w2 = bfe64(b, a, 20, 16);
    uint32_t w1 = bfe64(b, a, 24, 16);
    uint32_t w0 = bfe64(b, a, 28, 16);
    decode_w8<cb>(w0, w1, w2, w3, w4, w5, w6, w7, frag0, frag1);
}

template <int KA, int cb>
__device__ __forceinline__ void dq8_half(const uint32_t* ptr, int t_offset, FragB& frag0, FragB& frag1)
{
    constexpr int bits2 = 2 * KA + 1;
    constexpr int words = 4 * bits2;
    constexpr int gspan = 18 + 3 * KA;
    const int e7 = ((t_offset >> 1) + 4) * bits2 + 128 * bits2;
    const int e3 = e7 - 2 * bits2;
    uint32_t w0, w1, w2, w3, w4, w5, w6, w7;
    {
        const int hi = (e7 - 1) / 32;
        const int lo = (e7 - gspan) / 32;
        const int shift = (hi + 1) * 32 - e7;
        const uint32_t a = ptr[lo % words];
        const uint32_t b = ptr[hi % words];
        w7 = fshift(b, a, shift);
        w6 = w7 >> (KA + 1);
        w5 = w6 >> KA;
        w4 = w5 >> (KA + 1);
    }
    {
        const int hi = (e3 - 1) / 32;
        const int lo = (e3 - gspan) / 32;
        const int shift = (hi + 1) * 32 - e3;
        const uint32_t a = ptr[lo % words];
        const uint32_t b = ptr[hi % words];
        w3 = fshift(b, a, shift);
        w2 = w3 >> (KA + 1);
        w1 = w2 >> KA;
        w0 = w1 >> (KA + 1);
    }
    decode_w8<cb>(w0, w1, w2, w3, w4, w5, w6, w7, frag0, frag1);
}

template <int bits, int cb, bool half_k = false>
__device__ __forceinline__ void dq_dispatch(const uint32_t* ptr, int idx, FragB& frag0, FragB& frag1)
{
    if constexpr (half_k)
    {
        dq8_half<bits, cb>(ptr, idx, frag0, frag1);
    }
    else if constexpr (bits == 1)
    {
        dq8_aligned_1bit<cb>(ptr, idx, frag0, frag1);
    }
    else if constexpr (bits == 2)
    {
        dq8_aligned_2bits<cb>(ptr, idx, frag0, frag1);
    }
    else if constexpr (bits == 3)
    {
        dq8<bits, cb, 4>(ptr, idx, frag0, frag1);
    }
    else if constexpr (bits == 4)
    {
        dq8_aligned_4bits<cb>(ptr, idx, frag0, frag1);
    }
    else if constexpr (bits == 5)
    {
        uint32_t w[8];
        dq4_words<bits>(ptr, idx, w);
        dq4_words<bits>(ptr, idx + 4, w + 4);
        decode_w8<cb>(w[0], w[1], w[2], w[3], w[4], w[5], w[6], w[7], frag0, frag1);
    }
    else if constexpr (bits == 6)
    {
        uint32_t w[8];
        dq4_words<bits>(ptr, idx, w);
        dq4_words<bits>(ptr, idx + 4, w + 4);
        decode_w8<cb>(w[0], w[1], w[2], w[3], w[4], w[5], w[6], w[7], frag0, frag1);
    }
    else if constexpr (bits == 7)
    {
        dq2x2<bits, cb>(ptr, idx, frag0);
        dq2x2<bits, cb>(ptr, idx + 4, frag1);
    }
    else if constexpr (bits == 8)
    {
        uint32_t w[8];
        dq4_words<bits>(ptr, idx, w);
        dq4_words<bits>(ptr, idx + 4, w + 4);
        decode_w8<cb>(w[0], w[1], w[2], w[3], w[4], w[5], w[6], w[7], frag0, frag1);
    }
}