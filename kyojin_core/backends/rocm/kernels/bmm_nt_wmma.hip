// Strided batched NT GEMM on the gfx11 fp16 WMMA (v_wmma_f32_16x16x16_f16): C[b][m][n] = sum_k A[b][m][k] * B[b][n][k], fp32 accumulation.
// A and B are read in place through (batch stride, row stride) views, fp16 or bf16 each; bf16 values are converted to fp16 (clamped to the
// fp16 range, = .float().clamp(-65504, 65504).half()) while they are staged to LDS, so no transposed / cast copy of the operands is made.
// C is written in place (fp16 clamped, or bf16 round to nearest even) through its own (batch stride, row stride): e.g. the MLA q absorb
// q [T, H, nope + P] x k_b [H, D_c, nope] -> q_hm [H, T, D_c + P] and the MLA output o [H, T, D_c] x v_b [H, vd, D_c] -> [T, H * vd].
// Optional tail: A columns K .. K + P - 1 are copied (converted) into C columns N .. N + P - 1 (the rope part of the absorbed q).
// Block = 8 waves (2 along M x 4 along N), tile 128 x 128, K steps of 32; the global loads of step k + 1 are issued before the WMMAs of step k.
#include <hip/hip_runtime.h>
#include <stdint.h>

typedef _Float16 half16 __attribute__((ext_vector_type(16)));
typedef float float8 __attribute__((ext_vector_type(8)));
typedef unsigned int u32;
typedef unsigned short u16;

static constexpr int NT = 256, BM = 128, BN = 128, KS = 32, LDK = KS + 8;   // LDK: padded LDS row (fp16 elements), 80 bytes

__device__ __forceinline__ float bf2f(u32 h) { return __builtin_bit_cast(float, h << 16); }
__device__ __forceinline__ u32 f2h(float f)
{
    f = fminf(fmaxf(f, -65504.0f), 65504.0f);
    return __builtin_bit_cast(u16, (_Float16)f);
}
__device__ __forceinline__ u32 f2bf(float f)                  // round to nearest even (finite inputs)
{
    u32 u = __builtin_bit_cast(u32, f);
    return (u + 0x7fffu + ((u >> 16) & 1u)) >> 16;
}

// 8 elements of kind T (0 fp16, 1 bf16) -> 8 fp16
template <int T>
__device__ __forceinline__ uint4 to_h8(uint4 v)
{
    if constexpr (T == 0) {
        return v;
    } else {
        u32 w[4] = {v.x, v.y, v.z, v.w};
        #pragma unroll
        for (int j = 0; j < 4; j++) w[j] = f2h(bf2f(w[j] & 0xffffu)) | (f2h(bf2f(w[j] >> 16)) << 16);
        return make_uint4(w[0], w[1], w[2], w[3]);
    }
}

template <int TA, int TB, int TC>
__global__ void __launch_bounds__(NT) bmm_nt_k(const u16* __restrict__ A, const u16* __restrict__ B, u16* __restrict__ C, int M, int N, int K, int P,
                                               long long sab, int lda, long long sbb, int ldb, long long scb, int ldc)
{
    constexpr int IQ = BM * KS / 8 / NT;     // 8-element items per thread per step and operand (= 2)
    __shared__ __attribute__((aligned(16))) u16 as[BM * LDK];
    __shared__ __attribute__((aligned(16))) u16 bs[BN * LDK];

    const int t = threadIdx.x, lane = t & 31, wv = t >> 5, wm = wv & 1, wn = wv >> 1;
    const int n0 = blockIdx.x * BN, m0 = blockIdx.y * BM, bz = blockIdx.z;
    A += bz * sab;
    B += bz * sbb;
    C += bz * scb;

    uint4 ar[IQ], br[IQ];
    auto load = [&](int ks) {
        #pragma unroll
        for (int q = 0; q < IQ; q++) {
            int it = t + q * NT, row = it / (KS / 8), c = it % (KS / 8);
            bool oka = m0 + row < M, okb = n0 + row < N;
            ar[q] = oka ? *reinterpret_cast<const uint4*>(A + (size_t)(m0 + row) * lda + ks * KS + c * 8) : make_uint4(0, 0, 0, 0);
            br[q] = okb ? *reinterpret_cast<const uint4*>(B + (size_t)(n0 + row) * ldb + ks * KS + c * 8) : make_uint4(0, 0, 0, 0);
        }
    };
    auto store = [&]() {
        #pragma unroll
        for (int q = 0; q < IQ; q++) {
            int it = t + q * NT, row = it / (KS / 8), c = it % (KS / 8);
            *reinterpret_cast<uint4*>(&as[row * LDK + c * 8]) = to_h8<TA>(ar[q]);
            *reinterpret_cast<uint4*>(&bs[row * LDK + c * 8]) = to_h8<TB>(br[q]);
        }
    };

    float8 acc[4][2];
    #pragma unroll
    for (int a = 0; a < 4; a++) { acc[a][0] = float8{0, 0, 0, 0, 0, 0, 0, 0}; acc[a][1] = acc[a][0]; }

    const int nk = K / KS;
    load(0);
    store();
    __syncthreads();
    for (int ks = 0; ks < nk; ks++) {
        if (ks + 1 < nk) load(ks + 1);
        #pragma unroll
        for (int kk = 0; kk < KS / 16; kk++) {
            half16 b0 = *reinterpret_cast<const half16*>(&bs[(wn * 32 + (lane & 15)) * LDK + kk * 16]);
            half16 b1 = *reinterpret_cast<const half16*>(&bs[(wn * 32 + 16 + (lane & 15)) * LDK + kk * 16]);
            #pragma unroll
            for (int a = 0; a < 4; a++) {
                half16 av = *reinterpret_cast<const half16*>(&as[(wm * 64 + a * 16 + (lane & 15)) * LDK + kk * 16]);
                acc[a][0] = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(av, b0, acc[a][0]);
                acc[a][1] = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(av, b1, acc[a][1]);
            }
        }
        if (ks + 1 < nk) {
            __syncthreads();
            store();
            __syncthreads();
        }
    }
    #pragma unroll
    for (int a = 0; a < 4; a++) {
        #pragma unroll
        for (int i = 0; i < 8; i++) {
            int r = m0 + wm * 64 + a * 16 + 2 * i + (lane >> 4);
            if (r >= M) continue;
            #pragma unroll
            for (int h = 0; h < 2; h++) {
                int c = n0 + wn * 32 + h * 16 + (lane & 15);
                if (c < N) C[(size_t)r * ldc + c] = (u16)(TC == 0 ? f2h(acc[a][h][i]) : f2bf(acc[a][h][i]));
            }
        }
    }
    if (P > 0 && blockIdx.x == 0) {          // tail copy A[:, K : K + P] -> C[:, N : N + P] (TC == 0 only, checked by the launcher)
        const int pi = P / 8;
        for (int it = t; it < BM * pi; it += NT) {
            int row = it / pi, c = it % pi;
            if (m0 + row < M)
                *reinterpret_cast<uint4*>(C + (size_t)(m0 + row) * ldc + N + c * 8) =
                    to_h8<TA>(*reinterpret_cast<const uint4*>(A + (size_t)(m0 + row) * lda + K + c * 8));
        }
    }
}

template <int TA, int TB, int TC>
static void go(const void* a, const void* b, void* c, int M, int N, int K, int P, int nb, long long sab, int lda, long long sbb, int ldb,
               long long scb, int ldc, hipStream_t st)
{
    dim3 g((N + BN - 1) / BN, (M + BM - 1) / BM, nb);
    bmm_nt_k<TA, TB, TC><<<g, NT, 0, st>>>((const u16*)a, (const u16*)b, (u16*)c, M, N, K, P, sab, lda, sbb, ldb, scb, ldc);
}

extern "C" {
int bmm_nt_api() { return 1; }
// kinds: 0 fp16, 1 bf16. K % 32 == 0, P % 8 == 0 (P > 0 only with c_kind 0); every stride a multiple of 8 elements and every base 16-byte
// aligned (checked by the caller). Returns 0, or < 0 when refused (nothing launched).
int bmm_nt_launch(const void* a, int a_kind, const void* b, int b_kind, void* c, int c_kind, int M, int N, int K, int P, int nb,
                  long long sab, int lda, long long sbb, int ldb, long long scb, int ldc, void* stream)
{
    if (M < 1 || N < 1 || nb < 1 || nb > 65535 || K < KS || K % KS || P < 0 || P % 8 || (P && c_kind != 0)) return -1;
    if (a_kind < 0 || a_kind > 1 || b_kind < 0 || b_kind > 1 || c_kind < 0 || c_kind > 1) return -2;
    hipStream_t st = (hipStream_t)stream;
    const int key = a_kind * 4 + b_kind * 2 + c_kind;
    switch (key) {
    case 0: go<0, 0, 0>(a, b, c, M, N, K, P, nb, sab, lda, sbb, ldb, scb, ldc, st); break;
    case 1: go<0, 0, 1>(a, b, c, M, N, K, P, nb, sab, lda, sbb, ldb, scb, ldc, st); break;
    case 2: go<0, 1, 0>(a, b, c, M, N, K, P, nb, sab, lda, sbb, ldb, scb, ldc, st); break;
    case 3: go<0, 1, 1>(a, b, c, M, N, K, P, nb, sab, lda, sbb, ldb, scb, ldc, st); break;
    case 4: go<1, 0, 0>(a, b, c, M, N, K, P, nb, sab, lda, sbb, ldb, scb, ldc, st); break;
    case 5: go<1, 0, 1>(a, b, c, M, N, K, P, nb, sab, lda, sbb, ldb, scb, ldc, st); break;
    case 6: go<1, 1, 0>(a, b, c, M, N, K, P, nb, sab, lda, sbb, ldb, scb, ldc, st); break;
    default: go<1, 1, 1>(a, b, c, M, N, K, P, nb, sab, lda, sbb, ldb, scb, ldc, st); break;
    }
    return hipGetLastError() == hipSuccess ? 0 : -4;
}
}
