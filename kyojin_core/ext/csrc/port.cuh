#pragma once

// One-source portability layer for the Kyojin kernels (HIP / gfx11.5 and CUDA / sm_86).
// Every macro expands to the exact construct the ROCm build used before, so the ROCm build is unchanged;
// the CUDA side gets the nearest equivalent. Add a macro here instead of a new #if in a kernel.

#if !defined(USE_ROCM) && (defined(__HIP_PLATFORM_AMD__) || defined(__HIPCC__))
#define USE_ROCM 1
#endif

#define PORT_PRAGMA(x) _Pragma(#x)
// nvcc does not macro-expand the count of "#pragma unroll N"; going through _Pragma expands it first (same pragma on HIP).
#define PORT_UNROLL(n) PORT_PRAGMA(unroll n)

// Inline-asm register class of a 32-bit float: VGPR on AMDGPU, .f32 register on NVPTX.
#if defined(USE_ROCM)
#define PORT_ASM_F32 "v"
#else
#define PORT_ASM_F32 "f"
#endif

// ------------------------------------------------------------------------------------------------
// exl3_dec family (quant/exl3_dec.cu, RDNA wave32 code; one CUDA warp = one RDNA wave).
// ROCm: the gfx11.5 builtins the kernels were written with. CUDA: nearest sm_86 equivalent; same
// values everywhere except PORT_FDOT2_F32 (fp32 rounding of the pair sum may differ from v_dot2_f32_f16).
#if defined(USE_ROCM)
#define PORT_UBFE16(w, s) __builtin_amdgcn_ubfe(w, s, 16)
#define PORT_ALIGNBIT(hi, lo, s) __builtin_amdgcn_alignbit(hi, lo, s)
#define PORT_SAD_U8(a, acc) __builtin_amdgcn_sad_u8(a, 0u, acc)
#define PORT_SAD_HI_U8(a, acc) __builtin_amdgcn_sad_hi_u8(a, 0u, acc)
#define PORT_FDOT2_F32(a, b, acc) __builtin_amdgcn_fdot2(a, b, acc, false)
#define PORT_HFMA2(a, b, c) __builtin_elementwise_fma(a, b, c)
#define PORT_SCHED_BARRIER() __builtin_amdgcn_sched_barrier(0)
#define PORT_LD_STREAM(p) __builtin_nontemporal_load(p)
#define PORT_LD_COHERENT(p) __hip_atomic_load(p, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT)
#define PORT_SHFL_XOR(v, m) __shfl_xor(v, m)
// the value of lane l, the same l in every lane: v_readlane. HIP's __shfl is a ds_bpermute on gfx11, an instruction of the shared memory unit
#define PORT_SHFL(v, l) __builtin_bit_cast(float, __builtin_amdgcn_readlane(__builtin_bit_cast(int, (float)(v)), (int)(l)))
#define PORT_BALLOT(p) ((unsigned) __ballot(p))      // one bit per lane of a 32-lane warp
// wave-uniform u32 into an SGPR (frees the VGPRs a uniform value would hold)
#define PORT_READFIRSTLANE(u) __builtin_amdgcn_readfirstlane(u)
#define PORT_TRAP() __builtin_trap()
#define PORT_F16_BITS_TO_F32(u) ((float) __builtin_bit_cast(_Float16, (unsigned short) (u)))
// u32 -> packed fp16 pair of the kernel's own f16x2 type
#define PORT_AS_F16X2(u) __builtin_bit_cast(f16x2, u)
#else
// (w >> s) & 0xffff
#define PORT_UBFE16(w, s) (((uint32_t) (w) >> (s)) & 0xffffu)
// low 32 bits of ({hi, lo} >> s), s in 0..31: shf.r.wrap
#define PORT_ALIGNBIT(hi, lo, s) __funnelshift_r(lo, hi, s)
// sum of the 4 bytes of a + acc / (that sum << 16) + acc: dp4a against 0x01010101
#define PORT_SAD_U8(a, acc) __dp4a((uint32_t) (a), 0x01010101u, (uint32_t) (acc))
#define PORT_SAD_HI_U8(a, acc) ((__dp4a((uint32_t) (a), 0x01010101u, 0u) << 16) + (uint32_t) (acc))
// acc + a.x * b.x + a.y * b.y in fp32 (fp16 x fp16 products are exact in fp32)
__device__ __forceinline__ float port_fdot2_f32(__half2 a, __half2 b, float acc)
{
    const float2 fa = __half22float2(a), fb = __half22float2(b);
    return fmaf(fa.y, fb.y, fmaf(fa.x, fb.x, acc));
}
#define PORT_FDOT2_F32(a, b, acc) port_fdot2_f32(a, b, acc)
#define PORT_HFMA2(a, b, c) __hfma2(a, b, c)
#define PORT_SCHED_BARRIER() ((void) 0)
#define PORT_LD_STREAM(p) __ldcs(p)
// L2 load, not served from a stale L1 line (reads of other blocks' partials after __threadfence)
#define PORT_LD_COHERENT(p) __ldcg(p)
#define PORT_SHFL_XOR(v, m) __shfl_xor_sync(0xffffffffu, v, m)
#define PORT_SHFL(v, l) __shfl_sync(0xffffffffu, v, l)
#define PORT_BALLOT(p) __ballot_sync(0xffffffffu, p)
#define PORT_READFIRSTLANE(u) (u)
#define PORT_TRAP() __trap()
#define PORT_F16_BITS_TO_F32(u) __half2float(__ushort_as_half((unsigned short) (u)))
// __half2 is not trivially copyable, so no __builtin_bit_cast
__device__ __forceinline__ __half2 port_as_half2(uint32_t u)
{
    __half2 h;
    memcpy(&h, &u, sizeof(h));
    return h;
}
#define PORT_AS_F16X2(u) port_as_half2(u)
#endif

// Byte permute of CUDA's __byte_perm kind: the 16-bit selector carries four 4-bit nibbles, nibble j picks the result byte j
// from the 8 bytes of {a, b}: selector nibble j = byte index of result byte j, 0..3 = a's bytes, 4..7 = b's bytes (bit 3 ignored;
// CUDA __byte_perm semantics). ROCm: v_perm_b32 takes one selector BYTE per result byte (bits 2:0 = index), so the nibbles are
// spread over the 4 selector bytes first (3 shifts/ORs). v_perm_b32's index 0..3 is the SECOND operand (rocwmma blend_impl.hpp:
// "spec's select concatenation i[3:0] = src1 and i[7:4] = src0"), so the operands are passed swapped to keep CUDA's order.
// *p, in device memory. gfx11 reads a pointer the compiler cannot place (from an address table, a field of a struct) by FLAT, which counts as an access to shared
// memory as well: every wait for shared memory then waits for the device memory too, and nothing is read ahead. T: a scalar or a compiler vector.
#if defined(USE_ROCM)
template <class T> __device__ __forceinline__ T port_read(const void* p) { return *(const __attribute__((address_space(1))) T*)p; }
#else
template <class T> __device__ __forceinline__ T port_read(const void* p) { return *reinterpret_cast<const T*>(p); }
#endif

// A barrier that orders shared memory alone, for blocks whose threads trade nothing through device memory. On gfx11 __syncthreads() also empties the vector cache of the
// compute unit, for every wave on it.
#if defined(USE_ROCM)
__device__ __forceinline__ void port_sync_shared()
{
    __builtin_amdgcn_fence(__ATOMIC_RELEASE, "workgroup", "local");
    __builtin_amdgcn_s_barrier();
    __builtin_amdgcn_fence(__ATOMIC_ACQUIRE, "workgroup", "local");
}
#else
__device__ __forceinline__ void port_sync_shared() { __syncthreads(); }
#endif

#if defined(USE_ROCM)
__device__ __forceinline__ uint32_t port_perm_bytes(uint32_t a, uint32_t b, uint32_t sel16)
{
    const uint32_t s = (sel16 & 0x0007u) | ((sel16 & 0x0070u) << 4) | ((sel16 & 0x0700u) << 8) | ((sel16 & 0x7000u) << 12);
    return __builtin_amdgcn_perm(b, a, s);
}
#else
__device__ __forceinline__ uint32_t port_perm_bytes(uint32_t a, uint32_t b, uint32_t sel16)
{
    return __byte_perm(a, b, sel16);
}
#endif

// Standalone ctypes-library runtime helpers (stream type, error check, symbol lookup, read-only load).
#if defined(USE_ROCM)
#define PORT_STREAM_T hipStream_t
#define PORT_LAST_ERROR_OK() (hipGetLastError() == hipSuccess)
#define PORT_LAST_ERROR_INT() ((int)hipGetLastError())
#define PORT_DEVICE_SYNC() hipDeviceSynchronize()
#define PORT_GET_SYMBOL_ADDR(dst, sym) hipGetSymbolAddress((void**)(dst), HIP_SYMBOL(sym))
#define PORT_MEMCPY_FROM_SYMBOL(dst, sym, bytes) hipMemcpyFromSymbol((dst), HIP_SYMBOL(sym), (bytes))
#define PORT_LD_RO(ptr) (*(ptr))
#else
#define PORT_STREAM_T cudaStream_t
#define PORT_LAST_ERROR_OK() (cudaGetLastError() == cudaSuccess)
#define PORT_LAST_ERROR_INT() ((int)cudaGetLastError())
#define PORT_DEVICE_SYNC() cudaDeviceSynchronize()
#define PORT_GET_SYMBOL_ADDR(dst, sym) cudaGetSymbolAddress((void**)(dst), (sym))
#define PORT_MEMCPY_FROM_SYMBOL(dst, sym, bytes) cudaMemcpyFromSymbol((dst), (sym), (bytes))
#define PORT_LD_RO(ptr) __ldg(ptr)
#endif
