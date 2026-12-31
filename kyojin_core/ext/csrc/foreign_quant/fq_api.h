// Host entry points of the foreign-quant kernels (fq_dequant*.cu,
// fq_gemv*.cu, bound in bindings.cpp). Portable CUDA/HIP.
#pragma once

#include <torch/extension.h>

void fq_dequant_q8_0(torch::Tensor packed, torch::Tensor out);
void fq_dequant_iq2_xxs(torch::Tensor packed, torch::Tensor out);
void fq_dequant_nvfp4(torch::Tensor packed, torch::Tensor scales, double global_scale, torch::Tensor out);
void fq_gemv_q8_0(torch::Tensor x, torch::Tensor packed, torch::Tensor out);
void fq_gemv_iq2_xxs(torch::Tensor x, torch::Tensor packed, torch::Tensor out);
void fq_gemv_nvfp4(torch::Tensor x, torch::Tensor packed, torch::Tensor scales, double global_scale,
                   torch::Tensor out, bool pair = true);
// q8_1-activation path (fq_gemv_q8.cu): quantize + integer-dp4a dots.
torch::Tensor fq_q8_scratch(int dev, int M, int K);
void fq_quant_q8_1_rows(torch::Tensor x, torch::Tensor qb);
void fq_gemv_iq2_xxs_q8(torch::Tensor qb, torch::Tensor packed, torch::Tensor out);
void fq_gemv_nvfp4_q8(torch::Tensor qb, torch::Tensor packed, torch::Tensor scales,
                      double global_scale, torch::Tensor out);
void fq_gemv_q8_0_q8(torch::Tensor qb, torch::Tensor packed, torch::Tensor out);
// Unfused dequant-to-fp16 for the K-quants + IQ4_XS (fq_dequant_kq.cu):
// packed = raw GGUF bytes [N, Kb*bb] (bb = 144/176/210/136 B per
// 256-block), out = fp16 [N, K] with K = Kb*256. Bitwise-identical to
// dequant_row(blocks, fmt).astype(np.float16) in foreign_quant/k_quants.py.
void fq_dequant_q4_k(torch::Tensor packed, torch::Tensor out);
void fq_dequant_kq_grouped(torch::Tensor ptrs, torch::Tensor out, int64_t e0, int64_t ec, int64_t n, int64_t k, int64_t fmt);
void fq_dequant_q5_k(torch::Tensor packed, torch::Tensor out);
void fq_dequant_q6_k(torch::Tensor packed, torch::Tensor out);
void fq_dequant_iq4_xs(torch::Tensor packed, torch::Tensor out);
void fq_dequant_q3_k(torch::Tensor packed, torch::Tensor out);
// Unfused dequant-to-fp16 for GGUF IQ-quants + Q2_K (fq_dequant_iq.cu).
void fq_dequant_q2_k(torch::Tensor packed, torch::Tensor out);
void fq_dequant_iq2_xs(torch::Tensor packed, torch::Tensor out);
void fq_dequant_iq2_s(torch::Tensor packed, torch::Tensor out);
void fq_dequant_iq3_xxs(torch::Tensor packed, torch::Tensor out);
void fq_dequant_iq3_s(torch::Tensor packed, torch::Tensor out);
void fq_dequant_iq1_m(torch::Tensor packed, torch::Tensor out);
void fq_dequant_iq4_nl(torch::Tensor packed, torch::Tensor out);
void fq_dequant_iq_grouped(torch::Tensor ptrs, torch::Tensor out, int64_t e0, int64_t ec, int64_t n, int64_t k, int64_t fmt);
// q8_1-activation K-quant + IQ-quant decode GEMV (fq_gemv_kq.cu, fq_gemv_iq.cu).
// qb = caller-quantized activations (fq_quant_q8_1_rows); packed = raw GGUF
// bytes [N, nb*block_bytes].
void fq_gemv_q4_k_q8(torch::Tensor qb, torch::Tensor packed, torch::Tensor out);
void fq_gemv_q5_k_q8(torch::Tensor qb, torch::Tensor packed, torch::Tensor out);
void fq_gemv_q6_k_q8(torch::Tensor qb, torch::Tensor packed, torch::Tensor out);
void fq_gemv_iq4_xs_q8(torch::Tensor qb, torch::Tensor packed, torch::Tensor out);
void fq_gemv_q3_k_q8(torch::Tensor qb, torch::Tensor packed, torch::Tensor out);
void fq_gemv_q2_k_q8(torch::Tensor qb, torch::Tensor packed, torch::Tensor out);
void fq_gemv_iq2_xs_q8(torch::Tensor qb, torch::Tensor packed, torch::Tensor out);
void fq_gemv_iq2_s_q8(torch::Tensor qb, torch::Tensor packed, torch::Tensor out);
void fq_gemv_iq3_xxs_q8(torch::Tensor qb, torch::Tensor packed, torch::Tensor out);
void fq_gemv_iq3_s_q8(torch::Tensor qb, torch::Tensor packed, torch::Tensor out);
void fq_gemv_iq1_m_q8(torch::Tensor qb, torch::Tensor packed, torch::Tensor out);
void fq_gemv_iq4_nl_q8(torch::Tensor qb, torch::Tensor packed, torch::Tensor out);
// q8_1-activation grouped MoE for KQ/IQ4_XS SwiGLU experts (fq_moe_kq.cu):
// gate/up/down_ptrs = per-expert base addresses (E int64);
// strides are per-row bytes; partial = [S, K] float scratch.
void fq_moe_q4k_grouped_q8(torch::Tensor h, torch::Tensor sel, torch::Tensor wts,
                           torch::Tensor gate_ptrs, torch::Tensor up_ptrs,
                           torch::Tensor down_ptrs,
                           int64_t gate_stride, int64_t up_stride, int64_t down_stride,
                           torch::Tensor partial, torch::Tensor out, float clamp_lim = 0.0f);
void fq_moe_q5k_grouped_q8(torch::Tensor h, torch::Tensor sel, torch::Tensor wts,
                           torch::Tensor gate_ptrs, torch::Tensor up_ptrs,
                           torch::Tensor down_ptrs,
                           int64_t gate_stride, int64_t up_stride, int64_t down_stride,
                           torch::Tensor partial, torch::Tensor out, float clamp_lim = 0.0f);
void fq_moe_q6k_grouped_q8(torch::Tensor h, torch::Tensor sel, torch::Tensor wts,
                           torch::Tensor gate_ptrs, torch::Tensor up_ptrs,
                           torch::Tensor down_ptrs,
                           int64_t gate_stride, int64_t up_stride, int64_t down_stride,
                           torch::Tensor partial, torch::Tensor out, float clamp_lim = 0.0f);
void fq_moe_iq4xs_grouped_q8(torch::Tensor h, torch::Tensor sel, torch::Tensor wts,
                             torch::Tensor gate_ptrs, torch::Tensor up_ptrs,
                             torch::Tensor down_ptrs,
                             int64_t gate_stride, int64_t up_stride, int64_t down_stride,
                             torch::Tensor partial, torch::Tensor out, float clamp_lim = 0.0f);
void fq_moe_q3k_grouped_q8(torch::Tensor h, torch::Tensor sel, torch::Tensor wts,
                           torch::Tensor gate_ptrs, torch::Tensor up_ptrs,
                           torch::Tensor down_ptrs,
                           int64_t gate_stride, int64_t up_stride, int64_t down_stride,
                           torch::Tensor partial, torch::Tensor out, float clamp_lim = 0.0f);
void fq_moe_kq_grouped_mixed_q8(torch::Tensor h, torch::Tensor sel, torch::Tensor wts,
                                torch::Tensor gate_ptrs, torch::Tensor up_ptrs,
                                torch::Tensor down_ptrs,
                                int64_t gate_stride, int64_t up_stride, int64_t down_stride,
                                int64_t fmt_ug, int64_t fmt_down,
                                torch::Tensor partial, torch::Tensor out, float clamp_lim = 0.0f, int64_t fmt_up = -1);
#if defined(USE_ROCM)
// Decode MoE (R <= 8) for Q4_K / Q3_K gate-up + Q4_K down (fq_moe_dec.cu): same args as fq_moe_kq_grouped_mixed_q8, bit-equal; false = outside the instantiated shapes (caller keeps the stock launch).
bool q8_moe_dec(torch::Tensor h, torch::Tensor sel, torch::Tensor wts, torch::Tensor gate_ptrs, torch::Tensor up_ptrs, torch::Tensor down_ptrs,
                int64_t gate_stride, int64_t up_stride, int64_t down_stride, int64_t fmt_ug, int64_t fmt_down, torch::Tensor partial,
                torch::Tensor out, double clamp_lim);
#endif
// Grouped K-quant prefill MoE (fq_moe_prefill_kq.cu): expert-sorted rows, packed experts read in place, fp32 accumulation.
// fmt ids as above (0 q4_k, 1 q5_k, 4 q3_k supported).
bool fq_moe_prefill_kq_supported(int64_t fmt);
void fq_moe_prefill_kq(torch::Tensor xs, torch::Tensor offs, torch::Tensor inv, torch::Tensor w,
                       torch::Tensor gate_ptrs, torch::Tensor up_ptrs, torch::Tensor down_ptrs,
                       int64_t gate_stride, int64_t up_stride, int64_t down_stride,
                       int64_t fmt_ug, int64_t fmt_down, int64_t inter,
                       torch::Tensor act, torch::Tensor ys, torch::Tensor out, double clamp_lim = 0.0);
