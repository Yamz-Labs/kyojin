#pragma once
#include <ATen/Tensor.h>

// ROCm-only fused hyper-connection decode/verify kernels (fused_elt_rocm.cu).

// Qwen4Exp gated hyper-connection decode/verify (T <= 8): fused 128-bit bf16 down+inject + up_mix
void hc_gated_mix_dec
(
    const at::Tensor& n32,      // [T, HC, D] fp32 contiguous
    const at::Tensor& down,     // [R, HC*D] bf16 contiguous
    const at::Tensor& up,       // [HC*D, R] bf16 contiguous
    const at::Tensor& inject,   // [HC, HC*D] bf16 contiguous (or empty if !has_inj)
    at::Tensor& mix_raw,        // [T, R] fp32 scratch
    at::Tensor& mixed,          // [T, D] fp32/bf16/fp16 out
    at::Tensor& inj_out,        // [T, HC] fp32 out (or empty if !has_inj)
    bool has_inj
);

// same, int8 per-row weights (dq = [R + HC, K] down rows then inject rows, uq = [HC*D, R]) + fp32 per-row scales
#define HCQ_GD 128      // hc_gated_mix_dec_q8 group scales: consecutive k per down scale
#define HCQ_GU 64       // consecutive ranks per up scale
void hc_gated_mix_dec_q8(const at::Tensor& n32, const at::Tensor& dq, const at::Tensor& dsc, const at::Tensor& uq, const at::Tensor& usc, at::Tensor& mix_raw, at::Tensor& mixed, at::Tensor& inj_out, bool has_inj);
void hc_gated_mix_dec_q8_rows(const at::Tensor& n32, const at::Tensor& dq, const at::Tensor& dsc, const at::Tensor& uq, const at::Tensor& usc, at::Tensor& mix_raw, at::Tensor& mixed, at::Tensor& inj_out, bool has_inj, int64_t down_rows);
