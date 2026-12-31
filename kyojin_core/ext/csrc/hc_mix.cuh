#pragma once
#include <ATen/Tensor.h>

// Gated hyper-connection decode/verify (T = 1..8): ROCm in fused_elt_rocm.cu, CUDA in hc_mix_cuda.cu (same kernels).
// n32 [T, HC, D] fp32 normed streams; down [R, HC*D] / up [HC*D, R] / inject [HC, HC*D] bf16; mixed [T, D] f32/bf16/f16;
// mix_raw [T, R] fp32 scratch; inj_out [T, HC] fp32 = 2 * sigmoid(inject . n / HC) when has_inj.
void hc_gated_mix_dec
(
    const at::Tensor& n32,
    const at::Tensor& down,
    const at::Tensor& up,
    const at::Tensor& inject,
    at::Tensor& mix_raw,
    at::Tensor& mixed,
    at::Tensor& inj_out,
    bool has_inj
);

