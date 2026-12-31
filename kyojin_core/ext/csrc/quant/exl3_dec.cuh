#pragma once

#include <ATen/Tensor.h>

// Batch-1 EXL3 decode kernels for RDNA3.5 (gfx1151): one lane owns one 16x16 trellis tile, the
// bit windows sit at compile-time positions (fully unrolled decode, no LDS staging, no shuffles),
// fp32 accumulation through v_dot2_f32_f16. The input Hadamard (suh, H128) runs in
// the block prologue, the output Hadamard (H128, svh) in the epilogue of the last block to finish
// a 512-column strip, so one launch covers what the generic path does in three.
//
// K (bits per weight) in {2, 2.5, 3, 4, 5, 6}. `mcg` selects the codebook for all matrices of a
// launch (uniform per layer): false = mul1, true = mcg (GLM-5.3-Flash packs).
// The two templates decode bit-identically to their codebook's reference decode; only the
// summation order differs from the reconstruct+hgemm path.

#if defined(USE_ROCM) || defined(EXL3_PORT_DEC)

// y[N] = x[K] @ W, x fp16 [1, K], out fp16 or fp32 [1, N]. `scratch` is a float32 workspace and
// `counters` an int32 workspace (zeroed once, left zeroed by every call), see exl3_dec_workspace.
void exl3_dec_gemv
(
    const at::Tensor& x,
    const at::Tensor& trellis,
    const at::Tensor& suh,
    const at::Tensor& svh,
    at::Tensor& out,
    at::Tensor& scratch,
    at::Tensor& counters,
    double K,
    int mcg = 0,
    const c10::optional<at::Tensor>& epi_gate = c10::nullopt,
    const c10::optional<at::Tensor>& epi_add = c10::nullopt
);
// epi_gate / epi_add (fp16 out only): out = [sigmoid(epi_gate[0]) *] half(y) [+ epi_add], bit-identical to the unfused gate then add<Half>
// (sigmoid and the product in fp32, each result rounded to fp16). epi_add [N] must not alias out.

// Up to 8 GEMVs in one launch with per-launch control of the k-split. x_job_stride > 0: x is [n, K] and matrix i reads row i
// (grouped projections, e.g. the 8 o_a groups); 0: all matrices share x [1, K]. strips_hint > 0: ktw/kbs are chosen as for a
// launch of that many 512-column strips (pass the strips of ONE equivalent single call to stay bit-identical to separate calls).
void exl3_dec_gemv_x
(
    const at::Tensor& x,
    const std::vector<at::Tensor>& trellis,
    const std::vector<at::Tensor>& suh,
    const std::vector<at::Tensor>& svh,
    const std::vector<at::Tensor>& out,
    at::Tensor& scratch,
    at::Tensor& counters,
    const std::vector<double>& K,
    int mcg,
    int64_t x_job_stride,
    int64_t strips_hint
);

// Up to 4 GEMVs sharing one input x in one launch (e.g. q/k/v projections). All matrices must
// share K and the codebook.
void exl3_dec_gemv_multi
(
    const at::Tensor& x,
    const std::vector<at::Tensor>& trellis,
    const std::vector<at::Tensor>& suh,
    const std::vector<at::Tensor>& svh,
    const std::vector<at::Tensor>& out,
    at::Tensor& scratch,
    at::Tensor& counters,
    const std::vector<double>& K,
    int mcg = 0
);

// R-row dense GEMV: y[R, N] = x[R, K] @ W, one launch, each weight tile decoded once
// and applied to every row -- bit-exact vs R independent exl3_dec_gemv calls PROVIDED the caller
// doesn't touch EXL3_DEC_KTW/EXL3_DEC_MIN_BLOCKS/EXL3_DEC_KBS differently between the two (same
// pick_ktw/kbs_of call as batch-1). x must be contiguous [R, K]; no strided (x_gstride) form yet.
// mcg: codebook as in exl3_dec_gemv (glm-mtp step 8); row j stays bit-equal to exl3_dec_gemv(.., mcg).
// scratch/counters sized like exl3_dec_gemv_multi's but R times over (R * kbs * sum(N_i) floats,
// R * sum(strips_i) ints) -- pass a dedicated workspace, not the shared dec_workspace().
void exl3_dec_gemv_r
(
    const at::Tensor& x,
    const at::Tensor& trellis,
    const at::Tensor& suh,
    const at::Tensor& svh,
    at::Tensor& out,
    at::Tensor& scratch,
    at::Tensor& counters,
    double K,
    int mcg = 0
);

void exl3_dec_gemv_r_many
(
    const at::Tensor& x,
    const std::vector<at::Tensor>& trellis,
    const std::vector<at::Tensor>& suh,
    const std::vector<at::Tensor>& svh,
    const std::vector<at::Tensor>& out,
    at::Tensor& scratch,
    at::Tensor& counters,
    const std::vector<double>& K,
    int mcg = 0,
    int64_t strips_hint = 0
);

// Routed MoE for 1 token: out[H] (fp32) = sum_s w[s] * down_e(silu(gate_e(x)) * up_e(x)), e = sel[s].
// Pointer tables (int64 device, one entry per expert) as built by MultiLinear. Two launches.
// act: fp16 [topk, I] workspace. accumulate: out += sum (out holds the fp32 residual).
// act_limit > 0 clamps silu(gate) to +act_limit and up to +/-act_limit (GLM swiglu_limit).
// mcg: the three projections use the mcg codebook (uniform per layer) instead of mul1.
void exl3_dec_moe
(
    const at::Tensor& x,
    at::Tensor& out,
    const at::Tensor& selected,
    const at::Tensor& weights,
    const at::Tensor& gate_trellis,
    const at::Tensor& gate_suh,
    const at::Tensor& gate_svh,
    const at::Tensor& up_trellis,
    const at::Tensor& up_suh,
    const at::Tensor& up_svh,
    const at::Tensor& down_trellis,
    const at::Tensor& down_suh,
    const at::Tensor& down_svh,
    at::Tensor& act,
    at::Tensor& scratch,
    at::Tensor& counters,
    int64_t intermediate,
    double K_gu,
    double K_down,
    bool accumulate,
    double act_limit,
    int mcg,
    double act_beta = 0.0,
    double act_lb = 0.0,
    const c10::optional<at::Tensor>& i_of = c10::nullopt,   // int32 [experts]: per-expert I_e, `intermediate` = the widest
    bool gated = true                                       // false: 2-matrix experts (gate tables = up tables), act_limit = tanh clamp
);

// exl3_dec_moe with the shared expert folded in as slot topk (weight 1, own K / codebook),
// decB8 (EXL3_DEC_SHARED_FOLD). act: fp16 [topk + 1, I]. Routed K 2 / 2.5, shared K 4.
void exl3_dec_moe_shared
(
    const at::Tensor& x,
    at::Tensor& out,
    const at::Tensor& selected,
    const at::Tensor& weights,
    const at::Tensor& gate_trellis,
    const at::Tensor& gate_suh,
    const at::Tensor& gate_svh,
    const at::Tensor& up_trellis,
    const at::Tensor& up_suh,
    const at::Tensor& up_svh,
    const at::Tensor& down_trellis,
    const at::Tensor& down_suh,
    const at::Tensor& down_svh,
    const at::Tensor& sh_gate_trellis,
    const at::Tensor& sh_gate_suh,
    const at::Tensor& sh_gate_svh,
    const at::Tensor& sh_up_trellis,
    const at::Tensor& sh_up_suh,
    const at::Tensor& sh_up_svh,
    const at::Tensor& sh_down_trellis,
    const at::Tensor& sh_down_suh,
    const at::Tensor& sh_down_svh,
    at::Tensor& act,
    at::Tensor& scratch,
    at::Tensor& counters,
    int64_t intermediate,
    double K_gu,
    double K_down,
    double K_sh_gu,
    double K_sh_down,
    bool accumulate,
    double act_limit,
    bool mcg,
    double act_beta = 0.0,
    double act_lb = 0.0
);

// R-row union MoE, R<=8: x [R,H] fp16, out [R,H] fp32, selected/weights [R,topk].
// Each unique expert across the R rows' selections is decoded once and applied to every row that
// picked it, in the exact batch-1 exl3_dec_moe per-lane arithmetic order (row r bit-identical to
// a fresh batch-1 call). act: fp16 [R*topk, I], down_part: fp32 [R*topk, H] workspaces.
void exl3_dec_moe_union
(
    const at::Tensor& x,
    at::Tensor& out,
    const at::Tensor& selected,
    const at::Tensor& weights,
    const at::Tensor& gate_trellis,
    const at::Tensor& gate_suh,
    const at::Tensor& gate_svh,
    const at::Tensor& up_trellis,
    const at::Tensor& up_suh,
    const at::Tensor& up_svh,
    const at::Tensor& down_trellis,
    const at::Tensor& down_suh,
    const at::Tensor& down_svh,
    at::Tensor& act,
    at::Tensor& down_part,
    at::Tensor& scratch,
    at::Tensor& counters,
    int64_t intermediate,
    double K_gu,
    double K_down,
    bool accumulate,
    double act_limit,
    int mcg,
    double act_beta = 0.0,
    double act_lb = 0.0,
    const c10::optional<at::Tensor>& i_of = c10::nullopt,   // int32 [experts]: per-expert I_e, `intermediate` = the widest
    bool gated = true                                       // false: 2-matrix experts (gate tables = up tables), act_limit = tanh clamp
);

// Sigmoid top-k router for 1 token (routing_dots semantics, fp16 logits), one launch.
void exl3_dec_router
(
    const at::Tensor& x,
    const at::Tensor& gate,
    const c10::optional<at::Tensor>& bias,
    at::Tensor& selected,
    at::Tensor& weights,
    at::Tensor& scratch,
    at::Tensor& counters,
    double scale
);

// NR = 2..4 verify rows of exl3_dec_router in one launch (bitwise per row).
void exl3_dec_router_rows
(
    const at::Tensor& x,
    const at::Tensor& gate,
    const c10::optional<at::Tensor>& bias,
    at::Tensor& selected,
    at::Tensor& weights,
    at::Tensor& scratch,
    at::Tensor& counters,
    double scale
);

#endif
