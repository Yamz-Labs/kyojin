// SPDX-License-Identifier: MIT
// Unified pybind11 bindings for kyojin_ext (ROCm HIP & NVIDIA CUDA).
// Derived from turboderp-org/exllamav3 (MIT License, see kyojin_core/ext/LICENSE).

#include <torch/extension.h>
#include <pybind11/pybind11.h>
#include <cstdlib>

#include "hgemm.cuh"
void hgemm_tune_cancel(bool cancel);
#include "gdn.cuh"
#if defined(USE_ROCM)
#include "fused_elt.cuh"
#endif
#include "quant/reconstruct.cuh"
#include "quant/hadamard.cuh"
#include "quant/exl3_gemv.cuh"
#include "quant/exl3_gemv_int8.cuh"
#include "foreign_quant/fq_api.h"
#if defined(USE_ROCM) || defined(EXL3_PORT_DEC)
#include "quant/exl3_dec.cuh"
#endif
#include "quant/exl3_moe_prefill.cuh"            // grouped EXL3 MoE prefill: gfx11.5 WMMA (ROCm), mma.sync (CUDA)

#if !defined(USE_ROCM) && defined(KYOJIN_MOE_COOP)
#include "quant/exl3_moe_coop.cuh"          // V1 fused decode MoE (2 launches / layer)
#endif

#if !defined(USE_ROCM)
#include "hc_mix.cuh"                     // gated hyper-connection decode (hc_mix_cuda.cu; ROCm: fused_elt_rocm.cu)
#include "quant/exl3_gemm.cuh"
#include "norm.cuh"
#endif

namespace py = pybind11;

// TurboQuant KV decode / verify write and attention (kv/tq_attn.cu; CUDA and ROCm)
void tq_write(at::Tensor k_new, at::Tensor v_new, at::Tensor pos, at::Tensor sg, at::Tensor kcb, at::Tensor kmid, at::Tensor vcb, at::Tensor vmid,
              at::Tensor kw, at::Tensor ks, at::Tensor vw, at::Tensor vs, at::Tensor ssk, at::Tensor ssv, at::Tensor rk, at::Tensor rv,
              int64_t n_kv, int64_t D_, int64_t kb, int64_t vb, int64_t sink, int64_t nrm);
void tq_attn(at::Tensor q, at::Tensor kw, at::Tensor ks, at::Tensor vw, at::Tensor vs, at::Tensor sk, at::Tensor sv, at::Tensor rk, at::Tensor rv,
             at::Tensor kcb, at::Tensor vcb, at::Tensor sg, at::Tensor len, c10::optional<at::Tensor> tab, c10::optional<at::Tensor> snk,
             at::Tensor so, at::Tensor ml, at::Tensor out, double scale, int64_t sink, int64_t window, int64_t kb, int64_t vb,
             int64_t nspl, int64_t nfs, int64_t ch, int64_t ext, int64_t nrb, int64_t sp0, c10::optional<at::Tensor> qr);
void tq_merge(at::Tensor so, at::Tensor ml, at::Tensor sg, at::Tensor out, int64_t Hk, int64_t P);

// Single-source portable glue kernels (portable_glue.cu; CUDA and ROCm)
void portable_add_rmsnorm(at::Tensor x, at::Tensor r, at::Tensor w, double eps, at::Tensor hout, at::Tensor nout);
void portable_rmsnorm(at::Tensor x, at::Tensor w, double eps, at::Tensor y);
void portable_short_conv(at::Tensor x, at::Tensor ring, at::Tensor w, c10::optional<at::Tensor> dyn, c10::optional<at::Tensor> res, at::Tensor out,
                         at::Tensor pos, c10::optional<at::Tensor> slot, int64_t out_mod, int64_t s_row, int64_t s_head, int64_t s_slot, double inv,
                         double thr, int64_t flags, int64_t seq_t = 0);
void portable_head_clip(at::Tensor x, c10::optional<at::Tensor> scale, double thr, at::Tensor y);
void portable_qr_clip(at::Tensor q, at::Tensor sq, at::Tensor r, at::Tensor sr, int64_t heads, double thr_q, double thr_r,
                      c10::optional<at::Tensor> tau, c10::optional<at::Tensor> table, at::Tensor yq, at::Tensor yr, c10::optional<at::Tensor> ob);
void portable_gated_rmsnorm(at::Tensor h, at::Tensor z, at::Tensor w, double eps, at::Tensor out, int64_t wmod, int64_t sig, int64_t gf);
void portable_swiglu(at::Tensor g, at::Tensor u, at::Tensor y, double limit);
void portable_swiglu_rows(at::Tensor g, at::Tensor u, at::Tensor y, c10::optional<at::Tensor> y16, double limit);
void portable_rows_cast(at::Tensor w, double scale, at::Tensor y);
void portable_kda_gates(at::Tensor f, at::Tensor dt, at::Tensor alog, at::Tensor g, int64_t dk, double lb);
void portable_exl3_rows(at::Tensor packed, at::Tensor ids, at::Tensor cb, at::Tensor signs, at::Tensor y);
void portable_qsa_qnorm(at::Tensor q, at::Tensor w, double eps, at::Tensor y);
void portable_topn_rank(at::Tensor sc, int64_t n, at::Tensor v, at::Tensor idx, at::Tensor ok);
void portable_topn_sel(at::Tensor sc, int64_t n, at::Tensor v, at::Tensor idx, at::Tensor ok);
void portable_tok_topk(at::Tensor sc, int64_t K, at::Tensor out);
void portable_engram_epilogue(at::Tensor x, at::Tensor kvv, at::Tensor kb, at::Tensor gate, at::Tensor hcs, at::Tensor pg, at::Tensor live, double eps, int64_t round_x, at::Tensor out);
void portable_qsa_score(at::Tensor q, at::Tensor blk, at::Tensor pos, int64_t ratio, double scale, at::Tensor sc);
void portable_rope_norm(at::Tensor x, at::Tensor pos, at::Tensor fh, at::Tensor fl, at::Tensor y, int64_t NH, int64_t ROPE, double eps, bool norm, bool inverse);
void portable_rope(at::Tensor x, at::Tensor cs, at::Tensor sn, at::Tensor y, bool interleaved = false);
void portable_rope_heads(at::Tensor x, at::Tensor pos, at::Tensor y, int64_t dims, double log_base, int64_t mode, int64_t rot_off, int64_t rest_off, int64_t d_base);
void portable_rope_pos(at::Tensor x, at::Tensor pos, at::Tensor cs, at::Tensor y, int64_t H, int64_t DIMS);
void portable_idx_score_post(at::Tensor mm, at::Tensor w, at::Tensor lim, int64_t n0, bool zinit, at::Tensor out);
void portable_moe_group(at::Tensor flat, int64_t K, at::Tensor order, at::Tensor inv, at::Tensor idx, at::Tensor rows);

void portable_sparse_gqa(at::Tensor q, at::Tensor k, at::Tensor v, at::Tensor idx, at::Tensor valid, c10::optional<at::Tensor> sinks, c10::optional<at::Tensor> pq,
                         c10::optional<at::Tensor> pk, int64_t window, double scale, at::Tensor out);
void portable_hc_residual(at::Tensor x, at::Tensor post, at::Tensor out, c10::optional<at::Tensor> comb, at::Tensor y);
void portable_stream_write(at::Tensor x, at::Tensor u, at::Tensor wr, at::Tensor rt, at::Tensor out);
void portable_draft_tree(at::Tensor tab, at::Tensor root, int64_t K, int64_t kids, at::Tensor out, at::Tensor score, at::Tensor anc);
void portable_group_conv(at::Tensor x, at::Tensor base, at::Tensor dyn, int64_t gs, int64_t nb, int64_t side, at::Tensor y);
void portable_project_out(at::Tensor y, at::Tensor r, double w, at::Tensor out);
void portable_sign_scores(at::Tensor bits, at::Tensor scale, at::Tensor x, at::Tensor out);
void portable_head_rescore(at::Tensor s, at::Tensor x, at::Tensor w, at::Tensor err, at::Tensor lim, double rel, at::Tensor out);
void portable_hc_gates_fin(at::Tensor part, int64_t sq, int64_t K, at::Tensor scale, at::Tensor base, double eps, double hc_eps, double magnitude, int64_t iters, bool outside, int64_t hc, at::Tensor pre, at::Tensor post, at::Tensor comb);
void portable_hc_norm(at::Tensor x, at::Tensor nw, double eps, c10::optional<at::Tensor> xs, c10::optional<at::Tensor> post, c10::optional<at::Tensor> out, at::Tensor n32,
                      c10::optional<at::Tensor> nf, int64_t flags);

#if defined(USE_ROCM) || defined(EXL3_PORT_DEC)
static void bind_exl3_dec(py::module_& m)
{
    m.def("exl3_dec_gemv", &exl3_dec_gemv, "exl3_dec_gemv",
          py::arg("x"), py::arg("trellis"), py::arg("suh"), py::arg("svh"), py::arg("out"),
          py::arg("scratch"), py::arg("counters"), py::arg("K"), py::arg("mcg") = 0,
          py::arg("epi_gate") = py::none(), py::arg("epi_add") = py::none());
    m.attr("dec_gemv_books") = 3;    // the dense decode GEMVs take the codebook code of the routed experts (0 mul1, 1 mcg, 2 3inst)
    m.attr("dec_gemv_epi") = true;   // exl3_dec_gemv takes epi_gate / epi_add (callers fall back to the unfused ops without it)
    m.def("exl3_dec_gemv_multi", &exl3_dec_gemv_multi, "exl3_dec_gemv_multi",
          py::arg("x"), py::arg("trellis"), py::arg("suh"), py::arg("svh"), py::arg("out"),
          py::arg("scratch"), py::arg("counters"), py::arg("K"), py::arg("mcg") = 0);
    m.def("exl3_dec_gemv_x", &exl3_dec_gemv_x, "exl3_dec_gemv_x",
          py::arg("x"), py::arg("trellis"), py::arg("suh"), py::arg("svh"), py::arg("out"),
          py::arg("scratch"), py::arg("counters"), py::arg("K"), py::arg("mcg") = 0,
          py::arg("x_job_stride") = 0, py::arg("strips_hint") = 0);
    m.def("exl3_dec_moe", &exl3_dec_moe, "exl3_dec_moe",
          py::arg("x"), py::arg("out"), py::arg("selected"), py::arg("weights"),
          py::arg("gate_trellis"), py::arg("gate_suh"), py::arg("gate_svh"),
          py::arg("up_trellis"), py::arg("up_suh"), py::arg("up_svh"),
          py::arg("down_trellis"), py::arg("down_suh"), py::arg("down_svh"),
          py::arg("act"), py::arg("scratch"), py::arg("counters"),
          py::arg("intermediate"), py::arg("K_gu"), py::arg("K_down"),
          py::arg("accumulate"), py::arg("act_limit") = 0.0, py::arg("mcg") = false,
          py::arg("act_beta") = 0.0, py::arg("act_lb") = 0.0,
          py::arg("i_of") = py::none(), py::arg("gated") = true);
    m.def("exl3_dec_moe_shared", &exl3_dec_moe_shared, "exl3_dec_moe_shared",
          py::arg("x"), py::arg("out"), py::arg("selected"), py::arg("weights"),
          py::arg("gate_trellis"), py::arg("gate_suh"), py::arg("gate_svh"),
          py::arg("up_trellis"), py::arg("up_suh"), py::arg("up_svh"),
          py::arg("down_trellis"), py::arg("down_suh"), py::arg("down_svh"),
          py::arg("sh_gate_trellis"), py::arg("sh_gate_suh"), py::arg("sh_gate_svh"),
          py::arg("sh_up_trellis"), py::arg("sh_up_suh"), py::arg("sh_up_svh"),
          py::arg("sh_down_trellis"), py::arg("sh_down_suh"), py::arg("sh_down_svh"),
          py::arg("act"), py::arg("scratch"), py::arg("counters"),
          py::arg("intermediate"), py::arg("K_gu"), py::arg("K_down"),
          py::arg("K_sh_gu"), py::arg("K_sh_down"),
          py::arg("accumulate"), py::arg("act_limit") = 0.0, py::arg("mcg") = false,
          py::arg("act_beta") = 0.0, py::arg("act_lb") = 0.0);
    m.def("exl3_dec_moe_union", &exl3_dec_moe_union, "exl3_dec_moe_union",
          py::arg("x"), py::arg("out"), py::arg("selected"), py::arg("weights"),
          py::arg("gate_trellis"), py::arg("gate_suh"), py::arg("gate_svh"),
          py::arg("up_trellis"), py::arg("up_suh"), py::arg("up_svh"),
          py::arg("down_trellis"), py::arg("down_suh"), py::arg("down_svh"),
          py::arg("act"), py::arg("down_part"), py::arg("scratch"), py::arg("counters"),
          py::arg("intermediate"), py::arg("K_gu"), py::arg("K_down"),
          py::arg("accumulate"), py::arg("act_limit") = 0.0, py::arg("mcg") = false,
          py::arg("act_beta") = 0.0, py::arg("act_lb") = 0.0,
          py::arg("i_of") = py::none(), py::arg("gated") = true);
    m.def("exl3_dec_gemv_r", &exl3_dec_gemv_r, "exl3_dec_gemv_r",
          py::arg("x"), py::arg("trellis"), py::arg("suh"), py::arg("svh"), py::arg("out"),
          py::arg("scratch"), py::arg("counters"), py::arg("K"), py::arg("mcg") = 0);
    m.def("exl3_dec_gemv_r_many", &exl3_dec_gemv_r_many, "exl3_dec_gemv_r_many",
          py::arg("x"), py::arg("trellis"), py::arg("suh"), py::arg("svh"), py::arg("out"),
          py::arg("scratch"), py::arg("counters"), py::arg("K"), py::arg("mcg") = 0,
          py::arg("strips_hint") = 0);
    m.def("exl3_dec_router", &exl3_dec_router, "exl3_dec_router",
          py::arg("x"), py::arg("gate"), py::arg("bias"), py::arg("selected"), py::arg("weights"),
          py::arg("scratch"), py::arg("counters"), py::arg("scale"));
    m.def("exl3_dec_router_rows", &exl3_dec_router_rows, "exl3_dec_router_rows",
          py::arg("x"), py::arg("gate"), py::arg("bias"), py::arg("selected"), py::arg("weights"),
          py::arg("scratch"), py::arg("counters"), py::arg("scale"));
}
#endif

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m)
{
    m.attr("KYOJIN_NATIVE_EXT") = true;
    m.attr("TQ_MIN_BITS") = 2;                                        // the smallest code width they take
    m.attr("TQ_MIXED_BITS") = true;                                   // tq_write / tq_attn take K and V code widths that differ
    m.def("tq_write", &tq_write, "TurboQuant KV: fused K + V row write (rotate, quantize, pack, sink / ring copies)");
    m.def("tq_attn", &tq_attn, "TurboQuant KV: split-K decode / verify attention partials [sp0, P) (+ merge when sp0 == 0)");
    m.def("tq_merge", &tq_merge, "TurboQuant KV: merge of the attention partials + un-rotation");

    // Single-source portable glue kernels (gpu_port.h + portable_glue.h; CUDA and ROCm)
    m.def("portable_add_rmsnorm", &portable_add_rmsnorm, "portable_add_rmsnorm",
          py::arg("x"), py::arg("r"), py::arg("w"), py::arg("eps"), py::arg("hout"), py::arg("nout"));
    m.def("portable_short_conv", &portable_short_conv, "short causal conv + history ring + epilogue (add / l2clip / rms), one launch",
          py::arg("x"), py::arg("ring"), py::arg("w"), py::arg("dyn"), py::arg("res"), py::arg("out"), py::arg("pos"), py::arg("slot"),
          py::arg("out_mod"), py::arg("s_row"), py::arg("s_head"), py::arg("s_slot"), py::arg("inv"), py::arg("thr"), py::arg("flags"),
          py::arg("seq_t") = 0);
    m.def("portable_head_clip", &portable_head_clip, "per-head L2 clip (with optional scale) of decode / verify rows, one launch",
          py::arg("x"), py::arg("scale"), py::arg("thr"), py::arg("y"));
    m.def("portable_qr_clip", &portable_qr_clip, "q + rel clips (+ temperature, + rel-bias table) of one attention, one launch",
          py::arg("q"), py::arg("sq"), py::arg("r"), py::arg("sr"), py::arg("heads"), py::arg("thr_q"), py::arg("thr_r"), py::arg("tau"),
          py::arg("table"), py::arg("yq"), py::arg("yr"), py::arg("ob"));
    m.def("portable_rmsnorm", &portable_rmsnorm, "portable_rmsnorm",
          py::arg("x"), py::arg("w"), py::arg("eps"), py::arg("y"));
    m.def("portable_gated_rmsnorm", &portable_gated_rmsnorm, "portable_gated_rmsnorm",
          py::arg("h"), py::arg("z"), py::arg("w"), py::arg("eps"), py::arg("out"), py::arg("wmod") = 0, py::arg("sig") = 0, py::arg("gf") = 0);
    m.def("portable_rope_pos", &portable_rope_pos, "NeoX rope of the first DIMS features per head, angles gathered by position from a [cos|sin] table, fp32",
          py::arg("x"), py::arg("pos"), py::arg("cs"), py::arg("y"), py::arg("H"), py::arg("DIMS"));
    m.def("portable_rope_norm", &portable_rope_norm, "per (token, head): optional weight-less RMS + interleaved rope of the last ROPE features, angle from an fp32 hi / lo frequency table",
          py::arg("x"), py::arg("pos"), py::arg("fh"), py::arg("fl"), py::arg("y"), py::arg("NH"), py::arg("ROPE"), py::arg("eps"), py::arg("norm"), py::arg("inverse"));
    m.def("portable_swiglu_rows", &portable_swiglu_rows, "y = silu(g) * u on rows of any stride, y16 its saturated fp16 copy or None", py::arg("g"), py::arg("u"), py::arg("y"), py::arg("y16"), py::arg("limit") = 0.0);
    m.def("portable_rows_cast", &portable_rows_cast, "y [R, K] = fp16(w * scale), w fp16 / bf16, any row strides", py::arg("w"), py::arg("scale"), py::arg("y"));
    m.def("portable_swiglu", &portable_swiglu, "y = silu(g) * u; limit > 0: silu(min(g, limit)) * clamp(u, -limit, limit)",
          py::arg("g"), py::arg("u"), py::arg("y"), py::arg("limit") = 0.0);
    m.def("portable_kda_gates", &portable_kda_gates, "KDA decay gates", py::arg("f"), py::arg("dt"), py::arg("alog"), py::arg("g"), py::arg("dk"), py::arg("lb"));
    m.def("portable_exl3_rows", &portable_exl3_rows, "EXL3 trellis embedding rows: gather + decode in one launch",
          py::arg("packed"), py::arg("ids"), py::arg("cb"), py::arg("signs"), py::arg("y"));
    m.def("portable_qsa_qnorm", &portable_qsa_qnorm, "QSA indexer decode: per-head rms norm * (1 + w), fp32",
          py::arg("q"), py::arg("w"), py::arg("eps"), py::arg("y"));
    m.def("portable_engram_epilogue", &portable_engram_epilogue, "hashed n-gram engram epilogue after the kv projection, one launch",
          py::arg("x"), py::arg("kvv"), py::arg("kb"), py::arg("gate"), py::arg("hcs"), py::arg("pg"), py::arg("live"), py::arg("eps"), py::arg("round_x"), py::arg("out"));
    m.def("portable_qsa_score", &portable_qsa_score, "QSA indexer decode: masked block scores sum_h relu(q_h . blk[p]) * scale",
          py::arg("q"), py::arg("blk"), py::arg("pos"), py::arg("ratio"), py::arg("scale"), py::arg("sc"));
    m.def("portable_topn_rank", &portable_topn_rank, "top-n of fp32 score rows by rank (values descending, ties to the lower id)",
          py::arg("sc"), py::arg("n"), py::arg("v"), py::arg("idx"), py::arg("ok"));
    m.def("portable_topn_sel", &portable_topn_sel, "top-n of fp32 score rows by radix select, same outputs as portable_topn_rank (P <= 8192, n <= 1024)",
          py::arg("sc"), py::arg("n"), py::arg("v"), py::arg("idx"), py::arg("ok"));
    m.def("portable_tok_topk", &portable_tok_topk, "DSA token top-K of score rows (radix select): int32 key ids ascending, ties to the lower id, -1 tail",
          py::arg("sc"), py::arg("K"), py::arg("out"));
    m.def("portable_rope", &portable_rope, "portable_rope",
          py::arg("x"), py::arg("cs"), py::arg("sn"), py::arg("y"), py::arg("interleaved") = false);
    m.def("portable_rope_heads", &portable_rope_heads, "position-driven rotary over [T, H, HD] heads (interleaved / neox / proportional), fp32 angle in kernel",
          py::arg("x"), py::arg("pos"), py::arg("y"), py::arg("dims"), py::arg("log_base"), py::arg("mode"), py::arg("rot_off"), py::arg("rest_off"), py::arg("d_base"));
    m.def("portable_idx_score_post", &portable_idx_score_post, "DSA indexer score epilogue: sum_h relu(mm) * w, causal -inf mask");
    m.def("portable_moe_group", &portable_moe_group, "MoE expert grouping of the (token, slot) pairs: counting sort in one threadgroup (portable_moe_group_core)");

    m.def("portable_sparse_gqa", &portable_sparse_gqa, "attention over the DSA top-K key ids (GQA, sinks, window), keys read in place",
          py::arg("q"), py::arg("k"), py::arg("v"), py::arg("idx"), py::arg("valid"), py::arg("sinks"), py::arg("pq"), py::arg("pk"), py::arg("window"), py::arg("scale"), py::arg("out"));
    m.def("portable_hc_residual", &portable_hc_residual, "mHC residual: post * out + comb^T x (comb optional), fp32 math, stream dtype out",
          py::arg("x"), py::arg("post"), py::arg("out"), py::arg("comb"), py::arg("y"));
    m.def("portable_stream_write", &portable_stream_write, "wide-residual stream write: T(T(x * rt) + u * wr), one launch",
          py::arg("x"), py::arg("u"), py::arg("wr"), py::arg("rt"), py::arg("out"));
    m.def("portable_draft_tree", &portable_draft_tree, "best-first draft tree of a round from the drafter's candidate table, one launch",
          py::arg("tab"), py::arg("root"), py::arg("K"), py::arg("kids"), py::arg("out"), py::arg("score"), py::arg("anc"));
    m.def("portable_group_conv", &portable_group_conv, "grouped dynamic causal convolution along block rows, one launch",
          py::arg("x"), py::arg("base"), py::arg("dyn"), py::arg("gs"), py::arg("nb"), py::arg("side"), py::arg("y"));
    m.def("portable_project_out", &portable_project_out, "refusal-direction projection y - w R^T (R y), one launch",
          py::arg("y"), py::arg("r"), py::arg("w"), py::arg("out"));
    m.def("portable_sign_scores", &portable_sign_scores, "first stage of a draft head: hidden rows against the signs of the head");
    m.def("portable_head_rescore", &portable_head_rescore, "second stage of the output head: exact logits of the vocab rows the low-bit copy cannot rule out",
          py::arg("s"), py::arg("x"), py::arg("w"), py::arg("err"), py::arg("lim"), py::arg("rel"), py::arg("out"));
    m.def("portable_hc_gates_fin", &portable_hc_gates_fin, "mHC gates finalize: sum the partials, sigmoid pre / post, softmax + Sinkhorn comb (portable_hc_gates_fin_core)");
    m.def("portable_hc_norm", &portable_hc_norm, "grouped (1 + w) RMSNorm of a hyper-connection stream (+ optional folded no-comb residual): fp32 rows or rms factors, 16-bit copy",
          py::arg("x"), py::arg("nw"), py::arg("eps"), py::arg("xs"), py::arg("post"), py::arg("out"), py::arg("n32"), py::arg("nf"), py::arg("flags"));
#if defined(USE_ROCM)
    m.attr("KYOJIN_EXT_BACKEND") = "rocm";
#else
    m.attr("KYOJIN_EXT_BACKEND") = "cuda";
#endif

    // EXL3 decode / MoE / multi-job GEMV (ROCm, or CUDA when EXL3_PORT_DEC=1)
#if defined(USE_ROCM) || defined(EXL3_PORT_DEC)
    bind_exl3_dec(m);
#endif

#if !defined(USE_ROCM) && defined(KYOJIN_MOE_COOP)
    m.def("exl3_moe_coop", &exl3_moe_coop, "exl3_moe_coop");
#endif

    // EXL3 reconstruct, Hadamard, GEMV, int8 GEMV, MoE prefill
    m.def("reconstruct", &reconstruct, "reconstruct");
    m.def("reconstruct_slice", &reconstruct_slice, "reconstruct_slice");
    m.def("reconstruct_had_slice", &reconstruct_had_slice, "reconstruct_had_slice");
    m.def("had_r_128", &had_r_128, "had_r_128");
    m.def("exl3_gemv", &exl3_gemv, "exl3_gemv");
    m.def("exl3_gemv_supported", &exl3_gemv_supported, "exl3_gemv_supported");
    m.def("exl3_gemv_wmma_family", &exl3_gemv_wmma_family, "exl3_gemv_wmma_family");
    m.def("exl3_gemv_int8_pair", &exl3_gemv_int8_pair_eager, "exl3_gemv_int8_pair");
    m.def("exl3_gemv_int8_tri", &exl3_gemv_int8_tri_eager, "exl3_gemv_int8_tri");
    m.def("exl3_moe_prefill_gemm_test", &exl3_moe_prefill_gemm_test, "exl3_moe_prefill_gemm_test");
    m.def("exl3_moe_prefill_wmma", &exl3_moe_prefill_wmma, "exl3_moe_prefill_wmma",
          py::arg("A"), py::arg("output"), py::arg("selected"), py::arg("weights"),
          py::arg("order"), py::arg("expert_count"),
          py::arg("gate_trellis"), py::arg("gate_suh"), py::arg("gate_svh"),
          py::arg("up_trellis"), py::arg("up_suh"), py::arg("up_svh"),
          py::arg("down_trellis"), py::arg("down_suh"), py::arg("down_svh"),
          py::arg("K_gu"), py::arg("K_down"),
          py::arg("gu_had"), py::arg("gu_out"), py::arg("down_out"),
          py::arg("expert_offsets"), py::arg("inverse_order"), py::arg("tiles"), py::arg("tile_count"),
          py::arg("act_limit"), py::arg("codebook"),
          py::arg("addend"), py::arg("addend_gate") = c10::nullopt,
          py::arg("act_beta") = 0.0, py::arg("act_linear_beta") = 0.0,
          py::arg("i_of") = py::none(), py::arg("gated") = true);
    m.def("exl3_moe_prefill_wmma_mixed", &exl3_moe_prefill_wmma_mixed, "exl3_moe_prefill_wmma_mixed (one K group per GEMM launch)",
          py::arg("A"), py::arg("output"), py::arg("selected"), py::arg("weights"),
          py::arg("order"), py::arg("expert_count"),
          py::arg("gate_trellis"), py::arg("gate_suh"), py::arg("gate_svh"),
          py::arg("up_trellis"), py::arg("up_suh"), py::arg("up_svh"),
          py::arg("down_trellis"), py::arg("down_suh"), py::arg("down_svh"),
          py::arg("egroup"), py::arg("K_gu"), py::arg("K_down"), py::arg("codebook"), py::arg("group_experts"),
          py::arg("gu_had"), py::arg("gu_out"), py::arg("down_out"),
          py::arg("expert_offsets"), py::arg("inverse_order"), py::arg("tiles"), py::arg("tile_count"),
          py::arg("act_limit"), py::arg("addend"),
          py::arg("act_beta") = 0.0, py::arg("act_linear_beta") = 0.0,
          py::arg("i_of") = py::none(), py::arg("gated") = true);

    // BLAS / reconstruct GEMM
    m.def("hgemm", &hgemm, "hgemm");
    m.def("hgemm_recon", &hgemm_recon, "hgemm_recon");
    m.def("hgemm_tune_pending_count", &hgemm_tune_pending_count, "hgemm_tune_pending_count");
    m.def("hgemm_tune_pending", &hgemm_tune_pending, "hgemm_tune_pending", py::call_guard<py::gil_scoped_release>());   // seconds per key: HTTP threads keep running
    m.def("hgemm_tune_cancel", &hgemm_tune_cancel, "hgemm_tune_cancel", py::arg("cancel"));
#if defined(USE_ROCM)
    m.def("hc_gated_mix_dec", &hc_gated_mix_dec, "hc_gated_mix_dec");
    m.def("hc_gated_mix_dec_q8", &hc_gated_mix_dec_q8, "hc_gated_mix_dec_q8");
    m.def("hc_gated_mix_dec_q8_rows", &hc_gated_mix_dec_q8_rows, "hc_gated_mix_dec_q8 with the down-GEMV rows per block explicit (micro A/B)");
    m.def("hc_q8_group_sizes", []() { return std::vector<int64_t>{HCQ_GD, HCQ_GU}; }, "hc_gated_mix_dec_q8 group sizes (down k, up ranks)");
#endif

    // Gated DeltaNet (Qwen3.5 / GLM)
    m.def("gated_delta_net_fused_op_2", &gated_delta_net_fused_op_2, "gated_delta_net_fused_op_2");
    m.def("cuda_causal_conv1d_update", &cuda_causal_conv1d_update, "cuda_causal_conv1d_update");
    m.def("cuda_recurrent_gated_delta_rule", &cuda_recurrent_gated_delta_rule, "cuda_recurrent_gated_delta_rule");

#if !defined(USE_ROCM)
    m.def("hc_gated_mix_dec", &hc_gated_mix_dec, "hc_gated_mix_dec");
    // CUDA-only EXL3 tensor-core GEMM and gated norm (quantized KV write/dequant unified in qwrite_triton.py)
    m.def("exl3_gemm", &exl3_gemm, "exl3_gemm");
    // grouped / sliced EXL3 GEMM (V1 bindings.cpp: MultiLinear, SlicedMultiLinear). Already compiled in exl3_gemm.cu; bound for the
    // sliced qkv + z projection of spec verify rows (KYOJIN_QG_QKVZ, backends/cuda/blocks_exl3_gdn_kda._qkvz_rows)
    m.def("exl3_mgemm", &exl3_mgemm, "exl3_mgemm",
          py::arg("A"), py::arg("B"), py::arg("C"), py::arg("suh"), py::arg("A_had"), py::arg("svh"),
          py::arg("indices"), py::arg("weights"), py::arg("K"), py::arg("force_shape_idx"), py::arg("mcg"),
          py::arg("mul1"), py::arg("min_index"), py::arg("max_index"), py::arg("force_num_sms"),
          py::arg("num_tokens") = 1, py::arg("size_n_list") = py::none(), py::arg("c_ptrs") = py::none(),
          py::arg("n_stride_list") = py::none(), py::arg("had_src_list") = py::none(), py::arg("num_had_src") = 0);
    m.def("gated_rms_norm", &gated_rms_norm, "gated_rms_norm");
#endif

    // Portable foreign-quant kernels (GGUF K-quants Q4_K/Q5_K/Q6_K, Q8_0, IQ2_XXS, IQ4_XS, NVFP4)
    m.def("fq_dequant_q8_0", &fq_dequant_q8_0, "fq_dequant_q8_0",
          py::arg("packed"), py::arg("out"));
    m.def("fq_dequant_iq2_xxs", &fq_dequant_iq2_xxs, "fq_dequant_iq2_xxs",
          py::arg("packed"), py::arg("out"));
    m.def("fq_dequant_nvfp4", &fq_dequant_nvfp4, "fq_dequant_nvfp4",
          py::arg("packed"), py::arg("scales"), py::arg("global_scale"), py::arg("out"));
    m.def("fq_dequant_kq_grouped", &fq_dequant_kq_grouped, "fq_dequant_kq_grouped",
          py::arg("ptrs"), py::arg("out"), py::arg("e0"), py::arg("ec"), py::arg("n"), py::arg("k"), py::arg("fmt"));
    m.def("fq_dequant_q4_k", &fq_dequant_q4_k, "fq_dequant_q4_k",
          py::arg("packed"), py::arg("out"));
    m.def("fq_dequant_q5_k", &fq_dequant_q5_k, "fq_dequant_q5_k",
          py::arg("packed"), py::arg("out"));
    m.def("fq_dequant_q6_k", &fq_dequant_q6_k, "fq_dequant_q6_k",
          py::arg("packed"), py::arg("out"));
    m.def("fq_dequant_iq4_xs", &fq_dequant_iq4_xs, "fq_dequant_iq4_xs",
          py::arg("packed"), py::arg("out"));
    m.def("fq_dequant_q3_k", &fq_dequant_q3_k, "fq_dequant_q3_k",
          py::arg("packed"), py::arg("out"));
    m.def("fq_dequant_q2_k", &fq_dequant_q2_k, "fq_dequant_q2_k",
          py::arg("packed"), py::arg("out"));
    m.def("fq_dequant_iq2_xs", &fq_dequant_iq2_xs, "fq_dequant_iq2_xs",
          py::arg("packed"), py::arg("out"));
    m.def("fq_dequant_iq2_s", &fq_dequant_iq2_s, "fq_dequant_iq2_s",
          py::arg("packed"), py::arg("out"));
    m.def("fq_dequant_iq3_xxs", &fq_dequant_iq3_xxs, "fq_dequant_iq3_xxs",
          py::arg("packed"), py::arg("out"));
    m.def("fq_dequant_iq3_s", &fq_dequant_iq3_s, "fq_dequant_iq3_s",
          py::arg("packed"), py::arg("out"));
    m.def("fq_dequant_iq1_m", &fq_dequant_iq1_m, "fq_dequant_iq1_m",
          py::arg("packed"), py::arg("out"));
    m.def("fq_dequant_iq4_nl", &fq_dequant_iq4_nl, "fq_dequant_iq4_nl",
          py::arg("packed"), py::arg("out"));
    m.def("fq_gemv_q8_0", &fq_gemv_q8_0, "fq_gemv_q8_0",
          py::arg("x"), py::arg("packed"), py::arg("out"));
    m.def("fq_gemv_iq2_xxs", &fq_gemv_iq2_xxs, "fq_gemv_iq2_xxs",
          py::arg("x"), py::arg("packed"), py::arg("out"));
    m.def("fq_gemv_nvfp4", &fq_gemv_nvfp4, "fq_gemv_nvfp4",
          py::arg("x"), py::arg("packed"), py::arg("scales"), py::arg("global_scale"), py::arg("out"),
          py::arg("pair") = true);
    m.def("fq_q8_scratch", &fq_q8_scratch, "fq_q8_scratch",
          py::arg("dev"), py::arg("M"), py::arg("K"));
    m.def("fq_quant_q8_1_rows", &fq_quant_q8_1_rows, "fq_quant_q8_1_rows",
          py::arg("x"), py::arg("qb"));
    m.def("fq_gemv_iq2_xxs_q8", &fq_gemv_iq2_xxs_q8, "fq_gemv_iq2_xxs_q8",
          py::arg("qb"), py::arg("packed"), py::arg("out"));
    m.def("fq_gemv_q8_0_q8", &fq_gemv_q8_0_q8, "fq_gemv_q8_0_q8",
          py::arg("qb"), py::arg("packed"), py::arg("out"));
    m.attr("FQ_Q4_ONE_SCALE") = 1;          // fq_gemv_q4_k_q8 / fq_dequant_q4_k read the one-scale rows of q4_rows.cuh
    m.def("fq_gemv_q4_k_q8", &fq_gemv_q4_k_q8, "fq_gemv_q4_k_q8",
          py::arg("qb"), py::arg("packed"), py::arg("out"));
    m.def("fq_gemv_q5_k_q8", &fq_gemv_q5_k_q8, "fq_gemv_q5_k_q8",
          py::arg("qb"), py::arg("packed"), py::arg("out"));
    m.def("fq_gemv_q6_k_q8", &fq_gemv_q6_k_q8, "fq_gemv_q6_k_q8",
          py::arg("qb"), py::arg("packed"), py::arg("out"));
    m.def("fq_gemv_iq4_xs_q8", &fq_gemv_iq4_xs_q8, "fq_gemv_iq4_xs_q8",
          py::arg("qb"), py::arg("packed"), py::arg("out"));
    m.def("fq_gemv_q3_k_q8", &fq_gemv_q3_k_q8, "fq_gemv_q3_k_q8",
          py::arg("qb"), py::arg("packed"), py::arg("out"));
    m.def("fq_gemv_q2_k_q8", &fq_gemv_q2_k_q8, "fq_gemv_q2_k_q8",
          py::arg("qb"), py::arg("packed"), py::arg("out"));
    m.def("fq_gemv_iq2_xs_q8", &fq_gemv_iq2_xs_q8, "fq_gemv_iq2_xs_q8",
          py::arg("qb"), py::arg("packed"), py::arg("out"));
    m.def("fq_gemv_iq2_s_q8", &fq_gemv_iq2_s_q8, "fq_gemv_iq2_s_q8",
          py::arg("qb"), py::arg("packed"), py::arg("out"));
    m.def("fq_gemv_iq3_xxs_q8", &fq_gemv_iq3_xxs_q8, "fq_gemv_iq3_xxs_q8",
          py::arg("qb"), py::arg("packed"), py::arg("out"));
    m.def("fq_gemv_iq3_s_q8", &fq_gemv_iq3_s_q8, "fq_gemv_iq3_s_q8",
          py::arg("qb"), py::arg("packed"), py::arg("out"));
    m.def("fq_gemv_iq1_m_q8", &fq_gemv_iq1_m_q8, "fq_gemv_iq1_m_q8",
          py::arg("qb"), py::arg("packed"), py::arg("out"));
    m.def("fq_gemv_iq4_nl_q8", &fq_gemv_iq4_nl_q8, "fq_gemv_iq4_nl_q8",
          py::arg("qb"), py::arg("packed"), py::arg("out"));
    m.def("fq_moe_q4k_grouped_q8", &fq_moe_q4k_grouped_q8, "fq_moe_q4k_grouped_q8",
          py::arg("h"), py::arg("sel"), py::arg("wts"),
          py::arg("gate_ptrs"), py::arg("up_ptrs"), py::arg("down_ptrs"),
          py::arg("gate_stride"), py::arg("up_stride"), py::arg("down_stride"),
          py::arg("partial"), py::arg("out"), py::arg("clamp_lim") = 0.0f);
    m.def("fq_moe_q5k_grouped_q8", &fq_moe_q5k_grouped_q8, "fq_moe_q5k_grouped_q8",
          py::arg("h"), py::arg("sel"), py::arg("wts"),
          py::arg("gate_ptrs"), py::arg("up_ptrs"), py::arg("down_ptrs"),
          py::arg("gate_stride"), py::arg("up_stride"), py::arg("down_stride"),
          py::arg("partial"), py::arg("out"), py::arg("clamp_lim") = 0.0f);
    m.def("fq_moe_q6k_grouped_q8", &fq_moe_q6k_grouped_q8, "fq_moe_q6k_grouped_q8",
          py::arg("h"), py::arg("sel"), py::arg("wts"),
          py::arg("gate_ptrs"), py::arg("up_ptrs"), py::arg("down_ptrs"),
          py::arg("gate_stride"), py::arg("up_stride"), py::arg("down_stride"),
          py::arg("partial"), py::arg("out"), py::arg("clamp_lim") = 0.0f);
    m.def("fq_moe_iq4xs_grouped_q8", &fq_moe_iq4xs_grouped_q8, "fq_moe_iq4xs_grouped_q8",
          py::arg("h"), py::arg("sel"), py::arg("wts"),
          py::arg("gate_ptrs"), py::arg("up_ptrs"), py::arg("down_ptrs"),
          py::arg("gate_stride"), py::arg("up_stride"), py::arg("down_stride"),
          py::arg("partial"), py::arg("out"), py::arg("clamp_lim") = 0.0f);
    m.def("fq_moe_q3k_grouped_q8", &fq_moe_q3k_grouped_q8, "fq_moe_q3k_grouped_q8",
          py::arg("h"), py::arg("sel"), py::arg("wts"),
          py::arg("gate_ptrs"), py::arg("up_ptrs"), py::arg("down_ptrs"),
          py::arg("gate_stride"), py::arg("up_stride"), py::arg("down_stride"),
          py::arg("partial"), py::arg("out"), py::arg("clamp_lim") = 0.0f);
    m.def("fq_moe_kq_grouped_mixed_q8", &fq_moe_kq_grouped_mixed_q8, "fq_moe_kq_grouped_mixed_q8",
          py::arg("h"), py::arg("sel"), py::arg("wts"),
          py::arg("gate_ptrs"), py::arg("up_ptrs"), py::arg("down_ptrs"),
          py::arg("gate_stride"), py::arg("up_stride"), py::arg("down_stride"),
          py::arg("fmt_ug"), py::arg("fmt_down"),
          py::arg("partial"), py::arg("out"), py::arg("clamp_lim") = 0.0f, py::arg("fmt_up") = -1);
    m.def("fq_moe_prefill_kq", &fq_moe_prefill_kq, "fq_moe_prefill_kq",
          py::arg("xs"), py::arg("offs"), py::arg("inv"), py::arg("w"),
          py::arg("gate_ptrs"), py::arg("up_ptrs"), py::arg("down_ptrs"),
          py::arg("gate_stride"), py::arg("up_stride"), py::arg("down_stride"),
          py::arg("fmt_ug"), py::arg("fmt_down"), py::arg("inter"),
          py::arg("act"), py::arg("ys"), py::arg("out"), py::arg("clamp_lim") = 0.0);
#if defined(USE_ROCM)
    m.def("q8_moe_dec", &q8_moe_dec, "q8_moe_dec");
#endif
}
