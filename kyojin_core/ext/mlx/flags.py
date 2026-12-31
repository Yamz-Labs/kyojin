"""The declared levers of the engine: name -> environment variable, start value, doc. value(name) reads the variable at call time; a running server
switches them through server/admin_flags.py (which refuses what a live engine cannot apply).
"""
from __future__ import annotations

import os
from dataclasses import dataclass


@dataclass(frozen=True)
class Flag:
    env: str
    default: str
    doc: str
    runtime: bool = True
    reason: str = ""                       # why not runtime
    kind: str = "bool"                     # "bool" ("0" / "1"), "int", "float", or "str" (free text the flag's own parser validates, "" = off), or "mode" (one of the words in `choices`)
    choices: tuple = ()                    # kind "mode": the accepted values


FLAGS: dict[str, Flag] = {
    "moe_auto_skew": Flag("KYOJIN_MOE_AUTO_SKEW", "0", "zero-sync skew-adaptive MoE dispatch (gather vs prefill): tracks previous-step unique-expert ratio U/P "
                          "(from MoePrefill.last when active, else async_eval count_unique) and picks prefill when U/P <= 0.53 (moe, mlx_exl3)"),
    "moe_split8": Flag("KYOJIN_MOE_SPLIT8", "0", "routed MoE gather calls of more than 8 rows run as slices of 8 on the union GEMV (experts of UNION_MIN_BYTES or more; "
                       "rounding-class vs the unsplit call, gate: tools/mac_verify_kl.py --split8-gate). 0 = one plain gather call (default until KL PASS)"),
    "moe_hotk": Flag("KYOJIN_MOE_HOTK", "0", "routed MoE grouped path: groups of >= N rows take the NAX matmul2d GEMM (metal_nax, HalfK packs included; rounding-class, KL-gated), 0 = GEMV only", kind="int"),
    "fuse_rows": Flag("KYOJIN_FUSE_ROWS", "8", "rows of the one-launch fused dense linears (rot + GEMV + finalize, same-input groups, grouped wo_a): 0 = 4 as today, 5 .. 8 = a "
                      "verify block of that many rows takes the same fused launch as a plain step instead of the three-launch many-rows path, the S5 groups stay grouped and the "
                      "8 wo_a slices are one grouped launch set (kernels, fused_group, grouped, patch; a fused block keeps the row FMA class of its rows, so with HALF_ROWS 4 the 5..8 row "
                      "launch runs the packed-fp16 row FMAs of the 4-row class; read per call)", kind="int"),
    "loop_guard": Flag("KYOJIN_LOOP_GUARD", "1", "chat replies (kyojin_mlx.serve.loopguard; read per request): a thinking block that loops (one block repeated back to back 4+ times over 4000+ chars, or 12000 chars that "
                       "compress under 0.12) is closed with the template's close tag and the model writes its answer in a continuation request, once per reply; a second loop ends "
                       "the reply (finish_reason stop, text so far). A stop token inside an open think block gets the same single recovery. 0 = off (answers are never watched)"),
    "tool_repeat_guard": Flag("KYOJIN_TOOL_REPEAT_GUARD", "0", "chat replies (server/toolrepeat.py; read per request): a reply whose tool call equals (name + arguments) a call of the request history that has its result in the context is "
                              "not surfaced: the turn is resampled once from the end of its text with that repeated continuation excluded (thinking kept), only then surfaced. Tool calls of such a request "
                              "stream when the turn ends. 0 = off (the reply path is unchanged)"),
    "spec_lookup": Flag("KYOJIN_SPEC_LOOKUP", "1", "served MTP round: draft from a per-session 4-gram index of the committed tokens (prompt + output) when the last tokens "
                     "plus the round's first token occurred earlier (min suffix 8, 8 candidates; no draft-head forward), gated on measured tokens per ms against the "
                     "planned MTP round; greedy and sampled sessions keep the verify's compare-sample acceptance (read per round)"),
    "ced": Flag("KYOJIN_CED", "1", "CED prefill (engine/ced.py, port of kyojin-mac ced.py): on a layer layout with an even encoder / decoder split around one shared global KV "
                "(rule on the config: midpoint = KV + index source, compress ratio 1 from it on, no Engram at or after it), a prompt chunk of more than `tail` rows runs the "
                "decoder half on its last `tail` rows only; the midpoint's compressed KV and index keys still cover every row. Approximate (window shorter than "
                "sliding_window for the first tail rows of the decoder half), the vendor's own prefill; read per pass"),
    "ced_tail": Flag("KYOJIN_CED_TAIL", "", "CED prefill: rows of the decoder half per chunk. '' = sliding_window (V1 served default), 'exact' = the receptive field "
                     "(last-row logits and decoder rings equal the exact prefill up to matmul-shape rounding), or a row count >= sliding_window", kind="str"),
    "mlx_ced_chunk": Flag("KYOJIN_MLX_CED_CHUNK", "8192", "Prompt piece size of the MLX engine when the CED plan applies to the loaded graph (kyojin-mac autoconfig: "
                          "8192 on long-context packs); KYOJIN_MLX_CHUNK wins. Read at load", kind="int"),
    "kv_disk_off": Flag("KYOJIN_KV_DISK_OFF", "0", "bench: the disk KV tier neither answers nor writes, the same as --no-kv-disk without a model reload (tools/mu2_ab.py, tools/kvmem_ab.py)", kind="bool"),
    "kv_disk_ro": Flag("KYOJIN_KV_DISK_RO", "0", "bench: the disk KV tier answers lookups and writes nothing, so the same prompt can prefill its tail once per arm from one checkpoint (tools/depth_ab.py). Read per save"),
    "chat_fallback": Flag("KYOJIN_CHAT_FALLBACK", "1", "serve.chat.family_of: a model_type with no modeldesc row gets the Jinja family (the pack's own chat template + the XML / JSON "
                          "<tool_call> parser, the \"qwen\" family) instead of ValueError, so a new family can render a prompt and parse a tool call before it has a row. Rows keep their "
                          "family: output bit-identical for every described model. On by default; 0 = ValueError (opt-out). Read per call (tools/dayone)"),
    "fp8stored": Flag("KYOJIN_FP8STORED", "1", "foreign formats (foreign_linear, mlx-lm model classes): FP8 E4M3 safetensors linears (per-tensor / per-channel scale; block scales, E5M2 and "
                      "experts stay decoded) and GGUF Q8_0 matrices (not stacked experts) are read as stored, one byte per weight: a GEMV kernel up to KYOJIN_FOREIGN_GEMV8_ROWS (8) rows, "
                      "a simdgroup-matrix kernel (32-row slices) up to 32 rows, above it a dequant kernel to a transient fp16 matrix and one MLX matmul. "
                      "Value 1 (default) keeps stored bytes only (no extra resident fp16 copy: 22.5 GB on 27B NVFP4 vs 32.4 GB off). "
                      "Value 2 also keeps a resident fp16 copy of those matrices, which runs the matmul from 16 rows (42.3 GB on 27B NVFP4). "
                      "Scale applied to the sum in float, so not bit-equal to the fp16 decode at load. 0 = decoded to fp16 at load, as before", runtime=False,
                      reason="the weights are laid out once at load", kind="int"),
    "trained_fp8": Flag("KYOJIN_TRAINED_FP8", "0", "16-bit matrices that ship the FP8 scale they were trained with (`<p>.qscale_weight`, one value per row and block of 32 x n) are rounded to "
                        "FP8 with it at load and read as fp8b, one byte per weight; the 16-bit copy is not kept. On a CUDA / ROCm card this knob alone turns on the stored FP8 products it needs", runtime=False, reason="the weights are laid out once at load"),
    "kstored": Flag("KYOJIN_KSTORED", "1", "foreign formats (foreign_linear, GGUF files served through mlx-lm model classes): Q5_K, Q6_K and IQ4_XS 2D matrices are read as stored (0.53-0.83 byte per weight "
                    "instead of the 2 of the fp16 decode): a GEMV kernel (foreign_metal.gemv_source) up to KYOJIN_FOREIGN_GEMVK_ROWS (8) rows, above it one MLX matmul on a transient decode "
                    "(dequant_source). Value 2 also keeps a resident fp16 copy for those rows while it fits under 60 % of the working set. Row sums in float, saturated to the fp16 range. "
                    "0 = decoded to fp16 at load, as before", runtime=False, reason="the weights are laid out once at load", kind="int"),
    "spec_depth": Flag("KYOJIN_SPEC_DEPTH", "", "MLX engine speculative round depth cap (live, <= the load depth; empty = the load depth / per-drafter policy)", kind="str"),
    "prefill_chunk": Flag("KYOJIN_PREFILL_CHUNK", "", "Prefill chunk rows override (empty = the per-backend / VRAM policy)", kind="str"),
    "prefill_chunk_profile": Flag("KYOJIN_PREFILL_CHUNK_PROFILE", "", "1 = shrink the prefill chunk for profiled (scratch-heavy) runs", kind="str"),
    "warmup_rows": Flag("KYOJIN_WARMUP_ROWS", "", "Startup capture rows list; 0/none = lazy capture (empty = full warmup)", kind="str"),
    "spec": Flag("KYOJIN_SPEC", "", "Speculative mode word (0 / lookup / ngram; empty = the configured drafter)", kind="str"),
    "trim_cached_gib": Flag("KYOJIN_TRIM_CACHED_GIB", "8", "alloc_keep devices give the allocator's cached-but-free blocks back past this many GiB (0 = off)", kind="str"),
    "session_floor": Flag("KYOJIN_SESSION_FLOOR", "", "'max' = every session of a multi-session pool sizes its static KV for max_ctx once", kind="str"),
    "gdp_scan_warps": Flag("KYOJIN_GDP_SCAN_WARPS", "4", "GDP serial scan kernel num_warps", kind="str"),
    "mlx_cache_gb": Flag("KYOJIN_MLX_CACHE_GB", "", "MLX allocator buffer-cache bound in GB (empty = min(RAM/32, 2))", kind="str"),
    "mlx_chunk": Flag("KYOJIN_MLX_CHUNK", "", "prompt piece size of the MLX engine (empty = default_chunk(ctx))", kind="str"),
    "mlx_stream": Flag("KYOJIN_MLX_STREAM", "", "MLX stream dtype (empty = per-graph default: fp16, router products fp32)", kind="str"),
    "mac_spec": Flag("KYOJIN_MAC_SPEC", "", "load-time speculation mode of the MLX engine (empty = auto)", kind="str"),
    "ragged_rec": Flag("KYOJIN_RAGGED_REC", "auto", "recurrent layers of a pass with prompt slices of several lengths: 1 = projections once over all rows, 0 = session by session, auto = 1 where the backend's layer asks for it (`packs`)", kind="mode", choices=("auto", "0", "1")),
    "torch_stream": Flag("KYOJIN_TORCH_STREAM", "auto", "torch backend residual-stream dtype (auto = fp16 on a GPU, fp32 on CPU; fp32 = V2 reference; fp16 / 1 / half / bf16 = 16-bit stream)", kind="mode", choices=("auto", "fp16", "bf16", "fp32", "1", "half")),
    "pf_sdpa_lr": Flag("KYOJIN_PF_SDPA_LR", "1", "CUDA long-row prefill SDPA path (0 = off)"),
    "mlx_batch": Flag("KYOJIN_MLX_BATCH", "auto", "MLX batch policy: auto = batch when engine.batch_slots > 1, on = force, off = opt-out", kind="str"),
    "mlx_mix_rows": Flag("KYOJIN_MLX_MIX_ROWS", "-1", "rows of a mixed step (decode rows + chunked prompt slices of the prefilling lanes in ONE forward): 0 = off (prefill ticks alternate with decode ticks), -1 = auto (512 on a graph without recurrent or convolution states while every waiting prompt has <= 512 rows left, else off)", kind="int"),
}


def value(name: str) -> str:
    f = FLAGS[name]
    return os.environ.get(f.env, f.default)
