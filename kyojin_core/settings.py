# SPDX-License-Identifier: MIT
"""The settings a user needs: name, type, default, one-line help. A KYOJIN_* variable that is not a row here is internal,
not a supported option. Server flags (`python -m kyojin_core.server --help`) set the same variables.

get(name) reads the environment at the call (the CLI flags and /admin/flags change it at run time). Types: "flag" (default True: off only
when the value is 0 / off / false / no; default False: on only when it is "1"), "int" (unset / not a number = default), "str" (stripped). A default of None
means the engine picks the value itself (from the machine, the pack or the backend). PACK_DEFAULTS holds what the loaded pack declares for a setting the
environment does not set (int / str settings). Stdlib only."""
from __future__ import annotations

import os
from typing import NamedTuple

from kyojin_core._env import OFF_VALUES, env_float


class Setting(NamedTuple):
    name: str
    type: str
    default: object
    help: str
    on: str = ""                    # the one array framework ("mlx" / "torch") or backend kind ("rocm") whose engine reads it; "" = every engine. server/env_scope names
                                    # a set one at load on any other backend; tests/tools/test_feature_parity.py keeps the column equal to the readers in the code


_ROWS = (
    # install / load
    Setting("KYOJIN_EXT_SO", "str", None, "path of a prebuilt kyojin_ext.so to load instead of the one in ext/_build"),
    Setting("KYOJIN_SERVED_TREE", "str", None, "external exllamav3 tree that provides kernels this build lacks"),
    Setting("KYOJIN_MLX_PATH", "str", None, "external kyojin_mlx tree for Metal kernels this build lacks"),
    Setting("KYOJIN_DRAFT_DIR", "str", None, "directory of a separate draft model (--draft-policy dflash)"),
    Setting("KYOJIN_LOAD_THREADS", "int", 8, "threads that read the weight files"),
    Setting("KYOJIN_SERVE_DTYPE", "str", None, "working dtype of the loaded weights (f32 when unset)"),
    Setting("KYOJIN_CHAT_FALLBACK", "flag", True, "0 = no fallback chat family for an unknown model type"),
    Setting("KYOJIN_MODELS_DIR", "str", None, "directory the launcher looks for model packs in"),
    Setting("KYOJIN_TOKENIZER_DIR", "str", None, "tokenizer directory when the pack has none"),
    Setting("KYOJIN_MTP_DIR", "str", None, "directory of a separate MTP draft head"),
    Setting("KYOJIN_ROCM_ARCH", "str", None, "gfx target of the ROCm kernel build (unset = detected)", on="rocm"),
    Setting("KYOJIN_STRIX_KERNELS", "str", None, "directory of external ROCm kernel modules (not under --native-only)", on="rocm"),
    Setting("KYOJIN_KERNEL_CACHE", "str", None, "shared compiled-kernel cache directory (0 = off)", on="torch"),
    Setting("KYOJIN_TUNABLE_FILE", "str", None, "BLAS tuning results file (tools/gemm_tune.py)"),
    Setting("KYOJIN_TUNABLEOP", "flag", True, "0 = ignore the BLAS tuning results"),
    Setting("KYOJIN_LOAD_NOCACHE", "str", None, "1 = read weights outside the page cache, 0 = mmap (default: 1 on macOS)"),
    # memory / context
    Setting("KYOJIN_MEM_BUDGET_GIB", "str", None, "GiB of device memory the engine may use (0 / unset = measured)"),
    Setting("KYOJIN_KV_BITS", "str", None, "KV cache bits, 'K,V' or one number (--k-bits / --v-bits; unset = fp16)"),
    Setting("KYOJIN_TQ", "str", None, "TurboQuant KV cache 'kbits:vbits:sink:window' (--kv-mode tq; unset = off)"),
    Setting("KYOJIN_TQ_DECODE", "flag", True, "0 = TurboQuant decode through the unfused Metal path"),
    Setting("KYOJIN_TQ_NSPLIT", "int", 0, "Metal TurboQuant decode splits (0 = adaptive)", on="mlx"),
    Setting("KYOJIN_KVWIN", "str", None, "fp16 sink + recent window 'sink:window' next to the packed KV cache (CUDA / ROCm, with KYOJIN_KV_BITS)"),
    Setting("KYOJIN_PREFILL_CHUNK", "int", None, "prompt rows per prefill pass (unset = from the free memory)"),
    Setting("KYOJIN_MLA_KV", "str", None, "KV format of latent-attention layers"),
    Setting("KYOJIN_PREFILL_BUDGET", "int", None, "prompt rows interleaved per scheduler tick", on="torch"),
    Setting("KYOJIN_BATCH_SPEC_MAXN", "int", 8, "most sessions of one batched speculative round (memory and the measured rate still decide)"),
    Setting("KYOJIN_SPEC_RAM_CAP", "int", 8, "MLX, model filling the memory budget: lanes of a full-depth batched speculative round (more lanes share its verify rows)"),
    Setting("KYOJIN_HC_DECODE_ROWS", "int", None, "rows up to which the gated hyper-connection mix takes the 16-bit decode kernel, 1..8 (unset = per backend; 8 also serves 9..16 as two blocks)", on="torch"),
    Setting("KYOJIN_ARENA_MARGIN_GIB", "str", None, "GiB left free next to the slot arenas (unset = from the context)"),
    Setting("KYOJIN_SLOT_ARENA", "str", None, "1 / 0 = pooled slot state arenas on / off (unset = per backend)"),
    Setting("KYOJIN_SWA_POOL_CAP", "int", 16384, "MLX: longest position of the sliding-window key pool", on="mlx"),
    Setting("KYOJIN_ROW_CACHE_MB", "int", None, "MiB of the lookup-table row cache"),
    Setting("KYOJIN_EXPERT_OFFLOAD", "str", None, "keep MoE experts on disk and page them in"),
    Setting("KYOJIN_EXPERT_OFFLOAD_DIR", "str", None, "directory of the offloaded expert record files"),
    Setting("KYOJIN_EXPERT_OFFLOAD_GIB", "str", "1", "expert offload cache budget per layer, GiB (may be fractional)"),
    Setting("KYOJIN_MLX_CACHE_GB", "str", None, "MLX buffer cache cap, GiB", on="mlx"),
    Setting("KYOJIN_MLX_CED_CHUNK", "int", 8192, "MLX prompt piece size when the CED plan applies", on="mlx"),
    Setting("KYOJIN_FP8STORED", "int", 1, "MLX foreign FP8 / Q8_0 memory: 0 decode to fp16, 1 stored bytes, 2 plus a resident fp16 copy", on="mlx"),
    Setting("KYOJIN_PF_INT8", "int", 2, "prompt products on int8 activations (approximate, faster): 0 off (exact 16-bit), 1 weights under 8 bits (default for a pack that declares int8 activations), 2 (default) the MLP matrices of NVFP4 weights after a rotation (CUDA)", on="torch"),
    Setting("KYOJIN_STORED_ROWS", "int", 0, "1: linear weights in Q4_0, Q4_1, Q5_0, Q5_1, IQ1_S, FP8 and MXFP4, and the projections of recurrent blocks, stay in their stored bytes (exact; faster up to 32 rows, slower prompts)", on="torch"),
    Setting("KYOJIN_KSTORED", "int", 1, "MLX GGUF K-quant memory: 0 decode to fp16, 1 stored bytes, 2 plus a resident fp16 copy", on="mlx"),
    Setting("KYOJIN_MLX_CHUNK", "str", None, "MLX prefill chunk, rows", on="mlx"),
    Setting("KYOJIN_TRIM_CACHED_GIB", "str", 8, "GiB of cached buffers above which the MLX cache is trimmed"),
    Setting("KYOJIN_SESSION_FLOOR", "str", None, "sessions kept when the context is planned"),
    # prefix cache, disk tier, slots
    Setting("KYOJIN_BATCH_MIN", "int", None, "requests alive at once before a lone one batches (unset = 3, and 2 when the measured decode rates favour it)", on="torch"),
    Setting("KYOJIN_PC_KEEP", "int", None, "finished conversations kept for prefix reuse, per slot"),
    Setting("KYOJIN_PC_MIN", "int", 128, "shortest shared prefix worth reusing, tokens"),
    Setting("KYOJIN_KV_DISK", "str", "", "directory of the disk KV tier (--kv-disk)"),
    Setting("KYOJIN_KV_DISK_OFF", "flag", False, "1 = the disk KV tier neither answers nor writes"),
    Setting("KYOJIN_SLOT_SAVE_PATH", "str", "", "directory for /slots save and restore (--slot-save-path)"),
    Setting("KYOJIN_WIDE_BATCH", "flag", True, "0 = serial slots for wide-stream models"),
    Setting("KYOJIN_KV_DISK_GIB", "str", None, "size cap of the disk KV tier, GiB (--kv-disk-gib)"),
    Setting("KYOJIN_KV_DISK_BLOCK", "int", None, "tokens per disk KV block (--kv-disk-block)"),
    Setting("KYOJIN_KV_DISK_MIN", "int", None, "shortest prefix written to the disk KV tier, tokens"),
    Setting("KYOJIN_KV_DISK_FLOOR_GIB", "str", None, "free disk space the KV tier never goes below, GiB"),
    Setting("KYOJIN_KV_DISK_RO", "flag", False, "1 = the disk KV tier only reads"),
    # speculative decoding
    Setting("KYOJIN_SPEC", "flag", True, "0 = speculative decoding off"),
    Setting("KYOJIN_SPEC_DEPTH", "int", None, "most drafted tokens per round (--num-draft)"),
    Setting("KYOJIN_SPEC_TREE", "int", 16, "most rows of the draft tree one verify pass of a lone request reads (greedy, or sampled without a seed), at most 32; the measured cost picks the width (0 = chains)"),
    Setting("KYOJIN_SPEC_POLICY", "flag", True, "0 = fixed draft depth instead of the measured one"),
    Setting("KYOJIN_SPEC_LOOKUP", "flag", True, "0 = no drafts copied from the conversation; 1 set by hand also copies where the draft policy is off"),
    Setting("KYOJIN_MAC_SPEC", "str", None, "MLX: 0 = plain decode (unset = automatic)", on="mlx"),
    Setting("KYOJIN_CED", "flag", True, "0 = CED prefill off (--ced / --no-ced)"),
    Setting("KYOJIN_SPEC_HEAD", "str", None, "force one drafter kind (mtp, dspark, ngram, ...)"),
    Setting("KYOJIN_SPEC_BLOCK_CUT", "flag", True, "0 = a batched block draft always runs the trained block (on: half of it when that holds the drafts a round can verify)"),
    Setting("KYOJIN_SPEC_BATCH_MTP", "flag", True, "0 = disable batched drafts with the trunk's own MTP layer (default on, governed by AdaptGate)"),
    Setting("KYOJIN_SPEC_GATE", "flag", True, "0 = never switch speculation off when it measures slower (--no-spec-gate)"),
    Setting("KYOJIN_SPEC_LOOKUP_MIN_MATCH", "int", None, "shortest n-gram match that drafts (--ngram N)"),
    Setting("KYOJIN_SPEC_POLICY_FROZEN", "str", None, "*.json cost table: reproducible draft choices (unset = adaptive)"),
    Setting("KYOJIN_DSPARK_BATCH", "str", None, "0 = the mHC DSpark head drafts one session a pass on the default kernels (default: batched, Mac)"),
    Setting("KYOJIN_DSPARK_CONF", "str", None, "confidence cut of the DSpark draft head (--draft-conf)"),
    Setting("KYOJIN_DRAFT_PACK", "str", None, "separate block drafter pack (--draft-pack)"),
    Setting("KYOJIN_NO_DFLASH", "flag", False, "1 = no external block drafter from the pack's manifest / config, <pack>/drafter or beside the pack (--no-dflash)"),
    Setting("KYOJIN_DRAFT_KEY_WINDOW", "int", 0, "committed key rows the shared-KV draft head attends, the last ones (0 = all)"),
    Setting("KYOJIN_CED_TAIL", "str", None, "decoder rows per chunk of the reduced prefill (--ced-tail)"),
    # backends
    Setting("KYOJIN_HIP_GRAPH", "flag", True, "0 = ROCm decode without HIP graph capture", on="rocm"),
    Setting("KYOJIN_HIP_GRAPH_IDX", "flag", True, "0 = the DSA token indexer keeps growing keys and its decode step is not captured"),
    Setting("KYOJIN_FP32_MM", "str", "", "Mac fp32 matmul mode: 'exact' or 'fast'", on="mlx"),
    Setting("KYOJIN_FUSE_ROWS", "int", 8, "MLX: rows of the one-launch fused linears", on="mlx"),
    Setting("KYOJIN_PF_SDPA_LR", "flag", True, "CUDA long-row prefill as a causal SDPA bias (0 = bool mask)", on="torch"),
    Setting("KYOJIN_MLX_BATCH", "str", "auto", "batched MLX serving (auto / 0 / 1)", on="mlx"),
    Setting("KYOJIN_MLX_MIX_ROWS", "int", -1, "rows of a mixed decode + prefill step (0 = off, -1 = auto: 512 for short prompts on graphs without recurrent states)", on="mlx"),
    Setting("KYOJIN_SHARED_ROWS", "flag", True, "0 = every user of a common long prompt reads its own copy of the rows at each decode step", on="mlx"),
    Setting("KYOJIN_MLX_STREAM", "str", None, "streamed MLX decode (0 = off)", on="mlx"),
    Setting("KYOJIN_TORCH_STREAM", "str", "auto", "streamed torch decode (auto / 0 / 1)", on="torch"),
    Setting("KYOJIN_WARMUP_ROWS", "str", None, "rows of the start-up warm-up"),
    Setting("KYOJIN_PREFILL_CHUNK_PROFILE", "str", None, "prefill chunk profile"),
    # operations
    Setting("KYOJIN_ADMIN_FLAGS", "flag", False, "1 = serve /admin/flags to loopback clients"),
    Setting("KYOJIN_ALLOWED_HOSTS", "str", None, "host names, comma separated, whose web pages may use the server (server/web_origin.py; * = any)"),
    Setting("KYOJIN_DETERMINISTIC", "flag", False, "1 = deterministic torch algorithms"),
    Setting("KYOJIN_BENCH_ADMIN", "flag", False, "1 = per-request X-Kyojin-Flags for loopback A/B runs (tools/fast_ab.py)"),
    Setting("KYOJIN_NATIVE_ONLY", "flag", False, "1 = refuse any external kernel tree (--native-only)"),
    Setting("KYOJIN_LOOP_GUARD", "flag", True, "0 = no repetition guard on replies"),
    Setting("KYOJIN_TOOL_REPEAT_GUARD", "flag", False, "1 = resample a tool call identical to an answered one"),
    Setting("KYOJIN_HEAD_SCREEN", "flag", None, "1 / 0 = greedy tokens screen a 16-bit output head with a 4-bit copy, exact logits for the rows left (+0.28x the head's bytes; unset = on with MLX and ROCm)"),
    Setting("KYOJIN_ATTN_IMPL", "str", None, "torch / triton: force one attention implementation (reference oracle)"),
)
SETTINGS: dict[str, Setting] = {s.name: s for s in _ROWS}
PACK_DEFAULTS: dict = {}            # {name: value} of the pack being served (server/graph_engine.load_pack replaces it at each load)


def get(name: str):
    """the value of the user setting `name` (KeyError on a name that is not in the table)"""
    s = SETTINGS[name]
    raw = os.environ.get(name)
    if s.type == "flag":
        if raw is None:
            return s.default
        return raw.strip().lower() not in OFF_VALUES if s.default else raw == "1"
    if raw is None or not raw.strip():
        return PACK_DEFAULTS.get(name, s.default)
    if s.type == "int":
        try:
            return int(raw)
        except ValueError:
            return s.default
    return raw.strip()


# Internal switches: read here, each with its own parsing, and left out of the table above (no supported option, not settable through /admin/flags).
def kv_disk_idle_s(default: float) -> float:
    """KYOJIN_KV_DISK_IDLE_S: seconds of engine idle before dirty resident leaves go to kv-disk (0 = off; unset / not a number = `default`)"""
    return max(0.0, env_float("KYOJIN_KV_DISK_IDLE_S", default))


def shared_kv_graph() -> bool:
    """KYOJIN_SHARED_KV_GRAPH: only the value "0" switches off the captured graphs of the shared-KV draft head"""
    return os.environ.get("KYOJIN_SHARED_KV_GRAPH", "1") != "0"


def mla_absorb_q8() -> str | None:
    """KYOJIN_MLA_ABSORB_Q8 as set ("0" = never, "1" = on any card, else the card's policy: backends/mla_absorb); None when unset"""
    return os.environ.get("KYOJIN_MLA_ABSORB_Q8")
