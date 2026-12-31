# SPDX-License-Identifier: MIT
"""Backend capabilities: the ONE place that turns the torch build and its device (CUDA, ROCm, none) into named capabilities.

Common layers ask for a capability by name (`caps.current().cublas_workspace`), never for a device name. Each capability is a fact of
the build / device that a measurement or a vendor library decided; the table below says which profile has it, and why, once.
`current()` is read at call time (tests patch torch.version.hip / torch.cuda.is_available) and costs two attribute reads + one cached torch
call. Kernels (ext/*, backends/<device>/*) stay device-specific and do not go through this module."""
from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class Caps:
    kind: str                       # profile name for logs / identity only; never branched on outside this module
    accel: bool                     # torch sees an accelerator device (CUDA or ROCm build with a visible GPU)
    cublas_workspace: bool          # deterministic GEMMs need CUBLAS_WORKSPACE_CONFIG (cuBLAS)
    expandable_segments: bool       # the caching allocator takes expandable_segments by default (CUDA; ROCm iGPU: Flash-Next -c 65536 41K prompt kept 7.3 GB of cached blocks without it, 1.7 GB with)
    expandable_segments_big_pack_skip: bool  # unified-memory iGPU: skip expandable_segments default when pack > 0.5 x host RAM (large slab H2D copies stall under expandable_segments)
    blas_tuning_file: bool          # a hipBLASLt offline-tuned solution file applies (backends/gemm_tune)
    draft_view: bool                # the reduced draft head is a zero-copy view of the LM head (spec/heads/draft_vocab default rows)
    exl3_mgemm_slices: bool         # the EXL3 ext's sliced exl3_mgemm groups merged linears (backends/linear_merge)
    packed_draft_kv: bool           # the MTP draft head may keep a packed (trunk-format) KV store (spec/heads/mtp_gqa; not validated on ROCm)
    wdtype_mm: bool                 # torch.mm(out_dtype=) widening matmul is the default (RTX A/B +15 % decode; ROCm off until its own A/B)
    hip_mm: bool                    # the ROCm fp32-widening GEMM ext (backends/wdtype_mm.hip_mm) is the bf16 -> fp32 matmul route
    tiled_attn: bool                # picks the tiled attention path (backends/attn_tiled)
    prefill_rows: int               # fixed default prefill chunk of this build (ROCm 2048: measured on Strix); 0 = no fixed size
    vram_prefill: bool              # the default prefill chunk follows free VRAM, raw GGUF MoE chunking validated (spec/graph_spec)
    gemv_1row: bool                 # the Triton 1-row GEMV is the default small-T route (ROCm builds)
    profiler_activity: str          # torch.profiler.ProfilerActivity member naming the device kernels of this build; '' = host ops only
    load_nocache: bool = False      # weights load through pread + drop-cache, no shard mmap kept (weights/residency). ROCm iGPU: the device
    #                                 copy lives in host RAM (GTT), so mapped shard pages fight it for memory: glm 8K served prefill
    #                                 437/436/484/424 tok/s with 50K+ major faults (mmap) vs 514..538 steady, 9K faults (pread), Strix Halo
    alloc_keep: bool = False        # the caching allocator keeps its blocks while serving (no per-chunk / per-request empty_cache, the MoE
    #                                 prefill scratch stays): ROCm iGPU: device memory IS host RAM (GTT); handing blocks back and re-taking
    #                                 them every chunk makes Linux reclaim pages each time (swap + mapped-library rereads: glm 8K served
    #                                 52K major faults, swap +1.4 GB, legs INVALID; kept (+ pread load): 15K, 513..520 tok/s steady, Strix Halo). Trims only
    #                                 when host RAM is really short (sessions.trim_alloc_cache), as V1 frees its workspaces only at a switch.
    state_taps: bool = False        # the recurrent / conv ops hand over prefill mark taps inside the forward (spec/state_iface.tap_device):
    #                                 the ROCm chunk kernels write the state at a chunk boundary; the other builds keep the split prefill
    row_period: int = 0             # bytes: rows a multiple of this apart meet on few memory channels, many-row GEMMs then spread their operands
    #                                 (backends/wdtype_mm.row_pad); 0 = the row stride does not matter (RTX 3090: within 1 %)
    nn_prefill_gemm: bool = False   # many-row prefill GEMMs of a transient dequantized weight run NN (x @ w[K, N], the dequant writes [K, N])
    #                                 instead of TN (F.linear on [N, K]): hipBLASLt on gfx1151 runs TN 1.2-1.8x slower at the same shape
    #                                 (backends/foreign_quant_kernels._dequant_t_route). A per-call transpose copy does NOT pay (torch 5-8 GB/s).
    arch_fmt: str = "sm_{major}{minor}"  # the device arch string of this build, formatted from the torch device properties (major, minor,
    #                                 gcnArchName with its feature suffix cut): an identity VALUE (tune validators), not a branch
    exl3_moe_pf_wmma: bool = False  # EXL3 ext one-call fused MoE prefill (mma.sync / WMMA) for multi-group / non-mul1 codebooks (graph/exl3_experts.grouped_situ)
    exl3_dec_2k: tuple = ()         # 2K the EXL3 decode launches of this build are compiled for (ext/build.py EXL3_PORT_DEC_KB2_MASK); () = every one
    matrix_unit: str = ""           # the fp16 matrix instruction the packed-weight products run on ("tensor_core" | "wmma", "" = none): the key of the measured
    #                                 crossings of backends/linear_route (FEW_ROWS_RANGE, PACKED_GEMM_RANGE)
    host_stream_fn: bool = False    # driver stream host-callback launch (cuLaunchHostFunc) available for host-resident MoE experts (backends/moe_host_cpu)
    draft_head_copy: bool = False   # unified memory: the reduced draft head may be bound as its own copy of the LM head's first rows (N / vocab of the head in memory; spec/heads/draft_vocab default N there)
    topn_select_rows: int = 6144    # scores per row from which the radix select beats the rank count (ext.portable_glue.try_portable_topn, 128..512 kept):
    #                                 RTX 3090 rank 16 / 21 / 27 us at 3072 / 4096 / 5120 against 36 / 37 / 38, 45 against 40 at 6144;
    #                                 gfx1151 26 against 23 us at 2560, 31 against 24 at 3072
    ptx_asm: bool = False           # Triton kernels may carry inline PTX (the one-launch expert combine, backends/gguf_nvfp4_moe)
    fused_glue: bool = False        # the fused gate kernels and the norm that also writes its fp16 copy (cuda/glue_triton) were validated on this build
                                    #                                 (gfx1151, a dense 30B's prompt of 2048 rows with it on: same logits, 4618 against 4626 ms: left off)
    draft_launch: bool = False      # the block drafter's sessions take one launch for their attention and one for their new ring rows
                                    #                                 (backends/draft_triton); ROCm not measured: the per-session loops there
    dense_gemv_rows: int = 0        # rows a dense weight takes on the dense GEMV instead of the vendor GEMM (graph/device_dense.few_rows). A dense 0.8B, tok/s 1 row / 4 users,
    #                                 GEMM -> GEMV: gfx1151 42 -> 70 / 135 -> 201; RTX 3090 263 -> 304 / 403 -> 355 (one-row launches on side streams): GEMM kept
    small_gemv_work: int = 12 << 20 # rows * N * K up to which 17 to 128 rows of a small dense weight stay on the per-row GEMV (fastops_triton.dense_gemv_ok). us, product before -> GEMV, 32
    #                                 rows: gfx1151 fp32 [32, 2048] 78 -> 18, [256, 2048] 79 -> 26, crossing near 1 << 25; RTX 3090 fp32 [128, 2048] 53 -> 22, bf16 20 -> 17, crossing near 1 << 24
    lazy_state_bytes: int = 12 << 20  # recurrent state bytes of one batched step from which the states are stored one step in four (kda_triton.put_off). us, launch + a cold
    #                                 read behind it, every step -> one in four: RTX 3090 8 MB 75 -> 75, 12 MB 84 -> 82, 16 MB 94 -> 90, 64 MB 216 -> 171; under it 1 to 3 us slower;
    #                                 gfx1151 2 MB 399 -> 380, 8 MB 523 -> 433, 16 MB 648 -> 492, 64 MB 1269 -> 852, a tie at 1 MB
    silu_mul_elems: int = 3 << 16   # elements up to which one fp16 launch beats silu then mul (torch_graph_ops.silu_mul), us, pair -> one: RTX 3090 [32, 5120] 4.0 ->
    #                                 3.2, [32, 12288] 4.8 -> 5.4; gfx1151 fp16 has no limit ([64, 12288] 13.3 -> 7.8), its bf16 has this one ([32, 12288] 8.2 -> 10.7)
    splitk_rows: int = 16           # causal rows of the static KV store on the split-K kernel, more = the prompt kernels. us a layer, 17 / 32 rows, prompt -> split-K:
    #                                 ROCm 774 / 1164 -> 103 / 171 (2048 keys), 1898 / 2965 -> 312 / 542 (8192); CUDA 69 / 68 -> 71 / 81, 110 / 118 -> 122 / 192
    attn_chunk: int = 128           # split-K decode attention: keys of the smallest chunk, and live tiles per four units (`units`) above which the chunk doubles
    attn_chunk_big: int = 256       # the same for heads of 256 features and more
    attn_tiles: int = 4             # (triton_gqa.live_chunks); sweep of 64..1024 keys, 1 / 4 / 8 sessions, 250..30000 keys: RTX 3090 64 and 3 (4: 8 sessions of 8 kv heads +6 %), gfx1151 128 and 8
    #                                 (16: 1 session of 3000-4000 keys -25..32 %, but 8 sessions of 1500 / 3000 keys +8..15 %)
    attn_room: int = 0              # programs per unit above which one split-K program takes several key chunks in a row, 0 = never. 4 x 32 x 128 heads, 8 kv, 1000 keys:
    #                                 gfx1151 101 -> 92 us (4); RTX 3090 +5..8 % on every launch of 4 sessions and more (the loop itself)
    attn_many_rows_block: int = 16  # query rows of a split-K program from 64 rows a kv head, heads under 256 features (triton_gqa.attn_decode_sessions): every block reads
    #                                 the keys again. us a launch pair, 4 x 16 rows, 32 x 128 heads, 32K keys, 16 -> 32: RTX 3090 2 kv 1256 -> 833, 8 kv 1534 -> 1220, same bits
    #                                 BACKEND-ONLY: gfx1151 stays at 16, though 32 reads 3923 -> 2654: a verify row would leave the bits of the single step (test_gqa_sessions_row)
    attn_wide_rows: int = 16        # query rows of the tile that takes the key chunks all its rows see whole (triton_gqa._gqa_wide_kernel), same bits. us a call, 4 x 16 rows,
    #                                 32 x 128 heads, 2 kv, 18K / 64K keys: RTX 3090 469 / 1575 -> 327 / 1052 (a tile of 64 at 64K: 1352),
    #                                 16 = no wide tile. A build turns it on once tests/backends/test_gqa_wide_rows.py is bit-equal there. gfx1151, 64: 18K / 64K keys,
    #                                 4 x 16 rows 2356 / 8097 -> 1150 / 3841; a served verify step at 64K, 4 x 16 rows 292 -> 247 ms, 4 x 4 121 -> 114
    verify_block: int = 0           # query rows a kv head of one split-K program over the new rows of a static store (triton_gqa.attn_static_splitk: a draft
    #                                 tree's verify rows, no window, heads up to 128), 0 = 16 rows over 512-key chunks. us a launch pair, 32 x 128 heads, 2 kv,
    #                                 140K store, RTX 3090, 8 / 16 rows: 4K keys 30 / 46 -> 27 / 37, 16K 93 / 158 -> 66 / 83, 57K 280 / 518 -> 147 / 263
    #                                 BACKEND-ONLY: ROCm stays at 0, not measured
    exact_verify_rows: bool = False # a verify row runs the one-row split-K kernel, bit-identical to the plain decode row (torch_static_store.StaticKern)
    prefill_lower_right: bool = False  # prompt rows on a filled store may take the lower-right attention bias (else the bool mask; gfx1151, same prompt with it
                                       # on: same logits, 4685 against 4643 ms: left off)
    hc_prefill_fused: bool = False  # prefill rows of a gated hyper-connection on the fused Triton pair; gfx1151: 1018 us against 789 (WMMA pair) / 937 (vendor GEMM), T 1024
    hc_decode_rows: int = 1         # rows up to which hc_gated_mix takes the bf16 decode kernel (RTX 3090: 8, spec decode +15 %; gfx1151: 1 as tuned)
    latent_q8_wide: bool = False    # the absorbed latent decode takes its own wide tiles on an int8 store (triton_attn_rows.latent_tiles): measured on RTX 3090;
    #                                 gfx1151: the 64-head tile does not compile (make_amdgcn past 100 s) and the 16-bit tile is as fast (32K keys: 16 against 19 ms)
    lossy_host_copy: tuple = ()     # architectures whose runtime can lose a part of a pageable host <-> card copy over 128 KiB (backends/host_copy)
    vision_flash_arches: tuple = () # ROCm arches where AOTriton flash SDPA is gated behind an experimental env var and enabled for vision towers only (backends/torch_vision/towers.apply_vision_flash)
    vision_flash_widths: tuple = () # (head_dim, flash_width) pairs checked call-by-call for scoped vision flash (pad to flash_width when larger; unlisted widths stay on MATH)
    slot_arena: bool = False        # the slot arena (graph/arena.py: one captured graph per row bucket over every slot) is the default multi-session path (CUDA: rtx q27 8u +26 %, 16u mixed +46 %, 32u +15 %, 4u tie, greedy-exact; ROCm: gfx1151 numbers in graph/arena.enabled)
    slot_arena_spec: bool = False   # ... and its speculative verify rounds go over it too by default (graph/arena.spec_enabled)
    experts_by_input: bool = False  # MXFP4 experts behind a ReLU keep their last stack by input (mxfp4_moe.by_input, ext/csrc/live_cols.cu)
    fp16_key_store: bool = False    # the static token-index keys are kept once, in fp16 (backends/tokidx_static): what this build's score kernels read


#                    kind     accel  cublas_ws  exp_seg  exp_skip  blas_tune  draft_view  mgemm  packed_kv  wdtype_mm  hip_mm  tiled_attn  prefill_rows  vram_prefill  gemv_1row  profiler
_TORCH_GPU_NV = Caps("cuda", True, True, True, False, False, True, True, True, True, False, False, 0, True, False, "CUDA",
                     exl3_moe_pf_wmma=True, exl3_dec_2k=(4, 6, 8), host_stream_fn=True, slot_arena=True, slot_arena_spec=True, ptx_asm=True, matrix_unit="tensor_core",
                     fused_glue=True, draft_launch=True, prefill_lower_right=True, hc_prefill_fused=True, hc_decode_rows=8, latent_q8_wide=True, verify_block=128, attn_many_rows_block=32, attn_wide_rows=128, attn_chunk=64, attn_chunk_big=128, attn_tiles=3)
_TORCH_GPU_AMD = Caps("rocm", True, False, True, True, True, False, False, False, False, True, True, 2048, False, True, "CUDA", True, True, state_taps=True, nn_prefill_gemm=True, row_period=2048, arch_fmt="{gcnArchName}",
                      exl3_moe_pf_wmma=True, splitk_rows=32, dense_gemv_rows=8, small_gemv_work=1 << 25, lazy_state_bytes=2 << 20, silu_mul_elems=1 << 62,
                      draft_head_copy=True, topn_select_rows=2560, matrix_unit="wmma", exact_verify_rows=True, attn_wide_rows=64, attn_tiles=8, attn_room=4, lossy_host_copy=("gfx1151",), vision_flash_arches=("gfx1151",), vision_flash_widths=((64, 64), (72, 128), (128, 128)), slot_arena=True, experts_by_input=True, fp16_key_store=True)
_TORCH_CPU = Caps("cpu", False, False, False, False, False, False, True, False, True, False, False, 0, False, False, "",
                  exl3_moe_pf_wmma=True)
_TORCH_CPU_AMD = Caps("rocm-nodev", False, False, False, False, False, False, False, False, False, True, False, 2048, False, True, "")
_PROFILES = {(False, True): _TORCH_GPU_NV, (True, True): _TORCH_GPU_AMD, (False, False): _TORCH_CPU, (True, False): _TORCH_CPU_AMD}

# env names that set the torch caching allocator by hand (an explicit one always wins over our default)
ALLOC_CONF_ENV = ("PYTORCH_CUDA_ALLOC_CONF", "PYTORCH_ALLOC_CONF", "PYTORCH_HIP_ALLOC_CONF")
_EXPANDABLE = [False]                    # server/alloc.apply_default turned expandable_segments on in this process


def expandable_set(on: bool = True) -> None:
    _EXPANDABLE[0] = bool(on)


def expandable_active(env=None) -> bool:
    """the torch caching allocator maps with expandable_segments: applied by server/alloc.apply_default, or asked by the user's own *_ALLOC_CONF.
    Without it a freed segment goes back to the driver on an allocator trim (empty_cache), so a captured graph still reading it faults instead of
    reading the old (still mapped) bytes"""
    if _EXPANDABLE[0]:
        return True
    import os
    env = os.environ if env is None else env
    return any("expandable_segments:true" in env.get(k, "").replace(" ", "").lower() for k in ALLOC_CONF_ENV)


def current(torch_mod=None) -> Caps:
    """the capabilities of this process's torch build and device"""
    if torch_mod is None:
        import torch as torch_mod
    amd = bool(getattr(torch_mod.version, "hip", None))
    return _PROFILES[(amd, bool(torch_mod.cuda.is_available()))]


_ACCEL_TYPES = frozenset({"cuda"})       # torch device types of the accelerator (CUDA, and ROCm through torch's cuda device type)


def on_accel(dev) -> bool:
    """`dev` (a tensor, torch.device or device string) is on the torch accelerator: device graphs, the caching allocator, half compute,
    static (address-stable) buffers apply there; False on the CPU"""
    c = getattr(dev, "is_cuda", None)          # a tensor: torch's own accelerator flag (true on ROCm too), the per-call fast path
    if c is not None:
        return c
    d = getattr(dev, "device", dev)
    t = getattr(d, "type", None)
    return (str(d).split(":", 1)[0] if t is None else t) in _ACCEL_TYPES


_UNITS: dict = {}


def units(dev) -> int:
    """multiprocessors of the torch device `dev` (SMs on CUDA, what torch counts on ROCm), read once per device; 16 on a CPU shim run"""
    if not on_accel(dev):
        return 16
    import torch
    i = dev.index if dev.index is not None else torch.cuda.current_device()
    if i not in _UNITS:
        _UNITS[i] = torch.cuda.get_device_properties(i).multi_processor_count
    return _UNITS[i]


_FEED: dict = {}
FED_FROM = 10.0          # memory bytes per clock of one multiprocessor: about 13 on GA100 (HBM), 6 on GA102, 2.5 on AD104


def _driver_feed(i: int) -> float:
    """bytes the memory can bring to one multiprocessor in one of its clocks, from the CUDA driver; 0.0 when it does not say"""
    import ctypes
    try:
        cu, dev, v = ctypes.CDLL("libcuda.so.1"), ctypes.c_int(), ctypes.c_int()
        if cu.cuInit(0) or cu.cuDeviceGet(ctypes.byref(dev), i):
            return 0.0
        got = []
        for attr in (13, 16, 36, 37):          # CU_DEVICE_ATTRIBUTE_ CLOCK_RATE (kHz), MULTIPROCESSOR_COUNT, MEMORY_CLOCK_RATE (kHz), GLOBAL_MEMORY_BUS_WIDTH (bits)
            if cu.cuDeviceGetAttribute(ctypes.byref(v), attr, dev):
                return 0.0
            got.append(v.value)
    except (OSError, AttributeError):
        return 0.0
    clock, sms, mem, bits = got
    return 2.0 * mem * bits / 8 / (clock * sms) if clock and sms else 0.0


def fed(dev) -> bool:
    """the memory of this CUDA card outruns the integer / fp32 lanes of its multiprocessors: a kernel that decodes or adds in scalar lanes is the limit, not the read"""
    if not on_accel(dev) or of(dev).matrix_unit != "tensor_core":
        return False
    import torch
    dev = torch.device(getattr(dev, "device", dev))
    i = dev.index if dev.index is not None else torch.cuda.current_device()
    if i not in _FEED:
        _FEED[i] = _driver_feed(i)
    return _FEED[i] >= FED_FROM


def build(torch_mod=None) -> Caps:
    """the accelerator profile of this torch build (facts of the build: which vendor libraries and ext routes exist), no device query;
    the cheap read for per-call routes (one attribute read + one dict lookup)"""
    if torch_mod is None:
        import torch as torch_mod
    return _PROFILES[(bool(getattr(torch_mod.version, "hip", None)), True)]


def capturing() -> bool:
    """a device-graph capture is recording on the current stream: buffers must stay address-stable and host-side state must not move"""
    import torch
    return torch.cuda.is_available() and torch.cuda.is_current_stream_capturing()


def of(dev, torch_mod=None) -> Caps:
    """the capabilities of the device `dev` is on, by this torch build (a CPU profile for host devices; no device query)"""
    if torch_mod is None:
        import torch as torch_mod
    return _PROFILES[(bool(getattr(torch_mod.version, "hip", None)), on_accel(dev))]


def device_arch(caps: Caps, props) -> str:
    """the arch string of a device of this build from its torch device properties (caps.arch_fmt), e.g. 'sm_86', 'gfx1151'"""
    return caps.arch_fmt.format(major=props.major, minor=props.minor, gcnArchName=getattr(props, "gcnArchName", "")).split(":")[0]


def free_vram_bytes(device) -> int | None:
    """free bytes of the accelerator `device` (torch.cuda.mem_get_info); None when unknown (CPU, MLX unified memory, no torch)"""
    try:
        import torch
        if device is None or not on_accel(device):
            return None
        return alloc_free_bytes(torch.device(device) if isinstance(device, str) else device)
    except Exception:
        return None


def alloc_free_bytes(device=None) -> int:
    """bytes the torch allocator can still get on `device` (None = the current one): the device's free memory + the allocator's
    cached-but-unused blocks (reusable, and empty_cache returns them: else a request after a big prefill sees ~1-2 GiB less than it
    can really use). Raises as torch.cuda does without a device; free_vram_bytes is the None-on-CPU form"""
    import torch
    free = int(torch.cuda.mem_get_info(device)[0])
    active, reserved = allocator_bytes(device)
    return free + max(0, reserved - active)


def allocator_bytes(device=None, what: str = "current") -> tuple:
    """(allocated, reserved) bytes of torch's caching allocator, what = "current" | "peak"; zeros before the first allocation. torch.cuda.memory_allocated
    and its siblings flatten and sort the whole statistics tree on every call (~125 us, and a served round asks a dozen times): read from the tree"""
    import torch
    tree = torch.cuda.memory.memory_stats_as_nested_dict(device)
    return tuple(int(tree.get(k, {}).get("all", {}).get(what, 0)) for k in ("allocated_bytes", "reserved_bytes"))


def tile_width(d) -> bool:
    """a head width one Triton tile holds: tile lengths are powers of two (16: the narrowest matrix-unit operand, 512: the widest one checked)"""
    d = int(d or 0)
    return 16 <= d <= 512 and d & (d - 1) == 0


def rope_width(d) -> bool:
    """rope columns of a latent row the Triton / WMMA kernels take: none, or one tile up to the 128 their rope tables are checked for"""
    return d == 0 or (d <= 128 and tile_width(d))
