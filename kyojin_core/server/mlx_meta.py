# SPDX-License-Identifier: MIT
"""Pack metadata, KV-format reporting, cache sizing constants/helpers, chunk/probe math,
tap-tail/spec helpers, and generic graph/drafter binding helpers for the MLX server engine.

No mlx is imported at module import time. Re-exported from `kyojin_core.server.mlx_engine`
for backwards compatibility; mutable dicts (`CACHE_INFO`, `KV_INFO`) keep a single object
identity shared with `mlx_engine`.
"""
from __future__ import annotations

import os
import time

from ._engine_common import OFF_VALUES, spec_env_on
from kyojin_core.engine import kv_budget as KB
from kyojin_core.engine.ctx_plan import config_states
from kyojin_core.engine.kv_budget import CHUNK_ROW_BYTES
from kyojin_core.engine.startup import CHUNK_PROBE_NOISE, CHUNK_PROBE_ROWS, CHUNK_PROBE_SAFETY, budget_chunk, probe_need  # noqa: F401
from kyojin_core.engine.runtime_iface import get_runtime
from kyojin_core.ext.mlx import flags as _flags


# ---------------------------------------------------------------------- pack side (no mlx at import)


class Meta:
    """path, cfg (config.json), model_type, tokenizer, tok_dir, family, eos"""
    path = None
    cfg: dict | None = None
    model_type = None
    tokenizer = None
    tok_dir = None
    family = None
    eos = None


def load_meta(pack: str, arch: str | None = None) -> Meta:
    """config + tokenizer + chat family + stop ids of a pack, no weights, no mlx.
    Supports both config.json packs (EXL3 / safetensors) and GGUF-only packs (metadata -> config).
    """
    from kyojin_core.add import source, wire  # noqa: F401
    from kyojin_core.chat import registry  # noqa: F401
    m = Meta()
    m.path = pack
    from kyojin_core.weights.pack_descriptor import PackDescriptor
    desc = PackDescriptor.from_path(pack, config_json_first=True)
    m.fmt, m.raw_config, m.model_type = desc.format, desc.config, desc.model_type
    m.cfg = desc.graph_cfg()
    raw_gguf = desc.stop_meta()
    from kyojin_core.server import pack_config
    m.tok_dir, m.tokenizer, m.family, m.eos = pack_config.bind_tokenizer(pack, m.model_type, m.cfg, arch, raw_gguf)   # beside the pack, KYOJIN_TOKENIZER_DIR, else built from the GGUF metadata (V1 parity)
    return m


# ---------------------------------------------------------------------- KV format & cache info

CACHE_INFO: dict = {}                     # the applied buffer-cache limit and its rule (engine status = /health)
KV_INFO: dict = {}                        # the KV cache format the MLX engine really runs (kv_format_notes; engine status = /health)


def _text_cfg(cfg: dict) -> dict:
    tc = cfg.get("text_config")
    return dict(cfg, **tc) if isinstance(tc, dict) else cfg


def kv_format_notes(env=None, cfg: dict | None = None) -> list:
    """KV-format knobs the MLX graph engine does not honour (they would otherwise be silently dropped and a long-context run labelled k4v4 /
    TurboQuant would measure the unquantized cache): KYOJIN_KV_BITS (--k-bits / --v-bits, --kv-mode qN / quant) is the torch backends' packed
    store (kv/qc_static); KYOJIN_KVWIN is the exact window of that store (kv/kvwin). KYOJIN_TQ (--kv-mode tq) IS
    honoured: eligible GQA states hold the shared TurboQuant cache (backends/mlx_tq_kv); with `cfg` a pack whose attention is not eligible is reported
    as ignored. Sets KV_INFO {"kv_format": "unquantized" | "tq kKvV sinkS windowW", "kv_ignored": [...]} and returns one line per ignored knob."""
    env = os.environ if env is None else env
    ign, notes = [], []
    kb = str(env.get("KYOJIN_KV_BITS", "") or "").strip().lower()
    if kb and kb not in ("16", "16,16", "0", "off", "fp16"):
        ign.append(f"KYOJIN_KV_BITS={kb}")
        notes.append(f"KYOJIN_KV_BITS={kb} (--k-bits / --v-bits / --kv-mode q*): no effect on --device mlx, the packed KV store is a torch-backend "
                     "store; the MLX engine keeps its unquantized KV cache")
    v = str(env.get("KYOJIN_KVWIN", "") or "").strip().lower()
    if v and v not in ("0", "off"):
        ign.append(f"KYOJIN_KVWIN={v}")
        notes.append(f"KYOJIN_KVWIN={v}: no effect on the MLX graph engine, the quantized window pool is not wired into its KV states; the KV cache stays unquantized")
    from kyojin_core.backends import mlx_tq_kv
    tq = mlx_tq_kv.tq_config(env)
    fmt = "unquantized"
    if tq is not None:
        fmt = "tq k{kbits}v{vbits} sink{sink} window{window}".format(**tq)
        if cfg is not None and not any(mlx_tq_kv.eligible(s, tq) for s in config_states(cfg).values()):
            v = env.get("KYOJIN_TQ")
            ign.append(f"KYOJIN_TQ={v}")
            notes.append(f"KYOJIN_TQ={v} (--kv-mode tq): this pack's attention is not a plain GQA cache with head_dim in the TQ dims (MLA / compressed / "
                         "other head_dim): its KV cache stays unquantized")
            fmt = "unquantized"
    KV_INFO.clear()
    KV_INFO.update({"kv_format": fmt, "kv_ignored": ign})
    if tq is not None and fmt != "unquantized":
        KV_INFO["kv_tq"] = dict(tq)
    return notes


def kv_info_graph(graph, log=print) -> None:
    """after the graph is built: the exact TQ coverage of its kv states (KV_INFO kv_tq_states / kv_fp16_states, /health). States left fp16 under
    KYOJIN_TQ are sliding-window (bounded) or not eligible by shape; said once in the log."""
    from kyojin_core.backends import mlx_tq_kv
    cfg, on, off = mlx_tq_kv.graph_states(graph, mlx_tq_kv.tq_config())
    if cfg is None:
        return
    KV_INFO["kv_tq_states"], KV_INFO["kv_fp16_states"] = len(on), len(off)
    if not on:
        KV_INFO["kv_format"] = "unquantized"
    log(f"mlx engine: KYOJIN_TQ {KV_INFO.get('kv_format')}: {len(on)} kv states TurboQuant, {len(off)} fp16 (sliding window / not eligible)")


# ---------------------------------------------------------------------- cache sizing constants & pure helpers

CACHE_TIGHT_GIB = 4.0                     # room after the weights under which the cache stays at its floor (kyojin-mac serve/server.py)
CACHE_FLOOR_MAX_MB = 2048
# The prefill chunk's working set: one 8192-row MoE call alone allocates ~1.2 GB of 300 MB pair buffers (sorted rows, gate | up, activation, down,
# fp32 combine) and every op of the chunk sizes its buffers by the chunk rows, so a cache below that working set frees and re-allocates them at every
# layer. weights / 10 gives small packs the 2 GiB floor (Inkling2 NVFP4, 17.6 GB weights, one 8192-row chunk fenced per op: cache 2 / 4 / 8 / 16 GiB
# -> moe_experts 1342 / 770 / 677 / 665 ms, chunk 4907 / 3123 / 2261 / 2029 ms). With room >= CACHE_ROOM_MIN_GIB after the weights the cache gets at
# least room / CACHE_ROOM_DIV (capped 16 GiB); 0 = the weights / 10 rule alone.
CACHE_ROOM_MIN_GIB = 64.0
CACHE_ROOM_DIV = 8.0

CACHE_DEEP_HEADROOM_GIB = 25.0   # deep request: headroom (recommended working set - active) above this keeps a CAP cache
CACHE_DEEP_CAP_GIB = 8.0
LOAD_CACHE_BYTES = 2 * 2 ** 30            # allocator cache kept while weights load; load-time scratch is cleared before serving
LARGE_MODEL_ACTIVE_BYTES = 100 * 2 ** 30  # >= 100 GiB bound weights default to the 2 GiB idle cache; prefill_cache_scope raises it only around prefill chunks
PREFILL_CACHE_MAX = 8 * 2 ** 30           # temporary prefill-chunk cache ceiling when the idle limit is lower
PREFILL_CACHE_MARGIN = 4 * 2 ** 30        # free memory kept for the OS / other lanes before raising the prefill cache
CACHE_LONGCTX_TOKENS = 524288
LARGE_CACHE_MAX_BYTES = 8 * 2 ** 30      # ceiling of the auto idle cache for large models
LARGE_CACHE_HEADROOM_BYTES = 20 * 2 ** 30  # free working-set RAM that must remain after the cache
# the wired memory of the whole machine (OS included) stays under this share of the RAM while a prompt piece runs: the piece's allocator cache is bounded to
# what is left (backends/mlx_memory.prefill_cache_scope). 256 GB Mac, 198 GiB of weights, 8 GiB cache: 230.5 GiB wired at rest, 232.6 with a 4096-row
# piece and 233.8 with an 8192-row one unbounded, over the 234 GiB at which a guard kills the server; 0.905 = 231.7 GiB
WIRED_CAP_FRAC = 0.905
WIRED_GROWTH_SHARE = 0.5                  # what a piece adds to the wired memory, as a share of its measured transient (the rest comes from buffers the cache
                                          # already holds: 4096 rows 6.56 GiB / 2 measured, +2.1 GiB wired; 8192 rows +3.3 GiB)
WIRED_CACHE_FLOOR_BYTES = 4 << 30         # the cache a long piece reads fast with: an 8192-row piece under 1.3-2.6 GiB took 3.5-4.4 s for 2.2-3.2
WIRED_PEAK_FRAC = 0.92                    # the short peak of one prompt piece may reach this share of the RAM (what stays wired: WIRED_CAP_FRAC)
WIRED_LIMIT_MARGIN_BYTES = 4 << 30        # and never closer than this to the wired limit of the machine
WIRED_PIECE_CACHE_BYTES = 2 << 30         # a prompt piece keeps this much cache (the idle limit if lower), more only when it fits under the peak: a
                                          # 2048-row piece read in 6.6 s under 2 GiB, 7.5 s under 1 GiB
WIRED_PIECE_SLACK_BYTES = 1 << 29         # what a piece adds beside its transient: it takes most of its buffers from the cache
WIRED_PIECE_MIN_ROWS = 1024               # a prompt piece is not cut under these rows to fit (shorter ones cost as much memory and read slower)
WIRED_CHUNK_MIN = 4096                    # a prompt piece over these rows is kept only when its whole transient fits under the ceiling beside the cache floor
                                          # (8192 rows read no faster: 3690 vs 3680 rows/s); smaller pieces keep the chunk grid, the cache bound covers them
# runtime memory pressure (backends/mlx_memory.relieve_pressure): under max(MIN, FRAC * RAM) reclaimable the cache and the prefix snapshots are given back
PRESSURE_RESERVE_MIN = 8 * 2 ** 30
PRESSURE_RESERVE_FRAC = 0.04
PRESSURE_RECOVER_BYTES = 4 * 2 ** 30      # hysteresis: the idle cache limit returns at threshold + this
PRESSURE_POLL_S = 5.0                     # memory is read at most once per this period
PRESSURE_HOLD_S = 60.0                    # the cache limit goes back up one step only this long after the last short reading
PRESSURE_HOLD_MAX_S = 600.0               # the hold doubles (to this) when a raise brings the pressure back

def begin_load_cache(mx) -> None:
    """Keep the allocator cache small while weights are loaded (load-time temporaries are not retained)."""
    get_runtime("mlx").set_cache_limit(LOAD_CACHE_BYTES)


def end_load_cache(mx) -> None:
    """Drop load-time temporaries right after the weights are bound."""
    get_runtime("mlx").empty_cache()


def longctx_cache_tokens() -> int:
    return CACHE_LONGCTX_TOKENS


def longctx_cache_cap(ctx_tokens) -> bool:
    """CACHE_LONGCTX_TOKENS (524288): a served context this long keeps the allocator cache at its floor. At 983K the cache
    (16 GiB measured, DS4.1) sits on top of the weights, KV and prefill temporaries inside the unified memory the OS also needs: macguard fired on the
    compressor jump, V1 stackgate capped the cache to 1-2 GiB. The cache only speeds repeated chunk allocations; the floor is the V1 rule's own."""
    return bool(ctx_tokens and int(ctx_tokens) >= CACHE_LONGCTX_TOKENS)


def large_model_cache_bytes(free_after_load) -> int:
    """Idle cache for a large model: min(8 GiB, max(2 GiB, free//4)), 2 GiB unless free RAM keeps >= 20 GiB headroom after it.
    A 2 GiB cache thrashed the Metal residency commit (K=32 35 vs 102 tok/s at 8 GiB, same RSS)."""
    free = int(free_after_load or 0)
    lim = min(LARGE_CACHE_MAX_BYTES, max(LOAD_CACHE_BYTES, free // 4))
    return lim if free - lim >= LARGE_CACHE_HEADROOM_BYTES else LOAD_CACHE_BYTES


def apply_wired_limit(mx) -> int:
    """Wire MLX buffers into Metal's MTLResidencySet (matches mlx_lm / served lane).
    Without this, MLX defaults to wired_limit=0 and macOS evicts large (100+ GB) weight buffers
    under file-cache pressure, causing ~2s Metal re-paging stalls on every eval.
    The limit is max_recommended_working_set_size."""
    rt = get_runtime("mlx")
    info = rt.device_info()
    limit = int(info.get("max_recommended_working_set_size", 0) or 0)
    if limit > 0:
        rt.set_wired_limit(limit)
    return limit


# ---------------------------------------------------------------------- tap tail & spec helpers


def plain_cover_frac() -> float:
    """a BreakEven plain stretch covering at least this fraction of the request's remaining tokens
    becomes the rest of the request (bare plain, no taps): the tap-capturing stretch + the lost probe measured 15.1 vs 13.0 ms/token (Ink2 Mac prose)"""
    return 0.6


def spec_tap_need(n_ids: int, window: int) -> int:
    """prompt tap rows a head drafter needs to arm: min(prompt, window, 16). A continuation after a plain decode (no taps)
    restarts the tail at the new rows, fewer than the window: the head reads what it has (verify keeps the output exact; its window refills with
    each round) instead of the request going plain whole (ds41 Mac 8K cached prefix: 49 -> 65 tok/s)."""
    return min(int(n_ids), int(window), 16)


_spec_on = spec_env_on                                               # KYOJIN_SPEC=0 / off decodes plain with the drafter loaded (matrix_bench --spec-arm); graph_spec.spec_enabled's rule


# ---------------------------------------------------------------------- chunk & probe pure helpers

BIG_CHUNK = 8192             # the hard cap of a prefill chunk (16384-row chunks panicked the Ultra in V1)

PROBE_PIECE_CAP = 1024          # rows of one memory-probe piece: the probe fits a slope, it does not need a served-size chunk
PROBE_SKIP_WEIGHTS_FRAC = 0.5   # active weights above this share of RAM: no multi-thousand-row probe prefill, the static plan stands


def probe_piece(piece: int) -> int:
    """rows of one probe piece: the planned chunk, never above PROBE_PIECE_CAP (6 x 8192 random-expert rows took minutes on a 400B MoE)"""
    return max(1, min(int(piece), PROBE_PIECE_CAP))


PROBE_BUDGET_S = 20.0   # wall-clock budget of one memory probe, seconds (0 = unbounded)


def probe_skip_reason(active_bytes, ram_bytes) -> str | None:
    """why the probes must not run (weights take more than half of RAM), else None"""
    if active_bytes and ram_bytes and active_bytes > PROBE_SKIP_WEIGHTS_FRAC * ram_bytes:
        return f"weights {active_bytes / 2 ** 30:.0f} GiB > {PROBE_SKIP_WEIGHTS_FRAC:.0%} of {ram_bytes / 2 ** 30:.0f} GiB RAM"
    return None


class ProbeBudgetExceeded(RuntimeError):
    pass


class ProbeClock:
    """wall-clock budget of a probe loop: check() raises ProbeBudgetExceeded once `budget` seconds have passed (0 = never)"""

    def __init__(self, budget: float, now=time.monotonic):
        self.budget, self.now, self.t0 = float(budget), now, now()

    def check(self) -> None:
        if self.budget > 0 and self.now() - self.t0 > self.budget:
            raise ProbeBudgetExceeded(f"over the {self.budget:.0f}s probe budget")


TOTAL_CAP_FRAC = 0.81                   # loaded weights + the prefill peak of a chunk stay under this share of the RAM (256 GB Mac: 207.4 GiB, just
                                        # below the 208-209 GiB the macOS leakguard kills at: GLM-5.3 175.3 GiB + 38.9 GiB probed 8192-row peak = 214 GiB was killed).
                                        # 0.80 (204.8 GiB) left DS4.1 (active 197.8 GiB) 7.0 GiB for need(4096) = 7.1-7.3 GiB: the chunk flapped 4096 <-> 2048 on a
                                        # 0.03 GiB probe difference (-20 % prefill); measured wired peak at 4096, 33K prompt: 216 GiB (guard soft line 234)


def _measure_prefill_peaks(ns, run_rows) -> tuple[int, list[int]]:
    """Measure peak unified memory above the loaded baseline for each row count in `ns`: (base, deltas)."""
    rt = get_runtime("mlx")
    rt.empty_cache()
    base = int(rt.active_bytes())                  # one baseline for all pieces: chunk-sized buffers kept after a piece stay counted
    deltas = []
    for n in ns:
        rt.reset_peak()
        run_rows(n)
        deltas.append(max(0, int(rt.peak_bytes()) - base))
        rt.empty_cache()
    rt.reset_peak()
    return base, deltas


def probe_ids(cfg: dict, n: int) -> list:
    """n spread token ids over the vocabulary (fresh rows: MoE routes / row-table reads like a real prompt, not a warm repeated word). No vocabulary
    size: an error, never a guess (an id past the embedding table is an unchecked read: garbage rows on the GPU, a segfault on the CPU)"""
    V = int(_text_cfg(cfg or {}).get("vocab_size") or 0)
    if V < 1:
        raise ValueError("no vocab_size: the probe cannot pick token ids")
    return [(i * 7919 + 101) % V for i in range(int(n))]


# ---------------------------------------------------------------------- KV sizing & pack helpers

CTX_MARGIN_BYTES = 8 * 2 ** 30                                         # headroom kept out of the default-context fit (MemGuard, vision, host)
SLOT_FIXED_OVERHEAD = 256 * 2 ** 20                                    # 256 MiB fixed non-KV per-lane overhead (recurrent/conv/buffers)
slot_budget_note = KB.slot_budget_note
_UNSET = object()


def pack_weight_bytes(path: str) -> int:
    """bytes of the pack's weight files (safetensors / gguf, MTP sidecars included); a single .gguf path counts the files of its directory
    (split GGUF shards)"""
    from kyojin_core.add import source
    return source.weight_bytes(path)


def current_kv_format() -> str:
    """the KV format name of the env (engine/ctx_plan.FORMATS): KYOJIN_TQ k:v:... -> tq<max bits>, else fp16"""
    from kyojin_core.backends import mlx_tq_kv
    tq = mlx_tq_kv.tq_config()
    return f"tq{max(tq['kbits'], tq['vbits'])}" if tq else "fp16"


# ---------------------------------------------------------------------- graph builder & drafter binding helpers

_BUILDER_ALIAS = {"inkling2_loop": "inkling2"}


def _builder_cfg(cfg: dict) -> dict:
    """the config the graph builder sees: a loop-variant model_type builds under its base id"""
    mt = cfg.get("model_type") or ""
    return dict(cfg, model_type=_BUILDER_ALIAS[mt]) if mt in _BUILDER_ALIAS else cfg


def _host_row_reads(graph, W) -> bool:
    """True iff a bound weight reads rows on the host (a row table, .rows) somewhere a compiled step cannot feed it. The `table` of an embed block can
    be fed: the Stepper reads the step's rows on the host and passes them as program inputs . Row tables of other blocks (Engram) still block it."""
    fed = {n.weights.get("table") for n in graph.nodes if n.block in ("embed", "ple_ngram")}      # ple_ngram: the Stepper feeds its rows too
    return any(callable(getattr(v, "rows", None)) and k not in fed for k, v in W.cache.items())   # duck: the weight cache mixes mx arrays and row tables


def _all_states_fixed(graph) -> bool:
    """True iff every state slot in `graph` uses fixed-shape MLX buffers safe for mx.compile."""
    if not graph.states:
        return True
    from kyojin_core.backends import mlx_tq_kv
    tq, on, _ = mlx_tq_kv.graph_states(graph, mlx_tq_kv.tq_config())
    if any(not mlx_tq_kv.fixed_ok(graph.states[k], tq) for k in on):  # TurboQuant without a fp16 window grows (TqGqaKV): eager stepping
        return False
    return all(
        (spec.get("kind") in ("kv", "swa_pool", "recurrent", "conv", "ple", "qsa", "idx") or (spec.get("kind") == "kpool" and spec.get("form") == "ln"))
        for spec in graph.states.values()
    )


def _eager_segments(graph, compile_ok: bool) -> bool:
    """Executor.seg_compile of this graph. A compiled mla_dsa graph keeps it: several sessions, or a session without a compressed row yet, still
    run eagerly (engine/graph_decode_ops turns it off inside a trace)."""
    return not compile_ok or any("mla_dsa" in spec for spec in graph.states.values())


def _begin_stepper_load(cap: int):
    """Shared MLX stepper load prologue: load runtime, cap load cache, wire residency limit, grow swa_pool tables."""
    import importlib
    rt = importlib.import_module("kyojin_core.backends.mlx_runtime")
    return rt.begin_stepper_load(cap, begin_load_cache_fn=begin_load_cache, apply_wired_limit_fn=apply_wired_limit)


def _make_fresh(g, be_fn, W, state_fn, chunk, *, compile: bool = True, bound=None, arm=None, engine_chunk=None):
    """Build a `fresh()` closure returning a new Stepper over the same bound weights (compiled programs re-trace with current flags)."""
    from kyojin_core.graph.exec import Executor
    from kyojin_core.backends.mlx_stepper import Stepper

    aux, mean = (bound.taps, bound.mean) if bound is not None else ((), False)       # the head says which values it reads and how

    def fresh():
        s = Stepper(Executor(g, be_fn(), W, state_fn), chunk=chunk, compile=compile, aux=aux, aux_mean=mean)
        if arm is not None:
            arm(s)
        s.rebuild = fresh
        if engine_chunk:
            s.engine_chunk = engine_chunk
        return s

    return fresh


def _bind_drafter(pack, cfg, g, be_shared, W, cap, log=print, kinds=None, load=None):
    """the best drafter this pack can have (spec/binder.find_head) as the stepper runs it -> (pack_heads.BoundHead | None, copy_only)"""
    if _flags.value("mac_spec").strip().lower() in OFF_VALUES:
        log("mlx engine: speculation OFF (KYOJIN_MAC_SPEC=0)")
        return None, False
    from kyojin_core.backends.mlx_mla import new_state_fixed
    from kyojin_core.spec import binder
    from kyojin_core.spec import policy as _P
    from kyojin_core.spec.heads.pack_heads import BoundHead, Target
    from kyojin_core.spec.heads.rnn_head_cfg import head_config, mtp_cfg
    hc = head_config(cfg)
    built = getattr(g, "config", None) or {}                     # a drafter over the target's own K/V: its keys are the builder's
    cfg = built if built.get("draft.kv_layers") else hc if mtp_cfg(hc) else cfg      # a GGUF pack declares its head file in the tokenizer's config.json
    t = Target("mlx", g, be_shared, W, new_state_fixed(cap), cap, dirs=(pack,), load=load or W)
    b, kind = binder.find_head(cfg, binder.pack_dir_of(pack), target=t, kinds=kinds or binder.KINDS, log=log) or (None, None)
    if isinstance(b, tuple):                                     # a drafter without a head to arm: copies, or one plugged in by register_head
        new, taps = b
        b = BoundHead(None, tuple(taps), int(_flags.value("spec_depth") or _P.policy_config()["maxd"]), 128, kind, drafter_cls=lambda _head: new())
    if b is None or b.depth < 1:
        log(f"mlx engine: speculation OFF ({'no drafter' if b is None else 'KYOJIN_SPEC_DEPTH < 1'})")
        return None, False
    if b.window_rewind:
        os.environ["KYOJIN_MAC_SPEC"] = "1"                      # before the target states exist: swa_pool rows recorded -> in-place rewind
    drafter = b.new() if kind == "ngram" else None
    log(f"mlx engine: bound {b.what}, depth={b.depth}, window={b.window}, taps={b.taps}")
    return b, bool(getattr(drafter, "copy_only", False))
