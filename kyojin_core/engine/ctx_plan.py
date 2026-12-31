"""Context planner (common server layer, backend-agnostic, pure python): the largest context, the KV format and the concurrent users a model fits.

Inputs are mechanisms, never model names:
  - the graph's state specs (graph.states: kind + shapes): one cost rule per state kind / layout, mirroring what the backends allocate
    (state_cost); kinds whose bytes grow with the context in a way no shape rule covers (compressed / pooled caches) are reported as
    `growing` and get a measured slope from the engine after load (plan(..., measured_per_token=...)),
  - the declared max context of the config (declared_max_ctx),
  - the memory budget (device working set or free unified memory) minus the resident weights, the buffer cache, the prefill transient and a margin,
  - the KV formats the quality gate passed for this model (weights/ids/traits SERVING key `kv_gate`), FIT-DRIVEN: fp16 while the asked
    context x users fits the memory in fp16, else the smallest passing one (pick_format: tq4 < tq5 < tq6 < q8 < fp16) the backend stores
    (backends/registry.kv_caps: each backend declares its formats and the env selecting one; this module never names a backend). The packed
    stores pass the quality gate but are not free in decode speed, so they are taken only when they buy context or users.
Output: Plan(ctx, kv_format, users, per_token, fixed, ...): ctx = min(declared max, what one sequence fits); users = how many sequences of
`ctx` tokens fit at once (<= users_max). Explicit flags (-c, --slots, KYOJIN_TQ / KYOJIN_KV_BITS) always win over the plan.
"""
from __future__ import annotations

import os
from dataclasses import dataclass, field

from kyojin_core.backends import registry
from kyojin_core.graph.kpool_plan import static_shape
from kyojin_core.graph.mla_state import window_store_rows
from kyojin_core.engine.startup import (ALIGN, FLOOR, SNAP_CAP, SNAP_SHARE, USERS_MAX, after_load, cap_room, room_for_states,   # noqa: F401
                                        safe_budget, snap_pool)
from kyojin_core.kv import mla_q8 as MQ

GiB = 2 ** 30
DECLARED_KEYS = ("max_position_embeddings", "context_length", "max_sequence_length", "max_seq_len", "seq_length", "n_ctx", "model_max_length")
FALLBACK_CTX = 32768
# The two numbers of the context. A conversation is PLANNED for at most PLAN_CTX positions (KV format, slots, decode copies, warm-up,
# arenas, draft head): that is what every conversation costs. Without -c one of them may then grow to CEILING_CTX when the memory left
# holds it in fp16 (ceiling_ctx), which no other conversation pays for.
PLAN_CTX, CEILING_CTX = 65536, 524288

# KV formats, smallest first: (key bits, value bits) of the packed formats; fp16 = the dense store
FORMATS = {"tq4": (4, 4), "tq5": (5, 5), "tq6": (6, 6), "q8": (8, 8), "fp16": None}
ORDER = ("tq4", "tq5", "tq6", "q8", "fp16")
TQ_SINK, TQ_WINDOW, TQ_MARGIN = 4, 256, 80                         # TurboQuant fp16 sink + window overlay (docs/TQ_COMMON.md; fixed states need window > 0)
CONST_KINDS = ("recurrent", "conv", "ngram", "ple")              # bytes independent of the context
EXPLICIT_KNOBS = ("KYOJIN_TQ", "KYOJIN_KV_BITS", "KYOJIN_KVWIN", "KYOJIN_MLA_KV")   # a KV format the caller set (KYOJIN_MLA_KV: the MLA latent store)


def declared_max_ctx(cfg: dict) -> int | None:
    """the context the config declares (first known key; text_config wins over the top level); None when none is set"""
    tc = cfg["text_config"] if isinstance(cfg.get("text_config"), dict) else {}
    for src in (tc, cfg):
        for k in DECLARED_KEYS:
            v = src.get(k)
            if isinstance(v, (int, float)) and 0 < int(v) < 2 ** 31:
                return int(v)
    return None


def pick_format(passed, backend: str = "mlx") -> str:
    """the smallest KV format the quality gate passed that the backend stores (its registry.kv_caps; none = fp16 only); fp16 always passes"""
    caps = registry.kv_caps(backend)
    have = caps.KV_FORMATS if caps is not None else ("fp16",)
    ok = set(passed or ()) | {"fp16"}
    return next(f for f in ORDER if f in ok and f in have)


def format_env(fmt: str, backend: str = "mlx", states: dict | None = None) -> dict:
    """the env one KV format sets (empty for fp16). states (graph.states): a backend whose stores differ by state kind (kv_caps.kv_format_env
    with a `states` argument: the GQA packed store vs the MLA latent store) sets the knob of each kind the graph has"""
    bits = FORMATS.get(fmt)
    caps = registry.kv_caps(backend)
    if bits is None or caps is None:
        return {}
    return caps.kv_format_env(bits, TQ_SINK, TQ_WINDOW, states=states)


def explicit_format(env=None) -> bool:
    """the user set the KV format himself (the plan never overrides it)"""
    env = os.environ if env is None else env
    return any(str(env.get(k, "") or "").strip() for k in EXPLICIT_KNOBS)


def served_formats(env=None) -> tuple:
    """(GQA store, latent store) formats the KV env asks for, as FORMATS names; a width with no cost row counts as the next wider one"""
    env = os.environ if env is None else env
    latent = "q8" if str(env.get("KYOJIN_MLA_KV") or "").strip().lower() in ("q8", "int8", "8") else "fp16"
    tq = str(env.get("KYOJIN_TQ") or "").strip()
    raw = tq if tq else str(env.get("KYOJIN_KV_BITS") or "").strip().replace("/", ",")
    widths = [int(x) for x in raw.split(":" if tq else ",")[:2] if x.strip().isdigit()]
    bits = max(widths, default=0)
    gqa = "fp16" if not 2 <= bits <= 8 else "tq4" if bits <= 4 else f"tq{bits}" if bits <= 6 else "q8"
    return gqa, latent


def served_bytes(states: dict, cfg: dict, ctx: int, users=1, env=None, window_ctx: int | None = None, backend: str = "mlx") -> int:
    """bytes `users` sequences of `ctx` tokens may grow to, each store costed in the format the env serves it in"""
    gqa, latent = served_formats(env)
    one = 0.0
    for name, spec in (states or {}).items():
        c = state_cost({name: spec}, cfg, latent if isinstance(spec, dict) and spec.get("kv_lora") else gqa, window_ctx=window_ctx,
                       backend=backend)
        one += c.per_token * int(ctx) + c.fixed
    return int(max(1, int(users or 1)) * one)


def _tq_ok(spec: dict, bits) -> bool:
    """a dense full-attention GQA cache the packed store takes (kv/tq_format.gqa_spec_ok, the test backends/mlx_tq_kv.eligible uses)"""
    from kyojin_core.kv import tq_format as F
    return bits is not None and F.gqa_spec_ok(spec) and int(spec["head_dim"]) in F.SUPPORTED_DIMS    # size-ok: TurboQuant codebook widths


@dataclass
class Cost:
    per_token: float = 0.0                                         # bytes one more context token costs (one sequence)
    fixed: int = 0                                                 # bytes per sequence independent of the context (windows, overlays)
    growing: list = field(default_factory=list)                    # slots with no shape rule: the engine measures their slope
    by_kind: dict = field(default_factory=dict)                    # kind -> per-token bytes


def slot_cost(spec: dict, cfg: dict, fmt: str = "fp16", window_ctx: int | None = None, backend: str = "mlx") -> tuple:
    """(per-token bytes, fixed bytes, modeled) of one state slot under one KV format. Rules = what the backends allocate:
    GQA kv: 2 x n_kv x head_dim fp16 per token (+ an fp32 position per row for bias-sink caches); a sliding window (not global) bounds it to
    `window` rows; packed formats: the row bytes of `backend`'s packed store (its registry.kv_caps.kv_bytes_per_token: codes + the scales as
    that store lays them out), plus the fp16 sink + window overlay (TurboQuant).
    MLA kv: kv_lora + rope_dim fp16 per token. window_ctx (the served context, given by a runtime whose latent store slides): a windowed layer is
    a fixed cost of at most graph/mla_state.window_store_rows rows.
    kpool (indexer pool): fp32 value + gate rows of index_head_dim, + the pooled keys every `kpool` rows. Constant kinds: 0 per token.
    DSA / pooled-window caches (mla_dsa, swa_pool, qsa), idx (token_indexer keys) and unknown kinds: not modeled (measured by the
    context planner); a batch lane bounds them from the geometry their spec states (lane_state_bytes)."""
    kind = spec.get("kind")
    if kind in CONST_KINDS:
        return 0.0, 0, True
    if kind == "kv" and "mla_dsa" not in spec:
        if spec.get("kv_lora"):
            R, P = int(spec["kv_lora"]), int(spec.get("rope_dim") or 0)
            if FORMATS.get(fmt) == (8, 8) and MQ.layout_ok(R, P, spec.get("window")):
                return float(R + P + 2 * MQ.n_groups(R, P)), 0, True
            win = int(spec.get("window") or 0)
            if window_ctx is not None and win > 0 and not spec.get("glob"):
                return 0.0, (R + P) * 2 * min(int(window_ctx) + 16, window_store_rows(win)), True
            return float((R + P) * 2), 0, True
        if spec.get("n_kv") is not None and spec.get("head_dim") is not None:
            nkv, hd = int(spec["n_kv"]), int(spec["head_dim"])
            row = 2 * nkv * hd * 2 + (4 if spec.get("bias_sink") else 0)
            win = int(spec.get("window") or 0)
            if win > 0 and not spec.get("glob"):
                return 0.0, row * win, True
            bits = FORMATS.get(fmt)
            caps = registry.kv_caps(backend)
            if bits is not None and caps is not None and _tq_ok(spec, bits):
                return float(caps.kv_bytes_per_token(nkv, hd, *bits)), nkv * 2 * hd * 2 * (TQ_SINK + TQ_WINDOW + TQ_MARGIN), True
            return float(row), 0, True
        return 0.0, 0, False
    if kind == "idx":                                              # token_indexer keys, one head_dim row per token: fp32 + fp16 copy (torch), fp16 alone (mlx)
        return float(int(spec.get("head_dim") or 0) * (4 + 2)), 0, False   # row width known, still measured by the context planner
    if kind == "kpool":
        c = cfg["text_config"] if isinstance(cfg.get("text_config"), dict) else cfg
        ihd = int(c.get("index_head_dim") or c.get("attention.indexer.head_dim") or 0)
        if ihd <= 0:
            return 0.0, 0, False
        r = max(1, int(spec.get("kpool") or 1))
        if window_ctx is not None and static_shape(ihd, r):        # that runtime's static store: the pooled keys (+ id) and the open block
            return (ihd * 4 + 4) / r, 2 * ihd * 4 * r, True
        return float(2 * ihd * 4 + ihd * 2 / r), 0, True
    return 0.0, 0, False


SMALL_ROWS = 8                                                     # most rows of a verify pass: what the rewind records and ring slack hold
SWA_POOL_POSITIONS, SWA_POOL_MIN_ROWS = 16384, 2048                # positions the fixed-shape swa pool covers at least, its first allocation
DSA_TAIL_ROWS = 256                                                # dense rows a packed pool / key slot keeps before it packs them
DSA_SLAB = 1.25                                                    # MlaDsaCache.GROW_NUM: capacity of the pool / key slabs runs up to 1.25x their rows (measured 1.1x live)


def _dsa_geometry(spec: dict) -> tuple | None:
    """(publishes a pool, compress ratio, head_dim, index_head_dim, window) of one mla_dsa layer state; None: its spec does not state them"""
    d, i = spec.get("mla_dsa"), spec.get("layer")
    if not d or i is None or not all(d.get(k) for k in ("kv_source_layer_ids", "compress_ratios", "head_dim", "index_head_dim")):
        return None
    r = int(d["compress_ratios"][int(i)])
    return int(i) in d["kv_source_layer_ids"] and r >= 1, r, int(d["head_dim"]), int(d["index_head_dim"]), int(d.get("sliding_window") or 128)


def lane_state_bytes(spec: dict, cfg: dict, cap: int) -> int | None:
    """upper bound of the bytes one measured (unmodeled) state of a batch lane holds at capacity `cap`, by its kind and the geometry its spec
    states; None: no rule.
    mla_dsa: fp16 window ring + the open compressor group (fp32 values and scores, + its verify record) + for a KV source the packed pool and
    index-key rows with their slab slack (dsa_growth) and their dense fp16 tail.
    swa_pool: fp32 window ring, open group, rewind records + the compressed-entry pool as allocated (graph/swa_block.pool_grow_rows).
    qsa: fp32 pooled block keys (+ int32 ids) and the open block's rows with one copy per verify row.
    Any other kind: the row width slot_cost states x cap."""
    kind, cap = spec.get("kind"), int(cap)
    if spec.get("mla_dsa"):
        geo = _dsa_geometry(spec)
        if geo is None:
            return None
        source, r, hd, ihd, window = geo
        n = window * hd * 2
        if r > 1:
            n += (r + SMALL_ROWS) * hd * 4 * 2
        if source:
            n += int((cap // r + 1) * (hd + ihd) * 9 / 16 * DSA_SLAB) + min(cap // r + 1, DSA_TAIL_ROWS) * (hd + ihd) * 2
        return n
    if kind == "swa_pool":
        g = spec.get("swa_pool")
        if not g:
            return None
        from kyojin_core.graph.swa_block import pool_grow_rows
        window, hd, r = int(g["window"]), int(g["head_dim"]), int(g["ratio"])
        rows = window + 2 * SMALL_ROWS + SMALL_ROWS                       # ring (+ its slack), key record
        if r:
            rows += 4 * r + 2 * SMALL_ROWS                                # open group (keys, scores) + its record copies, projection records
            rows += pool_grow_rows(0, r, cap, max(cap, SWA_POOL_POSITIONS), SWA_POOL_MIN_ROWS)
        return rows * hd * 4
    if kind == "qsa":
        hd, r = int(spec.get("head_dim") or 0), int(spec.get("block") or 0)
        if hd <= 0 or r <= 0:
            return None
        return max(256, cap // r + 72) * (hd * 4 + 4) + (r + SMALL_ROWS) * hd * 4 * (1 + SMALL_ROWS)
    per = slot_cost(spec, cfg)[0]
    return int(per * cap) if per > 0 else None


def dsa_growth(states: dict, cfg: dict) -> float | None:
    """bytes per token the mla_dsa slots grow by, from the pack geometry: a kv-source layer publishes one fp4 pool row (head_dim) and one index-key row
    (index_head_dim) per `ratio` tokens, 9/16 B per element (codes + e4m3 scale per 16), x DSA_SLAB. None unless every growing slot is mla_dsa with its geometry."""
    tot = 0.0
    for spec in (states or {}).values():
        if not isinstance(spec, dict) or slot_cost(spec, cfg)[2]:
            continue
        geo = _dsa_geometry(spec)
        if geo is None:
            return None
        source, r, hd, ihd, _ = geo
        if source:
            tot += (hd + ihd) * 9 / 16 / r
    return tot * DSA_SLAB


def state_cost(states: dict, cfg: dict, fmt: str = "fp16", window_ctx: int | None = None, pooled_static: bool = True,
               backend: str = "mlx") -> Cost:
    """the per-sequence cost of a graph's states (graph.states) under one KV format. window_ctx: the served context, which bounds the
    windowed latent stores (graph/mla_state slides them on every backend). pooled_static False: the runtime has no static pooled
    index (slot_cost's kpool rule keeps the full buffers)"""
    out = Cost()
    for slot, spec in (states or {}).items():
        if not isinstance(spec, dict):
            continue
        ctx = None if spec.get("kind") == "kpool" and not pooled_static else window_ctx
        per, fixed, modeled = slot_cost(spec, cfg, fmt, ctx, backend)
        if not modeled:
            out.growing.append(slot)
            continue
        out.per_token += per
        out.fixed += fixed
        k = str(spec.get("kind"))
        out.by_kind[k] = out.by_kind.get(k, 0.0) + per
    return out


def config_states(cfg: dict | None) -> dict:
    """the state specs of the layers whose KV grows with the context, read from the config alone (no graph could be built): full-attention layers as GQA or
    MLA latents, and their indexer pool. {} = an attention no config rule describes (compressed KV: compress_ratios)"""
    from kyojin_core.config import _layer_types
    c = dict(cfg or {}, **(cfg["text_config"] if isinstance((cfg or {}).get("text_config"), dict) else {}))
    if c.get("compress_ratios") is not None:
        return {}
    heads, ihd = int(c.get("num_attention_heads") or 0), int(c.get("index_head_dim") or c.get("attention.indexer.head_dim") or 0)
    if c.get("kv_lora_rank"):
        spec = {"kind": "kv", "kv_lora": int(c["kv_lora_rank"]), "rope_dim": int(c.get("qk_rope_head_dim") or 0)}
    else:
        spec = {"kind": "kv", "n_kv": int(c.get("num_key_value_heads") or heads), "head_dim": int(c.get("head_dim") or int(c.get("hidden_size") or 0) // max(heads, 1))}
        if not (spec["n_kv"] and spec["head_dim"]):
            return {}
    full = [i for i, t in enumerate(_layer_types(c, int(c.get("num_hidden_layers") or 0))) if t in ("full_attention", "attention", "global_attention")]
    n, passes = int(c.get("num_hidden_layers") or 0), int(c.get("num_loops") or 1)      # a looped stack keeps one KV per pass
    full = [i + p * n for p in range(passes) for i in full]
    out = {f"kv{i}": spec for i in full}
    if ihd > 0:                                                    # no pool ratio in the config: the pooled keys are left out
        out.update({f"kpool{i}": {"kind": "kpool", "kpool": int(c.get("index_kpool") or 1 << 30)} for i in full})
    return out


def config_per_token(cfg: dict | None, fmt: str = "fp16") -> float:
    """bytes one more context token costs by the config alone; 0 = no rule"""
    return state_cost(config_states(cfg), cfg or {}, fmt).per_token


@dataclass
class Plan:
    ctx: int                     # planned context (tokens per request)
    declared: int                # the config's max
    fit: int | None              # the largest context one sequence fits (None: unbounded by the model, e.g. no growing state)
    kv_format: str
    users: int                   # sequences of `ctx` tokens that fit at once (<= users_max)
    per_token: float
    fixed: int
    room: int | None
    growing: list
    limit: str                   # what bounds ctx: declared | memory | floor

    def note(self) -> str:
        g = lambda v: "n/a" if v is None else f"{v / GiB:.1f}"
        return (f"ctx plan: ctx {self.ctx} (declared {self.declared}, fit {self.fit if self.fit is not None else 'n/a'}, bound by {self.limit}), "
                f"kv {self.kv_format}, users {self.users}, {self.per_token / 1024:.1f} KiB/token + {g(self.fixed)} GiB fixed per sequence, "
                f"room {g(self.room)} GiB" + (f", measured slots {len(self.growing)}" if self.growing else ""))

    def as_dict(self) -> dict:
        return {"ctx": self.ctx, "declared": self.declared, "fit": self.fit, "kv_format": self.kv_format, "users": self.users, "per_token": self.per_token,
                "fixed": self.fixed, "room": self.room, "limit": self.limit, "growing_slots": len(self.growing)}


def fit_tokens(room: int, per_token: float, fixed: int) -> int | None:
    """the largest context (multiple of ALIGN) one sequence fits in `room` bytes; None when no state grows with the context"""
    if per_token <= 0:
        return None
    return max(0, int((room - fixed) // per_token)) // ALIGN * ALIGN


def _fit_bounded(states: dict, cfg: dict, fmt: str, room: int, slope: float, dec: int, pooled_static: bool) -> int | None:
    """the largest context (multiple of ALIGN, <= dec rounded up) whose cost fits `room` when windowed stores are bounded by the context
    they are sized for (cost(n) grows with n, so the largest n is searched); None = nothing grows and the declared context fits"""
    def cost(n):
        c = state_cost(states, cfg, fmt, n, pooled_static)
        return (c.per_token + slope) * n + c.fixed

    if cost(dec) <= room:
        return None if state_cost(states, cfg, fmt, dec, pooled_static).per_token + slope <= 0 else max(dec, _largest(cost, room, dec))
    return _largest(cost, room, dec)


def _largest(cost, room: int, dec: int) -> int:
    lo, hi = 0, -(-int(dec) // ALIGN)
    while lo < hi:
        mid = (lo + hi + 1) // 2
        if cost(mid * ALIGN) <= room:
            lo = mid
        else:
            hi = mid - 1
    return lo * ALIGN


def plan(states: dict, cfg: dict, room: int | None, *, fmt: str = "fp16", measured_per_token: float = 0.0, users_max: int = USERS_MAX,
         declared: int | None = None, pooled_static: bool = False) -> Plan:
    """room = bytes left for the KV / states after the weights, the buffer cache, the prefill transient and the margin (None: unknown).
    measured_per_token = the slope the engine measured for the growing slots (added to the modeled cost)."""
    dec = int(declared or declared_max_ctx(cfg) or FALLBACK_CTX)
    slope = float(measured_per_token or 0.0)
    raw, c = state_cost(states, cfg, fmt), state_cost(states, cfg, fmt, dec, pooled_static)
    if room is None:
        fit = None
    elif (raw.per_token, raw.fixed) == (c.per_token, c.fixed):        # no store bounded by the context
        fit = fit_tokens(int(room), c.per_token + slope, c.fixed)
    else:
        fit = _fit_bounded(states, cfg, fmt, int(room), slope, dec, pooled_static)
    if fit is None:
        ctx, limit = dec, "declared"
    elif fit >= dec:
        ctx, limit = dec, "declared"
    elif fit >= FLOOR:
        ctx, limit = fit, "memory"
    else:
        ctx, limit = FLOOR, "floor"
    c = state_cost(states, cfg, fmt, ctx, pooled_static)               # windowed stores sized for the planned context
    per = c.per_token + slope
    lane = per * ctx + c.fixed
    if room is None:
        users = 1
    elif lane <= 0:
        users = users_max
    else:
        users = max(1, min(int(users_max), int(room // lane)))
    return Plan(ctx, dec, fit, fmt, users, per, c.fixed, room, c.growing, limit)


def gate_formats(model_type) -> tuple:
    """the KV formats the quality gate passed for a model id (weights/ids/traits SERVING key `kv_gate`; data, filled by the gate)"""
    try:
        from kyojin_core.weights.ids.traits import serving
        return tuple(serving(model_type).get("kv_gate") or ())
    except Exception:                                                   # noqa: BLE001
        return ()


def fits(states: dict, cfg: dict, room: int | None, fmt: str, ctx: int, users: int = 1, window_ctx: int | None = None,
         backend: str = "mlx") -> bool | None:
    """users sequences of ctx tokens fit `room` under one KV format (the modeled state cost; slots with no shape rule are measured after the
    load and do not shrink under a packed format). None = unknown (no room or no state specs)."""
    if room is None or not states:
        return None
    c = state_cost(states, cfg, fmt, window_ctx, backend=backend)
    return max(1, int(users)) * (c.per_token * int(ctx) + c.fixed) <= int(room)


def fit_format(passed, backend: str = "mlx", fits_fn=None) -> tuple:
    """(format, why): fp16 when it fits (fits_fn('fp16') True) or when the fit is unknown (fits_fn None or None result); else the smallest
    gate-passing format the backend stores (pick_format). why: 'fits' | 'no-fit' | 'unknown' | 'no-gate'."""
    small = pick_format(passed, backend)
    if small == "fp16":
        return "fp16", "no-gate"
    ok = None if fits_fn is None else fits_fn("fp16")
    if ok is None:
        return "fp16", "unknown"
    return ("fp16", "fits") if ok else (small, "no-fit")


KV_PICK = {"kv_format": None, "kv_reason": None}                    # the last apply_gate_format verdict (the MLX engine's /health ctx_plan shows the reason)
REASONS = {"fits": "fp16 fits the asked context x users", "unknown": "fp16: memory fit unknown", "no-gate": "fp16: no gate-passing packed format",
           "no-fit": "{f}: fp16 does not fit the asked context x users", "explicit": "explicit KV env", "engine-default": "the backend engine's default store"}


def _engine_stores(caps, backend) -> tuple:
    """(env, knobs): {knob: value} the backend's engine sets as its own default store(s) (kv_caps.engine_default_env), and the caller knobs
    of those stores (kv_caps.STORE_KNOBS; both always exist, empty on a backend that sets no default). No kv_caps = fp16 only: owns none."""
    if caps is None:
        return {}, set()
    own = dict(caps.engine_default_env(backend) or {})
    return own, {c for k in own for c in caps.STORE_KNOBS.get(k, (k,))}


def apply_gate_format(model_type, backend: str = "mlx", env=None, log=print, fits_fn=None, states: dict | None = None) -> str:
    """set the env of the KV format before the engine is built, FIT-DRIVEN (fit_format): fp16 while the asked context x users fits in fp16,
    the smallest gate-passing format the backend stores when it does not. An explicit format is kept ('explicit'). Only the env of a
    gate-picked packed format is written: a backend's own default store (set elsewhere) is never touched. states (graph.states): the stores
    of a backend whose knob depends on the state kind (format_env).
    Per store: a backend whose engine sets its own default for SOME stores (e.g. the GQA packed store) leaves those to it ('engine-default'
    when the graph has no other store) and plans the others (e.g. the MLA latent store) fit-driven; the engine's own default value in env
    (graph_engine.load_pack runs first) is not the caller's choice."""
    env = os.environ if env is None else env
    caps = registry.kv_caps(backend)
    own, owned = _engine_stores(caps, backend)
    if explicit_format({k: v for k, v in env.items() if not (k in own and str(v or "").strip() == str(own[k]))}):
        KV_PICK.update(kv_format=None, kv_reason=REASONS["explicit"])
        return "explicit"
    if owned is not None:                                              # a default the engine did not apply (graph_engine._check_kv dropped it for
        own = {k: v for k, v in own.items() if str(env.get(k) or "").strip() == str(v)}   # this graph): that store is planned fit-driven here
        owned = {c for k in own for c in caps.STORE_KNOBS.get(k, (k,))}
    if own and (owned is None or not states or set(format_env("q8", backend, states=states)) <= owned):
        KV_PICK.update(kv_format=None, kv_reason=REASONS["engine-default"])   # every store of this graph: the engine's own default
        return "engine-default"
    passed = gate_formats(model_type)
    fmt, why = fit_format(passed, backend, fits_fn)
    reason = REASONS[why].format(f=fmt)
    KV_PICK.update(kv_format=fmt, kv_reason=reason)
    if fmt != "fp16":
        fenv = {k: v for k, v in format_env(fmt, backend, states=states).items() if not owned or k not in owned}
        env.update(fenv)
        log(f"kv format {fmt} ({reason}; quality gate passed: {', '.join(passed)}; {fenv})")
    elif why == "fits":
        log(f"kv format fp16 ({reason}; quality gate passed: {', '.join(passed)}, used only when fp16 does not fit)")
    return fmt




def room_before_load(states: dict | None, cfg: dict, free: int | None, weights, extra: int, budget: int | None, fmt) -> int | None:
    """the bytes the states may take before anything is loaded: free memory minus the weights() and `extra` (buffer cache, prefill piece,
    margin), at most budget - those; None when unknown. fmt(): the KV format the states are costed in when the weights are above the free
    memory (disk-backed row tables: resident share unknown) - states sized by the context when allocated (fixed buffers, before the after-load
    check) then count the weights as resident, up to the budget."""
    if free is None:
        return None
    w = weights()
    if states and w > free:
        if state_cost(states, cfg, fmt()).per_token <= 0:
            return None
        w = w if budget is None else min(w, budget)
    return cap_room(free - w - extra, budget, w + extra)


def _served_cost(states: dict, cfg: dict, cap: int, pooled_static: bool, backend: str = "mlx") -> tuple | None:
    """(bytes per token, fixed bytes) of one sequence of `cap` tokens, each store in the format the KV env serves it in (served_formats), the
    states with no shape rule by their lane bound (lane_state_bytes); None: one of them has no rule"""
    (gqa, latent), per, fixed = served_formats(), 0.0, 0
    for slot, spec in states.items():
        c = state_cost({slot: spec}, cfg, latent if isinstance(spec, dict) and spec.get("kv_lora") else gqa, cap, pooled_static, backend)
        held = lane_state_bytes(spec, cfg, cap) if c.growing else 0
        if held is None:
            return None
        per, fixed = per + c.per_token + held / cap, fixed + c.fixed
    return per, fixed


def ceiling_cost(states: dict, cfg: dict, measured_per_token: float | None, *, top: int, head_per_token: float = 0.0,
                 pooled_static: bool = False, backend: str = "mlx") -> tuple | None:
    """(bytes per token, fixed bytes) of one sequence as the ceiling bills it: the modeled cost of the served KV format or the measured row bytes, the larger,
    plus the draft head's own KV; None: unknown"""
    cost = _served_cost(states, cfg, min(int(top), CEILING_CTX), pooled_static, backend)
    if measured_per_token is None or cost is None:
        return None
    return max(cost[0], float(measured_per_token)) + float(head_per_token), cost[1]


def ceiling_room(room: int, per: float, fixed: int, plan_ctx: int, slots: int = 1) -> int:
    """bytes left for one conversation's growing KV after reserving plan_ctx for the other slots - 1 and its own fixed state"""
    others = (max(1, int(slots)) - 1) * (per * int(plan_ctx) + fixed)
    return max(0, int(room - others) - int(fixed))


def ceiling_ctx(states: dict | None, cfg: dict, room: int | None, measured_per_token: float | None, *, plan_ctx: int, top: int,
                slots: int = 1, head_per_token: float = 0.0, pooled_static: bool = False, backend: str = "mlx") -> int:
    """the most positions one conversation is let grow to by default: the largest multiple of ALIGN, <= min(top, CEILING_CTX), that one
    sequence fits in the served KV format while the other slots - 1 hold plan_ctx each; never under plan_ctx.
    top: the config's declared context. room: bytes the states of all sequences may take, measured after the warm-up. measured_per_token:
    the row bytes the engine measured there; the modeled cost wins when larger.
    head_per_token: bytes a token takes in a draft head's own KV, which no state spec lists and the measured rows do not hold.
    pooled_static: the runtime's indexer keeps only the pooled keys (state_cost), not a full row per token.
    room or cost unknown: plan_ctx; states that are all constant in the context cost nothing to raise."""
    top, plan_ctx = min(int(top), CEILING_CTX), int(plan_ctx)
    if top <= plan_ctx or not states:
        return plan_ctx
    if not head_per_token and all(isinstance(s, dict) and s.get("kind") in CONST_KINDS for s in states.values()):
        return top
    cost = ceiling_cost(states, cfg, measured_per_token, top=top, head_per_token=head_per_token, pooled_static=pooled_static, backend=backend)
    if room is None or cost is None:
        return plan_ctx
    per, fixed = cost
    if per <= 0:
        return top
    fit = fit_tokens(ceiling_room(room, per, fixed, plan_ctx, slots), per, 0)
    return top if fit >= top else max(plan_ctx, fit)


def default_context(states: dict | None, cfg: dict, room: int | None, *, declared: int, fmt, log=print) -> int:
    """the served context when -c is not given: the declared max, capped by what the states fit in `room`. With state specs the cost is
    state_cost (every state kind, windows, the KV format) and one more 'ctx plan:' line; without them config_per_token."""
    if states:
        p = plan(states, cfg, room, fmt=fmt(), declared=declared)
        log(f"ctx default: {p.ctx} (max_position {declared}, fit {p.fit if p.fit is not None else 'n/a'})")
        log(p.note())
        return p.ctx
    per = config_per_token(cfg, fmt())
    fit = max(FLOOR, int(max(room, 0) // per) // ALIGN * ALIGN) if per and room is not None else None
    n = declared if fit is None else min(declared, fit)
    log(f"ctx default: {n} (max_position {declared}, fit {fit if fit is not None else 'n/a'})")
    return n


def lane_bytes(states: dict | None, cfg: dict | None, cap: int, measured: int, *, fmt, overhead: int) -> int | None:
    """unified bytes of one batch lane at state capacity `cap`. When every state has a shape rule (state_cost: windows bounded, globals and sinks per
    layer) or a lane bound (lane_state_bytes: the measured kinds) the lane costs exactly that; else config_per_token x cap. Never below `measured` (the live bytes of one state).
    None: neither a rule nor a measurement bounds it. fmt is read only when used."""
    if states:
        cost = state_cost(states, cfg or {}, fmt(), int(cap), pooled_static=False)
        held = [lane_state_bytes(states[slot], cfg or {}, cap) for slot in cost.growing]   # the slots the planner measures
        if None not in held and (held or cost.per_token > 0):
            return max(int(measured), int(cost.per_token * int(cap)) + int(cost.fixed) + sum(held) + overhead)
    per = config_per_token(cfg, fmt())
    if per > 0:
        return max(int(measured), int(per) * int(cap) + overhead)
    return int(measured) + overhead if measured > 0 else None
