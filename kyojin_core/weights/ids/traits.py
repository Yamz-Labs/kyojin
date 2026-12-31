"""Config traits an external model id implies without writing them in its config (HF `model_type` or GGUF `general.architecture`).

implied(cfg) fills them in as ordinary config keys, once, where a config is read (config.parse_config, graph.builders.build /
build_mtp); past that point the engine reads the keys, never the id. A key the config already carries (or one of its aliases)
wins: the table only supplies what the id leaves unsaid. Idempotent: implied(implied(c)) == implied(c)."""
from __future__ import annotations

# id pattern ("name" exact, "name*" prefix) -> keys the id implies
IMPLIED: tuple = (
    (("qwen3*", "olmo2*", "olmoe", "glm4_moe"), {"use_qk_norm": True}),    # RMS norm on q and k (GQA), per head
    (("olmo2*", "olmoe"), {"qk_norm_whole": True}),                         # ... over all the heads of a row at once
    (("gpt_oss",), {"attention_sinks": True}),                              # learned per-head attention sink logits
    (("qwen2*",), {"attention_bias": True}),                                # q / k / v projections carry a bias
    (("mistral", "mixtral"), {"use_sliding_window": True}),                 # `sliding_window` is live when set
    (("qwen3moe", "mixtral"), {"expert_weights_norm": True}),               # top-k router weights renormalised (GGUF has no key)
    (("llama", "mixtral"), {"gguf_rope_norm": True}),                       # GGUF: the converter permuted q / k for pairwise rope
    (("glm5_next",), {"mtp_head_apart": True}),                             # the draft layer's dense tensors are read apart from the trunk
    (("glm5_next_vision",), {"vit_kind": "rms_qknorm_swiglu_downsample"}),  # vision tower row (vision/vit.py KINDS), per transformers
                                                                            # Glm5NextVisionModel
    (("inkling2_vision",), {"vit_kind": "cls_layerscale_pairrope_pad",     # vision tower row (vision/vit_config.py KINDS), per transformers
                            "hidden_act": "gelu_exact"}),                   # Inkling2VisionModel (its config default: exact GELU)
    (("deepseek_v41_vision",), {"vision_layout": "half_rope"}),           # half-split-RoPE tower + aligner (graph/vision_towers.HalfRopeTower)
)
# the same, for a VISION config only: an id its text model carries too must not put tower keys into the text graph's config
VISION_IMPLIED: tuple = (
    (("hy_v4_flash",), {"vit_kind": "nope_conv_newline"}),                  # vision tower row (vision/vit_config.py KINDS), per transformers hy_v4_vl
)
ALIASES = {"attention_bias": ("qkv_bias",)}                                 # other spellings of the same key
ROPE_TYPES = {"deepseek_yarn": "yarn"}                                      # rope_scaling type spellings -> the mechanism


# model id -> serving facts the engine cannot read from the pack (never written into a config, so graph configs stay as given):
#   kernel_row      the hand-written kernel set that serves it (server/graph_engine.KERNEL_ROWS), norm_bias its RMSNorm weight offset there,
#                   exl3_only: the row serves EXL3 packs only;
#   serve_profile   the served-default env profile measured for it (backends/torch_serve.PROFILE_ENV; scoped to the measured id, exact);
#   mlx_stepper     the MLX stepper mechanism that serves it (server/mlx_engine.STEPPERS); unnamed = the generic format-driven stepper;
#   batch_env       the env flag that turns lane batching off for the id when set to 0 (rows of a batch can differ from solo on near ties); unnamed = always batched;
#   loader          the full pack loader mechanism a runtime registers for it (backends/torch_serve.Runtime.loaders key); unnamed = load_pack's generic path.
#   kv_gate         the KV formats (engine/ctx_plan.FORMATS: tq4 tq5 tq6 q8) that passed the KV quality gate on this id; FIT-DRIVEN: the server keeps
#                   fp16 while the asked context x users fits and serves the smallest one its backend has when fp16 does not (engine/ctx_plan.
#                   apply_gate_format), unless the KV format is set explicitly; unnamed = fp16.
SERVING: tuple = (
    (("qwen3_5*",), {"kernel_row": "exl3_gdn_gqa", "norm_bias": 1.0, "exl3_only": False}),
    (("qwen3_moe", "llama", "qwen3", "qwen2", "mistral", "lfm2_moe", "lfm2", "gemma4"),
     {"kernel_row": "exl3_gdn_gqa", "norm_bias": 0.0, "exl3_only": True}),
    (("qwen3_5",), {"serve_profile": "gdn_dense_lr4096"}),                  # Qwen 3.8 27B on the RTX 3090
    # KV gate (tools/kv_gate_mlx, wikitext n=256, tq4 = KYOJIN_TQ 4:4:4:256 vs fp16 KV, 12-12, 41b3cb87f): qwen3_5 8K dPPL +0.18 % top-1 99.2 %,
    # 32K +0.11 % 97.7 %; qwen3_5_moe 8K -0.27 % 98.0 %, 32K +0.44 % 97.3 % (gate: <= +5 %, >= 95 %); served pass key 32K ok on both
    # qwen4_exp / qwen4exp (the Qwen4-35B-A3B GGUF ids, QSA indexer): Mac approx_eval n=200 q35 tq4 vs fp16 KV, 12-17 (W-MAC-TQ, state/mactq/q35_tq4): acc 0.990 vs 0.985 OFF, 0 lost / 1 gained
    (("qwen3_5", "qwen3_5_moe", "qwen4_exp", "qwen4exp"), {"kv_gate": ("tq4",)}),
    (("mistral_large5",), {"batch_env": "KYOJIN_WIDE_BATCH"}),     # K lanes batched by default (2.1x at 8 users, approx_eval equal to serial)
    (("ernie5_5_moe",), {"serve_profile": "dense_f32", "mlx_stepper": "hc_hybrid_exl3", "loader": "hc_hybrid_exl3"}),   # ERNIE-5.5: Strix profile + loader, Mac stepper
    # KV gate, torch q8 MLA latent store (tools/decode_kl teacher-forced pf 8192 2x48 q8 vs fp16 store, net of the fp16-vs-fp16 2nd-load floor,
    # Strix ROCm 12-12, 12ccd2f82; gate <= 1e-3, served pass key 32K ok): glm5_next net 9.0e-4 (floor 9.7e-5), ernie5_5_moe 2.5e-5 (floor 0).
    # Not passed: the hy4 GGUF id (net 1.30e-3, floor 0) -> fp16 there, its context shrinks when fp16 does not fit.
    # Not listed: hy_v4_flash (NVFP4 pack, Strix ROCm 12-26, same method) net 7.2e-4 (pf 8192 2x48, floor 0, top-1 90/96; 7.0e-4 at pf 4096), passkey
    # 16K ok: under the 1e-3 gate but above the floor, so the row is the owner's call; KYOJIN_MLA_KV=q8 serves it now.
    (("glm5_next", "ernie5_5_moe"), {"kv_gate": ("q8",)}),
)


def norm_id(model_type) -> str:
    """one spelling of a model id: '-' and '.' as '_', a `_text` suffix dropped (qwen3.5 / qwen3-5 / qwen3_5_text -> qwen3_5)"""
    mt = str(model_type or "").replace("-", "_").replace(".", "_")
    return mt[:-5] if mt.endswith("_text") else mt


def serving(model_type) -> dict:
    """the serving facts of a model id (SERVING; the first row that names a key wins)"""
    mt, got = norm_id(model_type), {}
    for pats, keys in SERVING:
        if _match(mt, pats):
            for k, v in keys.items():
                got.setdefault(k, v)
    return got


def ids_implying(key: str) -> tuple:
    """the exact ids that imply `key` (a registry that is keyed by id, e.g. the vision tower contract, lists these)"""
    return tuple(p for pats, keys in IMPLIED + VISION_IMPLIED if key in keys for p in pats if not p.endswith("*"))


def rope_type(scaling: dict | None) -> str | None:
    """the rope scaling mechanism of an HF rope_scaling dict ("type" or "rope_type"), its id-specific spellings folded"""
    t = (scaling.get("type") or scaling.get("rope_type")) if scaling else None
    return ROPE_TYPES.get(t, t)


def plain_rope(c: dict) -> dict:
    """the rope_parameters of an HF config whose builder rotates with the plain frequencies; a context extension (yarn, llama3, linear ..) changes them at
    every position: refused by name, never ignored"""
    for k in ("rope_scaling", "rope_parameters"):
        d = c.get(k) if isinstance(c.get(k), dict) else {}
        for part in (d, *(v for v in d.values() if isinstance(v, dict))):           # one dict, or one per layer type
            if (t := rope_type(part)) not in (None, "default", "mrope"):
                raise ValueError(f"{k}: rope type {t!r} is not supported for model_type {c.get('model_type')!r}, its answers would be wrong")
    return c.get("rope_parameters") or {}


def _match(mt: str, pats) -> bool:
    return any(mt.startswith(p[:-1]) if p.endswith("*") else mt == p for p in pats)


def implied_vision(vc: dict) -> dict:
    """implied() of a vision config, plus the tower keys of VISION_IMPLIED (a key the config carries wins)"""
    vc = implied(vc)
    mt = str(vc.get("model_type") or "")
    add = {k: v for pats, keys in VISION_IMPLIED if _match(mt, pats) for k, v in keys.items() if k not in vc}
    return {**vc, **add} if add else vc


def implied(cfg: dict) -> dict:
    """cfg with the keys its model_type implies filled in (a new dict when anything is added, else cfg itself); a VLM wrapper's
    text_config gets the keys of its own model_type (the wrapper's when it has none)"""
    mt = str(cfg.get("model_type") or "")
    add = {}
    tc = cfg.get("text_config")
    if isinstance(tc, dict):
        tc2 = implied({**tc, "model_type": tc.get("model_type") or mt})
        tc2 = tc2 if "model_type" in tc else {k: v for k, v in tc2.items() if k != "model_type"}
        if tc2 != tc:
            add["text_config"] = tc2
    for pats, keys in IMPLIED:
        if _match(mt, pats):
            for k, v in keys.items():
                if k not in cfg and k not in add and not any(a in cfg for a in ALIASES.get(k, ())):
                    add[k] = v
    return {**cfg, **add} if add else cfg
