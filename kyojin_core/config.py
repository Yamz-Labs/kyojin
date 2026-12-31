"""THE model config schema (spec v2). `kyojin add` reads a checkpoint config into ModelConfig; the graph builder (B1) only reads
ModelConfig, never the raw config. Unknown model types: a parser is registered (data + a few lines), the schema does not change.

ModelConfig
  model_type, vocab, hidden, n_layers, norm_eps, tie_embeddings, max_ctx, logit_softcap
  rope: RopeSpec(kind default|partial|yarn|llama3|linear|mrope|none, base, dims, scaling)
  layers[i]: LayerSpec(attn: AttnSpec, ffn: FFNSpec)    one per decoder layer (mixed layouts: window / linear / dense-first)
    AttnSpec(kind gqa|mla|sparse_dsa|linear_gdn|linear_kda, n_heads, n_kv_heads, head_dim, window (0 = global), sinks, relbias,
             qk_norm, bias, q_lora, kv_lora, rope_dim, v_head_dim, index_topk, linear_heads, linear_head_dim, conv_kernel)
    FFNSpec(kind dense|moe, inter, act, n_experts, top_k, router softmax_topk|sigmoid_topk|sigmoid_topk_grouped, n_shared,
            shared_inter, expert_inter, n_group, topk_group, norm_topk, routed_scale)
  mtp_layers, hyper_connections, vision (dict | None), kv_formats, extra_blocks (catalog ids the parser adds, e.g. Inkling's),
  extras (raw fields a block reads)
ModelConfig.features() -> feature ids (kyojin_core.blocks) the model needs.  ModelConfig.kv_layout(fmt) -> per layer kind KVLayout (spec 3.1).
"""
from __future__ import annotations

from dataclasses import asdict, dataclass, field
from typing import Any, Callable, Dict, List, Optional

KV_BYTES = {"bf16": 2.0, "fp16": 2.0, "q8": 1.0 + 2 / 32, "int8": 1.0 + 2 / 32, "tq4": 0.5 + 2 / 32, "tq3": 0.375 + 2 / 32}


@dataclass
class RopeSpec:
    kind: str = "default"
    base: float = 10000.0
    dims: int = 0                       # rotated dims per head (0 = whole head)
    scaling: Dict[str, Any] = field(default_factory=dict)


@dataclass
class AttnSpec:
    kind: str = "gqa"
    n_heads: int = 0
    n_kv_heads: int = 0
    head_dim: int = 0
    window: int = 0
    sinks: bool = False
    relbias: bool = False
    qk_norm: bool = False
    bias: bool = False
    q_lora: int = 0
    kv_lora: int = 0
    rope_dim: int = 0
    v_head_dim: int = 0
    index_topk: int = 0
    linear_heads: int = 0
    linear_head_dim: int = 0
    conv_kernel: int = 0


@dataclass
class FFNSpec:
    kind: str = "dense"
    inter: int = 0
    act: str = "swiglu"
    n_experts: int = 0
    top_k: int = 0
    router: str = ""
    n_shared: int = 0
    shared_inter: int = 0
    expert_inter: int = 0
    n_group: int = 0
    topk_group: int = 0
    norm_topk: bool = True
    routed_scale: float = 1.0


@dataclass
class LayerSpec:
    attn: AttnSpec
    ffn: FFNSpec


@dataclass
class KVLayout:
    grows: bool                         # grows with context (False = fixed state / ring)
    bytes_per_token: float              # per layer of this kind, summed over its layers
    ring: int = 0                       # ring size in tokens for window layers (0 = none)
    state_bytes: int = 0                # fixed recurrent state (linear attention)
    n_layers: int = 0


@dataclass
class ModelConfig:
    model_type: str
    vocab: int
    hidden: int
    n_layers: int
    layers: List[LayerSpec]
    rope: RopeSpec = field(default_factory=RopeSpec)
    norm_eps: float = 1e-6
    tie_embeddings: bool = False
    max_ctx: int = 0
    logit_softcap: float = 0.0
    mtp_layers: int = 0
    hyper_connections: int = 0
    vision: Optional[Dict[str, Any]] = None
    kv_formats: List[str] = field(default_factory=lambda: ["bf16"])
    extra_blocks: List[str] = field(default_factory=list)
    extras: Dict[str, Any] = field(default_factory=dict)

    # ---- blocks ----
    def features(self) -> set:
        need = {"embed.tokens", "head.lm", "norm.rms", "kv.format"}
        if self.logit_softcap:
            need.add("head.logit_softcap")
        if self.rope.kind != "none":
            need.add("rope." + self.rope.kind)
        for ly in self.layers:
            a, f = ly.attn, ly.ffn
            if a.kind == "gqa":
                need.add("attention.gqa.relbias.window" if a.relbias else ("attention.gqa.window" if a.window else "attention.gqa"))
            elif a.kind == "mla":
                need.add("attention.mla")
            elif a.kind == "sparse_dsa":
                need |= {"attention.mla", "attention.sparse.dsa"}
            elif a.kind in ("linear_gdn", "linear_kda"):
                need.add("attention.linear." + a.kind.split("_")[1])
            else:
                need.add("attention." + a.kind)
            if f.kind == "dense":
                need.add("mlp.dense")
            else:
                need |= {"moe." + f.router.replace("_grouped", ".grouped"), "moe.experts"}
                if f.n_shared:
                    need.add("moe.shared")
        if self.mtp_layers:
            need.add("mtp.head")
        if self.hyper_connections:
            need.add("residual.hyper_connections")
        if self.vision:
            need.add("vision.tower")
        return need | set(self.extra_blocks)

    blocks = features                   # B2 hook name

    # ---- KV layout (spec 3.1: one place that says what grows with context) ----
    def kv_layout(self, fmt: str = "bf16") -> Dict[str, KVLayout]:
        b = KV_BYTES[fmt]
        out: Dict[str, KVLayout] = {}
        for ly in self.layers:
            a = ly.attn
            if a.kind in ("mla", "sparse_dsa"):
                key, per, ring, st = "mla", (a.kv_lora + a.rope_dim) * b, 0, 0
            elif a.kind.startswith("linear"):
                key, per, ring = "linear", 0.0, 0
                st = int(a.linear_heads * a.linear_head_dim * a.linear_head_dim * 4)
            else:
                key = "window" if a.window else "global"
                per, ring, st = 2 * a.n_kv_heads * a.head_dim * b, a.window, 0
            cur = out.setdefault(key, KVLayout(grows=key in ("mla", "global"), bytes_per_token=0.0, ring=ring))
            cur.bytes_per_token += per if cur.grows else 0.0
            cur.state_bytes += st + (int(per * ring) if key == "window" else 0)
            cur.n_layers += 1
        return out

    def kv_bytes_per_token(self, fmt: str = "bf16") -> float:
        return sum(k.bytes_per_token for k in self.kv_layout(fmt).values())

    # ---- (de)serialisation ----
    def to_dict(self) -> dict:
        return asdict(self)

    @classmethod
    def from_dict(cls, d: dict) -> "ModelConfig":
        d = dict(d)
        d["rope"] = RopeSpec(**d.get("rope", {}))
        d["layers"] = [LayerSpec(AttnSpec(**x["attn"]), FFNSpec(**x["ffn"])) for x in d["layers"]]
        return cls(**d)

    @classmethod
    def from_hf(cls, cfg: dict) -> "ModelConfig":
        return parse_config(cfg)


# ------------------------------------------------------------------------------------------------------------------------
# HF config -> ModelConfig. One generic parser covers llama / mistral / qwen2-3 / qwen-moe / deepseek-v2-v3 / glm4-moe / kimi /
# gpt-oss / qwen3-next / gemma-style layer_types. A model type that needs more registers a post-hook.
# ------------------------------------------------------------------------------------------------------------------------
_HOOKS: Dict[str, Callable[[dict, ModelConfig], ModelConfig]] = {}


def register_config_hook(model_type: str, fn: Callable[[dict, ModelConfig], ModelConfig]) -> None:
    _HOOKS[model_type] = fn


def _g(c: dict, *keys, default=None):
    for k in keys:
        if c.get(k) is not None:
            return c[k]
    return default


def _rope(c: dict, head_dim: int) -> RopeSpec:
    sc = dict(_g(c, "rope_scaling", "rope_parameters", default={}) or {})
    kind = (sc.get("rope_type") or sc.get("type") or "default").lower()
    if kind in ("dynamic", "default", "ntk"):
        kind = "default" if kind == "default" else "linear"
    if "mrope_section" in sc:
        kind = "mrope"
    base = float(_g(c, "rope_theta", default=sc.get("rope_theta", 10000.0)))
    prf = _g(c, "partial_rotary_factor", default=sc.get("partial_rotary_factor"))
    dims = int(head_dim * prf) if prf else int(_g(c, "qk_rope_head_dim", "rotary_dim", default=0))
    if kind == "default" and prf and prf < 1:
        kind = "partial"
    if c.get("no_rope") or c.get("use_rope") is False:
        kind = "none"
    return RopeSpec(kind=kind, base=base, dims=dims, scaling={k: v for k, v in sc.items() if k not in ("rope_theta",)})


def _layer_types(c: dict, n: int) -> List[str]:
    lt = c.get("layer_types")
    if lt:
        return list(lt)
    if c.get("full_attention_interval"):                       # qwen3-next: every k-th layer is full attention
        k = int(c["full_attention_interval"])
        return ["full_attention" if (i + 1) % k == 0 else "linear_attention" for i in range(n)]
    lac = c.get("linear_attn_config") or {}                     # kimi-linear: kda_layers / full_attn_layers (1-based)
    if lac.get("full_attn_layers"):
        full = {int(x) - 1 for x in lac["full_attn_layers"]}
        return ["full_attention" if i in full else "linear_attention" for i in range(n)]
    if c.get("sliding_window") and c.get("use_sliding_window", True) and c.get("sliding_window_pattern"):
        p = int(c["sliding_window_pattern"])
        return ["full_attention" if (i + 1) % p == 0 else "sliding_attention" for i in range(n)]
    if c.get("sliding_window") and c.get("use_sliding_window"):
        mwl = c.get("max_window_layers", n)
        return ["sliding_attention" if i < mwl else "full_attention" for i in range(n)]
    return ["full_attention"] * n


def _is_moe_layer(c: dict, i: int, n_exp: int) -> bool:
    if not n_exp:
        return False
    if i < int(_g(c, "first_k_dense_replace", default=0)):
        return False
    if i in set(c.get("mlp_only_layers") or ()):
        return False
    freq = int(_g(c, "moe_layer_freq", "decoder_sparse_step", default=1) or 1)
    return (i + 1) % freq == 0 if "decoder_sparse_step" in c else (i % freq == 0)


def parse_config(c: dict) -> ModelConfig:
    if isinstance(c.get("text_config"), dict):                   # VLM wrapper: text model inside, vision beside it
        inner = dict(c["text_config"])
        inner.setdefault("model_type", c.get("model_type"))
        inner["vision_config"] = c.get("vision_config") or inner.get("vision_config")
        c = inner
    from kyojin_core.weights.ids.traits import implied
    c = implied(c)                                               # what the model_type implies, as config keys (weights/ids)
    mt = c.get("model_type", "")
    n = int(_g(c, "num_hidden_layers", "n_layers", "num_layers"))
    hidden = int(_g(c, "hidden_size", "dim", "d_model"))
    nh = int(_g(c, "num_attention_heads", "n_heads", default=1))
    nkv = int(_g(c, "num_key_value_heads", "n_kv_heads", default=nh))
    hd = int(_g(c, "head_dim", default=hidden // nh) or hidden // nh)
    kv_lora = int(_g(c, "kv_lora_rank", default=0) or 0)
    n_exp = int(_g(c, "n_routed_experts", "num_experts", "num_local_experts", "moe_num_experts", default=0) or 0)
    scoring = str(_g(c, "scoring_func", default="sigmoid" if "n_routed_experts" in c else "softmax"))
    grouped = int(_g(c, "n_group", default=1) or 1) > 1
    router = ("sigmoid_topk" if scoring == "sigmoid" else "softmax_topk") + ("_grouped" if grouped and scoring == "sigmoid" else "")
    window = int(_g(c, "sliding_window", "attention_window", default=0) or 0)
    lac = c.get("linear_attn_config") or {}
    lin_kind = "linear_kda" if (lac or "kda" in mt) else "linear_gdn"
    act = str(_g(c, "hidden_act", "hidden_activation", default="silu"))
    act = "swiglu" if act in ("silu", "swish", "swiglu") else act
    layers = []
    for i, t in enumerate(_layer_types(c, n)):
        if t == "linear_attention":
            a = AttnSpec(kind=lin_kind, n_heads=nh, n_kv_heads=nkv, head_dim=hd,
                         linear_heads=int(_g(c, "linear_num_value_heads", default=lac.get("num_heads", nh))),
                         linear_head_dim=int(_g(c, "linear_value_head_dim", default=lac.get("head_dim", hd))),
                         conv_kernel=int(_g(c, "linear_conv_kernel_dim", default=lac.get("short_conv_kernel_size", 4))))
        elif kv_lora:
            a = AttnSpec(kind="sparse_dsa" if c.get("index_topk") else "mla", n_heads=nh, n_kv_heads=nh,
                         head_dim=int(_g(c, "qk_nope_head_dim", default=hd)) + int(_g(c, "qk_rope_head_dim", default=0)),
                         q_lora=int(_g(c, "q_lora_rank", default=0) or 0), kv_lora=kv_lora,
                         rope_dim=int(_g(c, "qk_rope_head_dim", default=64)), v_head_dim=int(_g(c, "v_head_dim", default=hd)),
                         index_topk=int(_g(c, "index_topk", default=0)))
        else:
            a = AttnSpec(kind="gqa", n_heads=nh, n_kv_heads=nkv, head_dim=hd, window=window if t == "sliding_attention" else 0,
                         sinks=bool(c.get("attention_sinks")), qk_norm=bool(c.get("use_qk_norm")),
                         bias=bool(_g(c, "attention_bias", "qkv_bias", default=False)),
                         relbias=bool(c.get("relative_attention_bias") or c.get("rel_bias")))
        if _is_moe_layer(c, i, n_exp):
            sh = int(_g(c, "n_shared_experts", "num_shared_experts", default=1 if c.get("shared_expert_intermediate_size") else 0) or 0)
            f = FFNSpec(kind="moe", act=act, n_experts=n_exp, top_k=int(_g(c, "num_experts_per_tok", "moe_top_k", "top_k", default=2)),
                        router=router, n_shared=sh,
                        expert_inter=int(_g(c, "moe_intermediate_size", "expert_intermediate_size", "intermediate_size", default=0)),
                        shared_inter=int(_g(c, "shared_expert_intermediate_size", default=0) or 0),
                        n_group=int(_g(c, "n_group", default=0) or 0), topk_group=int(_g(c, "topk_group", default=0) or 0),
                        norm_topk=bool(_g(c, "norm_topk_prob", default=True)), routed_scale=float(_g(c, "routed_scaling_factor", default=1.0)))
        else:
            f = FFNSpec(kind="dense", inter=int(_g(c, "intermediate_size", "ffn_dim", default=0)), act=act)
        layers.append(LayerSpec(a, f))
    mc = ModelConfig(model_type=mt, vocab=int(_g(c, "vocab_size", default=0)), hidden=hidden, n_layers=n, layers=layers,
                     rope=_rope(c, hd), norm_eps=float(_g(c, "rms_norm_eps", "layer_norm_eps", "norm_eps", default=1e-6)),
                     tie_embeddings=bool(c.get("tie_word_embeddings", False)),
                     max_ctx=int(_g(c, "max_position_embeddings", "max_seq_len", default=0)),
                     logit_softcap=float(_g(c, "final_logit_softcapping", "logit_softcap", default=0.0) or 0.0),
                     mtp_layers=int(_g(c, "num_nextn_predict_layers", "mtp_num_hidden_layers", "num_mtp_layers", default=0) or 0),
                     hyper_connections=int(_g(c, "hc_mult", "hyper_connections", default=0) or 0),
                     vision=c.get("vision_config") or None, extras={k: v for k, v in c.items() if k.startswith("kyojin_")})
    hook = _HOOKS.get(mt)
    return hook(c, mc) if hook else mc
