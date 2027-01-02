"""Mistral-native packs (consolidated*.safetensors + params.json + tekken.json, no config.json): the config and the routed-expert stacks.

The same hybrid published HF-style has no params.json: its config.json spells the sizes flat (`gdp_*` / `moe_*` / `dsa_*`) and is translated
(from_hf); its tensor names are mapped by the table's block_rules, and an MTP sidecar shard is declared from its tensors (mtp_section).
config: params.json as is, with the model_type it describes (the vLLM fork's MistralConfig adapter decides the same way: a `hybrid_layer_pattern`
with a `gdp` section is the Mistral 5 hybrid, `mistral_large5`). Any other params.json is refused by name (no guessing).
Experts: per-expert tensors `layers.{L}.experts.{E}.w1.weight` (up, [N, K/2] uint8 MXFP4: two e2m1 codes per byte, low nibble first) +
`.weight_scale` ([N, K/32] uint8 e8m0, exponent - 127), PackMxfp4RoutedExperts. `MxStack` is the stack protocol the TorchRef expert loop reads
(`.mm(e, x)`, `[e]`, `.n_in`): one expert decoded on use (weights/formats.dequant_mxfp4, exact), kept in a small LRU."""
from __future__ import annotations

import glob
import json
import os
import struct
from collections import OrderedDict



def is_params_json_pack(base: str) -> bool:
    return os.path.isfile(os.path.join(base, "params.json")) and not os.path.isfile(os.path.join(base, "config.json"))


def has_params_pack(base: str) -> bool:
    """params.json next to a config.json (an HF-style repack, e.g. EXL3: params.json is the full architecture the builder reads, config.json
    its flat summary)"""
    try:
        read_params(base)
        return True
    except (OSError, ValueError):
        return False


def model_type_of(params: dict) -> str:
    if params.get("hybrid_layer_pattern") and isinstance(params.get("gdp"), dict):
        return "mistral_large5"
    raise ValueError("params.json: not a Mistral 5 hybrid (no hybrid_layer_pattern + gdp): no other Mistral-native layout is described")


def is_hf_hybrid(cfg: dict) -> bool:
    """a config.json of the hybrid in its HF spelling (flat `gdp_*` / `moe_*` / `dsa_*` keys, top level or under text_config): by the keys, not a name"""
    c = cfg.get("text_config") if isinstance(cfg.get("text_config"), dict) else cfg
    return "hybrid_layer_pattern" in c and "gdp_n_qk_heads" in c


def from_hf(cfg: dict) -> dict:
    """that config.json as the params.json dict the builder reads. A value the graph does not implement is refused by name (ValueError)"""
    t = cfg.get("text_config") if isinstance(cfg.get("text_config"), dict) else {}
    c = {**cfg, **t}
    for k, want in (("ffn_type", "squared_relu"), ("moe_num_shared_experts", 1), ("moe_expert_latent_rms_norm", True),
                    ("moe_shortcut_pos1", True), ("tie_word_embeddings", False)):
        if c.get(k, want) != want:
            raise ValueError(f"config.json: {k} = {c[k]!r}, only {want!r} is described")
    try:
        out = {"model_type": "mistral_large5", "dim": c["hidden_size"], "n_layers": len(c["hybrid_layer_pattern"]),
               "head_dim": c["head_dim"], "hidden_dim": c["intermediate_size"], "n_heads": c["num_attention_heads"],
               "n_kv_heads": c["num_key_value_heads"], "norm_eps": c["rms_norm_eps"], "vocab_size": c["vocab_size"], "nope": "nope",
               "max_position_embeddings": c["max_position_embeddings"], "hybrid_layer_pattern": c["hybrid_layer_pattern"],
               "squared_relu_tanh_clamp_scale": c["squared_relu_tanh_clamp_scale"],
               "gdp": {"n_qk_heads": c["gdp_n_qk_heads"], "n_v_heads": c["gdp_n_v_heads"], "qk_head_dim": c["gdp_qk_head_dim"],
                       "v_head_dim": c["gdp_v_head_dim"], "conv_kernel_size": c["gdp_conv_kernel_size"], "num_householder": c["gdp_num_householder"],
                       "decay": {"lower_bound": c.get("gdp_decay_lower_bound")}},
               "moe": {"num_experts": c["moe_num_experts"], "num_experts_per_tok": c["moe_num_experts_per_tok"], "routed_scale": c["moe_routed_scale"],
                       "router_bias_space": c["moe_router_bias_space"], "expert_hidden_dim": c["moe_expert_hidden_dim"],
                       "expert_latent_dim": c["moe_expert_latent_dim"]},
               "dsa": {"topk": c["dsa_topk"], "n_heads": c["dsa_n_heads"], "head_dim": c["dsa_head_dim"], "norm_eps": c["dsa_norm_eps"],
                       "rope_head_dim": 0, "sharing": None},
               "residual": {"wide_residual": {"num_residuals": c["wide_residual_num_streams"],
                                              "retention": {"max_forget": c["wide_residual_max_forget"]}}}}
    except KeyError as e:
        raise ValueError(f"config.json: the hybrid lacks {e.args[0]!r}") from None
    for k in ("bos_token_id", "eos_token_id", "pad_token_id", "unemb_logits_in_fp32"):
        if k in c:
            out[k] = c[k]
    q = cfg.get("quantization_config") or t.get("quantization_config")
    if q:
        out["quantization_config"] = q
    return out


def mtp_section(names, dsa) -> dict:
    """the params.json "mtp" section of the MTP layer whose tensors are in `names`, {} without one (a config.json that does not declare it)"""
    names = set(names or ())
    p = "mtp_layers.0."
    if p + "attention_norm.weight" not in names:
        return {}
    n = 0
    while f"mtp_layers.{n}.attention_norm.weight" in names:
        n += 1
    return {"n_layers": n, "depth": 3, "nope": "nope", "norm_strategy": "megatron", "is_moe": p + "gate.weight" in names,
            "shortcut_moe": p + "shortcut_moe_pre_norm.weight" in names, "dsa": dsa if p + "attention.indexer.wq_b.weight" in names else None}


def _tensor_names(base: str) -> list:
    """every tensor name of the directory's top-level safetensors, sidecar shards the index does not list included (headers only)"""
    from .safetensors import read_header
    names = []
    for p in sorted(glob.glob(os.path.join(glob.escape(base), "*.safetensors"))):
        try:
            with open(p, "rb") as fh:
                names += read_header(fh)[1]
        except (OSError, ValueError, struct.error):
            continue                                        # a shard still being written: the weight open reports it
    return names


def read_params(base: str) -> dict:
    """params.json, else the config.json of the HF spelling (+ the MTP layer its shards carry)"""
    path = os.path.join(base, "params.json")
    if os.path.isfile(path):
        with open(path) as fh:
            p = json.load(fh)
        return dict(p, model_type=model_type_of(p))
    with open(os.path.join(base, "config.json")) as fh:
        cfg = json.load(fh)
    if not is_hf_hybrid(cfg):
        raise ValueError("config.json: not a Mistral 5 hybrid")
    p = from_hf(cfg)
    from .names import load_table
    tab = load_table(p["model_type"])
    mtp = mtp_section([tab.map("hf", n) or n for n in _tensor_names(base)], p["dsa"])      # the layer in either spelling: `mtp.layers.0.*` or Mistral's `mtp_layers.0.*`
    if mtp:
        p.update(mtp=mtp, num_nextn_predict_layers=mtp["n_layers"])
    return p


class MxStack:
    """routed experts of one layer and one projection ("w1" up [N, K] / "w2" down), read lazily from the per-expert MXFP4 tensors of `get`"""
    fmt = "stack"
    DENSE_ITEMS = True                                  # [e] is dense floats built on the host: never ask it what the stored format is

    def __init__(self, get, prefix: str, proj: str, n_experts: int, device="cpu", dtype=None, cap: int = 64, to_tensor=None):
        if to_tensor is None:
            from kyojin_core.graph.ops import get_ops
            o = get_ops("torch")

            def to_tensor(arr, device, dtype):
                return o.cast(o.put(arr, device), "bfloat16" if dtype is None else dtype)
        self.to_tensor = to_tensor
        self.get, self.prefix, self.proj, self.n_experts = get, str(prefix), proj, int(n_experts)
        self.device, self.dtype = device, dtype
        w0 = get(self._name(0))
        self.n_out, self.n_in = int(w0.shape[0]), int(w0.shape[1]) * 2
        self.shape = (self.n_experts, self.n_out, self.n_in)
        self.cache, self.cap = OrderedDict(), int(cap)

    def _name(self, e, part="weight"):
        return f"{self.prefix}.experts.{int(e)}.{self.proj}.{part}"

    def tensors(self):
        """(weights, scales) of every expert, as stored"""
        return tuple([self.get(self._name(e, part)) for e in range(self.n_experts)] for part in ("weight", "weight_scale"))

    def dense(self, e):
        """expert e as float32 numpy [N, K] (exact MXFP4 value)"""
        import numpy as np
        from .formats import dequant_mxfp4
        q, s = self.get(self._name(e)), self.get(self._name(e, "weight_scale"))
        return dequant_mxfp4(np.asarray(q.view()).reshape(self.n_out, self.n_in // 2), np.asarray(s.view()).reshape(self.n_out, self.n_in // 32))

    def __getitem__(self, e):
        e = int(e)
        w = self.cache.get(e)
        if w is None:
            w = self.to_tensor(self.dense(e), self.device, self.dtype)     # e2m1 x 2^k: exact in bf16
            self.cache[e] = w
            while len(self.cache) > self.cap:
                self.cache.popitem(last=False)
        else:
            self.cache.move_to_end(e)
        return w

    def mm(self, e, x):
        return x @ self[e].to(x.dtype).T


def expert_stack_name(name: str):
    """canonical `{prefix}.experts.{up|down}.weight` (prefix `layers.{L}` / `mtp_layers.{L}`) -> (prefix, "w1" | "w2"), else None"""
    head, sep, tail = name.rpartition(".experts.")
    if sep and head and tail in ("up.weight", "down.weight"):
        return head, {"up.weight": "w1", "down.weight": "w2"}[tail]
    return None


def bind_experts(weights, ws, device="cpu", dtype=None, cap: int = 64, to_tensor=None):
    """the binder's name -> weight callable, with the canonical expert stacks `layers.{L}.experts.{up|down}.weight` resolved as MxStack over the
    per-expert MXFP4 tensors of `ws` (every other name goes to `weights`; its attributes such as .preload stay reachable)"""
    stacks = {}

    def w(name):
        st = stacks.get(name)
        if st is not None:
            return st
        k = expert_stack_name(name)
        if k is not None and f"{k[0]}.experts.0.{k[1]}.weight_scale" in ws:          # MXFP4 experts only: other formats are the binder's
            from .source import count_indexed
            n = count_indexed(ws, f"{k[0]}.experts.{{}}.{k[1]}.weight")
            stacks[name] = st = MxStack(ws.get, k[0], k[1], n, device=device, dtype=dtype, cap=cap, to_tensor=to_tensor)
            return st
        return weights(name)
    for a in ("preload", "binds_in_perm"):
        if hasattr(weights, a):
            setattr(w, a, getattr(weights, a))
    return w
