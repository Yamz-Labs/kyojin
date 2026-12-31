"""Builders for the HF-family hybrids, canonical weight names (B3b tables, `weights/tables/<family>.json`):
  qwen3_5   Qwen3.5 dense: gated delta-net (gdn) layers + gated GQA every `full_attention_interval`-th layer + dense MLP (qwen3_5_moe: same trunk, routed + shared experts)
  glm5_next GLM-5.3: hyper-connection streams, kimi delta-attention (kda) layers + DSA MLA layers (kpool indexer), dense MLP then MoE (sigmoid router, shared expert)
  (the MLA-DSA + mHC family, deepseek_v41: mla_moe.build_mla_dsa_mhc, on the shared helpers of this module)
The MTP stages (`mtp.*`, the extra GLM layer) are drafters and are not part of the trunk graph. Structure follows the tensors present (`has`) as well as the config."""
from __future__ import annotations

import re

from . import register, register_mtp
from .blocks import GB, dense, experts, first, gqa, inputs_of, mhc_gates, mhc_in, mlp, moe_shared, names, presence, rms_qk, route, routed_moe, stack
from ..spec import Graph, GraphError
from kyojin_core.weights.ids.traits import plain_rope


def text_config(cfg: dict) -> dict:
    """flatten an HF config: text_config keys override the top level"""
    c = {k: v for k, v in cfg.items() if k != "text_config"}
    c.update(cfg.get("text_config", {}))
    return c


def _n_layers(c, tensors, default_key="num_hidden_layers"):
    if c.get(default_key):
        return int(c[default_key])
    return 1 + max(int(m.group(1)) for t in tensors for m in [re.match(r"layers\.(\d+)\.", t)] if m)


def _head_w(c, tensors, tied: bool = False) -> str:
    """the pack's head, else the tied embedding table. Unknown tensors: the config decides (`tied` when it says nothing). A config that says
    untied and a pack without the head is an incomplete pack, not a tied one"""
    if tensors is None:
        return "embed.weight" if c.get("tie_word_embeddings", tied) else "head.weight"
    if "head.weight" in tensors:
        return "head.weight"
    if c.get("tie_word_embeddings") is False:
        raise GraphError("head.weight: the config says tie_word_embeddings false, but the pack has no output head (lm_head): a shard is missing "
                         "or the pack is incomplete")
    return "embed.weight"


def _heads(c):
    """(hidden size, n_head, n_kv, head_dim)"""
    D, nh = int(c["hidden_size"]), int(c["num_attention_heads"])
    return D, nh, int(first(c.get("num_key_value_heads"), nh)), int(c.get("head_dim") or (D // nh))


def _n_types(c, n):
    """layer_types, or the every-k-th-layer full attention of the Qwen hybrids"""
    k = int(c.get("full_attention_interval", 4))
    return c.get("layer_types") or ["full_attention" if (i + 1) % k == 0 else "linear_attention" for i in range(n)]


def _gdn(b, t, L, x, c, eps, i, **params):
    b.states[f"rec{i}"] = {"kind": "recurrent", "conv_k": int(c["linear_conv_kernel_dim"])}
    return b.add(f"{t}.gdn", "gdn", [x], [f"{t}.o"],
                 {"n_k": int(c["linear_num_key_heads"]), "n_v": int(c["linear_num_value_heads"]), "dk": int(c["linear_key_head_dim"]),
                  "dv": int(c["linear_value_head_dim"]), "conv_k": int(c["linear_conv_kernel_dim"]), "eps": eps, **params},
                 {r: f"{L}.gdn.{r}" + ("" if r in ("A_log", "dt_bias") else ".weight") for r in ("qkv", "z", "a", "b", "conv", "A_log", "dt_bias", "norm", "o")},
                 state=f"rec{i}")


def _qwen_shared(b, t, L, x, f, has):
    """+ the Qwen shared expert, scaled by sigmoid(shared_expert_gate(x)) when the file has one"""
    if not has(f"{L}.moe.shared.gate.weight"):
        return f
    sh = dense(b, f"{t}.shared", x, f"{t}.sh", names(L + ".moe.shared.{}.weight"))
    if has(f"{L}.moe.shared.gate_scalar.weight"):
        sg = b.linear(f"{t}.shg", x, f"{t}.shg", f"{L}.moe.shared.gate_scalar.weight")
        sh = b.add(f"{t}.shsg", "sigmoid_gate", [sh, sg], [f"{t}.shs"])
    return b.add2(f"{t}.fsum", f, sh, f"{t}.f")


def _neox(dims, base, hd):
    return {"dims": dims, "base": base, "head_dim": hd, "mode": "neox"}


def _qwen_gqa(b, t, L, x, c, state, eps, split=True, rope=None, extra=None):
    """the gated GQA full-attention sublayer of the Qwen hybrids: q (+ output gate per head), zero-centred q/k RMSNorm, partial neox rope"""
    nh, nkv, hd = int(c["num_attention_heads"]), int(c["num_key_value_heads"]), int(c["head_dim"])
    b.states[state] = {"kind": "kv", "n_kv": nkv, "head_dim": hd}
    return gqa(b, t, x, L, state, nh, nkv, hd, q_out="qg", split=split, qk=lambda q, k: rms_qk(b, t, L, q, k, eps, weight_offset=1.0), rope=rope, extra=extra)


def _qwen35_gqa(b, t, L, x, c, state):
    rp = plain_rope(c)
    hd = int(c["head_dim"])
    prf = float(first(c.get("partial_rotary_factor"), rp.get("partial_rotary_factor"), 1.0))
    rope = _neox(int(hd * prf), float(first(c.get("rope_theta"), rp.get("rope_theta"), 1e7)), hd)
    return _qwen_gqa(b, t, L, x, c, state, float(c["rms_norm_eps"]), bool(c.get("attn_output_gate")), rope)


@register_mtp("qwen3_5", "qwen3_5_text")
def build_qwen3_5_mtp(c: dict, tensors=None) -> Graph:
    """the pack's own MTP layer (`mtp.layers.0`: gated GQA + dense MLP, zero-centred norms) -> `hidden` = mtp.norm(layer(x)). Inputs (x, pos): x = the
    projected pair fc(cat[rms(embed(tok_{j+1})), rms(hn_j)]) at position j (vLLM qwen3_next_mtp, V1 kyojin-mac qspec). The input projection and the head are
    described in config["mtp_input"] (canonical names) for the backend's drafter: concat has no catalog block."""
    c = text_config(c)
    eps = float(c["rms_norm_eps"])
    L, t = "mtp.layers.0", "mtp0"
    b = GB()
    x = b.norm(f"{t}.an", "x", f"{t}.x", eps, f"{L}.attn_norm.weight", weight_offset=1.0)
    r1 = b.add2(f"{t}.res1", "x", _qwen35_gqa(b, t, L, x, c, "kv_mtp"), f"{t}.r1")
    x2 = b.norm(f"{t}.fn", r1, f"{t}.x2", eps, f"{L}.ffn_norm.weight", weight_offset=1.0)
    y = b.add2(f"{t}.res2", r1, mlp(b, t, L, x2), f"{t}.out")
    b.norm(f"{t}.norm", y, "hidden", eps, "mtp.norm.weight", weight_offset=1.0)
    head_w = _head_w(c, tensors)
    cfg = dict(c, mtp_input={"embed": "embed.weight", "enorm": "mtp.pre_fc_norm_embed.weight", "hnorm": "mtp.pre_fc_norm_hidden.weight",
                             "fc": "mtp.fc.weight", "head": head_w, "eps": eps, "weight_offset": 1.0, "tap": "hn", "vocab": int(c["vocab_size"])})
    return b.graph("qwen3_5_mtp", cfg, ("x", "pos"), ("hidden",))


@register("qwen3_5", "qwen3_5_text")
def build_qwen3_5(c: dict, tensors=None) -> Graph:
    return _qwen3_5_trunk(c, tensors, "qwen3_5", lambda b, t, L, x2: mlp(b, t, L, x2))


@register("qwen3_5_moe", "qwen3_5_moe_text")
def build_qwen3_5_moe(c: dict, tensors=None) -> Graph:
    """Qwen3.5 / 3.6 MoE (35B-A3B): the qwen3_5 hybrid trunk (gdn + gated GQA) with routed + shared experts in place of the dense MLP on every layer
    (mlx-lm Qwen3NextSparseMoeBlock, llama.cpp qwen35moe.cpp): softmax over all experts, top-k, renormalised when norm_topk_prob; plus a shared
    expert scaled by sigmoid(shared_expert_gate(x)) when the file has one."""
    tc = text_config(c)
    has = presence(tensors)
    n_exp, top_k = int(tc["num_experts"]), int(tc["num_experts_per_tok"])
    norm_topk = bool(tc.get("norm_topk_prob", True))

    def ffn(b, t, L, x2):
        sel = route(b, t, x2, {"top_k": top_k, "score": "softmax", "norm": norm_topk, "scale": 1.0}, {"router": f"{L}.moe.router.weight"})
        f = experts(b, t, x2, sel, names(L + ".moe.experts.{}.weight"), n_exp)
        return _qwen_shared(b, t, L, x2, f, has)
    return _qwen3_5_trunk(c, tensors, "qwen3_5_moe", ffn)


def _qwen3_5_trunk(c: dict, tensors, name: str, ffn) -> Graph:
    """the Qwen3.5 hybrid trunk; ffn(b, t, L, x2) -> the ffn output of layer L (after the post-attention norm)"""
    c = text_config(c)
    n, eps = int(c["num_hidden_layers"]), float(c["rms_norm_eps"])
    types = _n_types(c, n)
    b = GB()

    def mixer(i, t, L, x):
        if types[i] == "linear_attention":
            return _gdn(b, t, L, x, c, eps, i)
        return _qwen35_gqa(b, t, L, x, c, f"kv{i}")
    h = stack(b, b.embed("embed.weight"), n, mixer, lambda i, t, L, y, r1: ffn(b, t, L, y), eps, weight_offset=1.0)
    h = b.norm("final_norm", h, "hn", eps, "final_norm.weight", weight_offset=1.0)
    b.head(h, _head_w(c, tensors), int(c["vocab_size"]))
    return b.graph(name, dict(c), inputs_of(c, "tokens", "pos"))


@register("qwen3_moe", "mistral", "nanbeige")
def build_qwen3_moe(c: dict, tensors=None) -> Graph:
    """HF GQA dense or MoE transformer (canonical `llama.json` / `qwen3moe.json` weight names):
    GQA (+ optional q/k RMSNorm, optional q/k/v/o bias, optional sliding window) + dense MLP or softmax top-k MoE (+ optional shared expert).
    num_loops > 1: the whole stack runs that many times with shared weights, the final norm closing every pass (skip_loop_final_norm: the last only)."""
    c = text_config(c)
    mt = c.get("model_type") or "qwen3_moe"
    has, has_opt = presence(tensors), presence(tensors, False)
    n = _n_layers(c, tensors or ())
    D, nh, nkv, hd = _heads(c)
    eps = float(first(c.get("rms_norm_eps"), 1e-6))
    rp = plain_rope(c)
    theta = float(first(c.get("rope_theta"), rp.get("rope_theta"), c.get("rotary_base"), 1e6 if mt.startswith("qwen") else 10000.0))
    rope = _neox(int(hd * float(first(c.get("partial_rotary_factor"), rp.get("partial_rotary_factor"), 1.0))), theta, hd)
    window = int(first(c.get("sliding_window"), 0))
    n_exp = int(c.get("num_experts") or c.get("n_routed_experts") or c.get("num_local_experts") or 0)
    top_k = int(first(c.get("num_experts_per_tok"), 8))
    norm_topk = bool(first(c.get("norm_topk_prob"), mt == "mixtral"))
    sparse_step = int(first(c.get("decoder_sparse_step"), 1))
    mlp_only = set(int(x) for x in (c.get("mlp_only_layers") or ()))
    attn_bias = bool(c.get("attention_bias", False)) and tensors is None
    b = GB()

    def mixer(i, t, L, x):
        b.states[f"kv{i}"] = {"kind": "kv", "n_kv": nkv, "head_dim": hd, **({"window": window} if window else {})}

        def w(r, unknown=attn_bias):
            bias = f"{L}.attn.{r}.bias"
            return {"weight": f"{L}.attn.{r}.weight", **({"bias": bias} if has_opt(bias) or unknown else {})}
        qk = None
        if has_opt(f"{L}.attn.q_norm.weight") or (tensors is None and c.get("use_qk_norm")):
            qk = lambda q, k: rms_qk(b, t, L, q, k, eps)
        return gqa(b, t, x, L, f"kv{i}", nh, nkv, hd, window=window, w=w, o=w("o", False), qk=qk, rope=rope)

    def ffn(i, t, L, x2, r1):
        if not (n_exp > 0 and sparse_step > 0 and i % n not in mlp_only and (i % n + 1) % sparse_step == 0 and has(f"{L}.moe.router.weight")):
            return mlp(b, t, L, x2)
        sel = route(b, t, x2, {"top_k": top_k, "score": "softmax", "norm": norm_topk, "scale": 1.0}, {"router": f"{L}.moe.router.weight"})
        return moe_shared(b, t, L, x2, experts(b, t, x2, sel, names(L + ".moe.experts.{}.weight"), n_exp), has_opt)
    between = None if c.get("skip_loop_final_norm") else lambda h, p: b.norm(f"pass{p}_norm", h, f"pass{p}.hn", eps, "final_norm.weight")
    h = stack(b, b.embed("embed.weight"), n, mixer, ffn, eps, passes=int(first(c.get("num_loops"), 1)), between=between)
    h = b.norm("final_norm", h, "hn", eps, "final_norm.weight")
    b.head(h, _head_w(c, tensors), int(c["vocab_size"]))
    return b.graph(mt, dict(c), inputs_of(c, "tokens", "pos"))


@register("lfm2", "lfm2_moe")
def build_lfm2(c: dict, tensors=None) -> Graph:
    """HF LFM2 / LFM2-MoE (`lfm2.json` canonical names): hybrid gated_short_conv + full GQA (+ q/k RMSNorm) + dense MLP / sigmoid+bias MoE."""
    c = text_config(c)
    mt = c.get("model_type") or "lfm2_moe"
    has, has_opt = presence(tensors), presence(tensors, False)
    n = _n_layers(c, tensors or ())
    D, nh, nkv, hd = _heads(c)
    eps = float(first(c.get("norm_eps"), c.get("rms_norm_eps"), 1e-5))
    conv_k = int(c.get("conv_L_cache") or 3)
    rp = plain_rope(c)
    rope = _neox(hd, float(first(c.get("rope_theta"), rp.get("rope_theta"), 1e6)), hd)
    types = c.get("layer_types")
    if not types:
        if c.get("full_attn_idxs") is not None:
            fa = set(int(x) for x in c["full_attn_idxs"])
            full = lambda i: i in fa
        elif tensors is not None:
            full = lambda i: f"layers.{i}.attn.q.weight" in tensors
        else:
            full = lambda i: (i + 1) % 4 == 0
        types = ["full_attention" if full(i) else "conv" for i in range(n)]
    n_dense = int(c.get("num_dense_layers") or 0)
    n_exp = int(c.get("num_experts") or 0)
    top_k = int(first(c.get("num_experts_per_tok"), 4))
    norm_topk = bool(first(c.get("norm_topk_prob"), True))
    route_scale = float(first(c.get("routed_scaling_factor"), 1.0))
    use_bias = bool(first(c.get("use_expert_bias"), True))
    conv_bias_cfg = bool(c.get("conv_bias", False))
    b = GB()

    def mixer(i, t, L, x):
        if types[i] == "conv":
            b.states[f"conv{i}"] = {"kind": "conv", "conv_k": conv_k}
            cw = {"in_proj": f"{L}.conv.in_proj.weight", "conv": f"{L}.conv.weight", "out_proj": f"{L}.conv.out_proj.weight"}
            if has_opt(f"{L}.conv.bias") or (tensors is None and conv_bias_cfg):
                cw["conv_bias"] = f"{L}.conv.bias"
            return b.add(f"{t}.conv", "gated_short_conv", [x], [f"{t}.o"], {"k": conv_k}, cw, state=f"conv{i}")
        b.states[f"kv{i}"] = {"kind": "kv", "n_kv": nkv, "head_dim": hd}
        qk = (lambda q, k: rms_qk(b, t, L, q, k, eps)) if has(f"{L}.attn.q_norm.weight") else None
        return gqa(b, t, x, L, f"kv{i}", nh, nkv, hd, qk=qk, rope=rope)

    def ffn(i, t, L, x2, r1):
        if not (n_exp > 0 and i >= n_dense and has(f"{L}.moe.router.weight")):
            return mlp(b, t, L, x2)
        rw = {"router": f"{L}.moe.router.weight"}
        if use_bias and (tensors is None or has_opt(f"{L}.moe.router.bias")):
            rw["bias"] = f"{L}.moe.router.bias"
        sel = route(b, t, x2, {"top_k": top_k, "score": "sigmoid", "norm": norm_topk, "scale": route_scale}, rw)
        return experts(b, t, x2, sel, names(L + ".moe.experts.{}.weight"), n_exp)
    h = stack(b, b.embed("embed.weight"), n, mixer, ffn, eps)
    h = b.norm("final_norm", h, "hn", eps, "final_norm.weight")
    b.head(h, _head_w(c, tensors), int(c["vocab_size"]))
    return b.graph(mt, dict(c), inputs_of(c, "tokens", "pos"))


def _glm_dsa(b, t, L, cur, c, has, kv_state, kpool_state):
    """the GLM-5 DSA attention sublayer (trunk DSA layers and the MTP layer): MLA (q_a / q_b, kv_a, NoPE) + the k-pool indexer when the pack has it
    -> the o projection"""
    eps, kv_lora = float(c["rms_norm_eps"]), int(c["kv_lora_rank"])
    b.states[kv_state] = {"kind": "kv", "kv_lora": kv_lora}
    qa = b.linear(f"{t}.qa", cur, f"{t}.qa", f"{L}.attn.q_a.weight")
    qa = b.norm(f"{t}.qan", qa, f"{t}.qan", eps, f"{L}.attn.q_a_norm.weight")
    q = b.linear(f"{t}.qb", qa, f"{t}.q", f"{L}.attn.q_b.weight")
    kva = b.linear(f"{t}.kva", cur, f"{t}.kva", f"{L}.attn.kv_a.weight")
    kva = b.norm(f"{t}.kvn", kva, f"{t}.kvn", eps, f"{L}.attn.kv_a_norm.weight", split=kv_lora)
    ins = [q, kva, "pos"]
    if has(f"{L}.attn.indexer.k.weight"):
        b.states[kpool_state] = {"kind": "kpool", "kpool": int(c["index_kpool"]), "form": "ln"}     # GLM form (no value projection): fixed-shape state on MLX
        ins.append(b.add(f"{t}.indexer", "kpool_indexer", [cur, qa], [f"{t}.allow"],
                         {"n_head": int(c["index_n_heads"]), "head_dim": int(c["index_head_dim"]), "top_k": int(c["index_topk"]), "kpool": int(c["index_kpool"]),
                          "select_tail": bool(c.get("index_kpool_always_select_tail", True)), "rope_dim": int(c.get("qk_rope_head_dim", 0)), "rope_base": 1e4, "eps": eps},
                         {"attn_k": f"{L}.attn.indexer.k.weight", "attn_q_b": f"{L}.attn.indexer.q_b.weight", "k_norm": f"{L}.attn.indexer.k_norm.weight",
                          "k_norm_bias": f"{L}.attn.indexer.k_norm.bias", "proj": f"{L}.attn.indexer.proj.weight", "ape": f"{L}.attn.indexer.compressor.ape",
                          "gate": f"{L}.attn.indexer.compressor.gate.weight"}, state=kpool_state))
    a = b.add(f"{t}.attn", "attn_mla", ins, [f"{t}.a"], {"n_head": int(c["num_attention_heads"]), "kv_lora": kv_lora, "rope_dim": int(c.get("qk_rope_head_dim", 0)),
              "window": 0, "masked": len(ins) == 4},
              {"k_b": f"{L}.attn.k_b.weight", "v_b": f"{L}.attn.v_b.weight"} if has(f"{L}.attn.k_b.weight") else {"kv_b": f"{L}.attn.kv_b.weight"},    # split absorb pair (GGUF) or the HF kv_b
              state=kv_state)
    return b.linear(f"{t}.o", a, f"{t}.op", f"{L}.attn.o.weight")


@register_mtp("glm5_next", "glm5_next_text")
def build_glm5_next_mtp(c: dict, tensors=None) -> Graph:
    """the pack's own MTP layer (`layers.{num_hidden_layers}`, no hyper-connection streams; spec/heads/mtp_head.py on torch): x -> attn_norm ->
    DSA attention (MLA + k-pool indexer) -> + x -> ffn_norm -> MoE (+ shared expert) -> + -> shared_head_norm = `hidden`. Inputs (x, pos): x =
    eh_proj(cat[rms(embed(tok_{j+1}), enorm), rms(hn_j, hnorm)]) at position j, described in config["mtp_input"]; the head is the trunk's lm_head.
    Verify-vs-single-row KL 6.6e-6 (1K) / 3.1e-7 (6K), top-1 1.0, memory flat over rounds, +29 % greedy decode on the Mac MLX engine."""
    c = text_config(c)
    n, eps = int(c["num_hidden_layers"]), float(c["rms_norm_eps"])
    L, t = f"layers.{n}", "mtp0"
    if tensors is not None and f"{L}.mtp.eh_proj.weight" not in tensors:
        raise KeyError(f"glm5_next MTP layer: no {L}.mtp.eh_proj.weight in the pack")
    has = presence(tensors)
    b = GB()
    cur = b.norm(f"{t}.an", "x", f"{t}.cur", eps, f"{L}.attn_norm.weight")
    o = _glm_dsa(b, t, L, cur, c, has, "kv_mtp", "kpool_mtp")
    r1 = b.add2(f"{t}.res1", "x", o, f"{t}.r1")
    cur2 = b.norm(f"{t}.fn", r1, f"{t}.cur2", eps, f"{L}.ffn_norm.weight")
    f = routed_moe(b, t, L, cur2, c, has, int(c["num_experts_per_tok"]), c.get("scoring_func", "sigmoid"), float(c.get("routed_scaling_factor", 1.0)),
             bool(c.get("norm_topk_prob", True)), int(c["n_routed_experts"]), float(c.get("swiglu_limit", 0.0)))
    y = b.add2(f"{t}.res2", r1, f, f"{t}.out")
    b.norm(f"{t}.norm", y, "hidden", eps, f"{L}.mtp.shared_head_norm.weight")
    cfg = dict(c, mtp_input={"embed": "embed.weight", "enorm": f"{L}.mtp.enorm.weight", "hnorm": f"{L}.mtp.hnorm.weight", "fc": f"{L}.mtp.eh_proj.weight",
                             "head": "head.weight", "eps": eps, "weight_offset": 0.0, "tap": "hn", "vocab": int(c["vocab_size"])})
    return b.graph("glm5_next_mtp", cfg, ("x", "pos"), ("hidden",))


@register("glm5_next", "glm5_next_text")
def build_glm5_next(c: dict, tensors=None) -> Graph:
    c = text_config(c)
    has = presence(tensors)
    n = int(c["num_hidden_layers"]); eps = float(c["rms_norm_eps"]); hc = int(c["hc_mult"]); hc_eps = float(c["hc_eps"])
    la = c.get("linear_attn_config") or {}
    types = c["layer_types"]; dense_n = int(c.get("first_k_dense_replace", 0))
    iters = int(c.get("hc_sinkhorn_iters", 20))        # mHC like DS4.1 (fn [hc*(2+hc), hc*D], scale [3], sinkhorn): layer 0 reads the embedding streams with the identity pre
    b = GB()
    e = b.embed("embed.weight", "e")
    x = b.add("streams", "expand_streams", [e], ["x0"], {"hc": hc})
    for i in range(n):
        L, t = f"layers.{i}", f"l{i}"
        pre_a, post, comb_a = mhc_gates(b, t, L, x, "attn", hc, eps, hc_eps, iters)
        cur = mhc_in(b, t, x, pre_a, f"{L}.attn_norm.weight", "attn", eps)
        if types[i] == "linear_attention":
            b.states[f"rec{i}"] = {"kind": "recurrent"}
            o = b.add(f"{t}.kda", "kda", [cur], [f"{t}.k"], {"heads": int(la.get("num_heads", c["num_attention_heads"])), "dk": int(la.get("head_dim", c.get("linear_key_head_dim", 128))), "dv": int(la.get("head_dim", c.get("linear_value_head_dim", 128))),
                      "conv_k": int(la.get("short_conv_kernel_size", c.get("linear_conv_kernel_dim", 4))), "eps": eps, "lower_bound": float(la.get("gate_lower_bound", -5.0))},
                      {r: f"{L}.kda.{r}" + ("" if r in ("A_log", "dt_bias") else ".weight") for r in ("qkv", "f_a", "f_b", "g_a", "g_b", "b", "conv", "A_log", "dt_bias", "o_norm")} | {"o": f"{L}.attn.o.weight"}, state=f"rec{i}")
        else:
            o = _glm_dsa(b, t, L, cur, c, has, f"kv{i}", f"kpool{i}")
        s1 = b.add(f"{t}.res1", "hc_residual", [x, post, o, comb_a], [f"{t}.s1"])
        pre_f, post2, comb_f = mhc_gates(b, t, L, s1, "ffn", hc, eps, hc_eps, iters)
        cur2 = mhc_in(b, t, s1, pre_f, f"{L}.ffn_norm.weight", "ffn", eps)
        if i < dense_n:
            f = mlp(b, t, L, cur2, limit=float(c.get("swiglu_limit", 0.0)))
        else:
            f = routed_moe(b, t, L, cur2, c, has, int(c["num_experts_per_tok"]), c.get("scoring_func", "sigmoid"), float(c.get("routed_scaling_factor", 1.0)),
                     bool(c.get("norm_topk_prob", True)), int(c["n_routed_experts"]), float(c.get("swiglu_limit", 0.0)))
        x = b.add(f"{t}.res2", "hc_residual", [s1, post2, f, comb_f], [f"{t}.out"])
    x = b.add("hc_final", "mean_streams", [x], ["xc"])                     # GLM: the final collapse is the unweighted mean of the streams (HyperHead mean=True), no head hc weights
    h = b.norm("hidden", x, "hn", eps, "final_norm.weight")   # hn = every row (the MTP drafter's tap), both ops are row-wise
    h = b.add("head_rows", "row_select", [h, "head_rows"], ["hr"])         # head on the needed rows only (serving: last)
    b.head(h, "head.weight", int(c["vocab_size"]))
    return b.graph("glm5_next", dict(c), inputs_of(c, "tokens", "pos", "head_rows"))


def _bf16_round(v: float) -> float:
    import struct
    u = struct.unpack("<I", struct.pack("<f", float(v)))[0]
    u = (u + 0x7FFF + ((u >> 16) & 1)) & 0xFFFF0000
    return struct.unpack("<f", struct.pack("<I", u))[0]


@register("gemma4", "gemma4_text")
def build_gemma4(c: dict, tensors=None) -> Graph:
    """HF Gemma 4 dense or MoE transformer (`gemma4.json` canonical names):
    scaled embed, sliding/full GQA (k_eq_v on full layers, q/k weighted + v unweighted RMSNorm, sm_scale=1.0, proportional RoPE),
    parallel dense GeGLU MLP + routed GeGLU MoE (router.scale * H^-0.5 + per_expert_scale), layer_scalar, and softcapped lm_head."""
    c = text_config(c)
    if int(c.get("hidden_size_per_layer_input") or 0):
        raise NotImplementedError("gemma4 per-layer inputs (PLE) are not implemented yet")
    if int(c.get("num_kv_shared_layers") or 0):
        raise NotImplementedError("gemma4 KV-shared layers are not implemented yet")
    mt = c.get("model_type") or "gemma4_text"
    has, has_opt = presence(tensors), presence(tensors, False)
    n = _n_layers(c, tensors or ())
    D = int(c["hidden_size"])
    eps = float(first(c.get("rms_norm_eps"), 1e-6))
    nh = int(c["num_attention_heads"])
    nkv_loc = int(c.get("num_key_value_heads") or nh)
    nkv_glob = int(c.get("num_global_key_value_heads") or nkv_loc)
    hd_loc = int(c.get("head_dim") or (D // nh))
    hd_glob = int(c.get("global_head_dim") or hd_loc)
    k_eq_v = bool(c.get("attention_k_eq_v", False))
    swa = int(c.get("sliding_window") or 0)
    types = c.get("layer_types") or ["full_attention"] * n
    if len(types) != n:
        raise ValueError(f"gemma4: len(layer_types)={len(types)} != num_hidden_layers={n}")
    rp = c.get("rope_parameters") or {}

    def _rope_cfg(kind: str, hd: int, default_theta: float):
        d = rp.get(kind) if isinstance(rp.get(kind), dict) else rp
        theta = float(first(d.get("rope_theta"), c.get("rope_theta"), default_theta))
        rd = int(hd * float(first(d.get("partial_rotary_factor"), 1.0)))
        if rd <= 0 or rd > hd or rd % 2 != 0:
            raise ValueError(f"gemma4: invalid rotary dim {rd} for head_dim={hd}")
        rtype = str(d.get("rope_type") or "default")
        rmode = "proportional" if (rtype == "proportional" and rd < hd) else "neox"
        return rd, theta, rmode

    rd_loc, base_loc, rmode_loc = _rope_cfg("sliding_attention", hd_loc, 10000.0)
    rd_glob, base_glob, rmode_glob = _rope_cfg("full_attention", hd_glob, 1000000.0)

    enable_moe = bool(c.get("enable_moe_block", False))
    n_exp = int(c.get("num_experts") or 0)
    top_k = int(c.get("top_k_experts") or c.get("num_experts_per_tok") or 8)
    softcap = float(c.get("final_logit_softcapping") or 0.0)
    embed_scale = _bf16_round(D ** 0.5)
    router_inv_sqrt_d = D ** -0.5

    b = GB()

    def mixer(i, t, L, x):
        is_full = types[i] == "full_attention"
        hd, nkv = (hd_glob, nkv_glob) if is_full else (hd_loc, nkv_loc)
        rd, base, rmode = (rd_glob, base_glob, rmode_glob) if is_full else (rd_loc, base_loc, rmode_loc)
        win = 0 if is_full else swa
        b.states[f"kv{i}"] = {"kind": "kv", "n_kv": nkv, "head_dim": hd, "window": win}

        def qk(q, k):
            # Gemma 4 uses sm_scale=1.0: absorb sqrt(hd) into q_norm output (RoPE is linear so RoPE(c*q) == c*RoPE(q))
            q = b.norm(f"{t}.qn", q, f"{t}.qn", eps, f"{L}.attn.q_norm.weight", scale=float(hd ** 0.5))
            return q, b.norm(f"{t}.kn", k, f"{t}.kn", eps, f"{L}.attn.k_norm.weight")
        o = gqa(b, t, x, L, f"kv{i}", nh, nkv, hd, window=win, qk=qk, vn=lambda v: b.norm(f"{t}.vn", v, f"{t}.vn", eps, head_dim=hd),
                rope={"dims": rd, "base": base, "head_dim": hd, "mode": rmode},
                k_as_v=is_full and k_eq_v and (tensors is None or not has_opt(f"{L}.attn.v.weight")))
        return b.norm(f"{t}.apn", o, f"{t}.o", eps, f"{L}.attn_post_norm.weight")

    def ffn(i, t, L, x_mlp, r1):
        f = dense(b, f"{t}.mlp", x_mlp, f"{t}.mlp", names(L + ".mlp.{}.weight"), "geglu")
        if enable_moe and n_exp > 0 and has(f"{L}.moe.router.weight"):
            f = b.norm(f"{t}.fpn1", f, f"{t}.fd", eps, f"{L}.ffn_post_norm_1.weight")
            r_in = b.norm(f"{t}.rn", r1, f"{t}.rin", eps, f"{L}.moe.router_scale", scale=router_inv_sqrt_d)
            has_pes = has(f"{L}.moe.per_expert_scale")
            sel = route(b, t, r_in, {"top_k": top_k, "score": "softmax", "norm": True, **({} if has_pes else {"scale": 1.0})},
                        {"router": f"{L}.moe.router.weight", **({"scale": f"{L}.moe.per_expert_scale"} if has_pes else {})})
            x_moe = b.norm(f"{t}.fn2", r1, f"{t}.xmoe", eps, f"{L}.ffn_norm_2.weight")
            f_moe = experts(b, t, x_moe, sel, names(L + ".moe.experts.{}.weight"), n_exp, "geglu", "rmoe")
            f_moe = b.norm(f"{t}.fpn2", f_moe, f"{t}.fm", eps, f"{L}.ffn_post_norm_2.weight")
            f = b.add2(f"{t}.fsum", f, f_moe, f"{t}.fs")
        return b.norm(f"{t}.fpn", f, f"{t}.f", eps, f"{L}.ffn_post_norm.weight")
    h = stack(b, b.embed("embed.weight", scale=embed_scale), n, mixer, ffn, eps, x2="xmlp",
              res_weights=lambda L: {"scale": f"{L}.layer_scalar"} if has(f"{L}.layer_scalar") else {})
    h = b.norm("final_norm", h, "hn", eps, "final_norm.weight")
    b.head(h, _head_w(c, tensors, True), int(c["vocab_size"]), softcap)
    return b.graph(mt, dict(c), inputs_of(c, "tokens", "pos"))


@register("qwen4_exp", "qwen4_exp_text", "qwen4_moe", "qwen4_moe_text")
def build_qwen4_exp(c: dict, tensors=None) -> Graph:
    return _qwen4_exp(c, tensors, False)


@register_mtp("qwen4_exp", "qwen4_exp_text", "qwen4_moe", "qwen4_moe_text")
def build_qwen4_exp_mtp(c: dict, tensors=None) -> Graph:
    """the pack's MTP layer (`mtp.layers.0`): one full-attention QSA + MoE layer of the trunk's own block catalogue over the hc streams. Input x = the
    projected streams [T, hc, D] (eh_proj per stream of cat[rms(embed), rms_stream(h)], described in config["mtp_input"]); output `hidden` = the layer's
    streams (the next draft step's h); the head (hc_final mix, then the trunk's lm_head) is config["mtp_input"]["head_graph"]."""
    return _qwen4_exp(c, tensors, True)


def _qwen4_exp(c: dict, tensors, mtp: bool) -> Graph:
    """Qwen4Exp / Qwen3.8-Flash-Next hybrid: gated 4-stream hyper-connections, GDN (sigmoid gate) +
    QSA sparse full attention (mean-pooled 4-token block indexer), 512-expert softmax MoE + gated shared expert,
    and optional SSD-sharded PLE n-gram layer."""
    c = text_config(c)
    has = presence(tensors)
    n = int(c["num_hidden_layers"])
    eps = float(c.get("rms_norm_eps", 1e-6))
    hc = int(c.get("hc_count") or c.get("hc_num_streams") or 4)
    hd = int(c["head_dim"])
    types = _n_types(c, n)
    rp = plain_rope(c)
    prf = float(first(c.get("partial_rotary_factor"), rp.get("partial_rotary_factor", 0.25)))
    theta = float(first(c.get("rope_theta"), rp.get("rope_theta", 1e7)))
    rope_dim = int(hd * prf)
    idx_nh = int(c.get("indexer_n_heads") or c.get("qsa_num_heads") or 4)
    idx_hd = int(c.get("indexer_head_dim") or c.get("qsa_head_dim") or 128)
    idx_rd = int(idx_hd * prf)
    idx_budget = int(c.get("indexer_budget") or c.get("qsa_budget") or 2048)
    idx_ratio = int(c.get("indexer_compress_ratio") or c.get("qsa_compress_ratio") or 4)
    gdn_act = str(c.get("output_gate_type") or "sigmoid")
    ple_ids = set(int(x) for x in (c.get("ple_layer_ids") or ()))
    eos_v = c.get("eos_token_id", 248044)
    eos_id = int(eos_v[0] if isinstance(eos_v, list) else eos_v)
    n_exp = int(c["num_experts"])
    top_k = int(c["num_experts_per_tok"])

    b = GB()
    if mtp:
        x = "x"
    else:
        e = b.embed("embed.weight", "e")
        x = b.add("streams", "expand_streams", [e], ["x0"], {"hc": hc})
    for i in ([n] if mtp else range(n)):
        L, t = ("mtp.layers.0", "mtp0") if mtp else (f"layers.{i}", f"l{i}")
        ltype = "full_attention" if mtp else types[i]
        ple_table = has(f"{L}.engram.ngram.shard.0.weight") or has(f"{L}.engram.ngram.table")     # SSD trellis shards (EXL3 pack) or one row table (GGUF)
        if (i + 1) in ple_ids and has(f"{L}.ple.key.weight") and not ple_table:
            raise GraphError(f"layer {i}: PLE weights ({L}.ple.key.weight) without its n-gram table: the layer would be dropped")
        if (i + 1) in ple_ids and has(f"{L}.ple.key.weight") and ple_table:
            b.states[f"ple{i}"] = {"kind": "ple"}
            x = b.add(f"{t}.ple", "ple_ngram", [x, "tokens"], [f"{t}.xp"],
                      {"hc": hc, "eps": eps, "ngram_size": int(c.get("ngram_size") or c.get("ple_ngram_size") or 3),
                       "heads_per_ngram": int(c.get("heads_per_ngram") or c.get("ple_heads_per_ngram") or 8), "eos_token_id": eos_id,
                       "conv_k": int(c.get("ple_conv_kernel_size", 4))},
                      {"key": f"{L}.ple.key.weight", "value": f"{L}.ple.value.weight",
                       "norm_key": f"{L}.ple.norm_key.weight", "norm_query": f"{L}.ple.norm_query.weight",
                       "norm_conv": f"{L}.ple.norm_conv.weight", "conv1d": f"{L}.ple.conv1d.weight",
                       "head_bias": f"{L}.engram.ngram.head_bias", "head_offsets": f"{L}.engram.ngram.head_offsets",
                       "head_vocab_sizes": f"{L}.engram.ngram.head_vocab_sizes",
                       "layer_multipliers": f"{L}.engram.ngram.layer_multipliers",
                       "table": f"{L}.engram.ngram.table"}, state=f"ple{i}")
        def mix(x, which, site, o_cur, o_inj):
            return b.add(f"{t}.{site}", "hc_gated_mix", [x], [f"{t}.{o_cur}", f"{t}.{o_inj}"], {"hc": hc, "eps": eps, "use_combine": True},
                         names(f"{L}.hc.{which}.{{}}.weight", ("norm", "down", "up", "inject")))
        cur, inj_a = mix(x, "attn", "hca", "xa", "ia")
        if ltype == "linear_attention":
            o = _gdn(b, t, L, cur, c, eps, i, gate_act=gdn_act)
        else:
            def qsa():
                if not has(f"{L}.attn.indexer.qk.weight"):
                    return []
                b.states[f"qsa{i}"] = {"kind": "qsa", "block": idx_ratio, "head_dim": idx_hd}
                return [b.add(f"{t}.qsa", "qsa_indexer", [cur, "pos"], [f"{t}.allow"],
                              {"n_head": idx_nh, "head_dim": idx_hd, "budget": idx_budget, "compress_ratio": idx_ratio, "rope_dim": idx_rd,
                               "rope_base": theta, "eps": eps}, names(L + ".attn.indexer.{}.weight", ("qk", "q_norm", "k_norm")), state=f"qsa{i}")]
            o = _qwen_gqa(b, t, L, cur, c, f"kv{i}", eps, rope=_neox(rope_dim, theta, hd), extra=qsa)
        s1 = b.add(f"{t}.res1", "hc_residual", [x, inj_a, o], [f"{t}.s1"])
        cur2, inj_f = mix(s1, "ffn", "hcf", "xf", "if")
        sel = route(b, t, cur2, {"top_k": top_k, "score": "softmax", "norm": True, "scale": 1.0}, {"router": f"{L}.moe.router.weight"})
        f = experts(b, t, cur2, sel, names(L + ".moe.experts.{}.weight"), n_exp)
        f = _qwen_shared(b, t, L, cur2, f, has)
        x = b.add(f"{t}.res2", "hc_residual", [s1, inj_f, f], [f"{t}.out"])
    head_w = _head_w(c, tensors)

    def mix_out(b, x, out, pre=""):
        return b.add("hc_final", "hc_gated_mix", [x], [out], {"hc": hc, "eps": eps, "use_combine": False},
                     names(pre + "hc_final.{}.weight", ("norm", "down", "up")))
    if mtp:
        hb = GB()
        mix_out(hb, "x", "hidden", "mtp.")
        hg = hb.graph("qwen4_exp_mtp_head", dict(c), ("x",), ("hidden",))
        cfg = dict(c, mtp_input={"embed": "embed.weight", "enorm": "mtp.pre_fc_norm_embed.weight", "hnorm": "mtp.pre_fc_norm_hidden.weight",
                                 "fc": "mtp.fc_embedding.weight", "fc_hidden": "mtp.fc_hidden.weight", "head": head_w, "eps": eps, "weight_offset": 1.0,
                                 "tap": f"l{n - 1}.out", "vocab": int(c["vocab_size"]), "hc": hc, "head_graph": hg,
                                 "depth": 1})                 # measured Mac Q4_K_M: verify of T rows reads ~T x the top-8 experts, depth 1 90 tok/s > 2: 88 > 3: 84 (plain 70)
        return b.graph("qwen4_exp_mtp", cfg, ("x", "pos"), (x,))
    x = b.add("head_rows", "row_select", [x, "head_rows"], ["xr"])
    b.head(mix_out(b, x, "hn"), head_w, int(c["vocab_size"]))
    return b.graph("qwen4_exp", dict(c), inputs_of(c, "tokens", "pos", "head_rows"))


@register("muse_glimmer", "muse_glimmer_text")
def build_norm_sandwich_gqa(c: dict, tensors=None) -> Graph:
    """HF dense GQA transformer with a norm sandwich, gated attention and per-layer rope (`muse_glimmer` config keys):
    weightless RMSNorm on the embedding (norm_eps); per layer: centered RMSNorm (x * (1 + w), weight_offset 1.0) -> q / k / v (+ gate_proj when present)
    -> weightless q / k RMSNorm (q scaled by qk_scale_factor; weighted when the file carries q_norm / k_norm weights, e.g. GGUF stores them synthesized)
    -> neox RoPE where layer_rope_theta[i] != 0 (NoPE elsewhere) -> causal GQA with sliding_window on sliding_attention layers (layer_types)
    -> attn_out * sigmoid(gate) -> o_proj -> centered post norm with post_norm_eps -> residual -> centered pre-FFN norm -> SwiGLU MLP -> centered post norm
    with post_norm_eps -> residual; weighted final RMSNorm; lm_head * output_multiplier, then softcap * tanh(x / softcap)."""
    c = text_config(c)
    mt = c.get("model_type") or "muse_glimmer_text"
    has, has_t = presence(tensors), presence(tensors, False)
    n = _n_layers(c, tensors or ())
    D = int(c["hidden_size"]); nh = int(c["num_attention_heads"]); nkv = int(c.get("num_key_value_heads") or nh)
    hd = int(c.get("head_dim") or (D // nh))
    eps = float(first(c.get("rms_norm_eps"), 1e-5))
    post_eps = float(first(c.get("post_norm_eps"), 1e-8))
    sw = int(c.get("sliding_window") or 0)
    types = list(c.get("layer_types") or ["full_attention"] * n)
    if len(types) != n:
        raise ValueError(f"{mt}: len(layer_types)={len(types)} != num_hidden_layers={n}")
    rp = plain_rope(c)
    theta_g = float(c.get("rope_theta") or rp.get("rope_theta") or 10000.0)
    thetas = c.get("layer_rope_theta")
    if thetas is None:
        thetas = [theta_g] * n
    if len(thetas) != n:
        raise ValueError(f"{mt}: len(layer_rope_theta)={len(thetas)} != num_hidden_layers={n}")
    qk_scale = float(c.get("qk_scale_factor") or 1.0)
    softcap = float(c.get("final_logit_softcapping") or 0.0)
    out_mult = float(c.get("output_multiplier") or 1.0)
    h_act = str(c.get("hidden_activation") or c.get("hidden_act") or "silu")
    act = "swiglu" if h_act in ("silu", "swiglu") else h_act
    b = GB()

    def post(t, L, x, name, out):
        return b.norm(f"{t}.{name}", x, f"{t}.{out}", post_eps, f"{L}.{'attn' if name == 'apn' else 'ffn'}_post_norm.weight", weight_offset=1.0)

    def mixer(i, t, L, x):
        win = sw if types[i] == "sliding_attention" else 0
        theta = float(thetas[i])
        b.states[f"kv{i}"] = {"kind": "kv", "n_kv": nkv, "head_dim": hd, "window": win}

        def qk(q, k):
            if has_t(f"{L}.attn.q_norm.weight"):
                return rms_qk(b, t, L, q, k, eps)
            return b.norm(f"{t}.qn", q, f"{t}.qn", eps, scale=qk_scale, head_dim=hd), b.norm(f"{t}.kn", k, f"{t}.kn", eps, head_dim=hd)
        o = gqa(b, t, x, L, f"kv{i}", nh, nkv, hd, window=win, qk=qk, rope=_neox(hd, theta, hd) if theta > 0.0 else None,
                gate_w=f"{L}.attn.gate.weight" if has(f"{L}.attn.gate.weight") else None)
        return post(t, L, o, "apn", "ap")

    def ffn(i, t, L, x2, r1):
        return post(t, L, mlp(b, t, L, x2, act), "fpn", "fp")
    h = stack(b, b.embed("embed.weight", norm_eps=eps, embed_norm=True), n, mixer, ffn, eps, x2="xmlp", weight_offset=1.0)
    h = b.norm("final_norm", h, "hn", eps, "final_norm.weight")
    b.head(h, _head_w(c, tensors), int(c["vocab_size"]), softcap, mult=out_mult)
    return b.graph(mt, dict(c), inputs_of(c, "tokens", "pos"))


MTP_LAYERS = {"gqa": build_qwen3_5_mtp, "hc_qsa_moe": build_qwen4_exp_mtp, "mla_moe": build_glm5_next_mtp}   # by the mechanism of the MTP tensors in the pack (spec/heads/mtp_head)
