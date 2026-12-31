"""MLA attention + MoE FFN family. build_mla_moe: one config-driven builder for the llama.cpp GGUF names (deepseek2 / deepseek3 / glm4moe /
glm4_moe_lite / hy_v4_flash). build_mla_dsa_mhc: the MLA-DSA + mHC streams variant on HF checkpoint names (deepseek_v41, see its docstring).
Every feature is read from the config (or from the tensor names when the pack is known), never from the model name:
  streams        `hyper_connection.count` (+ .epsilon, .magnitude): hc residual streams; each site is a hyper_connection (mix + collapse + its
                 norm), the residuals are hc_residual and the head is hyper_head; the router is the fp16-stable sigmoid (eps 2^-14).
                 Without it: rmsnorm sites, plain add residuals, output_norm head, router score from `expert_gating_func`.
  engram         `ple.layers` (+ ple.*, engram.*, embedding_length_per_layer_input): hashed n-gram rows added to the streams before the layer.
  window         `attention.sliding_window_pattern` / `attention.sliding_window` / `rope.freq_base_swa`: per-layer windowed MLA.
  indexer        `attention.indexer.*`: DSA k-pool indexer (allow mask) on the full layers whose `indexer.attn_k` exists.
  MLA dims       `attention.key_length_mla` / `attention.value_length_mla`: explicit q / v head dims, q roped per head (norm mode).
  latent MoE     `expert_latent_length`: routed experts run on ffn_routed_down(x), back through ffn_routed_up; `swiglu_clamp_exp` clamps.
  sinks, output gate, post-attention / post-ffw norms: present when their tensors are (tensors unknown: with the streams layout).
  q_lora         attn_q_a / attn_q_a_norm / attn_q_b when present, else attn_q.
The trunk is block_count - nextn_predict_layers layers: the nextn blocks are MTP drafters (build_mla_moe_mtp), not trunk layers.
Per layer: [engram] -> site -> q (lora) + kv_a_mqa (latent | rope key) -> rmsnorm(latent), rope_heads -> [kpool_indexer] -> attn_mla -> [sigmoid gate]
-> o -> [post norm] -> residual -> site -> dense_mlp (first `leading_dense_block_count` layers) | moe_route + moe_experts [latent] + shared dense_mlp
-> [post norm] -> residual.
Unsupported on MLX: the deepseek3 / glm4moe aliases have no MLX weight table (deepseek2 has one: tables/deepseek2.json) (MLX_UNSUPPORTED; server/mlx_engine refuses them by name at load)."""
from __future__ import annotations

from . import register, register_mtp
from .blocks import GB, dense, experts, inputs_of, mhc_gates, mhc_in, names, presence, route, routed_moe
from .hf_hybrid import _n_layers, text_config
from ..spec import Graph, GraphError

MLX_UNSUPPORTED = ("deepseek3", "glm4moe")
_STABLE_SIGMOID_EPS = 6.103515625e-5                                   # 2^-14: the streams layout's router (sigmoid_stable)


def _cfg(c: dict, tensors):
    """the config-driven feature set of an MLA-MoE config (see the module docstring)"""
    has = presence(tensors)
    hc = int(c.get("hyper_connection.count", 0))
    f = {"has": has, "hc": hc, "eps": float(c["attention.layer_norm_rms_epsilon"]), "kv_lora": int(c["attention.kv_lora_rank"]),
         "rd": int(c["rope.dimension_count"]), "base": float(c.get("rope.freq_base", 10000.0)), "dense_n": int(c.get("leading_dense_block_count", 0)),
         "mla_dims": "attention.key_length_mla" in c, "latent": "expert_latent_length" in c, "swa": c.get("attention.sliding_window_pattern"),
         "idx_types": c.get("attention.indexer.types"), "clamp": c.get("swiglu_clamp_exp")}
    # optional per-layer tensors: their presence when the pack is known, else the streams layout carries them
    f["opt"] = presence(tensors, bool(hc))
    if f["mla_dims"]:
        f["hd"], f["vd"] = int(c["attention.key_length_mla"]), int(c["attention.value_length_mla"])
    if hc:
        f["hc_eps"], f["mag"] = float(c["hyper_connection.epsilon"]), float(c["hyper_connection.magnitude"])
    return f


def _n_trunk(c: dict) -> int:
    return int(c["block_count"]) - int(c.get("nextn_predict_layers", 0))


def _mla(b: GB, c: dict, f: dict, t: str, L: str, cur: str, *, n_head: int, window: int, rope_base: float, kv_state: str, kpool_state: str,
         indexer: bool, kv_spec: dict) -> str:
    """q (lora) + latent kv + rope_heads [+ kpool_indexer] -> attn_mla [-> sigmoid gate] -> o [-> post-attention norm]: the attention output"""
    eps, has, opt = f["eps"], f["has"], f["opt"]
    b.states[kv_state] = kv_spec
    if has(f"{L}.attn_q_a.weight"):
        qa = b.linear(f"{t}.qa", cur, f"{t}.qa", f"{L}.attn_q_a.weight")
        qa = b.norm(f"{t}.qan", qa, f"{t}.qan", eps, f"{L}.attn_q_a_norm.weight")
        q = b.linear(f"{t}.qb", qa, f"{t}.q", f"{L}.attn_q_b.weight")
    else:
        qa = None
        q = b.linear(f"{t}.q", cur, f"{t}.q", f"{L}.attn_q.weight")
    kva = b.linear(f"{t}.kva", cur, f"{t}.kva", f"{L}.attn_kv_a_mqa.weight")
    kva = b.add(f"{t}.kvn", "rmsnorm", [kva], [f"{t}.kvn"], {"eps": eps, "split": f["kv_lora"]}, {"weight": f"{L}.attn_kv_a_norm.weight"})
    rp = {"dims": f["rd"], "base": rope_base}
    if f["mla_dims"]:
        rp.update({"head_dim": f["hd"], "mode": "norm"})
    q = b.add(f"{t}.qr", "rope_heads", [q, "pos"], [f"{t}.qr"], rp)
    ins = [q, kva, "pos"]
    if indexer and qa is not None and has(f"{L}.indexer.attn_k.weight"):
        kp = int(c["attention.indexer.kpool"])
        b.states[kpool_state] = {"kind": "kpool", "kpool": kp}
        allow = b.add(f"{t}.indexer", "kpool_indexer", [cur, qa], [f"{t}.allow"],
                      {"n_head": int(c["attention.indexer.head_count"]), "head_dim": int(c["attention.indexer.key_length"]), "top_k": int(c["attention.indexer.top_k"]),
                       "kpool": kp, "select_tail": bool(c["attention.indexer.kpool_select_tail"]), "rope_dim": f["rd"], "rope_base": f["base"], "eps": eps},
                      {"attn_k": f"{L}.indexer.attn_k.weight", "attn_q_b": f"{L}.indexer.attn_q_b.weight", "k_norm": f"{L}.indexer.k_norm.weight",
                       "proj": f"{L}.indexer.proj.weight", "ape": f"{L}.indexer_compressor_ape.weight", "gate": f"{L}.indexer_compressor_gate.weight",
                       "norm": f"{L}.indexer_compressor_norm.weight", "value": f"{L}.indexer_compressor_value.weight"}, state=kpool_state)
        ins.append(allow)
    ap = {"n_head": n_head, "kv_lora": f["kv_lora"], "rope_dim": f["rd"], "window": window}
    if f["mla_dims"]:
        ap.update({"masked": len(ins) == 4, "hd": f["hd"], "vd": f["vd"], "rope_base": rope_base})
    aw = {"k_b": f"{L}.attn_k_b.weight", "v_b": f"{L}.attn_v_b.weight"}
    if opt(f"{L}.attn_sinks.weight"):
        aw["sinks"] = f"{L}.attn_sinks.weight"
    o = b.add(f"{t}.attn", "attn_mla", ins, [f"{t}.o"], ap, aw, state=kv_state)
    if opt(f"{L}.attn_gate.weight"):
        g = b.linear(f"{t}.gate", cur, f"{t}.g", f"{L}.attn_gate.weight")
        o = b.add(f"{t}.sg", "sigmoid_gate", [o, g], [f"{t}.og"])
    o = b.linear(f"{t}.o", o, f"{t}.op", f"{L}.attn_output.weight")
    if opt(f"{L}.post_attention_norm.weight"):
        o = b.norm(f"{t}.pn", o, f"{t}.opn", eps, f"{L}.post_attention_norm.weight")
    return o


def _ffn(b: GB, c: dict, f: dict, t: str, L: str, y: str, *, moe: bool, clamp: float, out: str) -> str:
    """dense_mlp | moe_route + moe_experts [routed latent down / up] (+ shared dense_mlp) [-> post-ffw norm]: the ffn output"""
    has, opt, hc = f["has"], f["opt"], f["hc"]
    if moe:
        r = {"router": f"{L}.ffn_gate_inp.weight"}
        if has(f"{L}.exp_probs_b.bias"):
            r["bias"] = f"{L}.exp_probs_b.bias"
        if hc:
            rp = {"top_k": int(c["expert_used_count"]), "score": "sigmoid_stable", "norm": bool(c["expert_weights_norm"]),
                  "scale": float(c["expert_weights_scale"]), "eps": _STABLE_SIGMOID_EPS}
        else:
            gating = {0: "softmax", 1: "softmax", 2: "sigmoid"}.get(c.get("expert_gating_func", 1), "softmax")
            rp = {"top_k": int(c["expert_used_count"]), "score": gating, "norm": bool(c.get("expert_weights_norm", True)),
                  "scale": float(c.get("expert_weights_scale", 1.0))}
        sel = route(b, t, y, rp, r)
        ew = {"gate": f"{L}.ffn_gate_exps.weight", "up": f"{L}.ffn_up_exps.weight", "down": f"{L}.ffn_down_exps.weight"}
        act = f"swiglu_clamp@{clamp}" if clamp else "swiglu"
        if f["latent"]:
            z = b.linear(f"{t}.rdown", y, f"{t}.z", f"{L}.ffn_routed_down.weight")
            lat = experts(b, t, z, sel, ew, int(c["expert_count"]), act, "lat")
            e = b.linear(f"{t}.rup", lat, f"{t}.r", f"{L}.ffn_routed_up.weight")
        else:
            e = b.add(f"{t}.experts", "moe_experts", [y, sel[0], sel[1]], [out], {"act": act, "n_expert": int(c["expert_count"])}, ew)
        if has(f"{L}.ffn_gate_shexp.weight"):
            s = dense(b, f"{t}.shared", y, f"{t}.sh", names(L + ".ffn_{}_shexp.weight"))
            e = b.add(f"{t}.fsum", "add", [e, s], [f"{t}.f" if f["latent"] else f"{t}.fs"])
        o = e
    else:
        o = dense(b, f"{t}.mlp", y, out, names(L + ".ffn_{}.weight"))
    if opt(f"{L}.post_ffw_norm.weight"):
        o = b.norm(f"{t}.pf", o, f"{t}.fpn", f["eps"], f"{L}.post_ffw_norm.weight")
    return o


def _clamp(c: dict, i: int) -> float:
    cl = c.get("swiglu_clamp_exp")
    if isinstance(cl, list) and cl:
        return float(cl[i] if len(cl) > i else cl[-1])
    return float(cl) if cl else 0.0


def _engram(b: GB, c: dict, t: str, L: str, i: int, x: str, hc: int) -> str:
    ple = sorted(c.get("ple.layers", []))
    e, ng, hp = ple.index(i), int(c["ple.ngram_size"]), int(c["ple.heads_per_ngram"])
    nc = (ng - 1) * hp
    b.states[f"ngram{i}"] = {"kind": "ngram", "n": ng, "heads": hp}
    return b.add(f"{t}.engram", "engram", [x, "tokens"], [f"{t}.xe"],
                 {"ngram": ng, "heads": hp, "hc": hc, "head_dim": int(c["embedding_length_per_layer_input"]),
                  "mult": c["ple.layer_multipliers"][e * ng:(e + 1) * ng], "primes": c["ple.head_vocab_sizes"][e * nc:(e + 1) * nc],
                  "offs": c["ple.head_offsets"][e * nc:(e + 1) * nc], "token_map": c["engram.token_map"], "pad_id": int(c["engram.pad_token_id"])},
                 {r: f"{L}.engram_{r}.weight" for r in ("kv", "kv_b", "lookup_norm", "gate", "hc_scale", "pre_gamma")} | {"table": "per_layer_token_embd.weight"},
                 state=f"ngram{i}")


@register("deepseek2", "deepseek3", "glm4moe", "glm4_moe_lite", "hy_v4_flash")
def build_mla_moe(c: dict, tensors=None) -> Graph:
    f = _cfg(c, tensors)
    has, hc, eps = f["has"], f["hc"], f["eps"]
    n = _n_trunk(c)
    heads = c["attention.head_count"]
    heads = heads if isinstance(heads, list) else [heads] * n
    swa, window = f["swa"], int(c.get("attention.sliding_window", 0))
    ple = set(c.get("ple.layers", []))
    b = GB()
    if hc:
        e = b.embed("token_embd.weight", "e")
        x = b.add("streams", "expand_streams", [e], ["x0"], {"hc": hc})
        hcp = {"hc": hc, "eps": eps, "hc_eps": f["hc_eps"], "magnitude": f["mag"]}
    else:
        x = b.embed("token_embd.weight")
    for i in range(n):
        L, t = f"blk.{i}", f"l{i}"
        sw = bool(swa and swa[i])
        win = window if sw else 0
        if i in ple:
            x = _engram(b, c, t, L, i, x, hc)
        if hc:
            post, cur = b.add(f"{t}.hca", "hyper_connection", [x], [f"{t}.post", f"{t}.cur"], hcp,
                              {"fn": f"{L}.hc_attn_fn.weight", "base": f"{L}.hc_attn_base.weight", "scale": f"{L}.hc_attn_scale.weight", "norm": f"{L}.attn_norm.weight"})
        else:
            cur = b.norm(f"{t}.an", x, f"{t}.x", eps, f"{L}.attn_norm.weight")
        kv_spec = {"kind": "kv", "kv_lora": f["kv_lora"], "rope_dim": f["rd"]}
        kv_spec.update({"window": win} if swa is not None else {"glob": True})
        rope_base = float(c["rope.freq_base_swa"]) if sw else f["base"]
        idx = bool(f["idx_types"] and f["idx_types"][i]) and not sw
        o = _mla(b, c, f, t, L, cur, n_head=int(heads[i]), window=win, rope_base=rope_base, kv_state=f"kv{i}", kpool_state=f"kpool{i}", indexer=idx,
                 kv_spec=kv_spec)
        moe = i >= f["dense_n"] and has(f"{L}.ffn_gate_inp.weight")
        if hc:
            s1 = b.add(f"{t}.res1", "hc_residual", [x, post, o], [f"{t}.s1"])
            post2, cur2 = b.add(f"{t}.hcf", "hyper_connection", [s1], [f"{t}.post2", f"{t}.cur2"], hcp,
                                {"fn": f"{L}.hc_ffn_fn.weight", "base": f"{L}.hc_ffn_base.weight", "scale": f"{L}.hc_ffn_scale.weight", "norm": f"{L}.ffn_norm.weight"})
            y = _ffn(b, c, f, t, L, cur2, moe=moe, clamp=_clamp(c, i), out=f"{t}.f")
            x = b.add(f"{t}.res2", "hc_residual", [s1, post2, y], [f"{t}.out"])
        else:
            x = b.add2(f"{t}.res1", x, o, f"{t}.r1")
            y = b.norm(f"{t}.fn", x, f"{t}.y", eps, f"{L}.ffn_norm.weight")
            y = _ffn(b, c, f, t, L, y, moe=moe, clamp=_clamp(c, i), out=f"{t}.ffn")
            x = b.add2(f"{t}.res2", x, y, f"{t}.out")
    if hc:
        h = b.add("head_site", "hyper_head", [x], ["hidden"], {"hc": hc, "eps": eps, "hc_eps": f["hc_eps"]},
                  {"fn": "output_hc_fn.weight", "base": "output_hc_base.weight", "scale": "output_hc_scale.weight", "norm": "output_norm.weight"})
    else:
        h = b.norm("out_norm", x, "hidden", eps, "output_norm.weight")
    b.head(h, "output.weight", int(c.get("vocab_size", 0)))
    return b.graph(c["model_type"], dict(c), inputs_of(c, "tokens", "pos"))


@register_mtp("hy_v4_flash")
def build_mla_moe_mtp(c: dict, tensors=None) -> Graph:
    """the nextn MTP layer graph (`blk.{n}`, n = block_count - nextn_predict_layers): one plain-residual layer of the trunk's MLA / MoE blocks
    (no streams, no window) + `nextn.shared_head_norm`. Inputs (`x` [T, D] post eh_proj, `pos` [T]); output `hidden` [T, D]."""
    f = _cfg(c, tensors)
    has, eps = f["has"], f["eps"]
    n = int(c["block_count"]) - int(c.get("nextn_predict_layers", 1))
    L, t = f"blk.{n}", f"mtp{n}"
    heads = c["attention.head_count"]
    b = GB()
    cur = b.add(f"{t}.anorm", "rmsnorm", ["x"], [f"{t}.cur"], {"eps": eps}, {"weight": f"{L}.attn_norm.weight"})
    kv_spec = {"kind": "kv", "kv_lora": f["kv_lora"], "rope_dim": f["rd"]}
    kv_spec.update({"window": 0} if f["swa"] is not None else {"glob": True})
    o = _mla(b, c, f, t, L, cur, n_head=int(heads[-1] if isinstance(heads, list) else heads), window=0, rope_base=f["base"], kv_state="kv_mtp",
             kpool_state="kpool_mtp", indexer=True, kv_spec=kv_spec)
    s1 = b.add2(f"{t}.res1", "x", o, f"{t}.s1")
    cur2 = b.norm(f"{t}.fnorm", s1, f"{t}.cur2", eps, f"{L}.ffn_norm.weight")
    y = _ffn(b, c, f, t, L, cur2, moe=has(f"{L}.ffn_gate_exps.weight"), clamp=_clamp(c, n), out=f"{t}.f")
    y = b.add2(f"{t}.res2", s1, y, f"{t}.out")
    b.norm(f"{t}.shn", y, "hidden", eps, f"{L}.nextn.shared_head_norm.weight")
    return b.graph(f"{c.get('model_type', 'mla_moe')}_mtp", dict(c), ("x", "pos"), ("hidden",))


# ------------------------------------------------------------------ MLA-DSA + mHC streams (HF checkpoint names)
@register("deepseek_v41", "ds41")
def build_mla_dsa_mhc(c: dict, tensors=None) -> Graph:
    """MLA-DSA attention (attn_mla_dsa: low-rank q, one shared kv head, window ring + compressed pool + indexer, sinks, grouped o_a / o_b) +
    mHC streams (hc_gates sinkhorn, single-pass collapse with the previous site's pre) + optional hashed n-gram engram rows + sqrtsoftplus MoE,
    HF checkpoint names (`layers.{i}.attn.*`, `layers.{i}.engram.*`). The served attention module is rebuilt from the text config
    (`compress_ratios` + layer index) carried by the kv state spec."""
    c = text_config(c)
    has = presence(tensors)
    n = _n_layers(c, tensors or ())
    eps = float(c.get("rms_norm_eps", 1e-6)); hc = int(c.get("hc_mult", 4)); hc_eps = float(c.get("hc_eps", 1e-6))
    iters = int(c.get("hc_sinkhorn_iters", 20)); pre_prev = None        # layer 0 reads the embedding streams with the identity pre
    b = GB()
    e = b.embed("embed.weight", "e")
    x = b.add("streams", "expand_streams", [e], ["x0"], {"hc": hc})
    for i in range(n):
        L, t = f"layers.{i}", f"l{i}"
        table = has(f"{L}.engram.table.weight")
        if not table and i in (c.get("engram_layer_ids") or ()):     # dropping the layer's Engram would load fine and answer worse
            raise GraphError(f"{L}.engram.table.weight: the config names layer {i} in engram_layer_ids but the pack has no table for it (stored as "
                             f"{L}.engram.embed.weight). Converted packs may leave the table shards out: copy them from the original model's "
                             "repository into the pack folder")
        if table:
            b.states[f"ngram{i}"] = {"kind": "ngram"}
            if "engram_layer_ids" in c:                      # the engram config rides on the state spec (row-id function of the backend block)
                b.states[f"ngram{i}"]["engram"] = {"layer_ids": list(c["engram_layer_ids"]), "num_embeddings": list(c["engram_num_embeddings"]), "max_ngram_size": int(c["engram_max_ngram_size"]),
                                                   "vocab_size": int(c["engram_vocab_size"]), "n_heads": int(c["engram_n_heads"]), "head_dim": int(c["engram_head_dim"]),
                                                   "pad_token_id": int(c["engram_pad_token_id"]), "compressed_vocab_size": int(c["engram_compressed_vocab_size"]),
                                                   "image_token_id": int(c.get("image_token_id", 129264))}     # the reference default, as the tower's (vision/halfrope_prep)
            x = b.add(f"{t}.engram", "engram_qk", [x, "tokens"], [f"{t}.xe"], {"layer": i, "eps": eps}, {r: f"{L}.engram.{r}.weight" for r in ("q", "k", "kv", "table")}, state=f"ngram{i}")
        pre_a, post, comb_a = mhc_gates(b, t, L, x, "attn", hc, eps, hc_eps, iters)
        cur = mhc_in(b, t, x, pre_prev, f"{L}.attn_norm.weight", "attn", eps)
        b.states[f"kv{i}"] = {"kind": "kv", "heads": 1}
        if "compress_ratios" in c:                                   # DS4.1: the attention block rebuilds the served module from the text config (+ layer index)
            b.states[f"kv{i}"].update({"layer": i, "mla_dsa": dict(c)})
        w = {"q_a": "q_a.weight", "q_a_norm": "q_a_norm.weight", "q_b": "q_b.weight", "kv": "kv.weight", "kv_a_norm": "kv_a_norm.weight", "sinks": "sinks", "o_a": "o_a.weight", "o_b": "o_b.weight",
             "compressor_kv": "compressor.kv.weight", "compressor_gate": "compressor.gate.weight", "compressor_norm": "compressor.norm.weight",
             "indexer_k": "indexer.k.weight", "indexer_k_norm": "indexer.k_norm.weight", "indexer_proj": "indexer.proj.weight", "indexer_q_b": "indexer.q_b.weight"}
        weights = {r: f"{L}.attn.{nm}" for r, nm in w.items() if not r.startswith(("compressor", "indexer")) or has(f"{L}.attn.{nm}")}
        o = b.add(f"{t}.attn", "attn_mla_dsa", [cur, "pos"], [f"{t}.o"], {"n_head": int(c.get("num_attention_heads", 64)), "head_dim": int(c.get("head_dim", 512)),
                  "rope_dim": int(c.get("qk_rope_head_dim", 64)), "window": int(c.get("sliding_window", 128)), "ratio": int(has(f"{L}.attn.compressor.kv.weight")), "eps": eps},
                  weights, state=f"kv{i}")
        s1 = b.add(f"{t}.res1", "hc_residual", [x, post, o, comb_a], [f"{t}.s1"])
        pre_f, post2, comb_f = mhc_gates(b, t, L, s1, "ffn", hc, eps, hc_eps, iters)
        cur2 = mhc_in(b, t, s1, pre_a, f"{L}.ffn_norm.weight", "ffn", eps)
        f = routed_moe(b, t, L, cur2, c, has, int(c.get("num_experts_per_tok", 6)), "sqrtsoftplus", float(c.get("routed_scaling_factor", 1.0)), True,
                 int(c.get("n_routed_experts", 384)), float(c.get("swiglu_limit", 10.0)))
        x = b.add(f"{t}.res2", "hc_residual", [s1, post2, f, comb_f], [f"{t}.out"])
        pre_prev = pre_f
    x = b.add("head_rows", "row_select", [x, "head_rows"], ["xr"])        # head on the needed rows only (serving: last)
    pre_prev = b.add("head_pre", "row_select", [pre_prev, "head_rows"], ["prer"])   # the collapse weights of those same rows
    x = b.add("hc_final", "hc_collapse", [x, pre_prev], ["xc"], {"hc": hc})       # served: hc_pre(h, last layer's pending ffn pre)
    h = b.norm("hidden", x, "hn", eps, "final_norm.weight")
    b.head(h, "head.weight", int(c.get("vocab_size", 0)))
    return b.graph("deepseek_v41", dict(c), inputs_of(c, "tokens", "pos", "head_rows"))
