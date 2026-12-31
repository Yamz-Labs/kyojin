"""Multi-stream hybrid attention + latent-MoE family (builder name `hc_hybrid`), from catalog blocks only, driven by the config and the family's
strict schema (graph/config_strict.py; data in weights/tables/<family>.json "config", whose "builder" names this module: no model name here).
Per layer: mHC (`hc_mult` streams, 2-pass: gates from the stream, collapse -> norm -> sublayer -> hc_residual); the layer kind comes from
`compress_ratios[i]`: > 0 -> SWA-pool attention (window + gated pool of one row per `ratio` tokens + sink, grouped low-rank o), -2 -> MLA
(latent kv, k_b / v_b, sink); both with VHA post-mix + sigmoid output gate. FFN: dense MLP for the first `first_k_dense_replace` layers, then
latent MoE (multi-router top-k) + shared MLP. Head = hyper_head -> lm_head (-> logit multimax when config multimax == "lm_head").
Schema constants (`const`): hc_post_mult, eps_mode, n_routers, round_sigmoid, multimax_fp32. Canonical weight names: the family table.
The DSA indexer is NOT in the graph (top-k `index_topk` selects every key while the context <= index_topk; the backend / driver asserts that bound).
`build_block_draft` = the block-draft head (`mtp.{i}` stages + `dspark.*`) from the same blocks."""
from __future__ import annotations

from . import register_draft, register_family
from ..config_strict import consts, map_config
from .blocks import GB, names, route
from ..spec import Graph


def _hc(b, t, L, x, site, norm_w, a):
    pre, post, comb = b.add(f"{t}.g{site}", "hc_gates", [x], [f"{t}.pre_{site}", f"{t}.post_{site}", f"{t}.comb_{site}"],
                            {"hc": a["hc"], "eps": a["eps"], "hc_eps": a["hc_eps"], "magnitude": a["hc_post_mult"], "iters": a["iters"], "eps_mode": a["eps_mode"]},
                            {"fn": f"{L}.hc.{site}.fn", "base": f"{L}.hc.{site}.base", "scale": f"{L}.hc.{site}.scale"})
    c = b.add(f"{t}.c{site}", "hc_collapse", [x, pre], [f"{t}.col_{site}"], {"hc": a["hc"]})
    n = b.norm(f"{t}.n{site}", c, f"{t}.nin_{site}", a["eps"], f"{L}.{norm_w}.weight")
    return post, comb, n


def _swa_pool(b, t, L, n, a, i):
    H, hd, rd, eps = a["n_head"], a["head_dim"], a["rope_dim"], a["eps"]
    rp = {"n_head": H, "head_dim": hd, "rope_dim": rd, "base": a["swa_base"], "yarn": a["yarn"], "eps": eps}
    qa = b.linear(f"{t}.qa", n, f"{t}.qa", f"{L}.attn.q_a.weight")
    qn = b.norm(f"{t}.qan", qa, f"{t}.qan", eps, f"{L}.attn.q_a_norm.weight")
    qh = b.linear(f"{t}.qb", qn, f"{t}.qh", f"{L}.attn.q_b.weight")
    gt = b.linear(f"{t}.gate", qn, f"{t}.gt", f"{L}.attn.gate.weight")
    q = b.add(f"{t}.qrope", "rope_head_norm", [qh, "pos"], [f"{t}.q"], dict(rp, norm=True))
    kv = b.linear(f"{t}.kv", n, f"{t}.kv", f"{L}.attn.kv.weight")
    kv = b.norm(f"{t}.kvn", kv, f"{t}.kvn", eps, f"{L}.attn.kv_norm.weight")
    kv = b.add(f"{t}.kvrope", "rope_head_norm", [kv, "pos"], [f"{t}.kvr"], dict(rp, n_head=1, norm=False))
    b.states[f"kv{i}"] = {"kind": "swa_pool", "swa_pool": {"window": a["window"], "head_dim": hd, "ratio": a["ratio"]}}
    w = {"sinks": f"{L}.attn.sinks"}
    if a["ratio"]:
        w.update(ckv=f"{L}.attn.ckv", cgate=f"{L}.attn.cgate", cape=f"{L}.attn.cape", cnorm=f"{L}.attn.cnorm")
    o = b.add(f"{t}.attn", "attn_swa_pool", [q, kv, n, "pos"], [f"{t}.a"], {"n_head": H, "head_dim": hd, "rope_dim": rd, "window": a["window"], "ratio": a["ratio"],
              "eps": eps, "base": a["swa_base"], "yarn": a["yarn"]}, w, state=f"kv{i}")
    o = b.add(f"{t}.vha", "vha_postmix", [o], [f"{t}.vm"], {"n_head": H}, {"U": f"{L}.attn.vha_U", "V": f"{L}.attn.vha_V"})
    o = b.add(f"{t}.inv", "rope_head_norm", [o, "pos"], [f"{t}.ai"], dict(rp, norm=False, inverse=True))
    o = b.add(f"{t}.oa", "group_linear", [o], [f"{t}.oa"], {"groups": a["o_groups"]}, {"weight": f"{L}.attn.o_a.weight"})
    o = b.add(f"{t}.sg", "sigmoid_gate", [o, gt], [f"{t}.og"], {"round_sigmoid": a["round_sigmoid"]})
    return b.linear(f"{t}.ob", o, f"{t}.op", f"{L}.attn.o_b.weight")


def _mla(b, t, L, n, a, i):
    H, eps, R, P = a["mla_heads"], a["eps"], a["kv_lora"], a["mla_rope"]
    hd, vd = a["mla_nope"] + P, a["mla_v"]
    qa = b.linear(f"{t}.qa", n, f"{t}.qa", f"{L}.attn.q_a.weight")
    qn = b.norm(f"{t}.qan", qa, f"{t}.qan", eps, f"{L}.attn.q_a_norm.weight")
    qh = b.linear(f"{t}.qb", qn, f"{t}.qh", f"{L}.attn.q_b.weight")
    gt = b.linear(f"{t}.gate", qn, f"{t}.gt", f"{L}.attn.gate.weight")
    q = b.add(f"{t}.qrope", "rope_heads", [qh, "pos"], [f"{t}.q"], {"dims": P, "base": a["mla_base"], "head_dim": hd, "mode": "norm"})
    kva = b.linear(f"{t}.kva", n, f"{t}.kva", f"{L}.attn.kv_a.weight")
    kva = b.norm(f"{t}.kvn", kva, f"{t}.kvn", eps, f"{L}.attn.kv_a_norm.weight", split=R)
    b.states[f"kv{i}"] = {"kind": "kv", "kv_lora": R}
    o = b.add(f"{t}.attn", "attn_mla", [q, kva, "pos"], [f"{t}.a"], {"n_head": H, "kv_lora": R, "rope_dim": P, "window": 0, "masked": False, "hd": hd, "vd": vd,
              "rope_base": a["mla_base"]}, {"k_b": f"{L}.attn.k_b", "v_b": f"{L}.attn.v_b", "sinks": f"{L}.attn.sinks"}, state=f"kv{i}")
    o = b.add(f"{t}.vha", "vha_postmix", [o], [f"{t}.vm"], {"n_head": H}, {"U": f"{L}.attn.vha_U", "V": f"{L}.attn.vha_V"})
    o = b.add(f"{t}.sg", "sigmoid_gate", [o, gt], [f"{t}.og"], {"round_sigmoid": a["round_sigmoid"]})
    return b.linear(f"{t}.o", o, f"{t}.op", f"{L}.attn.o.weight")


def _mlp_params(c):
    return {"act": c["hidden_act"], "beta": float(c["activation_situ_beta"]), "linear_beta": float(c["activation_situ_linear_beta"])}


def _moe(b, t, L, n, c, a):
    mp = _mlp_params(c)
    sel, w = route(b, t, n, {"top_k": int(c["num_experts_per_tok"]), "score": c["scoring_func"], "norm": bool(c["norm_topk_prob"]), "n_routers": a["n_routers"]},
                   {r: f"{L}.moe.{r}" for r in ("router", "bias", "scale")})
    r = b.add(f"{t}.moe", "moe_latent", [n, sel, w], [f"{t}.routed"], {"act": mp["act"], "n_expert": int(c["n_routed_experts"]), "beta": mp["beta"],
              "linear_beta": mp["linear_beta"], "latent_eps": float(c["rms_norm_eps"])},
              {"latent_in": f"{L}.moe.fc1", "latent_out": f"{L}.moe.fc2", "gate": f"{L}.moe.experts.gate.weight", "up": f"{L}.moe.experts.up.weight",
               "down": f"{L}.moe.experts.down.weight", "latent_norm": f"{L}.moe.latent_norm.weight"})
    s = b.add(f"{t}.shared", "dense_mlp", [n], [f"{t}.sh"], mp, names(L + ".moe.shared.{}"))
    return b.add2(f"{t}.ffn", r, s, f"{t}.f")


def _attrs(c: dict, swa_base: float, yarn) -> dict:
    """the config read once into the builder's attribute dict (+ the schema constants)"""
    k = consts(c)
    return {"n_head": int(c["num_attention_heads"]), "head_dim": int(c["head_dim"]), "rope_dim": int(c["qk_rope_head_dim"]), "eps": float(c["rms_norm_eps"]),
            "hc_eps": float(c["hc_eps"]), "hc": int(c["hc_mult"]), "iters": int(c["hc_sinkhorn_iters"]), "swa_base": swa_base, "yarn": yarn,
            "window": int(c["sliding_window"]), "o_groups": int(c["o_groups"]), "mla_heads": int(c["hybrid_mla_num_attention_heads"]),
            "kv_lora": int(c["hybrid_mla_kv_lora_rank"]), "mla_rope": int(c["hybrid_mla_qk_rope_head_dim"]), "mla_nope": int(c["hybrid_mla_qk_nope_head_dim"]),
            "mla_v": int(c["hybrid_mla_v_head_dim"]), "mla_base": float(c["rope_theta"]), "hc_post_mult": float(k["hc_post_mult"]), "eps_mode": k["eps_mode"],
            "n_routers": int(k["n_routers"]), "round_sigmoid": bool(k["round_sigmoid"]), "multimax_fp32": bool(k["multimax_fp32"])}


def _yarn(c):
    rs = c["rope_scaling"]
    return {"factor": float(rs["factor"]), "orig": int(rs["original_max_position_embeddings"]), "beta_fast": float(rs["beta_fast"]), "beta_slow": float(rs["beta_slow"])}


def _head(b, x, a, pre):
    return b.add("hc_head", "hyper_head", [x], ["hn"], {"hc": a["hc"], "eps": a["eps"], "hc_eps": a["hc_eps"], "eps_mode": a["eps_mode"]},
                 {"fn": f"{pre}head_hc.fn", "base": f"{pre}head_hc.base", "scale": f"{pre}head_hc.scale", "norm": f"{pre}{'norm' if pre else 'final_norm'}.weight"})


@register_family("hc_hybrid")
def build_hc_hybrid(c: dict, tensors=None) -> Graph:
    map_config(c)                                             # strict: unknown / blocked keys raise
    n = int(c["num_hidden_layers"])
    a = _attrs(c, float(c["compress_rope_theta"]), _yarn(c))
    ratios = c["compress_ratios"]
    b = GB()
    e = b.embed("embed.weight", "e")
    x = b.add("streams", "expand_streams", [e], ["x0"], {"hc": a["hc"]})
    for i in range(n):
        L, t = f"layers.{i}", f"l{i}"
        post, comb, nin = _hc(b, t, L, x, "attn", "input_norm", a)
        o = _mla(b, t, L, nin, a, i) if ratios[i] == -2 else _swa_pool(b, t, L, nin, dict(a, ratio=int(ratios[i])), i)
        s1 = b.add(f"{t}.res1", "hc_residual", [x, post, o, comb], [f"{t}.s1"])
        post, comb, nin = _hc(b, t, L, s1, "ffn", "post_norm", a)
        if i < int(c["first_k_dense_replace"]):
            f = b.add(f"{t}.mlp", "dense_mlp", [nin], [f"{t}.f"], _mlp_params(c), names(L + ".mlp.{}.weight"))
        else:
            f = _moe(b, t, L, nin, c, a)
        x = b.add(f"{t}.res2", "hc_residual", [s1, post, f, comb], [f"{t}.out"])
    x = b.add("head_rows", "row_select", [x, "head_rows"], ["xr"])
    h = _head(b, x, a, "")
    out = "logits0" if c.get("multimax") == "lm_head" else "logits"
    lg = b.head(h, "head.weight", int(c["vocab_size"]), out=out)
    if out == "logits0":
        b.add("multimax", "logit_multimax", [lg], ["logits"], {"fp32": a["multimax_fp32"]}, {"ranges": "multimax.ranges", "ts": "multimax.ts"})
    return b.graph(str(c["model_type"]), dict(c), ("tokens", "pos", "head_rows"), ("logits",))


@register_draft("hc_hybrid")
def build_block_draft(c: dict, rope: str = "yarn") -> tuple:
    """Block-draft head (model.mtp.*) from the SAME blocks as the target: `n_stage` SWA-only mHC stages (SWA-pool attention with ratio 0: window + sink, no
    pool; stage weights mtp.{i}, states kv{n_layer + i}) + the target's embed / lm_head. rope = 'plain' (rope_theta, no YaRN) | 'yarn' (compress_rope_theta + YaRN).
    Returns (ctx_graph, draft_graph): ctx_graph (hid [Tc, n_feat*D], pos) writes the per-stage context KV rows (main_proj -> main_norm -> stage kv -> kv_norm
    -> rope) into the stage window states kv{n_layer + i}; draft_graph (tokens [T], pos) = embed -> streams -> stages -> hyper head -> norm -> lm_head (no
    multimax) = base logits [T, V]. The two graphs share states by name (give the executors the same state dict)."""
    map_config(c)
    n = int(c["num_hidden_layers"])
    base = float(c["rope_theta"]) if rope == "plain" else float(c["compress_rope_theta"])
    a = dict(_attrs(c, base, None if rope == "plain" else _yarn(c)), ratio=0)
    n_stage = int(c.get("dspark_num_stages", 3))
    mt = str(c["model_type"])
    # context graph
    b = GB()
    m = b.add("mp", "linear", ["hid"], ["mp"], {}, {"weight": "dspark.main_proj.weight"})
    m = b.add("mn", "rmsnorm", [m], ["mx"], {"eps": a["eps"]}, {"weight": "dspark.main_norm.weight"})
    outs = []
    for i in range(n_stage):
        L, t = f"mtp.{i}", f"s{i}"
        k = b.linear(f"{t}.ckv", m, f"{t}.ck", f"{L}.attn.kv.weight")
        k = b.norm(f"{t}.ckn", k, f"{t}.ckn", a["eps"], f"{L}.attn.kv_norm.weight")
        k = b.add(f"{t}.ckr", "rope_head_norm", [k, "pos"], [f"{t}.ckr"], {"n_head": 1, "head_dim": a["head_dim"], "rope_dim": a["rope_dim"], "base": base,
                  "yarn": a["yarn"], "eps": a["eps"], "norm": False})
        b.states[f"kv{n + i}"] = {"kind": "swa_pool", "swa_pool": {"window": a["window"], "head_dim": a["head_dim"], "ratio": 0}}
        outs.append(b.add(f"{t}.cap", "swa_kv_append", [k, "pos"], [f"{t}.ca"], {"window": a["window"], "head_dim": a["head_dim"]}, state=f"kv{n + i}"))
    ctx = b.graph(f"{mt}.draft_ctx", dict(c), ("hid", "pos"), tuple(outs))
    # draft graph
    b = GB()
    e = b.embed("embed.weight", "e")
    x = b.add("streams", "expand_streams", [e], ["x0"], {"hc": a["hc"]})
    for i in range(n_stage):
        L, t = f"mtp.{i}", f"s{i}"
        post, comb, nin = _hc(b, t, L, x, "attn", "input_norm", a)
        o = _swa_pool(b, t, L, nin, a, n + i)
        s1 = b.add(f"{t}.res1", "hc_residual", [x, post, o, comb], [f"{t}.s1"])
        post, comb, nin = _hc(b, t, L, s1, "ffn", "post_norm", a)
        f = _moe(b, t, L, nin, c, a)
        x = b.add(f"{t}.res2", "hc_residual", [s1, post, f, comb], [f"{t}.out"])
    h = _head(b, x, a, "dspark.")
    b.head(h, "head.weight", int(c["vocab_size"]))
    draft = b.graph(f"{mt}.draft", dict(c), ("tokens", "pos"), ("logits", "hn"))
    return ctx, draft
