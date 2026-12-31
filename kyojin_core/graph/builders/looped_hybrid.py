"""Looped hybrid family (config-driven, catalog blocks only): a looped core (graph/loop.LoopSchedule: shared-weight passes,
cross-pass depth-mix messages, loop_control gates) + block depth attention residual + short convs + relative-bias GQA with a
sink logit (sliding / global layers) + sigmoid-router MoE. Optional LoopCD-Hidden (graph/loop.py, default OFF).
Config keys = the GGUF metadata keys without the arch prefix (see graph.config.from_gguf_meta) or an HF config.json with a
`loop_config` (normalized by _norm_hf_looped). The model types served by this family are mapped in builders/__init__.py."""
from __future__ import annotations

from . import register
from ..loop import LoopSchedule, loop_options
from .blocks import GB, presence
from ..spec import Graph


def _scalar(v):
    return v[0] if isinstance(v, (list, tuple)) else v


def _norm_hf_looped(raw: dict) -> dict:
    """Normalize an HF looped-hybrid config.json (top level or `text_config`, `loop_config`) into builder keys."""
    tc = {k: v for k, v in raw.items() if k != "text_config"}
    if isinstance(raw.get("text_config"), dict):
        tc.update(raw["text_config"])
    n_phys = int(tc["num_hidden_layers"])
    lc = tc.get("loop_config") or {}
    cs = int(lc.get("core_start", 0))
    ce = int(lc.get("core_end", 0))
    n_loops = int(lc.get("num_passes", 1))
    sched = LoopSchedule(n_phys, cs, ce, n_loops)
    n_app = sched.n_app
    local_ids = set(int(i) for i in (tc.get("local_layer_ids") or ()))
    pattern = [(sched.phys(il) in local_ids) for il in range(n_app)]
    return {
        "model_type": tc.get("model_type", raw.get("model_type", "looped_hybrid")),
        "_hf": True,
        "block_count": n_app,
        "num_loops": n_loops,
        "loop.core_start": cs,
        "loop.core_end": ce,
        "embedding_length": int(tc["hidden_size"]),
        "attention.layer_norm_rms_epsilon": float(tc.get("rms_norm_eps", 1e-6)),
        "attention.head_count": int(tc["num_attention_heads"]),
        "attention.head_count_kv": int(tc["num_key_value_heads"]),
        "attention.key_length": int(tc["head_dim"]),
        "attention.sliding_window": int(tc.get("sliding_window_size", 1024)),
        "attention.sliding_window_pattern": pattern,
        "shortconv.l_cache": int(tc.get("sconv_kernel_size", 4)),
        "attn_res.block_size": int(tc.get("n_layers_per_attn_res_block", 6)),
        "attention.qk_clip": float(tc.get("qk_l2_clip_threshold", 22.627416997969522)),
        "attention.relative_clip": float(tc.get("rel_l2_clip_threshold", 8.0)),
        "attention.relative_length": int(tc.get("d_rel", 16)),
        "attention.relative_extent": int(tc.get("rel_extent", 1024)),
        "attention.log_scale_alpha": float(tc.get("log_scaling_alpha", 0.1)),
        "attention.log_scale_floor": float(tc.get("log_scaling_n_floor", 8192)),
        "vocab_size": int(tc["vocab_size"]),
        "vocab_size_unpadded": int(tc.get("unpadded_vocab_size", tc["vocab_size"])),
        "final_logit_softcapping": float(tc.get("final_logit_softcapping", 0.0)),
        "expert_count": int(tc["n_routed_experts"]),
        "expert_used_count": int(tc["num_experts_per_tok"]),
        "expert_weights_scale": float(tc.get("route_scale", 1.0)),
        "activation.situ_beta": float(tc.get("mlp_gate_softcap", 4.0)),
        "activation.situ_linear_beta": float(tc.get("mlp_up_softcap", 25.0)),
    }


@register("looped_hybrid")
def build_looped_hybrid(c: dict, tensors=None) -> Graph:
    is_hf = ("hidden_size" in c or "text_config" in c) and "block_count" not in c
    if is_hf:
        c = _norm_hf_looped(c)
    has = presence(tensors)
    sched = LoopSchedule.from_applied(int(c["block_count"]), int(c.get("loop.core_start", 0)), int(c.get("loop.core_end", 0)),
                                      int(c.get("num_loops", 1)))
    pattern = [bool(x) for x in c["attention.sliding_window_pattern"]]
    assert len(pattern) == sched.n_app
    passes, cd_omega = loop_options(c)
    if passes and sched.n_core and passes != sched.passes:          # run fewer / more core passes than trained (LoopCD gate)
        new = sched.with_passes(passes)
        pattern, sched = sched.relayout(pattern, new), new
    n_app, cs, ce, n_core = sched.n_app, sched.core_start, sched.core_end, sched.n_core
    cd_on = cd_omega != 0.0 and n_core > 0
    D = int(c["embedding_length"]); eps = float(c["attention.layer_norm_rms_epsilon"])
    nh, nkv = _scalar(c["attention.head_count"]), _scalar(c["attention.head_count_kv"])
    hd = int(c["attention.key_length"]); kvd = nkv * hd
    window = int(c["attention.sliding_window"])
    n_conv = int(c["shortconv.l_cache"]); blk = int(c["attn_res.block_size"])
    qk_clip, rel_clip = float(c["attention.qk_clip"]), float(c["attention.relative_clip"])
    n_rel, ext = int(c["attention.relative_length"]), int(c["attention.relative_extent"])
    vocab = int(c.get("vocab_size_unpadded", c["vocab_size"]))
    n_chan = 2 * kvd + 2 * D

    def _w(gguf_name: str, canon_name: str) -> str:
        return canon_name if is_hf else gguf_name

    b = GB()
    add, states = b.add, b.states

    cur = "emb"
    add("embed", "embed", ["tokens"], [cur], {"norm_eps": eps},
        {"table": _w("token_embd.weight", "embed.weight"), "norm": _w("token_embd_norm.weight", "embed_norm.weight")})
    blocks, prelude_blocks, prelude_cur, bank, bank_last, h_first = [], None, None, [], None, None
    for il in range(n_app):
        ip = sched.phys(il); L = f"blk.{ip}"; C = f"layers.{ip}"; swa = pattern[il]; t = f"a{il}"
        msgs = [None] * 4
        if n_core and cs <= ip < ce:
            pss = (il - cs) // n_core
            if ip == cs:
                if pss == 0:
                    prelude_blocks, prelude_cur = list(blocks), cur
                else:
                    bank, bank_last = blocks[len(prelude_blocks) + 1:], cur
                    blocks, cur = list(prelude_blocks), prelude_cur
            if pss > 0:
                row = 2 * (ip - cs)
                ma = add(f"{t}.msg_a", "depth_mix", bank + [bank_last], [f"{t}.ma0", f"{t}.ma1"],
                         {"n_query": 2, "eps": 1e-6, "rows": (row, row + 2)},
                         {"query": _w("loop_res_query.weight", "loop.cross_pass_query")}, app=il)
                mk = add(f"{t}.msg_kv", "depth_mix", bank + [bank_last], [f"{t}.mk0", f"{t}.mk1"],
                         {"n_query": 2, "eps": 1e-6, "rows": (row, row + 2)},
                         {"query": _w("loop_kv_res_query.weight", "loop.cross_pass_kv_query")}, app=il)
                msgs = [ma[0], mk[0], mk[1], ma[1]]                     # q(attn), k, v, mlp
        states[f"conv{il}"] = {"kind": "conv", "channels": n_chan, "k": n_conv}
        states[f"kv{il}"] = {"kind": "kv", "n_kv": nkv, "head_dim": hd, "window": window if swa else 0, "glob": not swa, "bias_sink": True}
        inp_sa = cur
        inputs = [cur, cur, cur]
        aq_name = _w(f"{L}.attn_res_query.weight", f"{C}.depth.attn_query")
        if ip > 0 and has(aq_name):
            nq = 1 if swa else 3
            outs = add(f"{t}.mix", "depth_mix", blocks + [cur], [f"{t}.m{j}" for j in range(nq)], {"n_query": nq, "eps": 1e-6},
                       {"query": aq_name}, app=il)
            outs = [outs] if nq == 1 else outs
            inputs = [outs[0 if swa else j] for j in range(3)]
        if msgs[0] is not None:
            for j, nm in enumerate(("attn", "k", "v")):
                inputs[j] = add(f"{t}.ctl{j}", "loop_control", [inputs[j], msgs[j]], [f"{t}.c{j}"], {"eps": 1e-6},
                                {r: _w(f"{L}.loop_{nm}_{r}.weight", f"{C}.loop.{nm}.{r}.weight") for r in ("down", "gain", "forget")}, app=il)
        if swa:
            nw = {"weight": _w(f"{L}.attn_norm.weight", f"{C}.attn_norm.weight")}
            if msgs[0] is not None:
                inputs = [add(f"{t}.n{j}", "rmsnorm", [inputs[j]], [f"{t}.x{j}"], {"eps": eps}, nw, app=il) for j in range(3)]
            else:
                x = add(f"{t}.n0", "rmsnorm", [inputs[0]], [f"{t}.x0"], {"eps": eps}, nw, app=il)
                inputs = [x, x, x]
        else:
            inputs = [add(f"{t}.n{j}", "rmsnorm", [inputs[j]], [f"{t}.x{j}"], {"eps": eps},
                          {"weight": _w(f"{L}.attn_{c_}_inp_norm.weight", f"{C}.attn.{c_}_input_norm.weight")}, app=il)
                      for j, c_ in enumerate("qkv")]
        xq, xk, xv = inputs
        lin = lambda nm, x, wg, wc: add(f"{t}.{nm}", "linear", [x], [f"{t}.{nm}"], {}, {"weight": _w(f"{L}.{wg}.weight", f"{C}.{wc}.weight")}, app=il)
        Q = lin("q", xq, "attn_q", "attn.q")
        Kp = lin("k", xk, "attn_k", "attn.k")
        Vp = lin("v", xv, "attn_v", "attn.v")
        R = lin("r", xq, "attn_rel", "attn.rel")
        dk = dv = None
        if not swa:
            dk = lin("dk", xk, "attn_k_conv_proj", "attn.k_conv.proj")
            dv = lin("dv", xv, "attn_v_conv_proj", "attn.v_conv.proj")
        kc = add(f"{t}.kconv", "short_conv", [Kp] + ([dk] if dk else []), [f"{t}.kc"], {"k": n_conv, "channels": kvd, "dynamic": not swa, "off": 0, "heads": nkv},
                 {"taps": _w(f"{L}.attn_k_conv.weight", f"{C}.attn.k_conv.weight")}, state=f"conv{il}", app=il)
        vc = add(f"{t}.vconv", "short_conv", [Vp] + ([dv] if dv else []), [f"{t}.vc"], {"k": n_conv, "channels": kvd, "dynamic": not swa, "off": kvd, "heads": nkv},
                 {"taps": _w(f"{L}.attn_v_conv.weight", f"{C}.attn.v_conv.weight")}, state=f"conv{il}", app=il)
        Qn = add(f"{t}.qn", "head_norm_clip", [Q], [f"{t}.Qn"], {"heads": nh, "dim": hd, "mode": "scale_l2clip", "clip": qk_clip},
                 {"scale": _w(f"{L}.attn_q_clip.weight", f"{C}.attn.q_clip.scale")}, app=il)
        Kn = add(f"{t}.kn", "head_norm_clip", [kc], [f"{t}.Kn"], {"heads": nkv, "dim": hd, "mode": "l2clip", "clip": qk_clip}, app=il)
        Vn = add(f"{t}.vn", "head_norm_clip", [vc], [f"{t}.Vn"], {"heads": nkv, "dim": hd, "mode": "rms", "clip": eps}, app=il)
        Rn = add(f"{t}.rn", "head_norm_clip", [R], [f"{t}.Rn"], {"heads": nh, "dim": n_rel, "mode": "scale_l2clip", "clip": rel_clip},
                 {"scale": _w(f"{L}.attn_rel_clip.weight", f"{C}.attn.rel_clip.scale")}, app=il)
        if not swa:
            pa = {"alpha": float(c["attention.log_scale_alpha"]), "floor": float(c["attention.log_scale_floor"])}
            Qn = add(f"{t}.qtau", "pos_scale", [Qn, "pos"], [f"{t}.Qt"], pa, app=il)
            Rn = add(f"{t}.rtau", "pos_scale", [Rn, "pos"], [f"{t}.Rt"], pa, app=il)
        layer_ext = window if (swa and window) else ext
        tab = add(f"{t}.tab", "rel_bias_table", [Rn], [f"{t}.tab"], {"extent": layer_ext},
                  {"table": _w(f"{L}.attn_rel_bias.weight", f"{C}.attn.rel_bias.weight")}, app=il)
        sinks = lin("sink", xq, "attn_sink_proj", "attn.sink_proj")
        o = add(f"{t}.attn", "attn_gqa_bias_sink", [Qn, Kn, Vn, tab, sinks, "pos"], [f"{t}.o"],
                {"n_head": nh, "n_kv": nkv, "head_dim": hd, "glob": not swa, "window": window if swa else 0, "ext": layer_ext}, state=f"kv{il}", app=il)
        g = lin("gate", xq, "attn_gate", "attn.gate")
        o = add(f"{t}.sg", "sigmoid_gate", [o, g], [f"{t}.og"], app=il)
        o = lin("o", o, "attn_output", "attn.o")
        cur = add(f"{t}.postconv", "short_conv", [o], [f"{t}.attn_out"], {"k": n_conv, "channels": D, "dynamic": False, "off": 2 * kvd, "heads": 1},
                  {"taps": _w(f"{L}.attn_post_conv.weight", f"{C}.attn.post_conv.weight")}, state=f"conv{il}", app=il)
        if ip % blk == 0:
            blocks.append(inp_sa)
        else:
            cur = add(f"{t}.res1", "add", [inp_sa, cur], [f"{t}.r1"], app=il)
        ffn_inp = cur
        cur = add(f"{t}.fmix", "depth_mix", blocks + [cur], [f"{t}.fm"], {"n_query": 1, "eps": 1e-6},
                  {"query": _w(f"{L}.ffn_res_query.weight", f"{C}.depth.ffn_query")}, app=il)
        if msgs[3] is not None:
            cur = add(f"{t}.fctl", "loop_control", [cur, msgs[3]], [f"{t}.fc"], {"eps": 1e-6},
                      {r: _w(f"{L}.loop_mlp_{r}.weight", f"{C}.loop.mlp.{r}.weight") for r in ("down", "gain", "forget")}, app=il)
        cur = add(f"{t}.fnorm", "rmsnorm", [cur], [f"{t}.fn"], {"eps": eps},
                  {"weight": _w(f"{L}.ffn_norm.weight", f"{C}.ffn_norm.weight")}, app=il)
        rb_name = _w(f"{L}.exp_probs_b.bias", f"{C}.moe.router.bias")
        rtr_w = {"router": _w(f"{L}.ffn_gate_inp.weight", f"{C}.moe.router.weight")}
        if has(rb_name):
            rtr_w["bias"] = rb_name
        sel = add(f"{t}.route", "moe_route", [cur], [f"{t}.sel", f"{t}.wts"],
                  {"top_k": int(c["expert_used_count"]), "score": "sigmoid", "norm": True, "scale": float(c.get("expert_weights_scale", 1.0)), "eps": 1e-20},
                  rtr_w, app=il)
        gu = _w(f"{L}.ffn_gate_up_exps.weight", f"{C}.moe.experts.gate_up.weight")
        dn = _w(f"{L}.ffn_down_exps.weight", f"{C}.moe.experts.down.weight")
        wts = {"gate_up": gu, "down": dn}
        for role, nm in (("gate_up_scale", gu[:-6] + "scale"), ("down_scale", dn[:-6] + "scale")):
            if has(nm):
                wts[role] = nm
        cur = add(f"{t}.experts", "moe_experts", [cur, sel[0], sel[1]], [f"{t}.ffn"],
                  {"act": "situ", "n_expert": int(c["expert_count"]), "beta": float(c["activation.situ_beta"]), "linear_beta": float(c["activation.situ_linear_beta"])}, wts, app=il)
        cur = add(f"{t}.fpost", "short_conv", [cur], [f"{t}.ffn_out"], {"k": n_conv, "channels": D, "dynamic": False, "off": 2 * kvd + D, "heads": 1},
                  {"taps": _w(f"{L}.ffn_post_conv.weight", f"{C}.ffn.post_conv.weight")}, state=f"conv{il}", app=il)
        cur = add(f"{t}.res2", "add", [ffn_inp, cur], [f"{t}.out"], app=il)
        if cd_on and il == cs + n_core - 1:
            h_first = cur                                               # h_1: the hidden state after the first core pass
        if cd_on and il == sched.core_exit - 1 and sched.passes > 1:   # LoopCD-Hidden before the coda layers
            cur = add(f"{t}.loopcd", "loop_extrapolate", [cur, h_first], [f"{t}.lcd"], {"omega": cd_omega}, app=il)
    cur = add("out_mix", "depth_mix", blocks + [cur], ["out_m"], {"n_query": 1, "eps": 1e-6},
              {"query": _w("output_res_query.weight", "depth.output_query")})
    cur = add("out_norm", "rmsnorm", [cur], ["hidden"], {"eps": eps},
              {"weight": _w("output_norm.weight", "final_norm.weight")})
    add("head", "lm_head", [cur], ["logits"], {"vocab": vocab, "softcap": float(c.get("final_logit_softcapping", 0.0))},
        {"weight": _w("output.weight", "head.weight")})
    return b.graph(str(c.get("model_type", "looped_hybrid")), dict(c), ("tokens", "pos"))
