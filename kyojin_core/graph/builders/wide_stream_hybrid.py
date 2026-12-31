"""Builder of the Mistral 5 hybrid family (model_type `mistral_large5`: NemoChonk Nano 95B-A7B / Flash 422B-A24B, Mistral-native consolidated
checkpoint + params.json), from catalog blocks only. Reference: the vLLM fork mistral/Mistral5-NemoChonk-Preview, vllm/models/mistral/mistral_large5.

Trunk: `hybrid_layer_pattern` = one char per sublayer: M gated DeltaProduct mixer, * NoPE MQA attention, E latent shortcut MoE, - dense FFN; a block =
a mixer + the FFN char that follows it (if any). Residual = `num_residuals` wide streams (stream_read / stream_write, static sigmoid gates), started
as copies of the embedding. Per block: the mixer reads the block-input streams (attention_connection + attention_norm); a MoE block also reads its
routed "shortcut" input there (shortcut_moe_reader + shortcut_moe_pre_norm), before the mixer writes. The FFN reads after the mixer write
(ffn_connection + ffn_norm): shared expert / dense FFN on it, routed experts on the shortcut; routed + shared is written once.
Checkpoint names: a mixer and its MoE live under layers.{mixer sublayer}; a dense FFN under layers.{its own sublayer} (ffn.ffn.w1 / w2).
Canonical derived names: layers.{L}.gdn.qkv.weight / layers.{L}.gdn.conv.weight (q | k | v rows, weights/tables/mistral_large5.json concat);
expert stacks layers.{L}.experts.{up,down}.weight ([E, N, K], w1 / w2).
Not in the graph: the DSA indexer (top-k `dsa.topk` keys: exact while the context <= topk, the driver bounds it), MTP, vision.
Precision: BF16 weights as stored (the reference re-quantises activations to MXFP8 for the BLOCK-quantised projections; this graph does not)."""
from __future__ import annotations

from . import register, register_mtp
from ...weights.params_json import from_hf, is_hf_hybrid, mtp_section
from ..spec import Graph, GraphError
from .blocks import GB, dense, gqa, route


def blocks_of(pattern: str):
    """[(mixer kind, mixer sublayer, ffn kind | None, ffn sublayer | None)] of a hybrid_layer_pattern"""
    out, i = [], 0
    while i < len(pattern):
        m = pattern[i]
        if m not in "M*":
            raise GraphError(f"hybrid_layer_pattern: sublayer {i} {m!r} is not a mixer (M | *)")
        if i + 1 < len(pattern) and pattern[i + 1] in "E-":
            out.append((m, i, pattern[i + 1], i + 1))
            i += 2
        else:
            out.append((m, i, None, None))
            i += 1
    return out


def _params(c: dict) -> dict:
    """the params.json spelling of `c` (an HF config.json of the hybrid is translated)"""
    return c if "dim" in c or not is_hf_hybrid(c) else from_hf(c)


def dims(c: dict) -> dict:
    g, moe, res = c["gdp"], c["moe"], c["residual"]["wide_residual"]
    if str(c.get("nope", "nope")) != "nope":
        raise GraphError("mistral_large5: only NoPE attention is described")
    decay, space = g.get("decay") or {}, moe.get("router_bias_space", "score")
    if g.get("output_gate", "mamba2") != "mamba2" or decay.get("activation", "softplus") != "softplus":
        raise GraphError(f"mistral_large5: gdp gate {g.get('output_gate')} / decay {decay.get('activation')} not described")
    if moe.get("renorm_strategy", "NORMALIZED_SIGMOID") != "NORMALIZED_SIGMOID" or space not in ("score", "logit"):
        raise GraphError("mistral_large5: router other than normalised sigmoid + score- or logit-space bias")
    dsa, pat = c.get("dsa") or None, str(c["hybrid_layer_pattern"])
    sharing = None
    if dsa:                                                      # DeepSeek sparse attention: NoPE lightning indexer, per-sublayer sharing
        if int(dsa.get("rope_head_dim") or 0) != 0 or dsa.get("ssmax_scaling"):
            raise GraphError("mistral_large5: dsa indexer with rope / ssmax not described")
        sharing = str(dsa.get("sharing") or ",".join("full" if ch == "*" else "off" for ch in pat)).split(",")
        if len(sharing) != len(pat) or any(m not in ("full", "shared", "off") for m in sharing):
            raise GraphError(f"mistral_large5: dsa sharing must give full|shared|off per sublayer ({len(pat)})")
    return {"D": int(c["dim"]), "eps": float(c["norm_eps"]), "nh": int(c["n_heads"]), "nkv": int(c["n_kv_heads"]), "hd": int(c["head_dim"]),
            "n_k": int(g["n_qk_heads"]), "n_v": int(g["n_v_heads"]), "dk": int(g["qk_head_dim"]), "dv": int(g["v_head_dim"]),
            "conv_k": int(g["conv_kernel_size"]), "n_hh": int(g.get("num_householder", 1)),
            "decay": {} if decay.get("lower_bound") is None else {"lower_bound": float(decay["lower_bound"])},
            "score": "sigmoid" if space == "score" else "sigmoid_logit", "n_exp": int(moe["num_experts"]), "top_k": int(moe["num_experts_per_tok"]), "scale": float(moe["routed_scale"]),
            "n_res": int(res["num_residuals"]), "max_forget": float(res["retention"]["max_forget"]),
            "act": "relu2_clamp@%g" % float(c["squared_relu_tanh_clamp_scale"]), "vocab": int(c["vocab_size"]),
            "dsa": dsa, "dsa_sharing": sharing}


def _indexer(b, t, x, X, dsa, st):
    b.states[st] = {"kind": "idx", "head_dim": int(dsa["head_dim"])}
    return b.add(f"{t}.idx", "token_indexer", [x, "pos"], [f"{t}.allow"],
                 {"n_head": int(dsa["n_heads"]), "head_dim": int(dsa["head_dim"]), "top_k": int(dsa["topk"]), "eps": float(dsa["norm_eps"])},
                 {"q_norm": f"{X}.q_input_norm.weight", "q_norm_bias": f"{X}.q_input_norm.bias", "wq": f"{X}.wq_b.weight",
                  "wk": f"{X}.wk.weight", "k_norm": f"{X}.k_norm.weight", "k_norm_bias": f"{X}.k_norm.bias", "wts": f"{X}.weights_proj.weight"},
                 state=st)


def _mqa(b, a, t, x, A, st, allow):
    """NoPE MQA (A = the `...attention` prefix), optional DSA allow mask"""
    b.states[st] = {"kind": "kv", "n_kv": a["nkv"], "head_dim": a["hd"]}
    return gqa(b, t, x, None, st, a["nh"], a["nkv"], a["hd"], w=lambda r: {"weight": f"{A}.w{r}.weight"}, o={"weight": f"{A}.wo.weight"},
               extra=(lambda: [allow]) if allow is not None else None, o_names=("wo", "o"))


def _moe(b, a, t, sc, f_in, F):
    """latent shortcut MoE: routed experts on the shortcut read `sc`, shared expert on `f_in`"""
    act = a["act"]
    sel, w = route(b, t, sc, {"top_k": a["top_k"], "score": a["score"], "norm": True, "scale": a["scale"]}, {"router": f"{F}.gate.weight", "bias": f"{F}.router_biases"})
    r = b.add(f"{t}.experts", "moe_latent", [sc, sel, w], [f"{t}.re"], {"act": act, "n_expert": a["n_exp"], "latent_eps": a["eps"]},
              {"latent_in": f"{F}.routed_expert_down_proj.weight", "latent_out": f"{F}.routed_expert_up_proj.weight",
               "up": f"{F}.experts.up.weight", "down": f"{F}.experts.down.weight", "latent_norm": f"{F}.routed_expert_norm.weight"})
    sh = dense(b, f"{t}.shared", f_in, f"{t}.sh", {"up": f"{F}.shared_experts.w1.weight", "down": f"{F}.shared_experts.w2.weight"}, act)
    return b.add2(f"{t}.usum", r, sh, f"{t}.u")


@register("mistral_large5", "nemochonk", "nemochonk_text")
def build_mistral_large5(c: dict, tensors=None) -> Graph:
    c = _params(c)
    a = dims(c)
    eps, act = a["eps"], a["act"]
    b = GB()

    def read(t, S, logit, norm, out=None):
        return b.add(t, "stream_read", [S], [out or t], {"eps": eps}, {"logit": logit, "norm": norm})

    def write(t, S, u, conn):
        return b.add(t, "stream_write", [S, u], [t], {"max_forget": a["max_forget"]},
                     {"write": f"{conn}.writer.write_logit", "retention": f"{conn}.writer.discount.retention_logit"})

    h = b.embed("tok_embeddings.weight")
    S = b.add("streams", "expand_streams", [h], ["S"], {"hc": a["n_res"]})
    last_allow = None
    for bi, (mk, i, fk, j) in enumerate(blocks_of(str(c["hybrid_layer_pattern"]))):
        L, t = f"layers.{i}", f"b{bi}"
        x = read(f"{t}.rin", S, f"{L}.attention_connection.reader.read_logit", f"{L}.attention_norm.weight")
        sc = read(f"{t}.rsc", S, f"{L}.shortcut_moe_reader.read_logit", f"{L}.shortcut_moe_pre_norm.weight") if fk == "E" else None
        if mk == "M":
            b.states[f"rec{i}"] = {"kind": "recurrent", "conv_k": a["conv_k"]}
            o = b.add(f"{t}.gdn", "gdn", [x], [f"{t}.o"],
                      {"n_k": a["n_k"], "n_v": a["n_v"], "dk": a["dk"], "dv": a["dv"], "conv_k": a["conv_k"], "eps": eps, "n_hh": a["n_hh"], "gate_first": True, **a["decay"]},
                      {"qkv": f"{L}.gdn.qkv.weight", "conv": f"{L}.gdn.conv.weight", "z": f"{L}.attention.wo_gate.weight", "a": f"{L}.attention.w_decay.weight",
                       "b": f"{L}.attention.w_beta.weight", "A_log": f"{L}.attention.decay.A_log", "dt_bias": f"{L}.attention.decay.dt_bias",
                       "norm": f"{L}.attention.o_norm.weight", "o": f"{L}.attention.wo.weight"}, state=f"rec{i}")
        else:
            mode = a["dsa_sharing"][i] if a["dsa"] else "off"
            if mode == "full":                                    # this layer's own lightning indexer -> the allow mask
                allow = last_allow = _indexer(b, t, x, f"{L}.attention.indexer", a["dsa"], f"idx{i}")
            elif mode == "shared":                                # the previous indexer's selection
                if last_allow is None:
                    raise GraphError(f"mistral_large5: dsa sharing 'shared' at sublayer {i} before any 'full' indexer")
                allow = last_allow
            else:
                allow = None
            o = _mqa(b, a, t, x, f"{L}.attention", f"kv{i}", allow)
        S = write(f"{t}.wmix", S, o, f"{L}.attention_connection")
        if fk is None:
            continue
        F = L if fk == "E" else f"layers.{j}"                     # a MoE lives under its mixer's index, a dense FFN under its own
        f_in = read(f"{t}.rffn", S, f"{F}.ffn_connection.reader.read_logit", f"{F}.ffn_norm.weight")
        if fk == "-":
            u = dense(b, f"{t}.ffn", f_in, f"{t}.u", {"up": f"{F}.ffn.ffn.w1.weight", "down": f"{F}.ffn.ffn.w2.weight"}, act)
        else:
            u = _moe(b, a, t, sc, f_in, F)
        S = write(f"{t}.wffn", S, u, f"{F}.ffn_connection")
    hn = read("final", S, "wide_residual_readout.read_logit", "norm.weight", out="hidden")    # the model output = the MTP input h
    b.head(hn, "output.weight", a["vocab"])
    return b.graph("mistral_large5", dict(c), ("tokens", "pos"))


def _mtp_cfg(c: dict) -> dict:
    m = c.get("mtp") or {}
    if int(m.get("n_layers", 0) or 0) != 1 or not m.get("is_moe") or str(m.get("nope", "nope")) != "nope" \
            or str(m.get("norm_strategy", "megatron")) != "megatron" or m.get("dspark") or m.get("ragged_attention"):
        raise GraphError(f"mistral_large5: MTP other than 1 megatron-norm NoPE MoE layer not described: {m}")
    return m


@register_mtp("mistral_large5", "nemochonk", "nemochonk_text")
def build_mistral_large5_mtp(c: dict, tensors=None) -> Graph:
    """the MTP layer (fork mtp.py MistralLarge5MTPDecoderLayer, one plain residual stream): r = x + MQA(rms(x)) (own DSA indexer);
    routed experts on rms_shortcut(x) (the block input; without `shortcut_moe`: on the ffn input), shared expert on rms_ffn(r); hidden = rms_mtp(r + routed + shared).
    Input: h' = mtp_linear(cat[mtp_norm_e(embed(tok)), mtp_norm_h(h)]), h = the trunk's normed readout (`hidden`)"""
    c = _params(c)
    if not c.get("mtp"):                                        # not declared: the layer the pack's tensors carry
        c = dict(c, mtp=mtp_section(tensors, c.get("dsa")))
    m = _mtp_cfg(c)
    a = dims(c)
    eps = a["eps"]
    b = GB()
    P = "mtp_layers.0"
    xn = b.norm("m.anorm", "x", "m.xn", eps, f"{P}.attention_norm.weight")
    allow = _indexer(b, "m", xn, f"{P}.attention.indexer", m["dsa"], "mtp_idx") if m.get("dsa") else None
    o = _mqa(b, a, "m", xn, f"{P}.attention", "mtp_kv", allow)
    r = b.add2("m.r1", "x", o, "m.r")
    f_in = b.norm("m.fnorm", r, "m.fin", eps, f"{P}.ffn_norm.weight")
    sc = b.norm("m.snorm", "x", "m.sc", eps, f"{P}.shortcut_moe_pre_norm.weight") if m.get("shortcut_moe") else f_in
    u = _moe(b, a, "m", sc, f_in, P)
    y = b.add2("m.r2", r, u, "m.y")
    b.norm("m.out", y, "hidden", eps, "mtp_norm.weight")
    cfg = dict(c, mtp_input={"embed": "tok_embeddings.weight", "head": "output.weight", "enorm": "mtp_norm_e.weight", "hnorm": "mtp_norm_h.weight",
                             "fc": "mtp_linear.weight", "eps": float(c["norm_eps"]), "D": int(c["dim"]), "vocab": int(c["vocab_size"]),
                             "weight_offset": 0.0, "tap": "hidden", "need": ("mtp_norm.weight",), "depth": int(m.get("depth", 3) or 3)})
    return b.graph("mistral_large5_mtp", cfg, ("x", "pos"), ("hidden",))
