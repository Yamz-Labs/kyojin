"""Decoder-only GQA transformer, dense or MoE FFN (llama.cpp GGUF tensor names): qwen3 / qwen3moe / llama / mixtral / olmoe.
Config = GGUF metadata keys without the arch prefix. Block list per layer:
  rmsnorm -> linear q,k,v [-> head rms q/k norm] -> rope q,k -> attn_gqa -> linear o -> add
  -> rmsnorm -> (dense_mlp | moe_route + moe_experts [+ dense_mlp shared expert]) -> add; final rmsnorm + lm_head."""
from __future__ import annotations

from . import register
from .blocks import GB, dense, experts, gqa, names, presence, route, stack
from ..spec import Graph


# rope layout of llama.cpp (src/llama-model.cpp llama_model_rope_type), as the config key gguf_rope_norm (weights/ids/traits): LLAMA (also the arch
# of Mixtral files) is ROPE_TYPE_NORM, consecutive
# pairs on the q / k rows the converter permuted (conversion LlamaModel.permute); QWEN2 / QWEN2MOE / QWEN3 / QWEN3MOE / OLMOE are ROPE_TYPE_NEOX (split halves).


@register("qwen3moe", "qwen3", "llama", "mixtral", "olmoe", "qwen2", "qwen2moe")
def build_moe_gqa(c: dict, tensors=None) -> Graph:
    tc = c.get("text_config") if isinstance(c.get("text_config"), dict) else {}
    if ("num_hidden_layers" in c or "num_hidden_layers" in tc) and "block_count" not in c:
        from .hf_hybrid import build_qwen3_moe
        return build_qwen3_moe(c, tensors)
    has = presence(tensors)
    mt = c["model_type"]
    n, D, eps = int(c["block_count"]), int(c["embedding_length"]), float(c["attention.layer_norm_rms_epsilon"])
    nh = int(c["attention.head_count"]); nkv = int(c.get("attention.head_count_kv", nh))
    hd = int(c.get("attention.key_length", D // nh))
    rope = {"dims": int(c.get("rope.dimension_count", hd)), "base": float(c.get("rope.freq_base", 10000.0)), "head_dim": hd,
            "mode": "norm" if c.get("gguf_rope_norm") else "neox"}    # llama.cpp llama_model_rope_type: the converter permuted q / k of these archs for pairwise rope
    b = GB()

    def mixer(i, t, L, x):
        b.states[f"kv{i}"] = {"kind": "kv", "n_kv": nkv, "head_dim": hd, "window": 0, "glob": True}
        qk = None
        if has(f"{L}.attn_q_norm.weight"):
            def qk(q, k):
                if c.get("qk_norm_whole"):
                    return [b.norm(f"{t}.{r}n", v, f"{t}.{r}n", eps, f"{L}.attn_{r}_norm.weight") for r, v in (("q", q), ("k", k))]
                return [b.add(f"{t}.{r}n", "head_norm_clip", [v], [f"{t}.{r}n"], {"heads": heads, "dim": hd, "mode": "rms", "clip": eps},
                              {"scale": f"{L}.attn_{r}_norm.weight"}) for r, v, heads in (("q", q, nh), ("k", k, nkv))]
        return gqa(b, t, x, L, f"kv{i}", nh, nkv, hd, w=lambda r: {"weight": f"{L}.attn_{r}.weight"}, o={"weight": f"{L}.attn_output.weight"},
                   qk=qk, rope=rope, a_out="o")

    def ffn(i, t, L, y, r1):
        if not has(f"{L}.ffn_gate_inp.weight"):
            return dense(b, f"{t}.mlp", y, f"{t}.ffn", names(L + ".ffn_{}.weight"))
        sel = route(b, t, y, {"top_k": int(c["expert_used_count"]), "score": "softmax", "norm": bool(c.get("expert_weights_norm")), "scale": 1.0},
                    {"router": f"{L}.ffn_gate_inp.weight"})
        f = experts(b, t, y, sel, names(L + ".ffn_{}_exps.weight"), int(c["expert_count"]), out="ffn")
        if has(f"{L}.ffn_gate_shexp.weight"):
            f = b.add2(f"{t}.fsum", f, dense(b, f"{t}.shared", y, f"{t}.sh", names(L + ".ffn_{}_shexp.weight")), f"{t}.fs")
        return f
    h = stack(b, b.embed("token_embd.weight"), n, mixer, ffn, eps, prefix="blk", x2="y")
    h = b.norm("out_norm", h, "hidden", eps, "output_norm.weight")
    b.head(h, "output.weight" if has("output.weight") else "token_embd.weight", int(c.get("vocab_size", 0)))
    return b.graph(mt, dict(c), ("tokens", "pos"))
