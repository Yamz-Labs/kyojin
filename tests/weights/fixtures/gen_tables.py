"""Generates the b3b name tables (data only). Output: kyojin_core/weights/tables/<family>.json"""
import json, sys, os
OUT = sys.argv[1]

def dump(fam, arch, gguf, hf):
    for k, v in (("gguf", gguf), ("hf", hf)):
        seen = set()
        for a, b in v:
            assert a not in seen, (fam, a)
            seen.add(a)
    with open(os.path.join(OUT, fam + ".json"), "w") as f:
        json.dump({"family": fam, "gguf_arch": arch, "gguf": [list(x) for x in gguf], "hf": [list(x) for x in hf]}, f, indent=1)
        f.write("\n")

def pre(nat, can, pairs):
    return [(nat + a, can + b) for a, b in pairs]

# ---------------- DS4.1 ----------------
def ds41():
    L = "blk.{L}."
    gg = [("token_embd.weight", "embed.weight"), ("output_norm.weight", "final_norm.weight"), ("output.weight", "head.weight"),
          ("per_layer_token_embd.weight", "engram.table.weight")]
    gg += pre(L, "layers.{L}.", [
        ("attn_norm.weight", "attn_norm.weight"), ("ffn_norm.weight", "ffn_norm.weight"),
        ("attn_sinks.weight", "attn.sinks"), ("attn_q_a.weight", "attn.q_a.weight"), ("attn_q_a_norm.weight", "attn.q_a_norm.weight"),
        ("attn_q_b.weight", "attn.q_b.weight"), ("attn_kv.weight", "attn.kv.weight"), ("attn_kv_a_norm.weight", "attn.kv_a_norm.weight"),
        ("attn_output_a.weight", "attn.o_a.weight"), ("attn_output_b.weight", "attn.o_b.weight"),
        ("attn_compressor_kv.weight", "attn.compressor.kv.weight"), ("attn_compressor_gate.weight", "attn.compressor.gate.weight"),
        ("attn_compressor_norm.weight", "attn.compressor.norm.weight"),
        ("indexer.attn_q_b.weight", "attn.indexer.q_b.weight"), ("indexer.proj.weight", "attn.indexer.proj.weight"),
        ("indexer.attn_k.weight", "attn.indexer.k.weight"), ("indexer.k_norm.weight", "attn.indexer.k_norm.weight"),
        ("ffn_gate_inp.weight", "moe.router.weight"), ("exp_probs_b.bias", "moe.router.bias"), ("exp_probs_b_vl.bias", "moe.router.bias_vl"),
        ("ffn_gate_exps.weight", "moe.experts.gate.weight"), ("ffn_up_exps.weight", "moe.experts.up.weight"), ("ffn_down_exps.weight", "moe.experts.down.weight"),
        ("ffn_gate_shexp.weight", "moe.shared.gate.weight"), ("ffn_up_shexp.weight", "moe.shared.up.weight"), ("ffn_down_shexp.weight", "moe.shared.down.weight"),
        ("engram_gate.weight", "engram.gate.weight"), ("engram_kv.weight", "engram.kv.weight")])
    for s in ("attn", "ffn"):
        for p in ("base", "fn", "scale"):
            gg.append((L + f"hc_{s}_{p}.weight", f"layers.{{L}}.hc.{s}.{p}"))
    hf = [("embed.weight", "embed.weight"), ("norm.weight", "final_norm.weight"), ("head.weight", "head.weight"),
          ("image_start", "vision.image_start"), ("image_end", "vision.image_end"), ("image_newline", "vision.image_newline"),
          ("vision.patch_embed.proj.weight", "vision.patch_embed.weight"), ("vision.patch_embed.proj.bias", "vision.patch_embed.bias"),
          ("vision.norm.weight", "vision.norm.weight")]
    hf += pre("vision.blocks.{L}.", "vision.blocks.{L}.", [("norm1.weight", "norm1.weight"), ("norm2.weight", "norm2.weight"),
        ("attn.wqkv.weight", "attn.qkv.weight"), ("attn.wqkv.bias", "attn.qkv.bias"), ("attn.wo.weight", "attn.o.weight"), ("attn.wo.bias", "attn.o.bias"),
        ("mlp.w1.weight", "mlp.w1.weight"), ("mlp.w2.weight", "mlp.w2.weight")])
    hf += [(f"aligner.w{i}.{k}", f"vision.aligner.w{i}.{k}") for i in (1, 2) for k in ("weight", "bias")]
    def block(n, c):
        r = []
        for hn, cn in (("attn_norm", "attn_norm"), ("ffn_norm", "ffn_norm")):
            r.append((f"{n}.{hn}.weight", f"{c}.{cn}.weight"))
        for s in ("attn", "ffn"):
            for p in ("base", "fn", "scale"):
                r.append((f"{n}.hc_{s}_{p}", f"{c}.hc.{s}.{p}"))
        r += [(f"{n}.attn.attn_sink", f"{c}.attn.sinks"), (f"{n}.attn.q_norm.weight", f"{c}.attn.q_a_norm.weight"),
              (f"{n}.attn.kv_norm.weight", f"{c}.attn.kv_a_norm.weight")]
        for a, b in (("wq_a", "q_a"), ("wq_b", "q_b"), ("wkv", "kv"), ("wo_a", "o_a"), ("wo_b", "o_b")):
            r += [(f"{n}.attn.{a}.weight", f"{c}.attn.{b}.weight"), (f"{n}.attn.{a}.scale", f"{c}.attn.{b}.scale")]
        for a, b in (("w1", "gate"), ("w3", "up"), ("w2", "down")):
            for k in ("weight", "scale"):
                r.append((f"{n}.ffn.shared_experts.{a}.{k}", f"{c}.moe.shared.{b}.{k}"))
                r.append((f"{n}.ffn.experts.{{E}}.{a}.{k}", f"{c}.moe.experts.{{E}}.{b}.{k}"))
        r += [(f"{n}.ffn.gate.weight", f"{c}.moe.router.weight"), (f"{n}.ffn.gate.bias", f"{c}.moe.router.bias"), (f"{n}.ffn.gate.bias_vl", f"{c}.moe.router.bias_vl")]
        return r
    lay = block("layers.{L}", "layers.{L}")
    lay += [("layers.{L}.attn.compressor.wkv.weight", "layers.{L}.attn.compressor.kv.weight"), ("layers.{L}.attn.compressor.wgate.weight", "layers.{L}.attn.compressor.gate.weight"),
            ("layers.{L}.attn.compressor.norm.weight", "layers.{L}.attn.compressor.norm.weight"),
            ("layers.{L}.attn.indexer.wq_b.weight", "layers.{L}.attn.indexer.q_b.weight"), ("layers.{L}.attn.indexer.wq_b.scale", "layers.{L}.attn.indexer.q_b.scale"),
            ("layers.{L}.attn.indexer.weights_proj.weight", "layers.{L}.attn.indexer.proj.weight"), ("layers.{L}.attn.indexer.wk.weight", "layers.{L}.attn.indexer.k.weight"),
            ("layers.{L}.attn.indexer.k_norm.weight", "layers.{L}.attn.indexer.k_norm.weight"),
            ("layers.{L}.engram.embed.weight", "layers.{L}.engram.table.weight"), ("layers.{L}.engram.embed.scale", "layers.{L}.engram.table.scale"),
            ("layers.{L}.engram.q_weight", "layers.{L}.engram.q.weight"), ("layers.{L}.engram.k_weight", "layers.{L}.engram.k.weight"),
            ("layers.{L}.engram.wkv.weight", "layers.{L}.engram.kv.weight"), ("layers.{L}.engram.wkv.scale", "layers.{L}.engram.kv.scale")]
    mtp = block("mtp.{L}", "mtp.{L}")
    mtp += [("mtp.{L}.main_proj.weight", "mtp.{L}.main_proj.weight"), ("mtp.{L}.main_proj.scale", "mtp.{L}.main_proj.scale"),
            ("mtp.{L}.main_norm.weight", "mtp.{L}.main_norm.weight"), ("mtp.{L}.norm.weight", "mtp.{L}.norm.weight"),
            ("mtp.{L}.markov_head.embed.weight", "mtp.{L}.markov_head.embed.weight"), ("mtp.{L}.markov_head.head.weight", "mtp.{L}.markov_head.head.weight"),
            ("mtp.{L}.confidence_head.proj.weight", "mtp.{L}.confidence_head.proj.weight")]
    dump("ds41", ["deepseek41"], gg, hf + lay + mtp)

# ---------------- Hy4-flash ----------------
def hy4():
    L = "blk.{L}."
    gg = [("token_embd.weight", "embed.weight"), ("output_norm.weight", "final_norm.weight"), ("output.weight", "head.weight"),
          ("per_layer_token_embd.weight", "engram.table.weight")]
    gg += [(f"output_hc_{p}.weight", f"head_hc.{p}") for p in ("base", "fn", "scale")]
    gg += pre(L, "layers.{L}.", [
        ("attn_norm.weight", "attn_norm.weight"), ("ffn_norm.weight", "ffn_norm.weight"),
        ("post_attention_norm.weight", "post_attn_norm.weight"), ("post_ffw_norm.weight", "post_ffn_norm.weight"),
        ("attn_q_a.weight", "attn.q_a.weight"), ("attn_q_a_norm.weight", "attn.q_a_norm.weight"), ("attn_q_b.weight", "attn.q_b.weight"),
        ("attn_kv_a_mqa.weight", "attn.kv_a.weight"), ("attn_kv_a_norm.weight", "attn.kv_a_norm.weight"),
        ("attn_k_b.weight", "attn.k_b.weight"), ("attn_v_b.weight", "attn.v_b.weight"), ("attn_output.weight", "attn.o.weight"),
        ("attn_gate.weight", "attn.gate.weight"), ("attn_sinks.weight", "attn.sinks"),
        ("indexer.attn_q_b.weight", "attn.indexer.q_b.weight"), ("indexer.attn_k.weight", "attn.indexer.k.weight"),
        ("indexer.k_norm.weight", "attn.indexer.k_norm.weight"), ("indexer.proj.weight", "attn.indexer.proj.weight"),
        ("indexer_compressor_ape.weight", "attn.indexer.compressor.ape.weight"), ("indexer_compressor_gate.weight", "attn.indexer.compressor.gate.weight"),
        ("indexer_compressor_norm.weight", "attn.indexer.compressor.norm.weight"), ("indexer_compressor_value.weight", "attn.indexer.compressor.value.weight"),
        ("ffn_gate.weight", "mlp.gate.weight"), ("ffn_up.weight", "mlp.up.weight"), ("ffn_down.weight", "mlp.down.weight"),
        ("ffn_gate_inp.weight", "moe.router.weight"), ("exp_probs_b.bias", "moe.router.bias"),
        ("ffn_gate_exps.weight", "moe.experts.gate.weight"), ("ffn_up_exps.weight", "moe.experts.up.weight"), ("ffn_down_exps.weight", "moe.experts.down.weight"),
        ("ffn_gate_shexp.weight", "moe.shared.gate.weight"), ("ffn_up_shexp.weight", "moe.shared.up.weight"), ("ffn_down_shexp.weight", "moe.shared.down.weight"),
        ("ffn_routed_up.weight", "moe.routed_up.weight"), ("ffn_routed_down.weight", "moe.routed_down.weight"),
        ("engram_gate.weight", "engram.gate.weight"), ("engram_kv.weight", "engram.kv.weight"), ("engram_kv_b.weight", "engram.kv_b.weight"),
        ("engram_lookup_norm.weight", "engram.lookup_norm.weight"), ("engram_pre_gamma.weight", "engram.pre_gamma.weight"),
        ("engram_hc_scale.weight", "engram.hc_scale.weight"),
        ("nextn.eh_proj.weight", "mtp.eh_proj.weight"), ("nextn.enorm.weight", "mtp.enorm.weight"), ("nextn.hnorm.weight", "mtp.hnorm.weight"),
        ("nextn.shared_head_norm.weight", "mtp.shared_head_norm.weight")])
    for s in ("attn", "ffn"):
        for p in ("base", "fn", "scale"):
            gg.append((L + f"hc_{s}_{p}.weight", f"layers.{{L}}.hc.{s}.{p}"))
    dump("hy4", ["hy_v4_flash"], gg, [])

# ---------------- EXL3 helpers ----------------
def hc(n, c):
    return [(f"{n}.hc_{s}_{p}", f"{c}.hc.{s}.{p}") for s in ("attn", "ffn") for p in ("base", "fn", "scale")]

def glm():
    n, c = "model.language_model.layers.{L}", "layers.{L}"
    hf = [("model.language_model.embed_tokens.weight", "embed.weight"), ("model.language_model.norm.weight", "final_norm.weight"), ("lm_head.weight", "head.weight")]
    hf += hc(n, c)
    hf += pre(n + ".", c + ".", [("input_layernorm.weight", "attn_norm.weight"), ("post_attention_layernorm.weight", "ffn_norm.weight")])
    hf += pre(n + ".self_attn.", c + ".", [
        ("o_proj.weight", "attn.o.weight"),
        ("qkv_proj.weight", "kda.qkv.weight"), ("f_a_proj.weight", "kda.f_a.weight"), ("f_b_proj.weight", "kda.f_b.weight"),
        ("g_a_proj.weight", "kda.g_a.weight"), ("g_b_proj.weight", "kda.g_b.weight"), ("b_proj.weight", "kda.b.weight"),
        ("A_log", "kda.A_log"), ("dt_bias", "kda.dt_bias"), ("conv1d.weight", "kda.conv.weight"), ("o_norm.weight", "kda.o_norm.weight"),
        ("q_a_proj.weight", "attn.q_a.weight"), ("q_a_layernorm.weight", "attn.q_a_norm.weight"), ("q_b_proj.weight", "attn.q_b.weight"),
        ("kv_a_proj_with_mqa.weight", "attn.kv_a.weight"), ("kv_a_layernorm.weight", "attn.kv_a_norm.weight"), ("kv_b_proj.weight", "attn.kv_b.weight"),
        ("indexer.wq_b.weight", "attn.indexer.q_b.weight"), ("indexer.wk.weight", "attn.indexer.k.weight"),
        ("indexer.weights_proj.weight", "attn.indexer.proj.weight"), ("indexer.k_norm.weight", "attn.indexer.k_norm.weight"),
        ("indexer.k_norm.bias", "attn.indexer.k_norm.bias"), ("indexer.index_kpool_compress_ape", "attn.indexer.compressor.ape"),
        ("indexer.index_kpool_compress_gate", "attn.indexer.compressor.gate.weight")])
    hf += pre(n + ".mlp.", c + ".", [("gate_proj.weight", "mlp.gate.weight"), ("up_proj.weight", "mlp.up.weight"), ("down_proj.weight", "mlp.down.weight"),
        ("gate.weight", "moe.router.weight"), ("gate.e_score_correction_bias", "moe.router.bias"),
        ("shared_experts.gate_proj.weight", "moe.shared.gate.weight"), ("shared_experts.up_proj.weight", "moe.shared.up.weight"), ("shared_experts.down_proj.weight", "moe.shared.down.weight"),
        ("experts.{E}.gate_proj.weight", "moe.experts.{E}.gate.weight"), ("experts.{E}.up_proj.weight", "moe.experts.{E}.up.weight"), ("experts.{E}.down_proj.weight", "moe.experts.{E}.down.weight")])
    hf += pre(n + ".", c + ".", [("enorm.weight", "mtp.enorm.weight"), ("hnorm.weight", "mtp.hnorm.weight"), ("eh_proj.weight", "mtp.eh_proj.weight"),
        ("shared_head.norm.weight", "mtp.shared_head_norm.weight")])
    hf += [(f"model.visual.{a}", f"visual.{b}") for a, b in [
        ("patch_embed.proj.weight", "patch_embed.weight"), ("patch_embed.proj.bias", "patch_embed.bias"), ("post_layernorm.weight", "post_norm.weight"),
        ("downsample.weight", "downsample.weight"), ("downsample.bias", "downsample.bias"),
        ("merger.proj.weight", "merger.proj.weight"), ("merger.post_projection_norm.weight", "merger.post_norm.weight"), ("merger.post_projection_norm.bias", "merger.post_norm.bias"),
        ("merger.gate_proj.weight", "merger.gate.weight"), ("merger.up_proj.weight", "merger.up.weight"), ("merger.down_proj.weight", "merger.down.weight")]]
    hf += pre("model.visual.blocks.{L}.", "visual.blocks.{L}.", [("norm1.weight", "norm1.weight"), ("norm2.weight", "norm2.weight"),
        ("attn.qkv.weight", "attn.qkv.weight"), ("attn.qkv.bias", "attn.qkv.bias"),
        ("attn.q_proj.weight", "attn.q.weight"), ("attn.k_proj.weight", "attn.k.weight"), ("attn.v_proj.weight", "attn.v.weight"), ("attn.proj.weight", "attn.o.weight"),
        ("attn.q_proj.bias", "attn.q.bias"), ("attn.k_proj.bias", "attn.k.bias"), ("attn.v_proj.bias", "attn.v.bias"), ("attn.proj.bias", "attn.o.bias"),
        ("attn.q_norm.weight", "attn.q_norm.weight"), ("attn.k_norm.weight", "attn.k_norm.weight"),
        ("mlp.gate_proj.weight", "mlp.gate.weight"), ("mlp.up_proj.weight", "mlp.up.weight"), ("mlp.down_proj.weight", "mlp.down.weight"),
        ("mlp.gate_proj.bias", "mlp.gate.bias"), ("mlp.up_proj.bias", "mlp.up.bias"), ("mlp.down_proj.bias", "mlp.down.bias")])
    # draft2s.st sidecar (vocab-pruned draft head pack, packed codes): kept under one namespace
    hf += [(k, "draft2s." + k) for k in ("pscale", "pcodes", "q3", "q3s", "E", "had")]
    dump("glm", [], [], hf)

def qwen():
    n, c = "model.language_model.layers.{L}", "layers.{L}"
    hf = [("model.language_model.embed_tokens.weight", "embed.weight"), ("model.language_model.norm.weight", "final_norm.weight"), ("lm_head.weight", "head.weight")]
    hf += pre(n + ".", c + ".", [("input_layernorm.weight", "attn_norm.weight"), ("post_attention_layernorm.weight", "ffn_norm.weight"),
        ("self_attn.q_proj.weight", "attn.q.weight"), ("self_attn.k_proj.weight", "attn.k.weight"), ("self_attn.v_proj.weight", "attn.v.weight"),
        ("self_attn.o_proj.weight", "attn.o.weight"), ("self_attn.q_norm.weight", "attn.q_norm.weight"), ("self_attn.k_norm.weight", "attn.k_norm.weight"),
        ("linear_attn.in_proj_qkv.weight", "gdn.qkv.weight"), ("linear_attn.in_proj_z.weight", "gdn.z.weight"), ("linear_attn.in_proj_a.weight", "gdn.a.weight"),
        ("linear_attn.in_proj_b.weight", "gdn.b.weight"), ("linear_attn.out_proj.weight", "gdn.o.weight"), ("linear_attn.A_log", "gdn.A_log"),
        ("linear_attn.dt_bias", "gdn.dt_bias"), ("linear_attn.conv1d.weight", "gdn.conv.weight"), ("linear_attn.norm.weight", "gdn.norm.weight"),
        ("mlp.gate_proj.weight", "mlp.gate.weight"), ("mlp.up_proj.weight", "mlp.up.weight"), ("mlp.down_proj.weight", "mlp.down.weight")])
    hf += pre("mtp.layers.{L}.", "mtp.layers.{L}.", [("input_layernorm.weight", "attn_norm.weight"), ("post_attention_layernorm.weight", "ffn_norm.weight"),
        ("self_attn.q_proj.weight", "attn.q.weight"), ("self_attn.k_proj.weight", "attn.k.weight"), ("self_attn.v_proj.weight", "attn.v.weight"),
        ("self_attn.o_proj.weight", "attn.o.weight"), ("self_attn.q_norm.weight", "attn.q_norm.weight"), ("self_attn.k_norm.weight", "attn.k_norm.weight"),
        ("mlp.gate_proj.weight", "mlp.gate.weight"), ("mlp.up_proj.weight", "mlp.up.weight"), ("mlp.down_proj.weight", "mlp.down.weight")])
    hf += [("mtp.fc.weight", "mtp.fc.weight"), ("mtp.norm.weight", "mtp.norm.weight"),
           ("mtp.pre_fc_norm_embedding.weight", "mtp.pre_fc_norm_embed.weight"), ("mtp.pre_fc_norm_hidden.weight", "mtp.pre_fc_norm_hidden.weight")]
    hf += [("model.visual.patch_embed.proj.weight", "visual.patch_embed.weight"), ("model.visual.patch_embed.proj.bias", "visual.patch_embed.bias"),
           ("model.visual.pos_embed.weight", "visual.pos_embed.weight"),
           ("model.visual.merger.norm.weight", "visual.merger.norm.weight"), ("model.visual.merger.norm.bias", "visual.merger.norm.bias")]
    hf += [(f"model.visual.merger.linear_fc{i}.{k}", f"visual.merger.fc{i}.{k}") for i in (1, 2) for k in ("weight", "bias")]
    hf += pre("model.visual.blocks.{L}.", "visual.blocks.{L}.", [("norm1.weight", "norm1.weight"), ("norm1.bias", "norm1.bias"),
        ("norm2.weight", "norm2.weight"), ("norm2.bias", "norm2.bias"), ("attn.qkv.weight", "attn.qkv.weight"), ("attn.qkv.bias", "attn.qkv.bias"),
        ("attn.q_proj.weight", "attn.q.weight"), ("attn.k_proj.weight", "attn.k.weight"), ("attn.v_proj.weight", "attn.v.weight"), ("attn.proj.weight", "attn.o.weight"),
        ("attn.q_proj.bias", "attn.q.bias"), ("attn.k_proj.bias", "attn.k.bias"), ("attn.v_proj.bias", "attn.v.bias"), ("attn.proj.bias", "attn.o.bias"),
        ("mlp.linear_fc1.weight", "mlp.fc1.weight"), ("mlp.linear_fc1.bias", "mlp.fc1.bias"), ("mlp.linear_fc2.weight", "mlp.fc2.weight"), ("mlp.linear_fc2.bias", "mlp.fc2.bias")])
    dump("qwen3_5", [], [], hf)

def moe_hf(prefix_scale):
    """flint / mimo: HF 'model.' tree, per-layer dense or MoE (from the rocm-apu exllamav3 architecture loaders)."""
    n, c = "model.layers.{L}", "layers.{L}"
    sfx = [("weight", "weight")] + ([("weight_scale_inv", "scale")] if prefix_scale else [])
    def w(a, b):
        return [(f"{a}.{x}", f"{b}.{y}") for x, y in sfx]
    hf = w("model.embed_tokens", "embed") + [("model.norm.weight", "final_norm.weight")] + w("lm_head", "head")
    hf += [(f"{n}.input_layernorm.weight", f"{c}.attn_norm.weight"), (f"{n}.post_attention_layernorm.weight", f"{c}.ffn_norm.weight")]
    hf += w(f"{n}.self_attn.o_proj", f"{c}.attn.o")
    for a, b in (("gate_proj", "gate"), ("up_proj", "up"), ("down_proj", "down")):
        hf += w(f"{n}.mlp.{a}", f"{c}.mlp.{b}")
        hf += w(f"{n}.mlp.experts.{{E}}.{a}", f"{c}.moe.experts.{{E}}.{b}")
    hf += [(f"{n}.mlp.gate.weight", f"{c}.moe.router.weight"), (f"{n}.mlp.gate.e_score_correction_bias", f"{c}.moe.router.bias")]
    return hf, n, c, w

def flint():
    hf, n, c, w = moe_hf(False)
    for a, b in (("q_proj", "q"), ("k_proj", "k"), ("v_proj", "v")):
        hf += w(f"{n}.self_attn.{a}", f"{c}.attn.{b}")
    hf += [(f"{n}.self_attn.q_norm.weight", f"{c}.attn.q_norm.weight"), (f"{n}.self_attn.k_norm.weight", f"{c}.attn.k_norm.weight"),
           (f"{n}.self_attn.softmax_offset", f"{c}.attn.sinks")]
    for a, b in (("gate_proj", "gate"), ("up_proj", "up"), ("down_proj", "down")):
        hf += w(f"{n}.mlp.shared_expert.{a}", f"{c}.moe.shared.{b}")
    dump("flint", [], [], hf)

def mimo():
    hf, n, c, w = moe_hf(True)
    hf += w(f"{n}.self_attn.qkv_proj", f"{c}.attn.qkv")
    hf += [(f"{n}.self_attn.attention_sink_bias", f"{c}.attn.sinks")]
    dump("mimo", [], [], hf)

def dflash():
    gg = [("dspark_fuse.weight", "draft.fuse.weight"), ("dspark_hidden_out.weight", "draft.markov.hidden_out.weight"),
          ("dspark_hidden_out.bias", "draft.markov.hidden_out.bias"), ("dspark_norm.weight", "draft.norm.weight"),
          ("joint_proj.weight", "draft.joint_proj.weight"), ("joint_proj.bias", "draft.joint_proj.bias"),
          ("markov_w1.weight", "draft.markov.w1.weight"), ("mask_embd.weight", "draft.mask_embed"), ("output_norm.weight", "draft.output_norm.weight")]
    gg += pre("blk.{L}.", "draft.layers.{L}.", [("attn_k.weight", "attn.k.weight"), ("attn_k_ctx.weight", "attn.k_ctx.weight"),
        ("attn_k_ctx_norm.weight", "attn.k_norm_ctx.weight"), ("attn_k_norm.weight", "attn.k_norm.weight"), ("attn_norm.weight", "attn_norm.weight"),
        ("attn_output.weight", "attn.o.weight"), ("attn_q.weight", "attn.q.weight"), ("attn_q_norm.weight", "attn.q_norm.weight"),
        ("attn_v.weight", "attn.v.weight"), ("attn_v_ctx.weight", "attn.v_ctx.weight"), ("dflare_norm.weight", "dflare_norm.weight"),
        ("ffn_down.weight", "mlp.down.weight"), ("ffn_gate.weight", "mlp.gate.weight"), ("ffn_up.weight", "mlp.up.weight"), ("ffn_norm.weight", "ffn_norm.weight")])
    dump("dflash", ["dflash"], gg, [])

dflash(); ds41(); hy4(); glm(); qwen(); flint(); mimo()
