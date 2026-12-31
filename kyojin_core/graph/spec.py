"""Graph IR: a model = an ordered list of Nodes, each one an instance of a catalog BLOCK (no model names here).

A backend executes a graph block by block (see exec.py): `backend.<block>(*inputs, **params, **weights)`. Values are named
strings; stateful blocks (attention KV, short-conv history) name their state slot in `state`.
"""
from __future__ import annotations

from dataclasses import dataclass, field, replace


@dataclass(frozen=True)
class ImageRule:
    """what an image prompt does to a block that hashes n-grams of token ids (the ids of image rows are placeholders, not text)"""
    mute: bool                     # image rows keep their input, the block adds nothing on them (vision/graph_hook.ngram_wraps)
    cut: bool                      # look-back ends at an image token: the rows after an image read the pad id from it on


@dataclass(frozen=True)
class BlockSpec:
    name: str                      # canonical block id == Backend method name
    doc: str
    params: tuple = ()             # required param keys
    weights: tuple = ()            # weight roles (a role ending with '?' is optional)
    stateful: str = ""             # state kind: "" | "kv" | "conv" | "kv+conv" | "rec" (linear attn) | "hc" (hyper-connection streams)
    n_out: int = 1
    fixed: tuple = ()              # state keys that are buffers of one size whatever the length read (graph/fixed_state, graph/arena)
    image: ImageRule | None = None # every n-gram block declares one (the references differ per block); None: the block hashes no token ids


def _b(name, doc, params=(), weights=(), stateful="", n_out=1, fixed=(), image=None):
    return BlockSpec(name, doc, tuple(params), tuple(weights), stateful, n_out, tuple(fixed), image)


# Canonical block catalog. Names that already exist in kyojin_core.backend.Backend keep their name; the rest are new methods.
CATALOG: dict[str, BlockSpec] = {b.name: b for b in [
    _b("embed", "token ids -> rows of the embedding table (optionally rmsnorm * norm weight)", ("norm_eps",), ("table", "norm?")),
    _b("rmsnorm", "x * rsqrt(mean(x^2)+eps) * weight (weight optional: unweighted)", ("eps",), ("weight?",)),
    _b("rmsnorm_f32", "rmsnorm computed and returned in fp32 whatever the stream dtype (graph/router_fp32: the MoE router's input twin); attrs as rmsnorm", ("eps",), ("weight?",)),
    _b("linear", "x @ W.T (W in any stored format: q8_0 / nvfp4 / q4_k / bf16 ...)", (), ("weight", "bias?")),
    _b("rope_heads", "rotary embedding", ("dims", "base"), ()),
    _b("dense_mlp", "gated MLP (act swiglu | silu | situ; situ takes the attrs beta, linear_beta); non-gated act relu2_clamp@C = relu(C tanh(up x / C))^2 reads no gate", ("act",), ("gate?", "up", "down")),
    _b("depth_mix", "depth attention over a list of block states: softmax(q.rms(s)/sqrt(D)) weighted sum; n_query outputs", ("n_query", "eps"), ("query",), n_out=1),
    _b("loop_control", "(1 - tanh(F h)) cur + tanh(G h) msg, h = D [rms(cur); rms(msg)] (looped-core controller)", ("eps",), ("down", "gain", "forget")),
    _b("loop_extrapolate", "LoopCD-Hidden (opt-in): h_R + omega (h_R - h_1), last core pass pushed away from the first, fp32 math, h_R dtype", ("omega",), ()),
    _b("short_conv", "causal depthwise conv + residual over time, per-channel taps (+ optional per-token dynamic taps)", ("k", "channels", "dynamic"), ("taps",), stateful="conv", fixed=("ring",)),
    _b("gated_short_conv", "gated short causal depthwise conv (LFM2): B,C,x = chunk(in_proj(h), 3); y = conv1d(B*x); out_proj(C*y)", ("k",), ("in_proj", "conv", "out_proj", "conv_bias?"), stateful="recurrent", fixed=("conv",)),
    _b("head_norm_clip", "per-head scale then L2 clip (q, r), L2 clip (k) or unweighted rms (v)", ("heads", "dim", "mode", "clip"), ("scale?",)),
    _b("pos_scale", "global layers: x *= 1 + alpha ln(max(1, (pos+1)/floor))", ("alpha", "floor"), ()),
    _b("rel_bias_table", "R [T, heads, n_rel] @ rel_bias.T -> per-query bias table over relative distance", ("extent",), ("table",)),
    _b("attn_gqa_bias_sink", "GQA attention with relative bias table, a sink logit (zero value) and an optional window", ("n_head", "n_kv", "head_dim", "glob", "window", "ext"), (), stateful="kv"),
    _b("split_gate", "[T, H*2*hd] -> q [T, H*hd], gate [T, H*hd] (per head [q | gate], gated attention)", ("n_head", "head_dim"), (), n_out=2),
    _b("attn_gqa", "plain GQA attention (rope applied before), causal, optional window", ("n_head", "n_kv", "head_dim", "window"), (), stateful="kv"),
    _b("attn_mla", "multi-head latent attention, absorbed form: q (nope|rope), latent kv + rope key, k_b / v_b up-projections", ("n_head", "kv_lora", "rope_dim", "window"), ("k_b?", "v_b?", "kv_b?", "sinks?"), stateful="kv"),
    # Hy4 (hyper-connection streams, engram, kpool indexer, latent MoE)
    _b("stream_read", "static-gate stream read: x [T, n, D] -> rmsnorm(sum_k sigmoid(logit[k]) x[:, k]) * norm (wide residual reader; the sum rounds to x dtype first)", ("eps",), ("logit", "norm")),
    _b("stream_write", "static-gate stream write: x [T, n, D], u [T, D] -> x[:, k] * (1 - max_forget sigmoid(-retention[k])) + 2 sigmoid(write[k]) u (wide residual writer)", ("max_forget",), ("write", "retention")),
    _b("stream_write_read", "fused stream_write(x, u) or stream_write(x, add(u, u2)) + the 1 or 2 stream_read of the streams it wrote (graph/fuse_stream); returns (new streams, read[, second read])", ("eps", "max_forget"), ("write", "retention", "logit", "norm", "logit2?", "norm2?")),
    _b("expand_streams", "[T, D] -> [T, hc, D] (the hyper-connection streams start as copies of the embedding)", ("hc",), ()),
    _b("hyper_connection", "stream site: mix = rms(x.flat) @ fn.T; pre / post gates (sigmoid * scale + base, + eps, post * magnitude); returns (post [T, hc], cur = rms(sum_h pre*x) * norm)", ("hc", "eps", "hc_eps", "magnitude"), ("fn", "base", "scale", "norm")),
    _b("hc_residual", "x [T, hc, D] + post [T, hc, 1] * out [T, 1, D]; optional 4th input comb [T, hc, hc]: post * out + comb^T-mix of x (mHC)", (), ()),
    _b("hc_gates", "[attr eps_mode: inside (default, rsqrt(mean+eps)) | outside_sqrt (ERNIE-5.5: 1/(sqrt(mean)+eps)); magnitude = post mult, ERNIE 2.0] mHC gates of one stream site: mix = rms(x.flat) @ fn.T; pre = sigmoid + hc_eps, post = magnitude * sigmoid, comb = sinkhorn(softmax) [iters]; returns (pre [T, hc], post [T, hc], comb [T, hc, hc]); the pre of a site is consumed by the NEXT site (single-pass mHC)", ("hc", "eps", "hc_eps", "magnitude", "iters"), ("fn", "base", "scale"), n_out=3),
    _b("hc_pre_norm", "fused mHC site (graph/fuse_mhc): hc_gates -> hc_collapse(x, pre) -> rmsnorm(norm_eps, norm) in one block; returns (normed layer input [T, D], post [T, hc], comb [T, hc, hc]); attrs as hc_gates", ("hc", "eps", "hc_eps", "magnitude", "iters", "norm_eps"), ("fn", "base", "scale", "norm?"), n_out=3),
    _b("hc_residual_pre_norm", "fused hc_residual(x, post0, out0, comb0) of the previous site + hc_pre_norm of the next one; returns (new stream [T, hc, D], normed layer input, post, comb)", ("hc", "eps", "hc_eps", "magnitude", "iters", "norm_eps"), ("fn", "base", "scale", "norm?"), n_out=4),
    _b("hc_pre_norm_ext", "fused staggered mHC site (DS4.1): hc_gates(x) -> (pre_next, post, comb) + hc_collapse(x, pre_in) -> rmsnorm(norm_eps, norm); returns (normed layer input, pre_next, post, comb)", ("hc", "eps", "hc_eps", "magnitude", "iters", "norm_eps"), ("fn", "base", "scale", "norm?"), n_out=4),
    _b("hc_residual_pre_norm_ext", "fused staggered hc_residual(xp, post0, out0, comb0) + hc_pre_norm_ext(x, pre_in); returns (new stream [T, hc, D], normed layer input, pre_next, post, comb)", ("hc", "eps", "hc_eps", "magnitude", "iters", "norm_eps"), ("fn", "base", "scale", "norm?"), n_out=5),
    _b("mean_streams", "[T, S, D] -> [T, D] mean over the streams", (), ()),
    _b("hc_collapse", "collapse the hc streams: sum_h pre[h] * x[:, h] -> [T, D] (fp32 sum, x dtype); pre omitted = identity (stream 0). Final collapse before the head of any hc model (DS4.1: the last site's pre; Hy4 hyper_head = gates + this)", ("hc",), ()),
    _b("row_select", "keep the rows a consumer needs: rows (graph input) 'last' -> x[-1:], 'all' -> x (head on needed rows only, no [T, V] logits in serving)", (), ()),
    _b("hyper_head", "[attr eps_mode as hc_gates] output site: same gates as hyper_connection, returns cur [T, D] (rms * norm) only", ("hc", "eps", "hc_eps"), ("fn", "base", "scale", "norm")),
    _b("engram", "n-gram hash lookup rows (per-layer token embedding) gated into the streams", ("ngram", "heads", "hc"), ("kv", "kv_b", "lookup_norm", "gate", "hc_scale", "pre_gamma", "table"), stateful="ngram",
       image=ImageRule(mute=True, cut=False)),    # its references mute the rows and may look back into the image
    _b("kpool_indexer", "DSA indexer: pooled K (compressor) scores, top-k selection -> allow mask [T, N]", ("n_head", "head_dim", "top_k", "kpool", "select_tail", "rope_dim", "rope_base", "eps"),
       ("attn_k", "attn_q_b", "k_norm", "proj", "ape", "gate", "norm?", "value?", "k_norm_bias?"), stateful="kpool"),
    # recurrent / delta-rule attention and DeepSeek-V4.1 attention (HF-family builders, canonical names)
    _b("gdn", "gated delta-net layer (Qwen3.5/Qwen4Exp): qkv + z + a/b projections, causal conv, delta-rule recurrence, gated rmsnorm, output projection. Optional attrs: n_hh > 1 = gated DeltaProduct (qkv = q [n_k dk] | k [n_k, n_hh, dk] | v [n_v, n_hh, dv], b = beta [n_v, n_hh]: per token the decay once, then n_hh delta-rule updates, q reads after the last); gate_first = gated rmsnorm as rmsnorm(o * act(z)) (Mamba2 norm_before_gate=False); lower_bound = the least log decay (absent: none)", ("n_k", "n_v", "dk", "dv", "conv_k", "eps"), ("qkv", "z", "a", "b", "conv", "A_log", "dt_bias", "norm", "o"), stateful="recurrent", fixed=("conv", "rec")),
    _b("kda", "kimi delta-attention layer (GLM-5): qkv, low-rank f / g gates, beta, causal conv, delta-rule recurrence, output norm; output projection o inside the block (like gdn)", ("heads", "dk", "dv", "conv_k", "eps"), ("qkv", "f_a", "f_b", "g_a", "g_b", "b", "conv", "A_log", "dt_bias", "o_norm", "o"), stateful="recurrent"),
    _b("hc_gated_mix", "gated hyper-connection mixer (Qwen4Exp): grouped +1 rmsnorm, low-rank silu down/up sigmoid stream mix, optional 2*sigmoid injection gate", ("hc", "eps"), ("norm", "down", "up", "inject?"), n_out=2),
    _b("token_indexer", "DSA lightning indexer over per-token keys (DeepSeek-V3.2 / Mistral 5 form, NoPE): q = wq(LayerNorm(x)) [H, d], k = LayerNorm(wk x) [d] cached, w = wts(x) * d^-0.5 H^-0.5; score[t, s] = sum_h w[t, h] relu(q[t, h] . k[s]) over visible s; returns None while every row sees <= top_k keys (= dense causal), else bool allow [T, N] of each row's top_k; equal scores (relu-0) -> the earliest keys", ("n_head", "head_dim", "top_k", "eps"), ("q_norm", "q_norm_bias", "wq", "wk", "k_norm", "k_norm_bias", "wts"), stateful="idx"),
    _b("qsa_indexer", "Qwen Sparse Attention block-mean top-k indexer: returns None <= budget or bool allow mask [T, N] past budget", ("n_head", "head_dim", "budget", "compress_ratio", "rope_dim", "rope_base", "eps"), ("qk", "q_norm", "k_norm"), stateful="qsa", fixed=("tail_k", "blk_k")),
    _b("ple_ngram", "per-layer hashed n-gram embedding (Qwen4Exp PLE): SSD-sharded trellis rows + per-head bias, or one table of rows (GGUF, no bias), key/value gated stream + dilated short conv", ("hc", "eps", "ngram_size", "heads_per_ngram", "eos_token_id", "conv_k"), ("key", "value", "norm_key", "norm_query", "norm_conv", "conv1d", "head_bias?", "head_offsets", "head_vocab_sizes", "layer_multipliers", "table"), stateful="ple", fixed=("conv",),
       image=ImageRule(mute=False, cut=False)),   # transformers: raw ids hashed, nothing muted
    _b("attn_mla_dsa", "MLA-DSA attention: q (low-rank) and one shared kv latent head, rope, sliding window + optional compressed pool / indexer selection, sinks, grouped low-rank output (o_a, o_b)", ("n_head", "head_dim", "rope_dim", "window", "ratio", "eps"), ("q_a", "q_a_norm", "q_b", "kv", "kv_a_norm", "sinks", "o_a", "o_b", "compressor_kv?", "compressor_gate?", "compressor_norm?", "indexer_k?", "indexer_k_norm?", "indexer_proj?", "indexer_q_b?"), stateful="kv"),
    _b("engram_qk", "q / k-gated engram: hashed n-gram rows of the table, q / k / kv projections, gated into the streams", ("layer", "eps"), ("q", "k", "kv", "table"), stateful="ngram",
       image=ImageRule(mute=True, cut=True)),     # official inference/engram.py = mlx-vlm NgramHashState
    _b("rope_head_norm", "per-head (optionally weightless-rmsnorm'd) interleaved rotary on the last rope_dim dims of every head, optional YaRN (attrs yarn_factor / yarn_orig / beta_fast / beta_slow), optional inverse (de-rotation); x [T, H*hd]", ("n_head", "head_dim", "rope_dim", "base"), ()),
    _b("attn_swa_pool", "single-kv-head (k = v) attention: sliding window + gated-pool compressed entries (ratio tokens -> 1 entry, softmax(score + ape) weighted, rmsnorm, rope at block start) + a sink logit; q [T, H*hd] and kv [T, hd] already roped, x = the layer input rows the compressor reads", ("n_head", "head_dim", "rope_dim", "window", "ratio", "eps", "base"), ("sinks", "ckv?", "cgate?", "cape?", "cnorm?"), stateful="kv"),
    _b("swa_kv_append", "write kv rows [T, hd] (already normed + roped) at positions pos into the window state of an attn_swa_pool stage without attending (DSpark context rows); returns kv", ("window", "head_dim"), (), stateful="kv"),
    _b("group_linear", "grouped projection: x [T, G*K] -> [T, G*R], weight [G*R, K] (group g reads its K slice and its R rows)", ("groups",), ("weight",)),
    _b("sigmoid_gate", "x * sigmoid(g) [attr round_sigmoid: round the sigmoid to the gate dtype first (ERNIE attention output gate, fused_sigmoid_mul)]", (), ()),
    _b("add_f32", "residual add computed and returned in fp32 whatever the stream dtype (graph/router_fp32 mode 2: an fp32 shadow of the residual stream)", (), ()),
    _b("add", "residual add (optional broadcast scale weight)", (), ("scale?",)),
    _b("moe_route", "router: sigmoid|sigmoid_stable|sigmoid_logit|softmax scores (+ selection bias; sigmoid_logit: the bias is added to the logits), top-k, renormalise, scale [attr n_routers: R routers fused in router [R*E, H], scores = sum of R sigmoids; scale may be a per-expert tensor (ERNIE multi_router_topk)]", ("top_k", "score", "norm"), ("router", "bias?", "scale?")),
    _b("moe_experts", "grouped expert FFN (gate_up | down, per-expert scales, situ / swiglu activation)", ("act", "n_expert"), ("gate_up?", "gate?", "up?", "down", "gate_up_scale?", "down_scale?")),
    _b("lm_head", "hidden -> logits (optional softcap, unpadded vocab)", ("vocab", "softcap"), ("weight",)),
    _b("kv_tq_write", "KV format: quantise", ("bits",), ()),
    _b("kv_tq_read", "KV format: dequantise", ("bits", "dim"), ()),
]}


# spec v2 additions. Signatures in kyojin_core/backend.py; no kernel yet.
CATALOG.update({b.name: b for b in [
    _b("layernorm", "LayerNorm (vision towers, some heads)", ("eps",), ("weight?", "bias?")),
    _b("hc_mix", "hyper-connections (Hy4 / mHC): n residual streams, per-layer learned read / write / mix", ("n_streams",), ("weight",), stateful="hc"),
    _b("engram_lookup", "engram: hashed n-gram memory rows gathered for the current tokens, projected and added", ("n_gram",), ("table", "proj?"),
       image=ImageRule(mute=True, cut=False)),    # no kernel, no builder yet: whoever writes one checks its reference
    _b("kpool_index", "kpool indexer: pooled keys score key blocks, returns the top blocks each query attends", ("topk", "block"), ("wq", "wk"), stateful="kv"),
    _b("attn_sparse_dsa", "DeepSeek sparse attention: lightning-indexer top-k keys, MLA (absorbed) over them; optional per-head attention sink (ERNIE softmax_offset): one extra logit per head, unscaled, zero value", ("n_head", "kv_lora", "rope_dim", "topk"), ("k_b", "v_b", "sinks?"), stateful="kv"),
    _b("attn_linear", "linear attention, kind gdn (gated delta-net) | kda (Kimi delta), recurrent state + short conv", ("kind", "heads", "head_dim"), (), stateful="rec"),
    _b("moe_latent", "latent MoE: experts in a down-projected latent space (shared latent in / out projections); optional latent_norm = RMSNorm(latent) of the routed sum before latent_out (ERNIE)", ("act", "n_expert"), ("latent_in", "latent_out", "down", "gate_up?", "gate?", "up?", "latent_norm?")),
    _b("moe_decode", "fused MoE decode site (graph/fuse_moe), inputs (x [, xe = experts row when an explicit projection feeds them]): moe_route(x) -> top-k -> moe_experts | moe_latent (attr experts) [-> + plain shared dense_mlp, weights shared_*]; returns (sel, w, y); combine order routed k = 0..top_k-1 then shared", ("top_k", "score", "norm", "act", "n_expert", "experts"), ("router", "bias?", "scale?", "gate_up?", "gate?", "up?", "down", "gate_up_scale?", "down_scale?", "latent_in?", "latent_out?", "latent_norm?", "shared_gate?", "shared_up?", "shared_down?"), n_out=3),
    _b("linear_pe", "GEMV with folded glue (graph/fuse_gemv): ins (x [, aux]), params pro ('' | rmsnorm, + eps, weight norm) and epi ('' | add | sigmoid_gate | sigmoid_gate_g), weight weight; = rmsnorm -> linear -> add / sigmoid_gate, same roundings", ("pro", "epi"), ("weight", "norm?")),
    _b("vha_postmix", "VHA cross-head low-rank mix o <- (I + V U^T) o over the head axis (ERNIE-5.5), mix folded in the weight dtype", ("n_head",), ("U", "V")),
    _b("logit_multimax", "multimax logit transform x + t0 relu(r0-x) + t1 relu(x-r1) + t2 relu(r2-x)^2 + t3 relu(x-r3)^2, every primitive rounded to the logits dtype (ERNIE-5.5, after lm_head)", (), ("ranges", "ts")),
    _b("vision_encode", "vision tower + projector -> image rows (virtual ids, server VID_BASE)", (), ("tower",)),
    _b("kv_write", "KV format: encode K / V rows (bf16 / fp16 / q8 / int8 / tq3 / tq4)", ("fmt",), ()),
    _b("kv_read", "KV format: decode stored K / V rows", ("fmt", "dim"), ()),
]})

@dataclass
class Node:
    id: str
    block: str
    ins: tuple                      # value names
    outs: tuple                     # value names
    params: dict = field(default_factory=dict)
    weights: dict = field(default_factory=dict)     # role -> tensor name (resolved by the weights loader)
    state: str = ""                 # state slot name (kv / conv history), "" = stateless
    tags: dict = field(default_factory=dict)        # free metadata (layer, app, phase) - never used for dispatch


class GraphError(ValueError):
    pass


def readers(nodes) -> dict:
    """value name -> indices (in `nodes`) of the nodes that read it"""
    r = {}
    for i, n in enumerate(nodes):
        for v in n.ins:
            r.setdefault(v, []).append(i)
    return r


def rewrite(g, drop, repl):
    """new Graph: `g` with the nodes at indices `drop` removed and those at `repl` (index -> Node) substituted; a replaced index wins over a drop"""
    return replace(g, nodes=[repl.get(k, nd) for k, nd in enumerate(g.nodes) if k in repl or k not in drop], source=g if g.source is None else g.source)


def node_kwargs(n, weight, strict: bool = True) -> dict:
    """the keyword arguments of node n's block call: its params + its weights resolved through `weight(name)`; strict: a missing
    required weight (role not marked `?` in the catalog) raises GraphError"""
    kw = dict(n.params)
    spec = CATALOG[n.block] if strict else None
    for role, name in n.weights.items():
        t = weight(name)
        if strict and t is None and (role + "?") not in spec.weights:
            raise GraphError(f"{n.id}: weight {name} ({role}) not found")
        kw[role] = t
    return kw


@dataclass
class Graph:
    model_type: str
    config: dict
    inputs: tuple                   # external value names (e.g. "tokens", "pos")
    outputs: tuple
    nodes: list
    states: dict = field(default_factory=dict)       # slot -> {"kind": "kv"|"conv", ...shape params}
    source: Graph | None = field(default=None, repr=False, compare=False)      # the graph as built, when this one is a rewrite of it (every Executor fuses its own copy)

    def required_blocks(self) -> set:
        return {n.block for n in self.nodes}

    def weight_names(self, optional=False) -> set:
        out = set()
        for n in self.nodes:
            spec = CATALOG[n.block]
            for role, name in n.weights.items():
                if optional or not (role + "?") in spec.weights:
                    out.add(name)
        return out

    def validate(self, catalog: dict = None) -> None:
        cat = catalog or CATALOG
        seen = set(self.inputs)
        ids = set()
        for n in self.nodes:
            if n.id in ids:
                raise GraphError(f"duplicate node id {n.id}")
            ids.add(n.id)
            if n.block not in cat:
                raise GraphError(f"{n.id}: block {n.block} not in the catalog")
            spec = cat[n.block]
            miss = [p for p in spec.params if p not in n.params]
            if miss:
                raise GraphError(f"{n.id} ({n.block}): missing params {miss}")
            roles = {w.rstrip("?") for w in spec.weights}
            bad = [r for r in n.weights if r not in roles]
            if bad:
                raise GraphError(f"{n.id} ({n.block}): unknown weight roles {bad}")
            need = [w for w in spec.weights if not w.endswith("?") and w not in n.weights]
            if need:
                raise GraphError(f"{n.id} ({n.block}): missing weights {need}")
            if spec.stateful and not n.state:
                raise GraphError(f"{n.id} ({n.block}): stateful block without a state slot")
            if n.state and n.state not in self.states:
                raise GraphError(f"{n.id}: state slot {n.state} not declared")
            for v in n.ins:
                if v not in seen:
                    raise GraphError(f"{n.id}: input value {v} is not produced before")
            seen.update(n.outs)
        miss = [o for o in self.outputs if o not in seen]
        if miss:
            raise GraphError(f"outputs not produced: {miss}")

    def summary(self) -> dict:
        from collections import Counter
        return {"model_type": self.model_type, "nodes": len(self.nodes), "blocks": dict(Counter(n.block for n in self.nodes)),
                "states": len(self.states), "weights": len(self.weight_names(optional=True))}
