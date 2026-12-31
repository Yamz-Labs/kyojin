"""tools/mac_ceiling_profile.py is graph-driven: op classes from the blocks + dataflow of the graph, bytes/token from the config + real shard headers.
Two families on CPU with tiny models: ERNIE-5.5 (mHC, latent MoE, HCA + MLA, per-expert keys) and Qwen (GQA, stacked experts, shared expert, tied / untied head)."""
import json, os, struct, sys

import pytest

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "..", "tools"))
import mac_ceiling_profile as cp  # noqa: E402
from kyojin_core.graph.builders import build  # noqa: E402

D, NH, NKV, HD, E, K, F, V, NL = 32, 4, 2, 8, 4, 2, 16, 64, 2


# ---------------------------------------------------------------------------------------------------------------------------- fixtures
def qwen_cfg(mt="qwen3moe"):
    return {"model_type": mt, "block_count": NL, "embedding_length": D, "attention.layer_norm_rms_epsilon": 1e-6, "attention.head_count": NH,
            "attention.head_count_kv": NKV, "attention.key_length": HD, "expert_used_count": K, "expert_count": E, "vocab_size": V}


def qwen_names(moe=True, tied=False):
    n = {"token_embd.weight", "output_norm.weight"} | (set() if tied else {"output.weight"})
    for i in range(NL):
        L = f"blk.{i}."
        n |= {L + x for x in ("attn_norm.weight", "ffn_norm.weight", "attn_q.weight", "attn_k.weight", "attn_v.weight", "attn_output.weight", "attn_q_norm.weight", "attn_k_norm.weight")}
        n |= {L + x for x in (("ffn_gate_inp.weight", "ffn_gate_exps.weight", "ffn_up_exps.weight", "ffn_down_exps.weight", "ffn_gate_shexp.weight", "ffn_up_shexp.weight",
                               "ffn_down_shexp.weight") if moe else ("ffn_gate.weight", "ffn_up.weight", "ffn_down.weight"))}
    return n


def qwen_shapes(names):
    sh = {"token_embd.weight": (V, D), "output.weight": (V, D), "output_norm.weight": (D,)}
    per = {"attn_norm.weight": (D,), "ffn_norm.weight": (D,), "attn_q.weight": (NH * HD, D), "attn_k.weight": (NKV * HD, D), "attn_v.weight": (NKV * HD, D),
           "attn_output.weight": (D, NH * HD), "attn_q_norm.weight": (HD,), "attn_k_norm.weight": (HD,), "ffn_gate_inp.weight": (E, D), "ffn_gate_exps.weight": (E, F, D),
           "ffn_up_exps.weight": (E, F, D), "ffn_down_exps.weight": (E, D, F), "ffn_gate_shexp.weight": (F, D), "ffn_up_shexp.weight": (F, D), "ffn_down_shexp.weight": (D, F),
           "ffn_gate.weight": (F, D), "ffn_up.weight": (F, D), "ffn_down.weight": (D, F)}
    return {n: sh[n] if n in sh else per[n.split(".", 2)[2]] for n in names}


def prod(s):
    r = 1
    for x in s:
        r *= x
    return r


def write_pack(dirname, shapes, elt=2):
    """a pack with real safetensors headers (zero payload) of `shapes` at `elt` bytes per element; returns the dir"""
    hdr, off = {}, 0
    for k, s in shapes.items():
        nb = prod(s) * elt
        hdr[k] = {"dtype": "F16", "shape": list(s), "data_offsets": [off, off + nb]}
        off += nb
    h = json.dumps(hdr).encode()
    os.makedirs(dirname, exist_ok=True)
    with open(os.path.join(dirname, "model.safetensors"), "wb") as f:
        f.write(struct.pack("<Q", len(h)) + h + b"\0" * off)
    return str(dirname)


ERNIE_BASE = json.load(open(os.path.join(HERE, "..", "ernie55", "data", "config.json")))
ERNIE_SMALL = dict(num_hidden_layers=6, hidden_size=64, head_dim=32, qk_rope_head_dim=8, num_attention_heads=4, o_groups=2, o_lora_rank=16, q_lora_rank=16,
                   sliding_window=16, hybrid_mla_num_attention_heads=4, hybrid_mla_kv_lora_rank=16, hybrid_mla_qk_rope_head_dim=8, hybrid_mla_qk_nope_head_dim=8,
                   hybrid_mla_v_head_dim=8, hybrid_mla_q_lora_rank=16, n_routed_experts=8, num_experts_per_tok=2, moe_latent_size=16, moe_intermediate_size=16,
                   intermediate_size=32, vocab_size=96, compress_ratios=[128, 128, -2, 128, 128, -2])


@pytest.fixture(autouse=True)
def _tiny_ernie(monkeypatch):
    from kyojin_core.graph.builders import hc_hybrid as B55
    monkeypatch.setattr(B55, "map_config", lambda c: None)          # the strict checks pin the 43-layer 4096-wide model (same as tests/ernie55/test_sessions.py)


def ernie_cfg():
    c = dict(ERNIE_BASE, **ERNIE_SMALL)
    c.pop("quantization_config", None)
    return c


def by_block(g, cls):
    out = {}
    for n in g.nodes:
        out.setdefault(n.block, set()).add(cls[n.id])
    return out


# ---------------------------------------------------------------------------------------------------------------------------- classifier
def test_classify_qwen_moe():
    g = build(qwen_cfg(), qwen_names())
    cls = cp.classify_graph(g)
    b = by_block(g, cls)
    assert b["attn_gqa"] == {"attention"} and b["rope_heads"] == {"attention"} and b["head_norm_clip"] == {"attention"}
    assert b["rmsnorm"] == {"norms"} and b["moe_route"] == {"router"} and b["moe_experts"] == {"moe_experts"} and b["lm_head"] == {"lm_head"}
    assert b["dense_mlp"] == {"shared_expert"}                       # reads the same normed input as the moe nodes
    assert b["embed"] == {"other"} and b["add"] == {"other"}
    assert b["linear"] == {"attention"}                              # q/k/v (forward to attention) and o (backward from attention)
    assert set(cls) == {n.id for n in g.nodes} and set(cls.values()) <= set(cp.CLASSES)
    assert cp.attention_variants(g) == {"attn_gqa": NL}


def test_classify_qwen_dense():
    g = build(qwen_cfg("qwen3"), qwen_names(moe=False))
    cls = cp.classify_graph(g)
    b = by_block(g, cls)
    assert b["dense_mlp"] == {"dense_mlp"} and "moe_route" not in b and b["linear"] == {"attention"}
    assert sum(1 for c in cls.values() if c == "router" or c == "moe_experts") == 0


def test_classify_ernie():
    g = build(ernie_cfg())
    cls = cp.classify_graph(g)
    b = by_block(g, cls)
    for hc in ("hc_gates", "hc_collapse", "hc_residual", "expand_streams", "hyper_head"):
        assert b[hc] == {"mhc"}, hc
    assert b["moe_latent"] == {"moe_experts"} and b["moe_route"] == {"router"} and b["rmsnorm"] == {"norms"}
    assert {"lm_head"} == b["lm_head"] and b["logit_multimax"] == {"lm_head"}
    assert b["attn_swa_pool"] == {"attention"} and b["attn_mla"] == {"attention"}
    assert b["linear"] == {"attention"} and b.get("group_linear", {"attention"}) == {"attention"} and b.get("vha_postmix", {"attention"}) == {"attention"}
    shared = {cls[n.id] for n in g.nodes if n.block == "dense_mlp" and n.id.endswith(".shared")}
    dense = {cls[n.id] for n in g.nodes if n.block == "dense_mlp" and not n.id.endswith(".shared")}
    assert shared == {"shared_expert"} and dense == {"dense_mlp"}     # layer 0 is a plain MLP, the MoE layers' shared expert is separate
    assert set(cls.values()) <= set(cp.CLASSES) and cp.attention_variants(g) == {"attn_swa_pool": 4, "attn_mla": 2}


def test_shares_sum_and_unknown_nodes_zero():
    g = build(qwen_cfg(), qwen_names())
    t = {n.id: 1.0 for n in g.nodes}
    sh = cp.shares_from_nodes(t, g)
    assert sum(sh.values()) == len(g.nodes) and sh["router"] == NL and sh["moe_experts"] == NL
    assert cp.shares_from_nodes({}, g)["attention"] == 0.0


# ---------------------------------------------------------------------------------------------------------------------------- bytes / ceiling
@pytest.mark.parametrize("tied", [False, True])
def test_bytes_qwen_moe_stacked(tmp_path, tied):
    names = qwen_names(tied=tied)
    shapes = qwen_shapes(names)
    g = build(qwen_cfg(), names)
    pk = write_pack(tmp_path, shapes)
    idx = cp.shard_index(pk)
    bm = cp.byte_model({k: v[0] for k, v in idx.items()}, qwen_cfg(), g, {k: v[1] for k, v in idx.items()})
    sz = {k: prod(s) * 2 for k, s in shapes.items()}
    exps = {k: b for k, b in sz.items() if "_exps" in k}
    emb = sz["token_embd.weight"]
    assert bm["topk"] == K and bm["n_expert"] == E and bm["moe_layers"] == NL and bm["tied_embeddings"] is tied
    assert bm["experts_total_bytes"] == sum(exps.values())
    assert bm["routed_bytes_per_token"] == pytest.approx(sum(exps.values()) / E * K)          # top-k of E experts per layer, from the graph
    dense = sum(b for k, b in sz.items() if k not in exps and k != "token_embd.weight")
    assert bm["dense_bytes"] == dense                                                       # shared experts + router + attention + (untied) head, never the table
    assert bm["shared_expert_bytes"] == sum(b for k, b in sz.items() if "shexp" in k)
    head = emb if tied else 0                                                               # tied: the head reads the whole table
    assert bm["active_bytes_per_token"] == pytest.approx(dense + head + emb / V + sum(exps.values()) / E * K)


def test_kv_bytes_gqa_window_and_ctx():
    g = build(qwen_cfg(), qwen_names())
    assert cp.kv_bytes(g, 100) == NL * 100 * 2 * NKV * HD * 2
    assert cp.kv_bytes(g, 0) == 0
    for n in g.nodes:                                                    # a sliding window caps the rows
        if n.block == "attn_gqa":
            n.params["window"] = 16
    assert cp.kv_bytes(g, 100) == NL * 16 * 2 * NKV * HD * 2 and cp.kv_bytes(g, 8) == NL * 8 * 2 * NKV * HD * 2


def test_decode_prefill_ceiling_arithmetic_qwen(tmp_path):
    names = qwen_names()
    pk = write_pack(tmp_path, qwen_shapes(names))
    g = build(qwen_cfg(), names)
    idx = cp.shard_index(pk)
    bm = cp.byte_model({k: v[0] for k, v in idx.items()}, qwen_cfg(), g, {k: v[1] for k, v in idx.items()})
    bw = 1e9
    c = cp.decode_ceiling(bm, g, 64, bw)
    assert c["bytes"] == bm["active_bytes_per_token"] + cp.kv_bytes(g, 64)
    assert c["ms"] == pytest.approx(1000 * c["bytes"] / bw) and c["tok_s"] == pytest.approx(bw / c["bytes"])
    p1 = cp.prefill_ceiling(bm, g, 1, 0, bw, None, 4.0)               # a chunk of 1 token reads top-k/E of the experts: the decode figure (no embedding table)
    assert p1["bytes_per_chunk"] == pytest.approx(bm["dense_bytes"] + bm["routed_bytes_per_token"])
    big = cp.prefill_ceiling(bm, g, 4096, 0, bw, None, 4.0)           # a long chunk reads every expert once
    assert big["bytes_per_chunk"] == pytest.approx(bm["dense_bytes"] + bm["experts_total_bytes"], rel=1e-6) and big["bound"] == "bandwidth"
    pc = cp.prefill_ceiling(bm, g, 256, 0, bw, 1e3, 4.0)              # tiny flops -> compute bound
    assert pc["bound"] == "compute" and pc["tok_s"] == pc["compute_tok_s"]


def _old_kv(cfg, ctx):                                                   # the pre-generalisation, config-driven ERNIE formula (oracle)
    tot = 0.0
    vd, rope, win = int(cfg.get("v_head_dim", 512)), int(cfg.get("qk_rope_head_dim", 64)), int(cfg.get("sliding_window", 128))
    for r in cfg["compress_ratios"][:int(cfg["num_hidden_layers"])]:
        tot += ctx * (vd + rope) * 2 if r in (-2, 0, 1) else (min(ctx, win) + ctx / abs(r)) * vd * 2
    return tot


def test_kv_bytes_ernie_matches_old_formula_on_the_real_shape():
    c = dict(ERNIE_BASE)
    c.pop("quantization_config", None)
    g = build(c)
    for ctx in (1024, 8192, 32768):
        assert cp.kv_bytes(g, ctx) == pytest.approx(_old_kv(c, ctx))


def test_bytes_ernie_per_expert_keys(tmp_path):
    c = ernie_cfg()
    g = build(c)
    Dm, LAT, FFm, Em, Vm = c["hidden_size"], c["moe_latent_size"], c["moe_intermediate_size"], c["n_routed_experts"], c["vocab_size"]
    sh = {"model.embed_tokens.weight": (Vm, Dm), "lm_head.weight": (Vm, Dm), "model.norm.weight": (Dm,), "mtp.0.proj.weight": (Dm, Dm),
          "model.layers.0.mlp.up_proj.weight": (Dm, Dm), "model.layers.9.self_attn.q_proj.weight": (Dm, Dm)}     # layer 9 >= num_hidden_layers (6): excluded
    for L in range(1, 6):
        p = f"model.layers.{L}.block_sparse_moe"
        sh[p + ".gate.weight"] = (Em, Dm)
        sh[p + ".shared_experts.w1.weight"] = (FFm, Dm)
        for e in range(Em):
            sh[f"{p}.experts.{e}.w1.weight"] = (FFm, LAT); sh[f"{p}.experts.{e}.w2.weight"] = (LAT, FFm)
    pk = write_pack(tmp_path, sh)
    idx = cp.shard_index(pk)
    bm = cp.byte_model({k: v[0] for k, v in idx.items()}, c, g, {k: v[1] for k, v in idx.items()})
    sz = {k: prod(s) * 2 for k, s in sh.items()}
    per_exp = 2 * FFm * LAT * 2
    assert bm["topk"] == c["num_experts_per_tok"] == 2 and bm["moe_layers"] == 5 and bm["tied_embeddings"] is False
    assert bm["routed_bytes_per_token"] == pytest.approx(5 * per_exp * 2)
    assert bm["mtp_bytes_excluded"] == sz["mtp.0.proj.weight"] + sz["model.layers.9.self_attn.q_proj.weight"]
    assert bm["embed_table_bytes"] == sz["model.embed_tokens.weight"] and bm["head_bytes"] == sz["lm_head.weight"]
    assert bm["shared_expert_bytes"] == 5 * FFm * Dm * 2
    assert bm["active_bytes_per_token"] == pytest.approx(bm["dense_bytes"] + sz["model.embed_tokens.weight"] / Vm + 5 * per_exp * 2)
    assert bm["dense_bytes"] >= sz["lm_head.weight"]


def test_byte_model_needs_topk_when_experts_exist():
    with pytest.raises(ValueError):
        cp.byte_model({"a.experts.0.w.weight": 8, "a.experts.1.w.weight": 8}, {"vocab_size": 4}, None)
    bm = cp.byte_model({"a.experts.0.w.weight": 8, "a.experts.1.w.weight": 8}, {"vocab_size": 4, "num_experts_per_tok": 1}, None)   # config fallback, no graph
    assert bm["routed_bytes_per_token"] == 8


# ---------------------------------------------------------------------------------------------------------------------------- tiny models on CPU
def test_profile_tiny_qwen_on_cpu_through_the_core(tmp_path):
    mx = pytest.importorskip("mlx.core")
    import numpy as np
    mx.set_default_device(mx.cpu)
    import mlx.nn as nn
    names = qwen_names()
    shapes = qwen_shapes(names)
    g = build(qwen_cfg(), names)
    rng = np.random.default_rng(0)
    cache = {}

    class Packed:                                                        # the experts object the MLX backend takes as `down=`
        packed = True

        def __init__(s, gt, up, dn):
            s.g, s.u, s.d = gt, up, dn

        def __call__(s, x, sel, w):
            out = mx.zeros(x.shape, dtype=mx.float32)
            for j in range(sel.shape[-1]):
                e = sel[:, j]
                h = nn.silu(mx.einsum("td,tfd->tf", x, s.g[e])) * mx.einsum("td,tfd->tf", x, s.u[e])
                out = out + w[:, j:j + 1] * mx.einsum("tf,tdf->td", h, s.d[e])
            return out.astype(x.dtype)

    def base(n):
        if n not in cache:
            cache[n] = mx.array((np.ones(shapes[n]) if "norm" in n else rng.standard_normal(shapes[n]) * 0.2).astype(np.float32))
        return cache[n]

    def weights(n):
        if n.endswith("ffn_down_exps.weight"):
            L = n[:-len("ffn_down_exps.weight")]
            return Packed(base(L + "ffn_gate_exps.weight"), base(L + "ffn_up_exps.weight"), base(n))
        return base(n)

    eng = cp.CoreEngine(mx, "-", qwen_cfg(), 64, 8, weights=weights, graph=g)
    assert eng.compile is False                                          # dynamic GQA kv: eager
    eng.warm()
    lg = eng.prefill([1, 2, 3, 4, 5, 6]); mx.eval(lg)
    nxt = int(mx.argmax(lg.reshape(-1, lg.shape[-1])[-1]).item())
    mx.eval(eng.step(nxt))
    cls_s, floor = eng.node_profile(nxt, reps=2)
    assert set(cls_s) <= set(cp.CLASSES) and {"attention", "moe_experts", "router", "norms", "lm_head", "shared_expert"} <= set(cls_s)
    assert all(v >= 0 for v in cls_s.values()) and floor > 0


ERNIE_REF = os.environ.get("ERNIE_REF_DIR")


@pytest.mark.skipif(not ERNIE_REF or not os.path.exists(os.path.join(ERNIE_REF or "", "tiny_config.json")), reason="ERNIE_REF_DIR not set")
def test_profile_tiny_ernie_loader_engine_on_cpu(tmp_path):
    mx = pytest.importorskip("mlx.core")
    pytest.importorskip("kyojin_mlx.ernie5_5")
    import numpy as np
    mx.set_default_device(mx.cpu)
    cfg = json.load(open(os.path.join(ERNIE_REF, "tiny_config.json")))
    z = np.load(os.path.join(ERNIE_REF, "ref_out.npz"))
    W = {k: z[k] for k in z.files if not k.startswith(("ref.", "in."))}
    g = build(cfg)
    pk = write_pack(tmp_path, {k: v.shape for k, v in W.items()}, elt=4)
    idx = cp.shard_index(pk)
    bm = cp.byte_model({k: v[0] for k, v in idx.items()}, cfg, g, {k: v[1] for k, v in idx.items()})
    assert bm["topk"] == cfg["num_experts_per_tok"] and bm["moe_layers"] == cfg["num_hidden_layers"] - cfg["first_k_dense_replace"]
    assert bm["mtp_bytes_excluded"] > 0 and bm["active_bytes_per_token"] < bm["pack_bytes"]
    assert cp.decode_ceiling(bm, g, 64, 1e9)["bytes"] == bm["active_bytes_per_token"] + cp.kv_bytes(g, 64)
    eng = cp.LoaderEngine(mx, os.path.join(ERNIE_REF, "ref_out.npz"), cfg, 64, 8)
    eng.warm(); lg = eng.prefill([5, 6, 7, 8]); mx.eval(lg)
    cls_s, _ = eng.node_profile(5, reps=2)
    assert {"attention", "moe_experts", "router", "norms", "lm_head"} <= set(cls_s) and set(cls_s) <= set(cp.CLASSES)
