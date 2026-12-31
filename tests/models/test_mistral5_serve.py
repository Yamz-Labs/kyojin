"""A Mistral-native pack served end to end on CPU: a tiny NemoChonk-shaped checkpoint written in the release layout (consolidated.safetensors with
BF16 projections, MXFP4 U8 experts + e8m0 scales, params.json with dsa + mtp, tekken.json) goes through load_pack (params.json config, q|k|v
concat table, MxStack experts, tekken tokenizer, mistral5 chat family) and the HTTP server; the reply == an in-process greedy oracle on the
same pack, with and without the MTP drafter (KYOJIN_SPEC). The math itself is checked in test_mistral_large5.py."""
from __future__ import annotations

import base64
import glob
import json
import os
import shutil
import sys

import numpy as np
import pytest

torch = pytest.importorskip("torch")

REPO = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, REPO)
from tests.server.test_serve_generic import SCRATCH, Server, oracle  # noqa: E402

from kyojin_core.chat.mistral5 import render_prompt  # noqa: E402

PATTERN = "M-M*EMEM-*"
SPECIALS = {0: "<unk>", 1: "<s>", 2: "</s>", 3: "[INST]", 4: "[/INST]", 5: "[AVAILABLE_TOOLS]", 6: "[/AVAILABLE_TOOLS]", 7: "[TOOL_RESULTS]",
            8: "[/TOOL_RESULTS]", 9: "[TOOL_CALLS]", 10: "[IMG]", 11: "<pad>", 12: "[IMG_BREAK]", 13: "[IMG_END]", 17: "[SYSTEM_PROMPT]",
            18: "[/SYSTEM_PROMPT]", 32: "[ARGS]", 34: "[THINK]", 35: "[/THINK]", 36: "[MODEL_SETTINGS]", 37: "[/MODEL_SETTINGS]"}
N_SP = 40
MERGES = [b"he", b"ll", b"hell", b"hello", b" t", b"th", b"the", b"in", b" in"]
V = N_SP + 256 + len(MERGES)
D, NH, HD, NK, NV, DK, DV, NHH, E, TOPK, FF, LAT, HID = 64, 4, 16, 4, 4, 8, 4, 3, 8, 3, 64, 32, 48
PARAMS = {"dim": D, "n_layers": len(PATTERN), "n_heads": NH, "n_kv_heads": 1, "head_dim": HD, "hidden_dim": HID, "norm_eps": 1e-5, "vocab_size": V,
          "hybrid_layer_pattern": PATTERN, "nope": "nope", "squared_relu_tanh_clamp_scale": 4.0,
          "gdp": {"n_qk_heads": NK, "n_v_heads": NV, "qk_head_dim": DK, "v_head_dim": DV, "conv_kernel_size": 4, "output_gate": "mamba2",
                  "decay": {"activation": "softplus", "lower_bound": None}, "num_householder": NHH},
          "moe": {"num_experts": E, "num_experts_per_tok": TOPK, "routed_scale": 3.16, "expert_hidden_dim": FF, "expert_latent_dim": LAT,
                  "renorm_strategy": "NORMALIZED_SIGMOID", "router_bias_space": "score"},
          "dsa": {"topk": 8, "n_heads": 2, "head_dim": 8, "rope_head_dim": 0, "norm_eps": 1e-6, "sharing": "off,off,off,full,off,off,off,off,off,shared"},
          "mtp": {"n_layers": 1, "depth": 3, "is_moe": True, "shortcut_moe": True, "nope": "nope", "norm_strategy": "megatron", "dspark": None,
                  "ragged_attention": None, "dsa": {"topk": 8, "n_heads": 2, "head_dim": 8, "rope_head_dim": 0, "norm_eps": 1e-6, "sharing": None}},
          "residual": {"wide_residual": {"num_residuals": 3, "retention": {"init": 0.999, "max_forget": 0.1}}}}


def _mxfp4(w: np.ndarray):
    """float [N, K] -> (U8 [N, K/2] OCP e2m1 pairs low nibble first, U8 e8m0 [N, K/32]): the exact values the pack will hold"""
    grid = np.array([0, 0.5, 1, 1.5, 2, 3, 4, 6], np.float32)
    N, K = w.shape
    blk = w.reshape(N, K // 32, 32)
    e = np.clip(np.ceil(np.log2(np.abs(blk).max(-1) / 6 + 1e-30)), -20, 20).astype(np.int32)
    x = blk / np.exp2(e)[..., None]
    code = np.abs(np.abs(x)[..., None] - grid).argmin(-1).astype(np.uint8) | np.where(x < 0, 8, 0).astype(np.uint8)
    code = code.reshape(N, K)
    return (code[:, 0::2] | (code[:, 1::2] << 4)).astype(np.uint8), (e + 127).astype(np.uint8)


def _tensors(seed=0):
    g = np.random.default_rng(seed)
    T = {}

    def bf(name, *shape, sc=None, base=None):
        a = g.standard_normal(shape).astype(np.float32) * (sc if sc is not None else 1 / np.sqrt(shape[-1]))
        T[name] = torch.from_numpy(a + (base or 0)).to(torch.bfloat16)

    def f32(name, *shape, sc=1.0):
        T[name] = torch.from_numpy(g.standard_normal(shape).astype(np.float32) * sc)

    def experts(P):
        for e in range(E):
            for w, (n, k) in (("w1", (FF, LAT)), ("w2", (LAT, FF))):
                q, s = _mxfp4(g.standard_normal((n, k)).astype(np.float32) / np.sqrt(k))
                T[f"{P}.experts.{e}.{w}.weight"], T[f"{P}.experts.{e}.{w}.weight_scale"] = torch.from_numpy(q), torch.from_numpy(s)

    def moe(P):
        bf(f"{P}.gate.weight", E, D); f32(f"{P}.router_biases", E, sc=0.05)
        bf(f"{P}.routed_expert_down_proj.weight", LAT, D); bf(f"{P}.routed_expert_up_proj.weight", D, LAT)
        bf(f"{P}.routed_expert_norm.weight", LAT, sc=0.1, base=1); bf(f"{P}.shortcut_moe_pre_norm.weight", D, sc=0.1, base=1)
        bf(f"{P}.shared_experts.w1.weight", FF, D); bf(f"{P}.shared_experts.w2.weight", D, FF)
        experts(P)

    def indexer(X):
        bf(f"{X}.q_input_norm.weight", D, sc=0.1, base=1); bf(f"{X}.q_input_norm.bias", D, sc=0.1); bf(f"{X}.wq_b.weight", 16, D)
        bf(f"{X}.wk.weight", 8, D); bf(f"{X}.k_norm.weight", 8, sc=0.1, base=1); bf(f"{X}.k_norm.bias", 8, sc=0.1); bf(f"{X}.weights_proj.weight", 2, D)

    def conn(p):
        bf(f"{p}.reader.read_logit", 3, sc=1.0); bf(f"{p}.writer.write_logit", 3, sc=1.0); bf(f"{p}.writer.discount.retention_logit", 3, sc=1.0)

    bf("tok_embeddings.weight", V, D, sc=1.0); bf("output.weight", V, D); bf("norm.weight", D, sc=0.1, base=1); bf("wide_residual_readout.read_logit", 3, sc=1.0)
    from kyojin_core.graph.builders.wide_stream_hybrid import blocks_of
    for mk, i, fk, j in blocks_of(PATTERN):
        L = f"layers.{i}"
        conn(f"{L}.attention_connection"); bf(f"{L}.attention_norm.weight", D, sc=0.1, base=1)
        A = f"{L}.attention"
        if mk == "M":
            bf(f"{A}.wq.weight", NK * DK, D); bf(f"{A}.wk.weight", NK * NHH * DK, D); bf(f"{A}.wv.weight", NV * NHH * DV, D)
            for p, n in (("q", NK * DK), ("k", NK * NHH * DK), ("v", NV * NHH * DV)):
                bf(f"{A}.{p}_conv1d.weight", n, 4, sc=0.5)
            bf(f"{A}.w_beta.weight", NV * NHH, D); bf(f"{A}.w_decay.weight", NV, D); bf(f"{A}.wo_gate.weight", NV * DV, D)
            bf(f"{A}.wo.weight", D, NV * DV); bf(f"{A}.o_norm.weight", NV * DV, sc=0.1, base=1)
            f32(f"{A}.decay.A_log", NV, sc=0.5); f32(f"{A}.decay.dt_bias", NV, sc=0.5)
        else:
            bf(f"{A}.wq.weight", NH * HD, D); bf(f"{A}.wk.weight", HD, D); bf(f"{A}.wv.weight", HD, D); bf(f"{A}.wo.weight", D, NH * HD)
            if i == 3:
                indexer(f"{A}.indexer")
        if fk == "-":
            F = f"layers.{j}"
            conn(f"{F}.ffn_connection"); bf(f"{F}.ffn_norm.weight", D, sc=0.1, base=1)
            bf(f"{F}.ffn.ffn.w1.weight", HID, D); bf(f"{F}.ffn.ffn.w2.weight", D, HID)
        elif fk == "E":
            conn(f"{L}.ffn_connection"); bf(f"{L}.ffn_norm.weight", D, sc=0.1, base=1); bf(f"{L}.shortcut_moe_reader.read_logit", 3, sc=1.0)
            moe(L)
    P = "mtp_layers.0"
    bf("mtp_linear.weight", D, 2 * D); bf("mtp_norm.weight", D, sc=0.1, base=1); bf("mtp_norm_e.weight", D, sc=0.1, base=1); bf("mtp_norm_h.weight", D, sc=0.1, base=1)
    bf(f"{P}.attention_norm.weight", D, sc=0.1, base=1); bf(f"{P}.ffn_norm.weight", D, sc=0.1, base=1)
    bf(f"{P}.attention.wq.weight", NH * HD, D); bf(f"{P}.attention.wk.weight", HD, D); bf(f"{P}.attention.wv.weight", HD, D); bf(f"{P}.attention.wo.weight", D, NH * HD)
    indexer(f"{P}.attention.indexer")
    moe(P)
    return T


def _tekken():
    sp = [{"rank": r, "token_str": SPECIALS.get(r, f"<SPECIAL_{r}>"), "is_control": True} for r in range(N_SP)]
    toks = [bytes([b]) for b in range(256)] + MERGES
    return {"config": {"pattern": r"[^\r\n\p{L}\p{N}]?[\p{Lu}\p{Lt}\p{Lm}\p{Lo}\p{M}]*[\p{Ll}\p{Lm}\p{Lo}\p{M}]+|\p{N}| ?[^\s\p{L}\p{N}]+[\r\n/]*|\s*[\r\n]+|\s+(?!\S)|\s+",
                       "num_vocab_tokens": V, "default_vocab_size": V, "default_num_special_tokens": N_SP, "version": "v15"},
            "vocab": [{"rank": i, "token_bytes": base64.b64encode(b).decode(), "token_str": None} for i, b in enumerate(toks)], "special_tokens": sp}


VD, VL, VH, VI, VP, VM, VMAX = 32, 2, 2, 48, 4, 2, 64             # tiny Pixtral tower (patch 4, merge 2, max 64 px) feeding the D-wide trunk
VENC = {"image_token_id": 10, "image_break_token_id": 12, "image_end_token_id": 13, "intermediate_size": VI, "num_hidden_layers": VL,
        "num_attention_heads": VH, "mm_projector_id": "patch_merge", "spatial_merge_size": VM, "hidden_size": VD, "num_channels": 3,
        "image_size": VMAX, "max_image_size": VMAX, "patch_size": VP, "rope_theta": 10000.0, "add_pre_mm_projector_layer_norm": True,
        "adapter_bias": False, "projector_gelu_tanh_approximate": True}


def _vision(seed=3):
    g = torch.Generator().manual_seed(seed)

    def r(*sh, scale=0.1):
        return (torch.randn(*sh, generator=g) * scale).to(torch.bfloat16)
    w = {"vision_encoder.patch_conv.weight": r(VD, 3, VP, VP), "vision_encoder.ln_pre.weight": 1 + r(VD), "pre_mm_projector_norm.weight": 1 + r(VD),
         "patch_merger.merging_layer.weight": r(VD, VD * VM * VM), "vision_language_adapter.w_in.weight": r(D, VD),
         "vision_language_adapter.w_out.weight": r(D, D, scale=0.3)}
    for i in range(VL):
        b = f"vision_encoder.transformer.layers.{i}."
        for n in ("wq", "wk", "wv", "wo"):
            w[b + f"attention.{n}.weight"] = r(VD, VD)
        w[b + "attention_norm.weight"], w[b + "ffn_norm.weight"] = 1 + r(VD), 1 + r(VD)
        w[b + "feed_forward.w1.weight"], w[b + "feed_forward.w3.weight"], w[b + "feed_forward.w2.weight"] = r(VI, VD), r(VI, VD), r(VD, VI)
    return w


@pytest.fixture(scope="module")
def pack():
    from safetensors.torch import save_file
    root = os.path.join(SCRATCH, f"mistral5_tiny_{os.getpid()}")
    shutil.rmtree(root, ignore_errors=True)
    os.makedirs(root)
    T = {**_tensors(), **_vision()}
    names = sorted(T)
    half = len(names) // 2
    files = {"consolidated-00001-of-00002.safetensors": names[:half], "consolidated-00002-of-00002.safetensors": names[half:]}
    for f, ns in files.items():
        save_file({n: T[n].contiguous() for n in ns}, os.path.join(root, f))
    json.dump({"metadata": {}, "weight_map": {n: f for f, ns in files.items() for n in ns}}, open(os.path.join(root, "consolidated.safetensors.index.json"), "w"))
    json.dump({**PARAMS, "vision_encoder": VENC}, open(os.path.join(root, "params.json"), "w"))
    json.dump(_tekken(), open(os.path.join(root, "tekken.json"), "w"))
    yield root
    shutil.rmtree(root, ignore_errors=True)
    # the server processes cache the built tokenizer under the real home (tests/conftest.py redirects only this process)
    for built in glob.glob(os.path.expanduser(f"~/.cache/kyojin/gguf_tok/{os.path.basename(root)}-*")):
        shutil.rmtree(built, ignore_errors=True)


@pytest.fixture(scope="module")
def pk(pack):
    from kyojin_core.server.graph_engine import load_pack
    return load_pack(pack, "cpu")


def test_load_pack_reads_the_params_json_pack(pk):
    assert pk.model_type == "mistral_large5" and pk.family == "mistral5"
    assert pk.eos == {2}
    ids = pk.tokenizer.encode("[INST]hello the[/INST]")
    assert ids[0] == 3 and ids[-1] == 4 and N_SP + 256 + 3 in ids and len(ids) < 2 + len("hello the")      # controls + BPE merges
    assert pk.tokenizer.decode(ids[1:-1]) == "hello the"
    st = pk.weights("layers.3.experts.up.weight")                       # MXFP4 experts as a stack, decoded on use
    assert st.shape == (E, FF, LAT) and float(st[0].abs().max()) > 0


@pytest.mark.parametrize("spec", ["0", "1"])
def test_served_reply_equals_oracle(pack, pk, spec):
    srv = Server(pack, os.path.join(SCRATCH, f"server_mistral5_spec{spec}_{os.getpid()}.log"), env={"KYOJIN_SPEC": spec})
    try:
        msgs = [{"role": "user", "content": "hello there, the inn"}]
        c, js = srv.post({"messages": msgs, "max_tokens": 24, "temperature": 0, "reasoning_effort": "low"})
        exp, stopped = oracle(pk, render_prompt(msgs, None, "low"), 24)
        assert c == 200, js
        m = js["choices"][0]["message"]
        got = (m.get("reasoning_content") or "") + (m.get("content") or "")
        assert got.strip() == exp.replace("[THINK]", "").replace("[/THINK]", "").strip(), (m, exp)     # the parser strips the reply ends
        assert js["usage"]["completion_tokens"] >= 1
    finally:
        srv.close()


def _reply(js):
    m = js["choices"][0]["message"]
    return ((m.get("reasoning_content") or "") + (m.get("content") or "")).strip()


def _exp(pk, msgs, n):
    exp, _ = oracle(pk, render_prompt(msgs, None, "low"), n)
    return exp.replace("[THINK]", "").replace("[/THINK]", "").strip()


@pytest.mark.parametrize("spec", ["0", "1"])
def test_concurrent_users_and_kept_session_equal_oracle(pack, pk, spec):
    """3 concurrent users (batched steps over gdn / indexer / kv slots, the DSA mask live past top_k 8) and a second turn that reuses the
    kept session (prefix hit over recurrent + indexer state): every reply == its solo greedy oracle"""
    import threading
    srv = Server(pack, os.path.join(SCRATCH, f"server_mistral5_multi{spec}_{os.getpid()}.log"), env={"KYOJIN_SPEC": spec, "KYOJIN_PC_MIN": "4"})
    try:
        users = ["hello there", "the inn the inn the hell", "in"]
        ns = [20, 14, 26]
        got = {}

        def one(i):
            got[i] = srv.post({"messages": [{"role": "user", "content": users[i]}], "max_tokens": ns[i], "temperature": 0, "reasoning_effort": "low"})
        ts = [threading.Thread(target=one, args=(i,)) for i in range(3)]
        [t.start() for t in ts]
        [t.join(120) for t in ts]
        for i in range(3):
            assert got[i][0] == 200, got[i]
            assert _reply(got[i][1]) == _exp(pk, [{"role": "user", "content": users[i]}], ns[i]), i
        m1 = [{"role": "user", "content": "first question about the hell inn"}]
        c, js1 = srv.post({"messages": m1, "max_tokens": 12, "temperature": 0, "reasoning_effort": "low"})
        m2 = m1 + [{"role": "assistant", "content": js1["choices"][0]["message"].get("content") or ""}, {"role": "user", "content": "and the second"}]
        c, js2 = srv.post({"messages": m2, "max_tokens": 12, "temperature": 0, "reasoning_effort": "low"})
        assert c == 200 and _reply(js2) == _exp(pk, m2, 12)
        assert js2["usage"]["prompt_tokens_details"]["cached_tokens"] > 0
    finally:
        srv.close()


def _png(h, w, seed):
    import io
    Image = pytest.importorskip("PIL.Image")
    a = (np.random.default_rng(seed).random((h, w, 3)) * 255).astype(np.uint8)
    b = io.BytesIO()
    Image.fromarray(a).save(b, format="PNG")
    return b.getvalue()


def _image_oracle(pack, pk, msgs, pngs, n):
    """in-process greedy: mistral5 template (one [IMG] per image) -> vision.expand -> the tower rows REPLACE the span embeddings (overlay)"""
    from kyojin_core import vision
    from kyojin_core.graph.exec import Executor
    v = vision.load(pack, "cpu")
    ids = pk.tokenizer.encode(str(render_prompt(msgs, None, "low", images=[])))
    ids, spans = v.expand(ids, [v.plan(p) for p in pngs])
    real = v.real_ids(ids)
    ex = Executor(pk.graph, pk.backend, pk.weights, new_state=pk.new_state)
    ex.patch = {"embed": lambda out: vision.overlay(out, spans, 0)}
    lg = ex.run(tokens=torch.tensor(real), pos=torch.arange(len(real)))["logits"]
    ex.patch = {}
    out = [int(lg[-1].argmax())]
    while len(out) < n and out[-1] not in pk.eos:
        lg = ex.run(tokens=torch.tensor([out[-1]]), pos=torch.tensor([len(real) + len(out) - 1]))["logits"]
        out.append(int(lg[-1].argmax()))
    cut = next((i for i, t in enumerate(out) if t in pk.eos), len(out))
    return pk.tokenizer.decode(out[:cut]).replace("[THINK]", "").replace("[/THINK]", "").strip(), len(real)


@pytest.mark.parametrize("spec", ["0", "1"])
def test_image_request_equals_overlay_oracle(pack, pk, spec):
    """OpenAI image_url parts (2 images, a 24x40 and a 16x16 PNG) served through the generic vision path (vision.wire -> [IMG] spans ->
    tower rows overlaid at prefill) == the in-process overlay oracle; a text-only control proves the image changes the reply"""
    srv = Server(pack, os.path.join(SCRATCH, f"server_mistral5_img{spec}_{os.getpid()}.log"), env={"KYOJIN_SPEC": spec})
    try:
        pngs = [_png(24, 40, 1), _png(16, 16, 2)]
        url = [{"type": "image_url", "image_url": {"url": "data:image/png;base64," + base64.b64encode(p).decode()}} for p in pngs]
        msgs = [{"role": "user", "content": [url[0], {"type": "text", "text": "the inn"}, url[1], {"type": "text", "text": "hello there"}]}]
        c, js = srv.post({"messages": msgs, "max_tokens": 20, "temperature": 0, "reasoning_effort": "low"})
        assert c == 200, js
        exp, n_prompt = _image_oracle(pack, pk, msgs, pngs, 20)
        assert _reply(js) == exp, (js, exp)
        assert js["usage"]["prompt_tokens"] == n_prompt
        txt = [{"role": "user", "content": "the inn hello there"}]
        assert _exp(pk, txt, 20) != exp
    finally:
        srv.close()
