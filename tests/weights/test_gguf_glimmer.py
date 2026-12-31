"""Muse Glimmer 1.5 (GGUF arch muse-glimmer, table glimmer, `gguf_via: foreign`): every GGUF kind reaches the canonical name the
norm-sandwich GQA builder binds; the four per-layer centered norms carry the converter's +1 and are undone (`minus1`) here while the
synthesized q/k norm weights and the plain output_norm pass untouched; the config comes from the GGUF metadata the way llama.cpp
(src/models/muse-glimmer.cpp) reads it; the builder graph runs on TorchRef and matches a hand-written reference forward
(weightless embed norm, centered norms, gated GQA, sliding window on sliding_attention layers, neox rope only where
layer_rope_theta != 0, lm_head * output_multiplier then tanh softcap)."""
import math

import pytest
pytest.importorskip("torch")
import numpy as np
import torch
import torch.nn.functional as F

from kyojin_core.backends.torch_ref import TorchRef, new_state
from kyojin_core.graph import Executor, builders, build
from kyojin_core.weights import gguf_foreign as GX
from kyojin_core.weights.ids import gguf_arch as FN
from kyojin_core.weights.names import family_for_gguf_arch, load_table
from kyojin_core.weights.tensor import Tensor

ARCH = "muse-glimmer"
N = 4                                                  # 3 sliding + 1 full (NoPE), the [Local, Local, Local, Global] pattern
D, I, V = 32, 48, 40
NH, NKV, HD = 4, 2, 8
QK_SCALE = 3.87
MULT = 0.19611613513818404
SOFT = 20.0
THETA = 500000.0
SWA = 3
KINDS = ["attn_norm", "ffn_norm", "post_attention_norm", "post_ffw_norm", "attn_q", "attn_k", "attn_v", "attn_gate", "attn_output",
         "attn_q_norm", "attn_k_norm", "ffn_gate", "ffn_up", "ffn_down"]


def _kv():
    p = ARCH + "."
    return {"general.architecture": ARCH, p + "block_count": N, p + "context_length": 4096, p + "embedding_length": D,
            p + "feed_forward_length": I, p + "attention.head_count": NH, p + "attention.head_count_kv": NKV,
            p + "attention.key_length": HD, p + "attention.value_length": HD, p + "attention.layer_norm_rms_epsilon": 1e-5,
            p + "rope.freq_base": THETA, p + "rope.freq_base_swa": THETA, p + "rope.dimension_count": HD,
            p + "final_logit_softcapping": SOFT, p + "logit_scale": MULT, p + "attention.sliding_window": SWA,
            p + "attention.sliding_window_pattern": [True, True, True, False], p + "vocab_size": V}


class _T:
    def __init__(self, ne):
        self.ne = ne


class _G:
    def __init__(self):
        self.kv = _kv()
        self.tensors = {"token_embd.weight": _T([D, V]), "output_norm.weight": _T([D]), "output.weight": _T([D, V])}
        for i in range(N):
            for k in KINDS:
                self.tensors[f"blk.{i}.{k}.weight"] = _T([D, D])


def _canon(name):
    return GX.canon_name(load_table("glimmer"), name, ARCH, _kv())


def test_table_opts_in():
    assert family_for_gguf_arch(ARCH) == "glimmer"
    assert GX.opted_in(load_table("glimmer"))
    assert load_table("glimmer").model_types == ["muse_glimmer", "muse_glimmer_text"]


def test_names_reach_the_builder_names():
    got = {f"blk.0.{k}.weight": _canon(f"blk.0.{k}.weight") for k in KINDS}
    for k in ("token_embd.weight", "output_norm.weight", "output.weight"):
        got[k] = _canon(k)
    missing = sorted(k for k, v in got.items() if v is None)
    assert not missing, missing
    assert got["token_embd.weight"] == "embed.weight" and got["output.weight"] == "head.weight" and got["output_norm.weight"] == "final_norm.weight"
    assert got["blk.0.attn_norm.weight"] == "layers.0.attn_norm.weight"
    assert got["blk.0.ffn_norm.weight"] == "layers.0.ffn_norm.weight"
    assert got["blk.0.post_attention_norm.weight"] == "layers.0.attn_post_norm.weight"
    assert got["blk.0.post_ffw_norm.weight"] == "layers.0.ffn_post_norm.weight"
    assert got["blk.0.attn_gate.weight"] == "layers.0.attn.gate.weight"
    assert got["blk.0.attn_q_norm.weight"] == "layers.0.attn.q_norm.weight"
    assert got["blk.0.attn_k_norm.weight"] == "layers.0.attn.k_norm.weight"


def test_only_the_four_centered_norms_are_unshifted():
    a = np.array([1.5, 0.25, -0.5, 2.0], np.float32)
    mk = lambda n: Tensor(n, n, "f32", (4,), a.nbytes, lambda: a.view(np.uint8))
    for k in ("attn_norm", "ffn_norm", "post_attention_norm", "post_ffw_norm"):
        t = mk(f"blk.0.{k}.weight")
        got = GX.transform(t, ARCH, _kv())
        assert np.array_equal(np.frombuffer(memoryview(got.view()).cast("B"), np.float32), a - 1.0), k
    for n in ("blk.0.attn_q_norm.weight", "blk.0.attn_k_norm.weight", "output_norm.weight", "blk.0.attn_gate.weight"):
        t = mk(n)
        assert GX.transform(t, ARCH, _kv()) is t, n


def test_config_from_metadata():
    c = FN._CONFIG["glimmer"](_G(), ARCH)
    assert c["hidden_size"] == D and c["intermediate_size"] == I and c["num_hidden_layers"] == N
    assert c["num_attention_heads"] == NH and c["num_key_value_heads"] == NKV and c["head_dim"] == HD
    assert c["layer_types"] == ["sliding_attention", "sliding_attention", "sliding_attention", "full_attention"]
    assert c["layer_rope_theta"] == [THETA, THETA, THETA, 0]
    assert c["sliding_window"] == SWA and c["final_logit_softcapping"] == SOFT
    assert c["output_multiplier"] == pytest.approx(MULT, rel=1e-6)
    assert c["rms_norm_eps"] == pytest.approx(1e-5) and c["post_norm_eps"] == 1e-8
    assert c["vocab_size"] == V and c["tie_word_embeddings"] is False
    g = FN.gguf_config(_G())
    assert g["model_type"] == "muse_glimmer_text" and g["architectures"] == ["MuseGlimmerForConditionalGeneration"]


def test_config_refuses_rope_scaling():
    g = _G()
    g.kv[ARCH + ".rope.scaling.type"] = "linear"
    with pytest.raises(Exception, match="rope.scaling"):
        FN._CONFIG["glimmer"](g, ARCH)


def _config():
    return dict(model_type="muse_glimmer_text", hidden_size=D, vocab_size=V, num_hidden_layers=2, num_attention_heads=NH,
                num_key_value_heads=NKV, head_dim=HD, intermediate_size=I, rms_norm_eps=1e-5, post_norm_eps=1e-8,
                hidden_activation="silu", layer_types=["sliding_attention", "full_attention"], layer_rope_theta=[THETA, 0],
                sliding_window=SWA, qk_scale_factor=QK_SCALE, final_logit_softcapping=SOFT, output_multiplier=MULT,
                tie_word_embeddings=False, rope_parameters={"rope_theta": THETA, "rope_type": "default"})


def _weights(weighted_qk):
    torch.manual_seed(7)
    W = {"embed.weight": torch.randn(V, D) * 0.1, "final_norm.weight": torch.ones(D) + torch.randn(D) * 0.05,
         "head.weight": torch.randn(V, D) * 0.1}
    for i in range(2):
        L = f"layers.{i}"
        for n in ("attn_norm", "attn_post_norm", "ffn_norm", "ffn_post_norm"):
            W[f"{L}.{n}.weight"] = torch.randn(D) * 0.05                 # centered norm weights (x * (1 + w))
        W[f"{L}.attn.q.weight"] = torch.randn(NH * HD, D) * 0.1
        W[f"{L}.attn.k.weight"] = torch.randn(NKV * HD, D) * 0.1
        W[f"{L}.attn.v.weight"] = torch.randn(NKV * HD, D) * 0.1
        W[f"{L}.attn.gate.weight"] = torch.randn(NH * HD, D) * 0.1
        W[f"{L}.attn.o.weight"] = torch.randn(D, NH * HD) * 0.1
        W[f"{L}.mlp.gate.weight"] = torch.randn(I, D) * 0.1
        W[f"{L}.mlp.up.weight"] = torch.randn(I, D) * 0.1
        W[f"{L}.mlp.down.weight"] = torch.randn(D, I) * 0.1
        if weighted_qk:                                              # GGUF: synthesized q_norm = qk_scale * ones, k_norm = ones
            W[f"{L}.attn.q_norm.weight"] = torch.full((HD,), QK_SCALE)
            W[f"{L}.attn.k_norm.weight"] = torch.ones(HD)
    return W


def _rms(x, eps):
    return x * torch.rsqrt(x.float().pow(2).mean(-1, keepdim=True) + eps).to(x.dtype)


def _rope_neox(x, pos, hd, base):
    T = x.shape[0]
    xh = x.reshape(T, -1, hd).float()
    inv = 1.0 / (base ** (torch.arange(0, hd, 2, dtype=torch.float32) / hd))
    ang = pos.float()[:, None] * inv[None, :]
    emb = torch.cat([ang, ang], -1)
    c, s = emb.cos()[:, None, :], emb.sin()[:, None, :]
    rot = torch.cat([-xh[..., hd // 2:], xh[..., :hd // 2]], -1)
    return (xh * c + rot * s).reshape(x.shape)


def _ref_forward(cfg, W, ids):
    Dm, nh, nkv, hd = cfg["hidden_size"], cfg["num_attention_heads"], cfg["num_key_value_heads"], cfg["head_dim"]
    eps, post = cfg["rms_norm_eps"], cfg["post_norm_eps"]
    pos = torch.arange(len(ids))
    h = _rms(W["embed.weight"][ids], eps)                                # weightless embedding norm
    for i in range(cfg["num_hidden_layers"]):
        L = f"layers.{i}"
        win = cfg["sliding_window"] if cfg["layer_types"][i] == "sliding_attention" else 0
        theta = float(cfg["layer_rope_theta"][i])
        x = _rms(h, eps) * (1.0 + W[f"{L}.attn_norm.weight"])
        q = x @ W[f"{L}.attn.q.weight"].T
        k = x @ W[f"{L}.attn.k.weight"].T
        v = x @ W[f"{L}.attn.v.weight"].T
        if f"{L}.attn.q_norm.weight" in W:
            q = _rms(q.reshape(-1, nh, hd), eps) * W[f"{L}.attn.q_norm.weight"]
            k = _rms(k.reshape(-1, nkv, hd), eps) * W[f"{L}.attn.k_norm.weight"]
        else:
            q = _rms(q.reshape(-1, nh, hd), eps) * cfg["qk_scale_factor"]
            k = _rms(k.reshape(-1, nkv, hd), eps)
        q, k = q.reshape(len(ids), -1), k.reshape(len(ids), -1)
        if theta > 0.0:
            q = _rope_neox(q, pos, hd, theta)
            k = _rope_neox(k, pos, hd, theta)
        qh = q.reshape(len(ids), nh, hd)
        kh = k.reshape(len(ids), nkv, hd).repeat_interleave(nh // nkv, 1)
        vh = v.reshape(len(ids), nkv, hd).repeat_interleave(nh // nkv, 1)
        sc = torch.einsum("thd,nhd->htn", qh, kh) / math.sqrt(hd)
        vis = pos[None, :] <= pos[:, None]
        if win:
            vis = vis & ((pos[:, None] - pos[None, :]) < win)
        sc = sc.masked_fill(~vis[None], float("-inf"))
        a = torch.einsum("htn,nhd->thd", torch.softmax(sc, -1), vh).reshape(len(ids), -1)
        a = a * torch.sigmoid(x @ W[f"{L}.attn.gate.weight"].T)
        o = a @ W[f"{L}.attn.o.weight"].T
        o = _rms(o, post) * (1.0 + W[f"{L}.attn_post_norm.weight"])
        r1 = h + o
        x2 = _rms(r1, eps) * (1.0 + W[f"{L}.ffn_norm.weight"])
        f = (F.silu(x2 @ W[f"{L}.mlp.gate.weight"].T) * (x2 @ W[f"{L}.mlp.up.weight"].T)) @ W[f"{L}.mlp.down.weight"].T
        f = _rms(f, post) * (1.0 + W[f"{L}.ffn_post_norm.weight"])
        h = r1 + f
    logits = (_rms(h, eps) * W["final_norm.weight"]) @ W["head.weight"].T
    logits = logits * cfg["output_multiplier"]
    return cfg["final_logit_softcapping"] * torch.tanh(logits / cfg["final_logit_softcapping"])


@pytest.mark.parametrize("weighted_qk", [False, True])
def test_builder_host_style_and_gguf_style_parity(weighted_qk):
    cfg = _config()
    W = _weights(weighted_qk)
    g = build(cfg, set(W.keys()))
    g.validate()
    assert g.states["kv0"]["window"] == SWA and g.states["kv1"]["window"] == 0
    ropes = [n for n in g.nodes if n.block == "rope_heads"]
    assert all(n.params["base"] == THETA and n.params["mode"] == "neox" for n in ropes)
    assert len(ropes) == 2 * 1                                        # 2 (q, k) on layer 0 only: layer 1 is NoPE
    head = [n for n in g.nodes if n.block == "lm_head"][0]
    assert head.params["mult"] == pytest.approx(MULT) and head.params["softcap"] == SOFT

    ids = [3, 7, 1, 12, 5, 9]
    ref = _ref_forward(cfg, W, ids)
    ex = Executor(g, TorchRef("cpu"), W.__getitem__, new_state)
    got = ex.run(tokens=ids, pos=torch.arange(len(ids)))["logits"]
    assert (got - ref).abs().max().item() < 1e-5

    ex2 = Executor(g, TorchRef("cpu"), W.__getitem__, new_state)
    ex2.run(tokens=ids[:4], pos=torch.arange(4))
    l5 = ex2.run(tokens=ids[4:5], pos=torch.tensor([4]))["logits"]
    l6 = ex2.run(tokens=ids[5:6], pos=torch.tensor([5]))["logits"]
    assert (l5[0] - ref[4]).abs().max().item() < 1e-5 and (l6[0] - ref[5]).abs().max().item() < 1e-5


def test_builder_uses_weighted_qk_norm_when_the_pack_names_them():
    cfg = _config()
    W_hf = _weights(False)
    W_gguf = _weights(True)
    g_hf = build(cfg, set(W_hf.keys()))
    g_gguf = build(cfg, set(W_gguf.keys()))
    qn_hf = [n for n in g_hf.nodes if n.id == "l0.qn"][0]
    qn_gg = [n for n in g_gguf.nodes if n.id == "l0.qn"][0]
    assert "weight" not in qn_hf.weights and qn_hf.params["scale"] == QK_SCALE and qn_hf.params["head_dim"] == HD
    assert qn_gg.weights["weight"] == "layers.0.attn.q_norm.weight"


def test_qk_rows_unpermuted_from_the_llama_cpp_norm_layout():
    """conversion/muse_glimmer.py _unpermute_for_rope stores q / k in llama.cpp NORM (interleaved) layout; the canonical HF rows come
    back through the foreign_xform rows gather (rotations stay neox)."""
    from kyojin_core.ext.mlx import foreign_xform as XF
    from kyojin_core.ext.mlx.foreign_gguf import GgufError
    rng = np.random.default_rng(0)
    kv = _kv()
    for rest, h in (("attn_q.weight", NH), ("attn_k.weight", NKV)):
        d = h * HD
        hf = rng.standard_normal((d, 7)).astype(np.float32)
        # converter: view(h, 2, d/h/2, cols).transpose(1, 2) -> stored
        stored = hf.reshape(h, 2, HD // 2, 7).transpose(0, 2, 1, 3).reshape(d, 7)
        xf = XF.plan(f"blk.0.{rest}", "muse-glimmer", kv, rows=d)
        assert xf is not None and xf.post is None and xf.cols is None
        assert len(xf.rows) == d
        assert np.array_equal(stored[xf.rows], hf)
    assert XF.plan("blk.0.attn_q_norm.weight", "muse-glimmer", kv, rows=HD) is None
    assert FN.ARCHS[ARCH].xform == "muse-glimmer"
