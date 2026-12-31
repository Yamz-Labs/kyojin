"""Two synthetic tiny families for the profiler tests and the doc example (no pack, CPU, random fp32 weights), built from catalog blocks only:
  dense: GQA decoder, one full-attention layer + one sliding-window layer, q/k head norms, dense MLP, untied head
  moe:   MLA (absorbed, latent kv) decoder, MoE FFN (router + stacked experts + shared expert), tied head
Weight names follow the llama.cpp tensor layout (blk.<i>.<..>) so the safetensors-header byte model of tools/mac_ceiling_profile.py reads them too."""
from __future__ import annotations

from kyojin_core.graph.spec import Graph, Node

FAMILIES = ("dense", "moe")
DIMS = dict(D=32, NH=4, NKV=2, HD=8, F=48, E=8, K=2, V=96, NL=2, R=16, P=4, WIN=16)


def _graph(kind: str, d: dict) -> Graph:
    D, NH, NKV, HD, F, E, K, V, NL, R, P, WIN = (d[k] for k in ("D", "NH", "NKV", "HD", "F", "E", "K", "V", "NL", "R", "P", "WIN"))
    nodes, states = [], {}

    def add(id_, block, ins, outs, params=None, weights=None, state=""):
        nodes.append(Node(id_, block, tuple(ins), tuple(outs), params or {}, weights or {}, state, {}))
        return outs

    cur = add("embed", "embed", ["tokens"], ["h"], {"norm_eps": 0.0}, {"table": "token_embd.weight"})[0]
    for i in range(NL):
        L, t = f"blk.{i}", f"l{i}"
        x = add(f"{t}.an", "rmsnorm", [cur], [f"{t}.x"], {"eps": 1e-6}, {"weight": f"{L}.attn_norm.weight"})[0]
        if kind == "dense":
            win = WIN if i % 2 else 0
            states[f"kv{i}"] = {"kind": "kv", "n_kv": NKV, "head_dim": HD, "window": win, "glob": not win}
            q, k, v = (add(f"{t}.{c}", "linear", [x], [f"{t}.{c}"], {}, {"weight": f"{L}.attn_{c}.weight"})[0] for c in "qkv")
            q = add(f"{t}.qn", "head_norm_clip", [q], [f"{t}.qn"], {"heads": NH, "dim": HD, "mode": "rms", "clip": 1e-6}, {"scale": f"{L}.attn_q_norm.weight"})[0]
            k = add(f"{t}.kn", "head_norm_clip", [k], [f"{t}.kn"], {"heads": NKV, "dim": HD, "mode": "rms", "clip": 1e-6}, {"scale": f"{L}.attn_k_norm.weight"})[0]
            q = add(f"{t}.qr", "rope_heads", [q, "pos"], [f"{t}.qr"], {"dims": HD, "base": 1e4})[0]
            k = add(f"{t}.kr", "rope_heads", [k, "pos"], [f"{t}.kr"], {"dims": HD, "base": 1e4})[0]
            o = add(f"{t}.attn", "attn_gqa", [q, k, v, "pos"], [f"{t}.o"], {"n_head": NH, "n_kv": NKV, "head_dim": HD, "window": win}, state=f"kv{i}")[0]
        else:
            states[f"kv{i}"] = {"kind": "kv", "kv_lora": R, "rope_dim": P}
            q = add(f"{t}.q", "linear", [x], [f"{t}.q"], {}, {"weight": f"{L}.attn_q.weight"})[0]
            q = add(f"{t}.qr", "rope_heads", [q, "pos"], [f"{t}.qr"], {"dims": P, "base": 1e4, "head_dim": HD, "mode": "norm"})[0]
            kva = add(f"{t}.kva", "linear", [x], [f"{t}.kva"], {}, {"weight": f"{L}.attn_kv_a_mqa.weight"})[0]
            o = add(f"{t}.attn", "attn_mla", [q, kva, "pos"], [f"{t}.o"], {"n_head": NH, "kv_lora": R, "rope_dim": P, "window": 0, "rope_base": 1e4},
                    {"k_b": f"{L}.attn_k_b.weight", "v_b": f"{L}.attn_v_b.weight"}, state=f"kv{i}")[0]
        o = add(f"{t}.o", "linear", [o], [f"{t}.op"], {}, {"weight": f"{L}.attn_output.weight"})[0]
        cur = add(f"{t}.res1", "add", [cur, o], [f"{t}.r1"])[0]
        y = add(f"{t}.fn", "rmsnorm", [cur], [f"{t}.y"], {"eps": 1e-6}, {"weight": f"{L}.ffn_norm.weight"})[0]
        if kind == "dense":
            f = add(f"{t}.mlp", "dense_mlp", [y], [f"{t}.ffn"], {"act": "swiglu"},
                    {"gate": f"{L}.ffn_gate.weight", "up": f"{L}.ffn_up.weight", "down": f"{L}.ffn_down.weight"})[0]
        else:
            sel = add(f"{t}.route", "moe_route", [y], [f"{t}.sel", f"{t}.w"], {"top_k": K, "score": "softmax", "norm": True, "scale": 1.0},
                      {"router": f"{L}.ffn_gate_inp.weight"})
            f = add(f"{t}.experts", "moe_experts", [y, sel[0], sel[1]], [f"{t}.ffn"], {"act": "swiglu", "n_expert": E},
                    {"gate": f"{L}.ffn_gate_exps.weight", "up": f"{L}.ffn_up_exps.weight", "down": f"{L}.ffn_down_exps.weight"})[0]
            s = add(f"{t}.shared", "dense_mlp", [y], [f"{t}.sh"], {"act": "swiglu"},
                    {"gate": f"{L}.ffn_gate_shexp.weight", "up": f"{L}.ffn_up_shexp.weight", "down": f"{L}.ffn_down_shexp.weight"})[0]
            f = add(f"{t}.fsum", "add", [f, s], [f"{t}.fs"])[0]
        cur = add(f"{t}.res2", "add", [cur, f], [f"{t}.out"])[0]
    cur = add("out_norm", "rmsnorm", [cur], ["hidden"], {"eps": 1e-6}, {"weight": "output_norm.weight"})[0]
    add("head", "lm_head", [cur], ["logits"], {"vocab": V, "softcap": 0.0}, {"weight": "output.weight" if kind == "dense" else "token_embd.weight"})
    cfg = {"model_type": f"tiny-{kind}", "block_count": NL, "embedding_length": D, "vocab_size": V, "tie_word_embeddings": kind == "moe"}
    return Graph(f"tiny-{kind}", cfg, ("tokens", "pos"), ("logits",), nodes, states)


def shapes(kind: str, d: dict = DIMS) -> dict:
    """weight name -> logical shape (torch order: out, in; experts stacked first)"""
    D, NH, NKV, HD, F, E, V, NL, R, P = (d[k] for k in ("D", "NH", "NKV", "HD", "F", "E", "V", "NL", "R", "P"))
    sh = {"token_embd.weight": (V, D), "output_norm.weight": (D,)}
    if kind == "dense":
        sh["output.weight"] = (V, D)
    for i in range(NL):
        L = f"blk.{i}."
        sh.update({L + "attn_norm.weight": (D,), L + "ffn_norm.weight": (D,), L + "attn_q.weight": (NH * HD, D), L + "attn_output.weight": (D, NH * HD)})
        if kind == "dense":
            sh.update({L + "attn_k.weight": (NKV * HD, D), L + "attn_v.weight": (NKV * HD, D), L + "attn_q_norm.weight": (HD,), L + "attn_k_norm.weight": (HD,),
                       L + "ffn_gate.weight": (F, D), L + "ffn_up.weight": (F, D), L + "ffn_down.weight": (D, F)})
        else:
            nope = HD - P
            sh.update({L + "attn_kv_a_mqa.weight": (R + P, D), L + "attn_k_b.weight": (NH, R, nope), L + "attn_v_b.weight": (NH, HD, R),
                       L + "ffn_gate_inp.weight": (E, D), L + "ffn_gate_exps.weight": (E, F, D), L + "ffn_up_exps.weight": (E, F, D),
                       L + "ffn_down_exps.weight": (E, D, F), L + "ffn_gate_shexp.weight": (F, D), L + "ffn_up_shexp.weight": (F, D), L + "ffn_down_shexp.weight": (D, F)})
    return sh


class Stack:
    """stacked experts [E, out, in] in the reference-backend shape (`.mm(e, x)`, `.n_in`)"""

    def __init__(self, t):
        self.t, self.n_in, self.shape = t, int(t.shape[-1]), tuple(t.shape)
        self.nbytes = t.numel() * t.element_size()

    def mm(self, e, x):
        return x @ self.t[e].T


class MlxPackedExperts:
    """MLX form of the stacked swiglu experts: the backend's packed path calls down(x, sel, w) (gate [E, F, D], up [E, F, D], down [E, D, F])"""
    packed = True

    def __init__(self, mx, gate, up, down):
        self.mx, self.g, self.u, self.d = mx, gate, up, down
        self.shape = tuple(down.shape)

    def __call__(self, x, sel, w):
        mx = self.mx
        y = None
        for k in range(sel.shape[-1]):
            e = sel[:, k]
            g = (mx.take(self.g, e, axis=0) @ x[:, :, None]).squeeze(-1)
            u = (mx.take(self.u, e, axis=0) @ x[:, :, None]).squeeze(-1)
            a = g * mx.sigmoid(g) * u
            o = (mx.take(self.d, e, axis=0) @ a[:, :, None]).squeeze(-1) * w[:, k:k + 1].astype(a.dtype)
            y = o if y is None else y + o
        return y.astype(x.dtype)


def family(kind: str, seed: int = 0, device: str = "cpu"):
    """-> (graph, weights callable name -> fp32 tensor, {name: (fmt, nbytes, shape)})"""
    import torch
    if kind not in FAMILIES:
        raise ValueError(f"fake-tiny family {kind!r} (known: {FAMILIES})")
    g = _graph(kind, DIMS)
    gen = torch.Generator().manual_seed(seed)
    W, meta = {}, {}
    for n, s in shapes(kind).items():
        if len(s) == 1:
            t = 1.0 + 0.05 * torch.randn(*s, generator=gen)
        else:
            t = torch.randn(*s, generator=gen) * (1.0 / s[-1] ** 0.5)
        W[n] = Stack(t.to(device)) if "_exps." in n else t.to(device)
        meta[n] = ("f32", t.numel() * 4, tuple(s))
    missing = g.weight_names() - set(W)
    if missing:
        raise AssertionError(f"tiny {kind}: no weight for {sorted(missing)}")
    return g, W.get, meta
