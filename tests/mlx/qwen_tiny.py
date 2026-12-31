"""Second real model family for the Mac generality proofs: a tiny Qwen3-style decoder (dense GQA + q/k head norm) and a Qwen3-MoE-style one (softmax top-k router + experts),
built by the core graph builder (kyojin_core.graph.builders.moe_gqa, llama.cpp GGUF tensor names) and run by the real MLXBackend on mx.cpu with seeded random fp32 weights."""
import numpy as np

import mlx.core as mx

from kyojin_core.backends.mlx import MLXBackend
from kyojin_core.backends.mlx_mla import new_state
from kyojin_core.graph.builders import build

V, D, NH, NKV, HD, F, E, K, NL = 40, 32, 4, 2, 8, 48, 6, 2, 2


class Experts:
    """packed experts object of the MLX backend contract: experts(x, sel, w) -> sum_k w_k * swiglu(x; gate/up/down[sel_k])"""
    packed = True

    def __init__(self, g, u, d):
        self.g, self.u, self.d = g, u, d

    def __call__(self, x, sel, w):
        gg, uu, dd = self.g[sel], self.u[sel], self.d[sel]                      # [T, K, F, D] / [T, K, D, F]
        a = mx.einsum("td,tkfd->tkf", x, gg)
        b = mx.einsum("td,tkfd->tkf", x, uu)
        y = mx.einsum("tkf,tkdf->tkd", (a * mx.sigmoid(a)) * b, dd)
        return (y * w[..., None]).sum(1)


def config(moe):
    c = {"model_type": "qwen3moe" if moe else "qwen3", "block_count": NL, "embedding_length": D, "attention.layer_norm_rms_epsilon": 1e-6, "attention.head_count": NH,
         "attention.head_count_kv": NKV, "attention.key_length": HD, "rope.freq_base": 10000.0, "vocab_size": V}
    if moe:
        c.update(expert_used_count=K, expert_count=E)
    return c


def weights(moe, seed=7):
    r = np.random.default_rng(seed)
    f = lambda *s, sc=0.3: mx.array((r.normal(size=s) * sc).astype(np.float32))
    W = {"token_embd.weight": f(V, D, sc=1.0), "output_norm.weight": 1 + f(D, sc=.1), "output.weight": f(V, D, sc=.5)}
    for i in range(NL):
        L = f"blk.{i}"
        W.update({f"{L}.attn_norm.weight": 1 + f(D, sc=.1), f"{L}.ffn_norm.weight": 1 + f(D, sc=.1), f"{L}.attn_q.weight": f(NH * HD, D), f"{L}.attn_k.weight": f(NKV * HD, D),
                  f"{L}.attn_v.weight": f(NKV * HD, D), f"{L}.attn_output.weight": f(D, NH * HD), f"{L}.attn_q_norm.weight": 1 + f(HD, sc=.1), f"{L}.attn_k_norm.weight": 1 + f(HD, sc=.1)})
        if moe:
            W[f"{L}.ffn_gate_inp.weight"] = f(E, D, sc=1.0)
            W[f"{L}.ffn_gate_exps.weight"], W[f"{L}.ffn_up_exps.weight"] = f(E, F, D), f(E, F, D)
            W[f"{L}.ffn_down_exps.weight"] = Experts(W[f"{L}.ffn_gate_exps.weight"], W[f"{L}.ffn_up_exps.weight"], f(E, D, F))
        else:
            W.update({f"{L}.ffn_gate.weight": f(F, D), f"{L}.ffn_up.weight": f(F, D), f"{L}.ffn_down.weight": f(D, F)})
    return W


def make(moe, backend=None, W=None):
    """-> (graph, backend, weights fn, new_state)"""
    W = W or weights(moe)
    g = build(config(moe), set(W))
    return g, backend or MLXBackend(), W.get, new_state
