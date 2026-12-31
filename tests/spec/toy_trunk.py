# SPDX-License-Identifier: MIT
"""Tiny Qwen3 decoder on TorchRef (CPU) shared by the drafter-contract tests."""
import numpy as np
import pytest

torch = pytest.importorskip("torch")

from kyojin_core.backends.torch_ref import TorchRef  # noqa: E402
from kyojin_core.graph.builders import build  # noqa: E402
from kyojin_core.graph.exec import Executor  # noqa: E402
from kyojin_core.spec.graph_spec import GraphSpec  # noqa: E402

V, D, NH, NKV, HD, F, NL = 40, 32, 4, 2, 8, 48, 2
CFG = {"model_type": "qwen3", "block_count": NL, "embedding_length": D, "attention.layer_norm_rms_epsilon": 1e-6, "attention.head_count": NH,
       "attention.head_count_kv": NKV, "attention.key_length": HD, "rope.freq_base": 10000.0, "vocab_size": V}


def _weights(seed=7):
    r = np.random.default_rng(seed)
    f = lambda *s, sc=0.3: torch.tensor((r.normal(size=s) * sc).astype(np.float32))
    W = {"token_embd.weight": f(V, D, sc=1.0), "output_norm.weight": 1 + f(D, sc=.1), "output.weight": f(V, D, sc=.5)}
    for i in range(NL):
        L = f"blk.{i}"
        W.update({f"{L}.attn_norm.weight": 1 + f(D, sc=.1), f"{L}.ffn_norm.weight": 1 + f(D, sc=.1), f"{L}.attn_q.weight": f(NH * HD, D),
                  f"{L}.attn_k.weight": f(NKV * HD, D), f"{L}.attn_v.weight": f(NKV * HD, D), f"{L}.attn_output.weight": f(D, NH * HD),
                  f"{L}.attn_q_norm.weight": 1 + f(HD, sc=.1), f"{L}.attn_k_norm.weight": 1 + f(HD, sc=.1),
                  f"{L}.ffn_gate.weight": f(F, D), f"{L}.ffn_up.weight": f(F, D), f"{L}.ffn_down.weight": f(D, F)})
    return W


W = _weights()
G = build(CFG, set(W))
GT = __import__("dataclasses").replace(G, outputs=("logits", "l1.out"))   # + a tap (the last layer's rows) for a head drafter


class StaticRef(TorchRef):
    """a static-KV attn_gqa (the CUDA / ROCm layout: kk / vv [n_kv, cap, hd] + n, written at slots n .. n + T - 1, causal by slot): the
    StaticKV kind rewinds it in place"""

    def attn_gqa(self, q, k_new, v_new, pos, allow=None, *, n_head, n_kv, head_dim, window, sinks=None, state):
        T = q.shape[0]
        if "kk" not in state:
            state["kk"], state["vv"], state["n"] = torch.zeros(n_kv, 256, head_dim), torch.zeros(n_kv, 256, head_dim), 0
        n0 = int(state["n"])
        state["kk"][:, n0:n0 + T] = k_new.reshape(T, n_kv, head_dim).transpose(0, 1)
        state["vv"][:, n0:n0 + T] = v_new.reshape(T, n_kv, head_dim).transpose(0, 1)
        state["n"] = N = n0 + T
        vis = torch.arange(N)[None, :] <= (n0 + torch.arange(T))[:, None]
        if allow is not None:
            vis = vis & (allow.to_dense_mask(N, None) if hasattr(allow, "to_dense_mask") else allow)
        g = n_head // n_kv
        K, V_ = state["kk"][:, :N].repeat_interleave(g, 0), state["vv"][:, :N].repeat_interleave(g, 0)
        qh = q.reshape(T, n_head, head_dim).transpose(0, 1)
        o = torch.nn.functional.scaled_dot_product_attention(qh, K, V_, attn_mask=vis[None])
        return o.transpose(0, 1).reshape(T, -1)


def _ex(be=None, taps=False):
    return Executor(GT if taps else G, be or TorchRef("cpu"), W.get, new_state=lambda s, spec: {})


def plain(ids, n, be=None):
    ex = _ex(be)
    o = ex.run(tokens=torch.tensor(ids), pos=torch.arange(len(ids)), head_rows="all")
    t, out = int(o["logits"][-1].argmax()), []
    for i in range(n):
        out.append(t)
        o = ex.run(tokens=torch.tensor([t]), pos=torch.tensor([len(ids) + i]), head_rows="all")
        t = int(o["logits"][-1].argmax())
    return out


IDS = [3, 5, 7, 11, 2, 9, 4, 13, 6, 1, 8, 12]
REF = plain(IDS, 80)
