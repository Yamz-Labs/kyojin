"""Tiny random ERNIE-5.5-shaped model (same graph, same block set, same canonical weight names) for engine-level tests without a checkpoint."""
import zlib

import torch

from tests.ernie55.toy_config import BASE, SMALL, config  # noqa: F401  (re-exported: the tests import them from here)


class Mat:
    def __init__(self, n_e, n_out, n_in, g):
        self.n_in = n_in
        self.w = torch.randn(n_e, n_out, n_in, generator=g) * 0.2

    def mm(self, e, x):
        return x @ self.w[e].T.to(x.dtype)


def weights(c, seed=0):
    """each weight is drawn from its own name: a fused graph reads the weights in another order and must still get the same model"""
    g = torch.Generator()
    D, H, hd, V, hc = c["hidden_size"], c["num_attention_heads"], c["head_dim"], c["vocab_size"], c["hc_mult"]
    G, OL, QL, E, LAT, FF = c["o_groups"], c["o_lora_rank"], c["q_lora_rank"], c["n_routed_experts"], c["moe_latent_size"], c["moe_intermediate_size"]
    R, P, NO, VD = c["hybrid_mla_kv_lora_rank"], c["hybrid_mla_qk_rope_head_dim"], c["hybrid_mla_qk_nope_head_dim"], c["hybrid_mla_v_head_dim"]
    ratios, cache = c["compress_ratios"], {}

    def r(*s, sc=0.15):
        return torch.randn(*s, generator=g) * sc

    def make(n):
        if n == "embed.weight": return r(V, D, sc=1.0)
        if n == "head.weight": return r(V, D, sc=0.3)
        if n == "final_norm.weight": return torch.ones(D)
        if n == "head_hc.fn": return r(hc, hc * D, sc=0.05)
        if n == "head_hc.base": return r(hc, sc=0.1)
        if n == "head_hc.scale": return torch.tensor([1.0])
        if n == "multimax.ranges": return torch.tensor([-8., 8., -12., 12.])
        if n == "multimax.ts": return torch.tensor([0.1, 0.1, 0.01, 0.01])
        _, L, rest = n.split(".", 2)
        L, mla = int(L), ratios[int(L)] == -2
        if rest.startswith("hc."):
            f = rest.split(".")[2]
            return {"fn": lambda: r((2 + hc) * hc, hc * D, sc=0.05), "base": lambda: r((2 + hc) * hc, sc=0.1), "scale": lambda: torch.tensor([0.5, 0.5, 0.5])}[f]()
        t = {"input_norm.weight": (D,), "post_norm.weight": (D,), "attn.q_a.weight": (QL, D), "attn.q_a_norm.weight": (QL,), "attn.vha_U": (H, 2), "attn.vha_V": (H, 2),
             "mlp.gate.weight": (FF * 2, D), "mlp.up.weight": (FF * 2, D), "mlp.down.weight": (D, FF * 2), "moe.fc1": (LAT, D), "moe.fc2": (D, LAT),
             "moe.latent_norm.weight": (LAT,), "moe.shared.gate": (FF * 2, D), "moe.shared.up": (FF * 2, D), "moe.shared.down": (D, FF * 2),
             "moe.router": (2 * E, D), "moe.bias": (E,), "moe.scale": (E,), "attn.sinks": (H,), "attn.o_b.weight": (D, G * OL), "attn.o.weight": (D, H * VD),
             "attn.q_b.weight": (H * (NO + P) if mla else H * hd, QL), "attn.gate.weight": (H * VD if mla else G * OL, QL), "attn.kv_a.weight": (R + P, D),
             "attn.kv_a_norm.weight": (R,), "attn.k_b": (H, R, NO), "attn.v_b": (H, VD, R), "attn.kv.weight": (hd, D), "attn.kv_norm.weight": (hd,), "attn.ckv": (hd, D),
             "attn.cgate": (hd, D), "attn.cape": (128, hd), "attn.cnorm": (hd,), "attn.o_a.weight": (G * OL, H * hd // G)}
        if rest in ("moe.w1", "moe.w3"): return Mat(E, FF, LAT, g)
        if rest == "moe.w2": return Mat(E, LAT, FF, g)
        s = t[rest]
        if rest.endswith("norm.weight") or rest in ("moe.scale", "attn.cnorm"):
            return torch.ones(*s) + r(*s, sc=0.05)
        if rest == "moe.scale": return torch.ones(*s)
        return r(*s, sc=0.3 if rest.startswith("attn.vha") else 0.15)

    from kyojin_core.weights.hc_hybrid_hf import legacy_name

    def w(n):
        n = legacy_name(n, len(ratios))
        if n not in cache:
            g.manual_seed(zlib.crc32(n.encode()) + seed)
            cache[n] = make(n)
        return cache[n]
    return w
