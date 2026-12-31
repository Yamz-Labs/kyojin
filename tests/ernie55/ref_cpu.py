"""CPU reference for ERNIE-5.5-Flash layers, float64 torch, written from the SGLang sources (ernie55.py, mhc.py `_mhc_pre_torch` / `_mhc_post_torch`, multi_router.py,
activation.SituAndMul.forward_native) and the DeepSeek-V4 reference model for the HCA attention (dsv4_pro_model.py: Attention.forward / Compressor / sparse_attn with sink).
Independent of kyojin_core blocks: only the weight READERS (formats.py, exact vs SGLang) are shared. Loads weights itself, dequantises ONLY the routed experts.
Every function takes / returns float64; weights are exact (fp8 * 2^k, mxfp4 * 2^k, bf16 are all representable)."""
from __future__ import annotations

import math

import torch

D = torch.float64


def rms(x, w=None, eps=1e-6):
    y = x * torch.rsqrt(x.square().mean(-1, keepdim=True) + eps)
    return y if w is None else y * w


def freqs_cis(dim, n, base, yarn):
    def cdim(rot):
        return dim * math.log(yarn["orig"] / (rot * 2 * math.pi)) / (2 * math.log(base))
    f = 1.0 / (base ** (torch.arange(0, dim, 2, dtype=D) / dim))
    if yarn:
        low, high = max(math.floor(cdim(yarn["beta_fast"])), 0), min(math.ceil(cdim(yarn["beta_slow"])), dim - 1)
        if low == high:
            high += 0.001
        smooth = 1 - ((torch.arange(dim // 2, dtype=D) - low) / (high - low)).clamp(0, 1)
        f = f / yarn["factor"] * (1 - smooth) + f * smooth
    return torch.polar(torch.ones(n, dim // 2, dtype=D), torch.outer(torch.arange(n, dtype=D), f))


def rot(x, fc, inverse=False):
    """x [T, H, d] (consecutive pairs); fc [T, d/2] complex"""
    z = torch.view_as_complex(x.reshape(*x.shape[:-1], -1, 2).contiguous())
    fc = fc.conj() if inverse else fc
    return torch.view_as_real(z * fc[:, None, :]).flatten(-2)


def situ(g, u, beta, lb):
    return beta * torch.tanh(g / beta) * torch.sigmoid(g) * (lb * torch.tanh(u / lb))


class Ref:
    def __init__(self, src, cfg):
        self.s, self.c = src, cfg
        self.eps = float(cfg["rms_norm_eps"])
        self.yarn = {"factor": 16.0, "orig": 65536, "beta_fast": 32.0, "beta_slow": 1.0}

    def f8(self, k):
        return torch.from_numpy(self.s.fp8(k)).to(D)

    def bf(self, k):
        return self.s.raw(k).to(D)

    def hc_pre(self, x, P, site):
        h = P + {"attn": "self_attention_hyper_connection", "ffn": "mlp_hyper_connection"}[site] + "."
        fn = self.bf(h + "mapping_proj.weight").T
        scale = torch.stack([self.bf(h + a).reshape(()) for a in ("alpha_pre", "alpha_post", "alpha_res")])
        base = self.bf(h + "bias")
        T, n, H = x.shape
        xf = x.reshape(T, n * H)
        mixes = (xf @ fn.T) * (1.0 / (xf.square().mean(-1, keepdim=True).sqrt() + 1e-6))
        pre = torch.sigmoid(mixes[:, :n] * scale[0] + base[:n]) + 1e-6
        post = 2.0 * torch.sigmoid(mixes[:, n:2 * n] * scale[1] + base[n:2 * n])
        comb = (mixes[:, 2 * n:].reshape(T, n, n) * scale[2] + base[2 * n:].reshape(n, n)).softmax(-1) + 1e-6
        comb = comb / (comb.sum(-2, keepdim=True) + 1e-6)
        for _ in range(19):
            comb = comb / (comb.sum(-1, keepdim=True) + 1e-6)
            comb = comb / (comb.sum(-2, keepdim=True) + 1e-6)
        return (pre[:, :, None] * x).sum(1), post[:, :, None], comb

    @staticmethod
    def hc_post(o, x, post, comb):
        return post * o[:, None, :] + (comb[:, :, :, None] * x[:, :, None, :]).sum(1)

    def vha(self, o, P, H):
        U, V = self.bf(P + "self_attn.vha_postmix_U"), self.bf(P + "self_attn.vha_postmix_V")
        mix = torch.eye(H, dtype=D) + V @ U.T
        return (mix @ o.reshape(o.shape[0], H, -1)).reshape(o.shape)

    def hca(self, n, P, pos, L):
        c, eps = self.c, self.eps
        T, H, hd, rd, win, ratio = n.shape[0], 64, 512, 64, int(c["sliding_window"]), int(c["compress_ratios"][L])
        fc = freqs_cis(rd, int(pos.max()) + 1, float(c["compress_rope_theta"]), self.yarn)
        a = P + "self_attn."
        qn = rms(n @ self.f8(a + "linear_q_down_proj.weight").T, self.bf(a + "q_layernorm.weight"), eps)
        q = (qn @ self.f8(a + "linear_q_up_proj.weight").T).reshape(T, H, hd)
        gate = qn @ self.f8(a + "gate_proj.weight").T
        q = rms(q, None, eps)
        q = torch.cat([q[..., :-rd], rot(q[..., -rd:], fc[pos])], -1)
        kv = rms(n @ self.f8(a + "linear_kv_proj.weight").T, self.bf(a + "kv_layernorm.weight"), eps)[:, None, :]
        kv = torch.cat([kv[..., :-rd], rot(kv[..., -rd:], fc[pos])], -1)[:, 0]
        ca = a + "core_attention.compressor."
        pool = []
        for j in range(T // ratio):
            xs = n[j * ratio:(j + 1) * ratio]
            kvc, sc = xs @ self.bf(ca + "linear_wkv.weight").T, xs @ self.bf(ca + "linear_wgate.weight").T + self.bf(ca + "ape")
            e = rms((kvc * sc.softmax(0)).sum(0), self.bf(ca + "norm.weight"), eps)[None, None, :]
            e = torch.cat([e[..., :-rd], rot(e[..., -rd:], fc[j * ratio:j * ratio + 1])], -1)[0, 0]
            pool.append(e)
        sink = self.bf(a + "core_attention.attn_sink")
        o = torch.zeros(T, H, hd, dtype=D)
        for t in range(T):
            ks = [kv[i] for i in range(max(0, t - win + 1), t + 1)] + [pool[j] for j in range(len(pool)) if (j + 1) * ratio <= t + 1]
            K = torch.stack(ks)
            s = torch.einsum("hd,nd->hn", q[t], K) * hd ** -0.5
            p = torch.cat([s, sink[:, None]], -1).softmax(-1)[:, :-1]
            o[t] = p @ K
        o = self.vha(o.reshape(T, -1), P, H).reshape(T, H, hd)
        o = torch.cat([o[..., :-rd], rot(o[..., -rd:], fc[pos], inverse=True)], -1)
        oa = torch.einsum("tgk,grk->tgr", o.reshape(T, 8, -1), self.f8(a + "linear_o_group_proj").reshape(8, 1024, -1)).reshape(T, -1)
        oa = oa * torch.sigmoid(gate)
        return oa @ self.f8(a + "o_proj.weight").T

    def mla(self, n, P, pos):
        c, eps = self.c, self.eps
        T, H, nope, rd, vd, R = n.shape[0], 64, 192, 64, 256, 512
        a = P + "self_attn."
        qn = rms(n @ self.f8(a + "q_a_proj.weight").T, self.bf(a + "q_a_layernorm.weight"), eps)
        q = (qn @ self.f8(a + "q_b_proj.weight").T).reshape(T, H, nope + rd)
        gate = qn @ self.f8(a + "gate_proj.weight").T
        fc = freqs_cis(rd, int(pos.max()) + 1, float(c["rope_theta"]), None)
        q = torch.cat([q[..., :nope], rot(q[..., nope:], fc[pos])], -1)
        kva = n @ self.f8(a + "kv_a_proj_with_mqa.weight").T
        lat = rms(kva[:, :R], self.bf(a + "kv_a_layernorm.weight"), eps)
        kpe = rot(kva[:, None, R:], fc[pos])[:, 0]
        kvb = self.f8(a + "kv_b_proj.weight").reshape(H, nope + vd, R)
        k_nope = torch.einsum("hdr,tr->thd", kvb[:, :nope], lat)
        v = torch.einsum("hdr,tr->thd", kvb[:, nope:], lat)
        K = torch.cat([k_nope, kpe[:, None, :].expand(-1, H, -1)], -1)
        s = torch.einsum("thd,nhd->htn", q, K) * (nope + rd) ** -0.5
        mask = torch.arange(T)[None, :] > torch.arange(T)[:, None]
        s = s.masked_fill(mask[None], float("-inf"))
        sink = self.bf(a + "core_attention.softmax_offset")
        p = torch.cat([s, sink[:, None, None].expand(-1, T, 1)], -1).softmax(-1)[..., :-1]
        o = torch.einsum("htn,nhd->thd", p, v).reshape(T, -1)
        o = self.vha(o, P, H) * torch.sigmoid(gate)
        return o @ self.f8(a + "o_proj.weight").T

    def mlp(self, n, P):
        c = self.c
        g, u = n @ self.f8(P + "mlp.gate_proj.weight").T, n @ self.f8(P + "mlp.up_proj.weight").T
        return situ(g, u, c["activation_situ_beta"], c["activation_situ_linear_beta"]) @ self.f8(P + "mlp.down_proj.weight").T

    def moe(self, n, P, L):
        c = self.c
        m = P + "block_sparse_moe."
        beta, lb = c["activation_situ_beta"], c["activation_situ_linear_beta"]
        sc = torch.sigmoid(n @ self.bf(m + "gate.weight").T) + torch.sigmoid(n @ self.bf(m + "gate.weight_1").T)
        sel = torch.sort(sc + self.bf(m + "e_score_correction_bias"), dim=-1, descending=True, stable=True).indices[:, :int(c["num_experts_per_tok"])]
        w = sc.gather(1, sel)
        w = w / w.sum(-1, keepdim=True) * self.bf(m + "gate.routed_scaling_factor_param")[sel]
        lat = n @ self.f8(m + "fc1_latent_proj.weight").T
        routed = torch.zeros_like(lat)
        for e in sel.unique().tolist():
            tok, slot = torch.where(sel == e)
            W = {k: torch.from_numpy(self.s.mxfp4(L, e, k)).to(D) for k in ("w1", "w2", "w3")}
            y = situ(lat[tok] @ W["w1"].T, lat[tok] @ W["w3"].T, beta, lb) @ W["w2"].T
            routed.index_add_(0, tok, y * w[tok, slot][:, None])
        routed = rms(routed, self.bf(m + "latent_norm.weight"), self.eps) @ self.f8(m + "fc2_latent_proj.weight").T
        sh = situ(n @ self.f8(m + "shared_experts.w1.weight").T, n @ self.f8(m + "shared_experts.w3.weight").T, beta, lb) @ self.f8(m + "shared_experts.w2.weight").T
        return routed + sh, sel, w

    def layer(self, x, L, pos):
        """x [T, 4, D] float64 -> (out, stages dict)"""
        P, st = f"model.layers.{L}.", {}
        n, post, comb = self.hc_pre(x, P, "attn")
        n = rms(n, self.bf(P + "input_layernorm.weight"), self.eps)
        st["attn_in"] = n
        o = self.mla(n, P, pos) if int(self.c["compress_ratios"][L]) == -2 else self.hca(n, P, pos, L)
        st["attn_out"] = o
        x1 = self.hc_post(o, x, post, comb)
        st["x1"] = x1
        n, post, comb = self.hc_pre(x1, P, "ffn")
        n = rms(n, self.bf(P + "post_attention_layernorm.weight"), self.eps)
        st["ffn_in"] = n
        if L < int(self.c["first_k_dense_replace"]):
            f = self.mlp(n, P)
        else:
            f, st["sel"], st["w"] = self.moe(n, P, L)
        st["ffn_out"] = f
        out = self.hc_post(f, x1, post, comb)
        st["out"] = out
        return out, st
