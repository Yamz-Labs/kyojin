# SPDX-License-Identifier: MIT
"""Numerical reference of Inkling 2 Mini (inkling2_loop): plain numpy float32 on CPU, no mlx, no torch.

Written from the transformers PR #51050 (modeling_inkling2_loop.py), checked against llama.cpp #32695 / #32694 (same loop dataflow:
every pass restarts from the prelude output and prelude blocks; pass p > 0 reads the bank = blocks of pass p - 1 after the first core
block + its output through 4 learned queries per core layer, and merges with the controllers (1 - tanh F) x + tanh G m).
Weights are read straight from the checkpoint (own safetensors parser, mmap): bf16 by bit shift, e4m3 by table, NVFP4 / MXFP8 experts
dequantized ONE EXPERT AT A TIME, only the experts a token selects. Peak RSS stays a few GB. Everything runs in float32 (the PR runs bf16
with fp32 islands): this is the exact-math target, the bf16 model is compared with a tolerance.

    python -I tools/inkling2_ref.py --model DIR [--out DIR] [--tokens 1,2,3 | --text "The capital of France is"]
Writes tokens.npy, hiddens.npy [n_app, T, H] (hidden after each of the 48 layer applications), topk.npy [n_app, T, k], final_hidden.npy,
logits.npy [T, unpadded_vocab], checksums.json, meta.json. A model dir holds config.json + model-00001-of-00001.safetensors | model.safetensors."""
from __future__ import annotations

import argparse
import json
import math
import os
import resource
import struct
import sys
import time

import numpy as np

E2M1 = np.array([0, .5, 1, 1.5, 2, 3, 4, 6, -0., -.5, -1, -1.5, -2, -3, -4, -6], np.float32)


def _e4m3_table():
    t = np.zeros(256, np.float32)
    for b in range(256):
        s, e, m = b >> 7, (b >> 3) & 15, b & 7
        v = np.nan if (e == 15 and m == 7) else (m / 8 * 2.0 ** -6 if e == 0 else (1 + m / 8) * 2.0 ** (e - 7))
        t[b] = -v if s else v
    return t


E4M3 = _e4m3_table()
NIB2 = np.stack([E2M1[np.arange(256) & 15], E2M1[np.arange(256) >> 4]], -1)       # byte -> (even element, odd element)


# ----------------------------------------------------------------------------------------------------------- checkpoint
class Ckpt:
    def __init__(self, path: str):
        for n in ("model-00001-of-00001.safetensors", "model.safetensors"):
            if os.path.exists(os.path.join(path, n)):
                self.file = os.path.join(path, n)
        self.cfg = json.load(open(os.path.join(path, "config.json")))
        with open(self.file, "rb") as f:
            n = struct.unpack("<Q", f.read(8))[0]
            self.h = json.loads(f.read(n))
        self.base = 8 + n
        self.mm = np.memmap(self.file, dtype=np.uint8, mode="r")

    def raw(self, k):
        o = self.h[k]["data_offsets"]
        return self.mm[self.base + o[0]:self.base + o[1]]

    def has(self, k):
        return k in self.h

    def f32(self, k, rows=None):
        e = self.h[k]
        r, shape = self.raw(k), e["shape"]
        if e["dtype"] == "BF16":
            a = (np.asarray(r).view("<u2").astype(np.uint32) << 16).view(np.float32)
        elif e["dtype"] == "F32":
            a = np.asarray(r).view("<f4").astype(np.float32)
        else:
            raise ValueError(f"{k}: dtype {e['dtype']}")
        a = a.reshape(shape)
        return a if rows is None else a[rows]

    def expert(self, layer, tag, e):
        """float32 [rows, K] of expert e of mlp.experts.<tag>_weight (NVFP4 or MXFP8), rows in checkpoint order (w13: gate / up interleaved)."""
        p = f"model.llm.layers.{layer}.mlp.experts.{tag}_weight"
        d = self.h[p]["dtype"]
        shape = self.h[p]["shape"]
        per = int(np.prod(shape[1:]))
        w = np.asarray(self.raw(p)[e * per:(e + 1) * per]).reshape(shape[1:])
        sshape = self.h[p + "_scale"]["shape"]
        sper = int(np.prod(sshape[1:]))
        s = np.asarray(self.raw(p + "_scale")[e * sper:(e + 1) * sper]).reshape(sshape[1:])
        if d == "U8":                                                                  # NVFP4: 2 e2m1 per byte, even element low nibble, e4m3 scale per 16, factor amax / denominator
            v = NIB2[w].reshape(shape[1], -1)
            sc = E4M3[s]
            fac = self.f32(p + "_amax")[e] / self.f32(p + "_outer_scale_denominator")[0]
            return (v.reshape(shape[1], -1, 16) * sc[..., None]).reshape(shape[1], -1) * np.float32(fac)
        sc = np.exp2(s.astype(np.float32) - 127.0)                                     # MXFP8: e4m3 values, E8M0 scale 2^(s-127) per 32
        return (E4M3[w].reshape(shape[1], -1, 32) * sc[..., None]).reshape(shape[1], -1)


# ----------------------------------------------------------------------------------------------------------- ops
def rms(x, w=None, eps=1e-6):
    y = x * (1.0 / np.sqrt((x * x).mean(-1, keepdims=True) + eps))
    return y if w is None else y * w


def sigmoid(x):
    return 1.0 / (1.0 + np.exp(-x))


def softmax(x):
    e = np.exp(x - x.max(-1, keepdims=True))
    return e / e.sum(-1, keepdims=True)


def l2clip(x, thr):
    n = np.sqrt((x * x).sum(-1, keepdims=True))
    return x * np.minimum(thr / (n + 1e-6), 1.0)


def logscale(pos, c):
    return 1.0 + c["log_scaling_alpha"] * np.log(np.maximum((pos + 1.0) / c["log_scaling_n_floor"], 1.0))


def static_conv(x, w, k):
    """HF Inkling2LoopShortConvolution on [T, C]: causal depthwise conv (w [C, 1, k], w[..., k-1] = current token), (conv + x) / sqrt(k + 1)."""
    T = x.shape[0]
    pad = np.concatenate([np.zeros((k - 1, x.shape[1]), np.float32), x], 0)
    out = sum(pad[j:j + T] * w[:, 0, j] for j in range(k))
    return (out + x) / math.sqrt(k + 1)


def dynamic_conv(x, static_w, wproj, dyn_in, nkv, k):
    """HF Inkling2LoopDynamicShortConvolution: taps = static_w [k, C] (tap 0 = current token) + per-token weights wproj(dyn_in) shared by the head's channels; (conv + x) / sqrt(2k + 1)."""
    T, C = x.shape
    dyn = (dyn_in @ wproj.T).reshape(T, nkv, 1, k)
    wt = static_w.T.reshape(nkv, C // nkv, k)[None] + dyn                              # [T, nkv, hd, k]
    pad = np.concatenate([np.zeros((k - 1, C), np.float32), x], 0)
    win = np.stack([pad[k - 1 - j:k - 1 - j + T] for j in range(k)], -1).reshape(T, nkv, C // nkv, k)   # lag j = token t - j
    return ((win * wt).sum(-1).reshape(T, C) + x) / math.sqrt(2 * k + 1)


def depth(stack, queries, H):
    """Block depth attention. stack [T, n, H] (blocks + current), queries [nq, H] -> [T, nq, H]; keys and values are the unweighted rms-normed states."""
    s = rms(stack)
    w = softmax(np.einsum("qh,tnh->tqn", queries, s) * H ** -0.5)
    return np.einsum("tqn,tnh->tqh", w, s)


# ----------------------------------------------------------------------------------------------------------- model
class Ref:
    def __init__(self, ck: Ckpt):
        self.ck = ck
        self.c = ck.cfg["text_config"]
        c = self.c
        self.L, self.H = c["num_hidden_layers"], c["hidden_size"]
        self.lo, self.hi, self.passes = (c["loop_config"][k] for k in ("core_start", "core_end", "num_passes"))
        self.glob = [i for i in range(self.L) if i not in c["local_layer_ids"]]
        self.rec = {"hid": [], "topk": []}
        self.cache = {}

    def w(self, name, rows=None):
        return self.ck.f32(name, rows)

    def attn(self, L, xq, xk, xv):
        c, ck = self.c, self.ck
        T, H, NH, NKV, HD, DR = xq.shape[0], self.H, c["num_attention_heads"], c["num_key_value_heads"], c["head_dim"], c["d_rel"]
        g = L in self.glob
        a = f"model.llm.layers.{L}.attn."
        pos = np.arange(T, dtype=np.float32)
        tau = logscale(pos, c)[:, None, None] if g else 1.0
        q = (xq @ self.w(a + "wq_du.weight").T).reshape(T, NH, HD) * self.w(a + "q_l2_clip.scale")
        q = l2clip(q, c["qk_l2_clip_threshold"]) * tau
        k = xk @ self.w(a + "wk_dv.weight").T
        v = xv @ self.w(a + "wv_dv.weight").T
        kk = c["sconv_kernel_size"]
        if g:
            k = dynamic_conv(k, self.w(a + "k_sconv.static_w"), self.w(a + "k_sconv.weight_proj"), xk, NKV, kk)
            v = dynamic_conv(v, self.w(a + "v_sconv.static_w"), self.w(a + "v_sconv.weight_proj"), xv, NKV, kk)
        else:
            k = static_conv(k, self.w(a + "k_sconv.weight"), kk)
            v = static_conv(v, self.w(a + "v_sconv.weight"), kk)
        k = l2clip(k.reshape(T, NKV, HD), c["qk_l2_clip_threshold"])
        v = rms(v.reshape(T, NKV, HD), None, c["rms_norm_eps"])
        ext = c["rel_extent"] if g else c["sliding_window_size"]
        r = (xq @ self.w(a + "wr_du.weight").T).reshape(T, NH, DR) * self.w(a + "rel_l2_clip.scale")
        r = l2clip(r, c["rel_l2_clip_threshold"]) * tau
        logits = np.einsum("thd,de->the", r, self.w(a + "rel_logits_proj.proj"))             # [T, NH, ext]
        dist = pos[:, None] - pos[None, :]                                                   # [Tq, Tk]
        di = np.clip(dist, 0, ext - 1).astype(np.int64)
        bias = np.take_along_axis(logits, np.broadcast_to(di[:, None, :], (T, NH, T)), -1)  # [T, NH, Tk]
        bias = np.where(((dist < 0) | (dist >= ext))[:, None, :], 0.0, bias)
        mask = dist < 0
        if not g:
            mask = mask | (dist >= c["sliding_window_size"])
        sink = xq @ self.w(a + "attn_sink_proj.weight").T                                    # [T, NH]
        kr, vr = np.repeat(k, NH // NKV, 1), np.repeat(v, NH // NKV, 1)                       # [T, NH, HD]
        sc = np.einsum("qhd,khd->hqk", q, kr).transpose(1, 0, 2) * HD ** -0.5 + bias         # [Tq, NH, Tk]
        sc = np.where(mask[:, None, :], -np.inf, sc)
        p = softmax(np.concatenate([sc, sink[:, :, None]], -1))[..., :-1]
        o = np.einsum("qhk,khd->qhd", p, vr).reshape(T, NH * HD)
        gate = sigmoid(xq @ self.w(a + "gate_attn.weight").T)
        return (o * gate) @ self.w(a + "wo_ud.weight").T

    def moe(self, L, x, app):
        c, ck = self.c, self.ck
        p = f"model.llm.layers.{L}.mlp."
        T, E, K = x.shape[0], c["n_routed_experts"], c["num_experts_per_tok"]
        sc = sigmoid(x @ self.w(p + "gate.weight").T)
        idx = np.argsort(-(sc + self.w(p + "gate.bias")), -1, kind="stable")[:, :K]
        wt = np.take_along_axis(sc, idx, 1)
        wt = wt / (wt.sum(-1, keepdims=True) + 1e-20) * c["route_scale"]
        self.rec["topk"].append(idx.astype(np.int32))
        out = np.zeros_like(x)
        gc, uc = c["mlp_gate_softcap"], c["mlp_up_softcap"]
        for e in np.unique(idx):
            tok, slot = np.nonzero(idx == e)
            w13 = ck.expert(L, "w13", int(e))
            gu = x[tok] @ w13.T
            g, u = gu[:, 0::2], gu[:, 1::2]                                                  # Interleave: even rows gate, odd rows up
            hdn = gc * np.tanh(g / gc) * sigmoid(g) * (uc * np.tanh(u / uc))
            y = hdn @ ck.expert(L, "w2", int(e)).T
            np.add.at(out, tok, y * wt[tok, slot][:, None])
        return out

    def gate(self, L, name, h, m):
        p = f"model.llm.layers.{L}.controllers.{name}."
        z = np.concatenate([rms(h), rms(m)], -1) @ self.w(p + "down_weight").T
        f, g = np.tanh(z @ self.w(p + "forget_weight").T), np.tanh(z @ self.w(p + "gain_weight").T)
        return (1.0 - f) * h + g * m

    def layer(self, L, h, blocks, messages=None):
        """One application of layer L. h [T, H], blocks list of [T, H], messages [T, 4, H] (q, k, v, mlp) or None. -> (new h, new blocks)."""
        c, H = self.c, self.H
        p = f"model.llm.layers.{L}."
        eps = c["rms_norm_eps"]
        boundary = L % c["n_layers_per_attn_res_block"] == 0
        g = L in self.glob
        res_in = h
        if L > 0:
            aq = self.w(f"model.llm.attn_res.attn_queries.{L - 1}").reshape(-1, H)
            d = depth(np.stack(blocks + [h], 1), aq, H)                                      # [T, nq, H]
        else:
            d = h[:, None, :]
        msg = None if messages is None else [messages[:, i] for i in range(4)]
        if g:
            qkv = [d[:, 0], d[:, 1], d[:, 2]] if L > 0 else [d[:, 0]] * 3
            if msg:
                qkv = [self.gate(L, n, x, m) for n, x, m in zip(("attn", "k", "v"), qkv, msg[:3])]
            xq, xk, xv = (rms(x, self.w(p + n + "_input_norm.weight"), eps) for x, n in zip(qkv, ("q", "k", "v")))
        else:
            x = d[:, 0]
            if msg:
                xs = [self.gate(L, n, x, m) for n, m in zip(("attn", "k", "v"), msg[:3])]
            else:
                xs = [x] * 3
            wn = self.w(p + "attn_norm.weight")
            xq, xk, xv = (rms(t, wn, eps) for t in xs)
        a = static_conv(self.attn(L, xq, xk, xv), self.w(p + "attn_sconv.weight"), c["sconv_kernel_size"])
        if boundary:
            blocks = blocks + [res_in]
            resid = a
        else:
            resid = a = res_in + a
        m_in = depth(np.stack(blocks + [a], 1), self.w(f"model.llm.attn_res.mlp_queries.{L}").reshape(-1, H), H)[:, 0]
        if msg:
            m_in = self.gate(L, "mlp", m_in, msg[3])
        y = self.moe(L, rms(m_in, self.w(p + "mlp_norm.weight"), eps), len(self.rec["hid"]))
        y = static_conv(y, self.w(p + "mlp_sconv.weight"), c["sconv_kernel_size"])
        out = resid + y
        self.rec["hid"].append(out.copy())
        return out, blocks

    def forward(self, ids):
        c, H = self.c, self.H
        emb = rms(self.w("model.llm.embed.weight", ids), self.w("model.llm.embed_norm.weight"), c["rms_norm_eps"])
        h, blocks = emb, []
        for L in range(self.lo):
            nh, blocks = self.layer(L, h, blocks)
            h = nh
        h_pre, b_pre = h, list(blocks)
        # NOTE: HF appends the layer INPUT to the model-level blocks at block boundaries; layer() already appended it (same tensor), so blocks is the model-level list.
        for L in range(self.lo, self.hi):
            h, blocks = self.layer(L, h, blocks)
        n_pre = len(b_pre)
        q_attn = self.w("model.llm.middle_cycle_cross_pass_queries")
        q_kv = self.w("model.llm.middle_cycle_cross_pass_kv_queries")
        for p in range(1, self.passes):
            bank, prev_h = blocks[n_pre + 1:], h
            h, blocks = h_pre, list(b_pre)
            for j, L in enumerate(range(self.lo, self.hi)):
                qs = np.stack([q_attn[2 * j], q_kv[2 * j], q_kv[2 * j + 1], q_attn[2 * j + 1]])   # q, k, v, mlp
                msgs = depth(np.stack(bank + [prev_h], 1), qs, H)                              # message_input: same attention, 4 queries per layer
                h, blocks = self.layer(L, h, blocks, msgs)
        for L in range(self.hi, self.L):
            h, blocks = self.layer(L, h, blocks)
        fin = depth(np.stack(blocks + [h], 1), self.w("model.llm.attn_res.output_query").reshape(-1, H), H)[:, 0]
        fin = rms(fin, self.w("model.llm.norm.weight"), c["rms_norm_eps"])
        return fin

    def logits(self, fin):
        c = self.c
        nv = c["unpadded_vocab_size"]
        out = np.zeros((fin.shape[0], nv), np.float32)
        for i in range(0, nv, 8192):                                                         # unembed in row chunks
            out[:, i:i + 8192] = fin @ self.w("model.llm.unembed.weight", slice(i, min(i + 8192, nv))).T
        return np.tanh(out / c["final_logit_softcapping"]) * c["final_logit_softcapping"]


def run(model_dir, ids, out_dir=None, log=print):
    t0 = time.time()
    ref = Ref(Ckpt(model_dir))
    fin = ref.forward(np.asarray(ids))
    logits = ref.logits(fin)
    hid = np.stack(ref.rec["hid"]).astype(np.float32)
    topk = np.stack(ref.rec["topk"])
    res = dict(tokens=np.asarray(ids), hiddens=hid, topk=topk, final_hidden=fin.astype(np.float32), logits=logits)
    peak = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / (2 ** 30 if sys.platform == "darwin" else 2 ** 20)
    log(f"ref: {hid.shape[0]} applications, T={len(ids)}, {time.time() - t0:.0f} s, peak RSS {peak:.2f} GB")
    if out_dir:
        os.makedirs(out_dir, exist_ok=True)
        for k, v in res.items():
            np.save(os.path.join(out_dir, k + ".npy"), v)
        cs = [dict(app=i, sum=float(h.sum()), mean=float(h.mean()), absmax=float(np.abs(h).max()), l2=float(np.sqrt((h.astype(np.float64) ** 2).sum()))) for i, h in enumerate(hid)]
        json.dump(cs, open(os.path.join(out_dir, "checksums.json"), "w"), indent=1)
        json.dump(dict(precision="float32 everywhere (PR: bf16 + fp32 islands); weights dequantized exactly", n_app=int(hid.shape[0]), peak_rss_gb=round(peak, 2), seconds=round(time.time() - t0),
                       model=os.path.basename(model_dir.rstrip("/")), top1_last=int(logits[-1].argmax()), source="transformers PR 51050 modeling_inkling2_loop.py",
                       app_order="0-5 prelude, 6-17 core pass 0, 18-29 pass 1, 30-41 pass 2, 42-47 coda (twin: see config)",
                       pr_notes="No dataflow disagreement between transformers 51050, llama.cpp 32695 (application order) and 32694 (slot order); layouts differ only. "
                                "Bank = blocks after the first core block of the previous pass + its output, in all three."), open(os.path.join(out_dir, "meta.json"), "w"), indent=1)
    return res


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--out")
    ap.add_argument("--tokens")
    ap.add_argument("--text")
    a = ap.parse_args()
    if a.tokens:
        ids = [int(t) for t in a.tokens.split(",")]
    else:
        from tokenizers import Tokenizer
        ids = Tokenizer.from_file(os.path.join(a.model, "tokenizer.json")).encode(a.text or "The capital of France is", add_special_tokens=False).ids
    print("tokens", ids)
    run(a.model, ids, a.out)
