# SPDX-License-Identifier: MIT
"""CPU check (no GPU): does the packed 4-bit KV FORMAT (kv/qc_static: H32 rotation / sqrt(32), absmax per 32 channels, fp16 scale, midpoint
codes; the qwrite_triton / q_cache.cu math) lose a needle with the context length or the head_dim? Synthetic keys with log-normal channel
scales (RoPE'd keys carry outlier channels), one needle the query points at; per (head_dim, L): the needle's softmax mass and the attention
KL / output error of qc4 vs fp16. Usage: python tools/qc_format_needle.py [--L 8192,32768,65536,131072] [--D 64,128,256] [--bits 4]"""
import argparse
import math

import torch


def h32(x):
    """unnormalised Walsh-Hadamard over the last 32 (groups of 32 channels) / sqrt(32): orthonormal"""
    s = x.shape
    y = x.reshape(-1, 32)
    h = 1
    while h < 32:
        y = y.reshape(-1, 32 // (2 * h), 2, h)
        a, b = y[:, :, 0], y[:, :, 1]
        y = torch.stack((a + b, a - b), 2)
        h *= 2
    return (y.reshape(s) / math.sqrt(32))


def qc_roundtrip(x, bits):
    """quantize + dequantize rows of x [L, D] like the packed store (fp16 input, fp16 scale), back in the original domain (H32 is its own inverse)"""
    r = h32(x.half().float())
    g = r.reshape(r.shape[0], -1, 32)
    s = (g.abs().amax(-1, keepdim=True) + 1e-10).half().float()
    m = 2 ** (bits - 1)
    code = torch.clamp(torch.floor(g / s * m + m), 0, 2 ** bits - 1)
    deq = ((code - m + 0.5) / m * s).half().float()
    return h32(deq.reshape(r.shape))


def run(L, D, bits, gen, margin):
    ch = torch.exp(torch.randn(D, generator=gen) * 0.8)                        # per-channel scale: a few outlier channels
    K = torch.randn(L, D, generator=gen) * ch
    V = torch.randn(L, D, generator=gen)
    pos = L // 2
    q = torch.randn(D, generator=gen)
    q = q / (K @ q).std() * 1.5                                                  # distractor logits: std 1.5
    mask = torch.ones(L, dtype=torch.bool)
    mask[pos] = False
    lse = torch.logsumexp((K @ q)[mask], 0)
    K[pos] = q / q.dot(q) * (lse + margin)                                       # needle logit = logsumexp(distractors) + margin: fp16 mass ~ sigmoid(margin)
    out = {}
    for name, (k, v) in {"fp16": (K.half().float(), V.half().float()), "qc": (qc_roundtrip(K, bits), qc_roundtrip(V, bits))}.items():
        lg = k @ q
        p = torch.softmax(lg, 0)
        out[name] = (p, p @ v)
    p0, o0 = out["fp16"]
    p1, o1 = out["qc"]
    kl = float((p0 * (p0.clamp_min(1e-30).log() - p1.clamp_min(1e-30).log())).sum())
    rel = float((o1 - o0).norm() / o0.norm())
    return float(p0[pos]), float(p1[pos]), kl, rel


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--L", default="8192,32768,65536,131072")
    ap.add_argument("--D", default="64,128,256")
    ap.add_argument("--bits", type=int, default=4)
    ap.add_argument("--margin", type=float, default=3.0, help="needle logit over the logsumexp of the distractors: fp16 needle mass = sigmoid(margin) at every L")
    ap.add_argument("--seeds", type=int, default=3)
    a = ap.parse_args()
    print(f"bits {a.bits} margin {a.margin}: per head_dim x L, mean over {a.seeds} seeds: needle mass fp16 -> qc, KL(fp16||qc), out rel err")
    for D in [int(x) for x in a.D.split(",")]:
        for L in [int(x) for x in a.L.split(",")]:
            r = [run(L, D, a.bits, torch.Generator().manual_seed(s), a.margin) for s in range(a.seeds)]
            m = [sum(x[i] for x in r) / len(r) for i in range(4)]
            print(f"D {D:4d} L {L:7d}: needle {m[0]:.3f} -> {m[1]:.3f}  KL {m[2]:.4f}  rel {m[3]:.4f}")


if __name__ == "__main__":
    main()
