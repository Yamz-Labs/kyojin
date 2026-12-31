"""Micro-bench of the QSA (block-top-k) prefill attention on CUDA: one prefill chunk of T rows at the end of an N-key context, q35-class shapes by
default (16 q heads, 2 kv heads, head dim 256, r = 4, budget 2048). Per layer: the gathered Triton kernel (triton_qsa_prefill, union build included)
vs the dense-masked SDPA path it replaces (attn_kernels: bool mask + enable_gqa) vs dense causal flash SDPA (no selection: the dense floor).
Selection: 'local' (neighbouring rows share most blocks, like a trained indexer) and 'random' (independent rows: the union worst case).
usage: python tools/qsa_pf_micro.py [--ctx 8192,32768] [--T 2048] [--sweep]"""
from __future__ import annotations

import argparse
import json
import math
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))


def _ms(fn, reps):
    import torch
    fn()
    torch.cuda.synchronize()
    e0, e1 = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
    e0.record()
    for _ in range(reps):
        fn()
    e1.record()
    torch.cuda.synchronize()
    return e0.elapsed_time(e1) / reps


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ctx", default="8192,32768")
    ap.add_argument("--T", type=int, default=2048)
    ap.add_argument("--H", type=int, default=16)
    ap.add_argument("--kv", type=int, default=2)
    ap.add_argument("--hd", type=int, default=256)
    ap.add_argument("--r", type=int, default=4)
    ap.add_argument("--budget", type=int, default=2048)
    ap.add_argument("--reps", type=int, default=5)
    ap.add_argument("--sweep", action="store_true")
    ap.add_argument("--json", default="")
    a = ap.parse_args()
    import torch
    F = torch.nn.functional
    from kyojin_core.backends import triton_qsa_prefill as QP
    from kyojin_core.backends.torch_block_ops import TorchBlockOps
    from kyojin_core.graph.qsa_allow import BlockRows
    res = {}
    btk = a.budget // a.r
    for N in [int(x) for x in a.ctx.split(",")]:
        T, n0 = a.T, N - a.T
        g = torch.Generator(device="cuda").manual_seed(N)
        K = torch.randn(a.kv, N, a.hd, device="cuda", generator=g).half()
        V = torch.randn(a.kv, N, a.hd, device="cuda", generator=g).half()
        q = torch.randn(T, a.H, a.hd, device="cuda", generator=g).half()
        q_ends = torch.arange(n0 + 1, N + 1, device="cuda")
        P = N // a.r
        cc = ((q_ends - 1) // a.r)[:, None]
        qh = q.transpose(0, 1)
        flops_dense = 4 * a.H * a.hd * sum(n0 + t + 1 for t in range(T))
        # dense causal over the whole context (lower-right): the chunk's rows see [0, n0 + t]
        mc = torch.arange(N, device="cuda")[None, :] < q_ends[:, None]
        for pat in ("local", "random"):
            if pat == "local":
                base = torch.rand(P, device="cuda", generator=g)
                sc = base[None, :] + 0.05 * torch.rand(T, P, device="cuda", generator=g)
            else:
                sc = torch.rand(T, P, device="cuda", generator=g)
            sc = sc.masked_fill(torch.arange(P, device="cuda")[None, :] >= cc, -math.inf)
            top_b = sc.topk(min(btk, P), dim=1).indices
            allow = BlockRows(TorchBlockOps("cuda"), top_b, q_ends, P, a.r, btk)
            m = allow.to_dense_mask(N)
            nr = 128                                                        # fp32 reference on the first rows (scores stay < 0.5 GB at 32K)
            ref = F.scaled_dot_product_attention(qh[None, :, :nr].float(), K[None].float().repeat_interleave(a.H // a.kv, 1),
                                                 V[None].float().repeat_interleave(a.H // a.kv, 1), attn_mask=m[:nr])[0].transpose(0, 1)
            out = QP.prefill(q, K, V, allow, a.hd ** -0.5)
            err = float((out[:nr].float() - ref).abs().max())
            del ref
            t_new = _ms(lambda: QP.prefill(q, K, V, allow, a.hd ** -0.5), a.reps)
            t_union = _ms(lambda: QP.union_blocks(allow, QP._cfg(a.hd, a.H // a.kv, a.r)[0]), a.reps)
            t_old = _ms(lambda: F.scaled_dot_product_attention(qh[None], K[None], V[None], attn_mask=m, enable_gqa=True), 2)
            U, NU, *_ = QP.union_blocks(allow, QP._cfg(a.hd, a.H // a.kv, a.r)[0])
            keys = float(NU.float().mean()) * a.r
            row = {"new_ms": round(t_new, 3), "union_ms": round(t_union, 3), "old_masked_sdpa_ms": round(t_old, 3), "maxabs_vs_fp32": err,
                   "union_keys_per_group": round(keys)}
            if a.sweep:
                row["sweep"] = {}
                for cfg in ((1, 64, 4, 2), (2, 64, 4, 2), (4, 64, 4, 2), (4, 32, 4, 2), (4, 64, 8, 2), (4, 32, 4, 3), (8, 32, 8, 1), (8, 32, 4, 2), (2, 32, 4, 3)):
                    rows, keysz, nw, st = cfg
                    c = (rows, max(1, keysz // a.r), nw, st)
                    try:
                        row["sweep"][str(cfg)] = round(_ms(lambda: QP.prefill(q, K, V, allow, a.hd ** -0.5, cfg=c), a.reps), 3)
                    except Exception as e:  # noqa: BLE001 (out of resources on a config: report it)
                        row["sweep"][str(cfg)] = f"ERR {type(e).__name__}"
            res[f"{N}/{pat}"] = row
            print(f"ctx {N} T {T} {pat}: new {t_new:.3f} ms (union {t_union:.3f}) | old masked SDPA {t_old:.3f} ms | maxabs {err:.2e} | "
                  f"union keys/group {keys:.0f} {row.get('sweep', '')}", flush=True)
        t_causal = _ms(lambda: F.scaled_dot_product_attention(qh[None], K[None], V[None], attn_mask=mc, enable_gqa=True), 2)
        res[f"{N}/dense_masked_causal_sdpa_ms"] = round(t_causal, 3)
        res[f"{N}/dense_flops_G"] = round(flops_dense / 1e9)
        print(f"ctx {N}: dense causal (bool-mask SDPA) {t_causal:.3f} ms; dense FLOPs {flops_dense / 1e9:.0f} G", flush=True)
        del K, V
    res["max_alloc_mib"] = round(torch.cuda.max_memory_allocated() / 2**20)
    print("max_alloc MiB", res["max_alloc_mib"], flush=True)
    if a.json:
        with open(a.json, "w") as f:
            json.dump(res, f, indent=1)


if __name__ == "__main__":
    main()
