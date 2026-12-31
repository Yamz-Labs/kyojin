#!/usr/bin/env python
"""Microbench of one DSA token_indexer decode row (T=1) per layer: old (torch.cat keys + full sort + dense [1,N] mask) vs new (in-place keys + key-encoded top-K).
  python tools/bench_tokidx_decode.py N [H d K]"""
import sys
import time

import torch

from kyojin_core.backends.torch_ref import _append_keys, _topk_ids_stable

N = int(sys.argv[1]); H, d, K = (int(x) for x in sys.argv[2:5]) if len(sys.argv) > 4 else (4, 128, 2048)
dev = "cuda"
g = torch.Generator(device=dev).manual_seed(0)
ik0 = torch.randn(N, d, device=dev, generator=g); ip0 = torch.arange(N, device=dev)
q = torch.randn(1, H, d, device=dev, generator=g); w = torch.rand(1, H, device=dev, generator=g)
k = torch.randn(1, d, device=dev, generator=g)


def score(ik):
    return (torch.relu(torch.einsum("thd,nd->thn", q, ik)) * w[:, :, None]).sum(1)


def old(st, pos):
    st["ik"], st["ipos"] = torch.cat([st["ik"], k], 0), torch.cat([st["ipos"], pos], 0)
    sc = score(st["ik"]).masked_fill(~(st["ipos"][None] <= pos[:, None]), float("-inf"))
    idx = torch.sort(sc, dim=-1, descending=True, stable=True).indices[:, :K]
    return torch.zeros(1, st["ik"].shape[0], dtype=torch.bool, device=dev).scatter_(1, idx, True)


def new(st, pos):
    _append_keys(st, k, pos)
    sc = score(st["ik"]).masked_fill(~(st["ipos"][None] <= pos[:, None]), float("-inf"))
    return _topk_ids_stable(sc, K)


def run(fn, n=20):
    st = {"ik": ik0.clone(), "ipos": ip0.clone()}
    for i in range(3):
        fn(st, torch.tensor([N + i], device=dev))
    torch.cuda.synchronize(); t = time.time()
    for i in range(n):
        fn(st, torch.tensor([N + 3 + i], device=dev))
    torch.cuda.synchronize()
    return (time.time() - t) / n * 1e3


for r in range(2):
    print(f"N={N} old {run(old):.2f} ms  new {run(new):.2f} ms  (per layer per token)")
