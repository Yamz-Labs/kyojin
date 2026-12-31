"""Microbench: dense masked GQA vs sparse top-K GQA. python tools/bench_sparse_gqa.py [N] [T] [Hq] [Hkv] [D] [K]"""
import math
import sys
import time

import torch

from kyojin_core.graph.key_attn import attend_keys
from kyojin_core.graph.ops import get_ops

N, T, Hq, Hkv, D, K = (int(a) for a in (sys.argv[1:] + ["16384", "2048", "32", "8", "128", "2048"][len(sys.argv) - 1:]))
dev, dt = "cuda", torch.float16
q, k, v = (torch.randn(*s, device=dev, dtype=dt) for s in ((T, Hq, D), (N, Hkv, D), (N, Hkv, D)))
pos = torch.arange(N - T, N, device=dev)
sc = torch.randn(T, N, device=dev).masked_fill(torch.arange(N, device=dev)[None] > pos[:, None], -1e9)
idx = sc.topk(K, -1).indices
valid = idx <= pos[:, None]
allow = torch.zeros(T, N, dtype=torch.bool, device=dev).scatter_(1, idx, valid)


def dense():
    out = []
    for r0 in range(0, T, 256):                                    # row blocks so the dense scores fit
        r1 = r0 + 256
        s = torch.einsum("thgd,nhd->thgn", q[r0:r1].reshape(-1, Hkv, Hq // Hkv, D).float(), k.float()) / math.sqrt(D)
        s = s.masked_fill(~allow[r0:r1, None, None, :], float("-inf"))
        out.append(torch.einsum("thgn,nhd->thgd", torch.softmax(s, -1), v.float()).reshape(-1, Hq, D).to(dt))
    return torch.cat(out)


def sparse():
    return attend_keys(get_ops("torch"), q, k, v, idx, valid, 1 / math.sqrt(D))


for n, f in (("dense", dense), ("sparse", sparse), ("dense", dense), ("sparse", sparse)):
    torch.cuda.synchronize(); t = time.time(); o = f(); torch.cuda.synchronize()
    print(n, f"{(time.time() - t) * 1000:.0f} ms", flush=True)
    if n == "dense":
        ref = o
print("max abs diff", float((o.float() - ref.float()).abs().max()))
