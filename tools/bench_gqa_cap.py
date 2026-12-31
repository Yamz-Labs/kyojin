"""Decode GQA kernel time vs the static KV capacity at a fixed live length (cap-independence check). Usage: python tools/bench_gqa_cap.py [live]"""
import sys
import time

import torch

import importlib.util
import os

if os.environ.get("TG_FILE"):                         # A/B: load a given triton_gqa.py (standalone module)
    _sp = importlib.util.spec_from_file_location("tg_ab", os.environ["TG_FILE"])
    tg = importlib.util.module_from_spec(_sp)
    _sp.loader.exec_module(tg)
else:
    from kyojin_core.backends import triton_gqa as tg

live = int(sys.argv[1]) if len(sys.argv) > 1 else 8192
n_head, n_kv, d = 32, 8, 128
dev = "cuda"
for cap in (8192, 32768, 131072, 262144, 524288, 1048576):
    if cap < live + 1:
        continue
    K = torch.randn(n_kv, cap, d, device=dev, dtype=torch.float16)
    V = torch.randn_like(K)
    q = torch.randn(1, n_head * d, device=dev, dtype=torch.float16)
    kn = torch.randn(1, n_kv * d, device=dev, dtype=torch.float16)
    pos = torch.tensor([live - 1], device=dev, dtype=torch.long)
    qg = q.reshape(n_kv, n_head // n_kv, d)
    out = []
    for name, fn in (("decode_static", lambda: tg.attn_decode_static(q, kn, kn, pos, K, V, n_head, n_kv, d, fold=True)),
                     ("splitk_ch512", lambda: tg.attn_static_splitk(qg, K, V, pos, n_head // n_kv, CH=512))):
        for _ in range(5):
            fn()
        torch.cuda.synchronize()
        t = time.perf_counter()
        for _ in range(100):
            fn()
        torch.cuda.synchronize()
        out.append(f"{name} {(time.perf_counter() - t) * 10:.3f} ms")
    print(f"live {live} cap {cap}: " + " | ".join(out), flush=True)
    del K, V
