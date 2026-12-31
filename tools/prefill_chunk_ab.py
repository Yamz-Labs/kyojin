"""Interleaved lone-prefill chunk check (PORTS row 13): T=8192 chunks 8192/2048 ABAB + 4096, T=4096 chunks 4096/2048 ABAB."""
import os
import random
import time

import torch

from kyojin_core.server.batch_engine import BatchGraphEngine
from kyojin_core.server.graph_engine import load_pack

pk = load_pack(os.environ["PACK"], "cuda", None)
eng = BatchGraphEngine.from_pack(pk, 16384, slots=1)
pool = eng.pool
pool.close(eng.sid)
print(f"pool.chunk default {pool.chunk}", flush=True)
rng = random.Random(0)
W = "river stone garden light paper window market silver forest engine morning winter yellow story signal harbor violet number".split()
ids = pk.tokenizer.encode(" ".join(rng.choice(W) for _ in range(4 * 9000)))[:8192]


def one(n, chunk):
    pool.chunk = chunk
    sid = pool.open()
    try:
        torch.cuda.synchronize()
        t = time.time()
        pool.prefill(sid, ids[:n])
        torch.cuda.synchronize()
        return time.time() - t
    finally:
        pool.close(sid)


one(512, 2048)
for n, seq in ((8192, (8192, 2048, 4096, 2048, 8192, 2048)), (4096, (4096, 2048, 4096, 2048))):
    for ch in seq:
        t = one(n, ch)
        print(f"T={n} chunk {ch}: {t:.3f} s = {n / t:.0f} tok/s", flush=True)
