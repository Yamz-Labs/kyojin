"""In-process lone-prefill chunk sweep on a ROCm box (PORTS_1218 row 13 kill test): T=8192 at chunk 2048/4096/8192, T=2048 at 1024/2048/4096."""
import os
import random
import time

import torch

from kyojin_core.server.batch_engine import BatchGraphEngine, prefill_budget
from kyojin_core.server.graph_engine import load_pack

pk = load_pack(os.environ["PACK"], "cuda", None)
eng = BatchGraphEngine.from_pack(pk, 16384, slots=1)
pool = eng.pool
pool.close(eng.sid)
print(f"pool.chunk default {getattr(pool, 'chunk', None)} prefill_budget {prefill_budget()} free_gb {torch.cuda.mem_get_info()[0] / 2**30:.1f}", flush=True)
rng = random.Random(0)
W = "river stone garden light paper window market silver forest engine morning winter yellow story signal harbor violet number".split()
ids = pk.tokenizer.encode(" ".join(rng.choice(W) for _ in range(4 * 9000)))[:8192]


def run(n, chunk):
    pool.chunk = chunk
    ts = []
    for _ in range(2):
        sid = pool.open()
        try:
            torch.cuda.synchronize()
            t = time.time()
            pool.prefill(sid, ids[:n])
            torch.cuda.synchronize()
            ts.append(time.time() - t)
        finally:
            pool.close(sid)
    return ts


pool.chunk = 2048
sid = pool.open()
try:
    pool.prefill(sid, ids[:512])
finally:
    pool.close(sid)
torch.cuda.synchronize()
for chunk in (2048, 4096, 8192):
    try:
        ts = run(8192, chunk)
        print(f"T=8192 chunk {chunk}: best {min(ts):.3f} s = {8192/min(ts):.1f} tok/s all {[round(x, 2) for x in ts]}", flush=True)
    except Exception as e:  # noqa: BLE001
        print(f"T=8192 chunk {chunk}: FAILED {type(e).__name__}: {e}", flush=True)
        pool.chunk = 2048
for chunk in (1024, 2048, 4096):
    try:
        ts = run(2048, chunk)
        print(f"T=2048 chunk {chunk}: best {min(ts):.3f} s = {2048/min(ts):.1f} tok/s all {[round(x, 2) for x in ts]}", flush=True)
    except Exception as e:  # noqa: BLE001
        print(f"T=2048 chunk {chunk}: FAILED {type(e).__name__}: {e}", flush=True)
        pool.chunk = 2048
print("max_mem_gb", round(torch.cuda.max_memory_allocated() / 2**30, 1), flush=True)
