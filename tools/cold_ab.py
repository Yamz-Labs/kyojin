"""Cold-row A/B of a live env knob: ONE load, every pass gets FRESH random tokens (the SSD row tables see cold rows, like a new served prompt);
arms alternate; then one parity pass (same tokens, off vs on: max |logit diff|, top-1).
Usage: python tools/cold_ab.py PACK NAME ON [--off 0] [--T 8192] [--n 3]"""
import argparse, os, random, sys, time
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
ap = argparse.ArgumentParser()
ap.add_argument("pack"); ap.add_argument("name"); ap.add_argument("on")
ap.add_argument("--off", default="0"); ap.add_argument("--T", type=int, default=8192); ap.add_argument("--n", type=int, default=3)
a = ap.parse_args()
import torch
from kyojin_core.server.batch_engine import BatchGraphEngine
from kyojin_core.server.graph_engine import load_pack
pk = load_pack(a.pack, "cuda", None)
eng = BatchGraphEngine.from_pack(pk, a.T + 64, slots=1)
pool = eng.pool
pool.close(eng.sid)
rng = random.Random(7)
def toks():
    return [rng.randrange(1000, 100000) for _ in range(a.T)]
def run(ids, v):
    for nm in a.name.split(","):                   # NAME may be a comma list (one grouped A/B)
        os.environ[nm] = v
    if a.name == "POOL_CHUNK":                      # NAME POOL_CHUNK: the arms are prefill chunk sizes (pool.chunk), not an env knob
        pool.chunk = int(v)
    sid = pool.open()
    try:
        torch.cuda.synchronize(); t = time.time()
        lg = pool.prefill(sid, ids).float().reshape(-1)
        torch.cuda.synchronize(); return lg, time.time() - t
    finally:
        pool.close(sid)
run(toks()[:2048], a.off)
tt = {a.off: [], a.on: []}
for i in range(a.n):
    for v in ((a.off, a.on) if i % 2 == 0 else (a.on, a.off)):
        _, dt = run(toks(), v)
        tt[v].append(dt)
        print(f"pass {i} {a.name}={v}: {a.T / dt:.0f} tok/s ({dt:.2f} s)", flush=True)
ids = toks()
l0, _ = run(ids, a.off)
l1, _ = run(ids, a.on)
d = (l0 - l1).abs().max().item()
off = sum(tt[a.off]) / len(tt[a.off]); on = sum(tt[a.on]) / len(tt[a.on])
print(f"COLD_AB {a.name}={a.on} vs {a.off}: {a.T / off:.0f} -> {a.T / on:.0f} tok/s (x{off / on:.3f}); parity max|dlogit| {d:.3e} top1 {int(l0.argmax())}/{int(l1.argmax())}", flush=True)
