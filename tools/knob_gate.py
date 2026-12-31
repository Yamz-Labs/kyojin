"""Tier-1 gate of an env knob that is read live: ONE load, each prompt prefilled three ways in the same process:
ref = fp32 residual stream with the knob OFF, off = served stream knob OFF, on = served stream knob ON.
PASS when, on every prompt, KL(ref||on) <= KL(ref||off) + --tol and the knob-on last-row top-1 equals the reference top-1.
Usage: python tools/knob_gate.py PACK NAME ON_VALUE [--off OFF_VALUE] [--T 2048] [--n 4] [--tol 1e-3]
(OFF_VALUE default "0"; the arms alternate order per prompt because the second pass of a prompt runs faster)"""
import argparse
import os
import random
import sys
import time

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
ap = argparse.ArgumentParser()
ap.add_argument("pack")
ap.add_argument("name")
ap.add_argument("on")
ap.add_argument("--off", default="0")
ap.add_argument("--T", type=int, default=2048)
ap.add_argument("--n", type=int, default=4)
ap.add_argument("--tol", type=float, default=1e-3)
a = ap.parse_args()

import torch  # noqa: E402
from kyojin_core.server.batch_engine import BatchGraphEngine  # noqa: E402
from kyojin_core.server.graph_engine import load_pack  # noqa: E402

pk = load_pack(a.pack, "cuda", None)
eng = BatchGraphEngine.from_pack(pk, a.T + 64, slots=1)
pool = eng.pool
if os.environ.get("KG_CHUNK"):
    pool.chunk = int(os.environ["KG_CHUNK"])
pool.close(eng.sid)
SERVED = os.environ.get("KYOJIN_TORCH_STREAM", "auto")
WORDS = "river stone garden light paper window market silver forest engine morning winter yellow story signal harbor violet number code function".split()


def run(ids, knob, stream):
    for nm in a.name.split(","):                  # NAME may be a comma list: a grouped gate of several knobs sharing on/off values
        os.environ[nm] = knob
    os.environ["KYOJIN_TORCH_STREAM"] = stream
    sid = pool.open()
    try:
        torch.cuda.synchronize()
        t = time.time()
        lg = pool.prefill(sid, ids).float().reshape(-1)
        torch.cuda.synchronize()
        return torch.log_softmax(lg, -1), time.time() - t
    finally:
        pool.close(sid)
        os.environ["KYOJIN_TORCH_STREAM"] = SERVED


def kl(p, q):
    return float((p.exp() * (p - q)).sum())


ok, t_off, t_on = True, 0.0, 0.0
for i in range(a.n):
    rng = random.Random(i)
    ids = pk.tokenizer.encode(" ".join(rng.choice(WORDS) for _ in range(4 * a.T)))[:a.T]
    if i == 0:
        for k in (a.off, a.on):
            run(ids[:256], k, SERVED)                          # warm / compile both arms
    ref, _ = run(ids, a.off, "fp32")
    if i % 2:
        l1, d1 = run(ids, a.on, SERVED)
        l0, d0 = run(ids, a.off, SERVED)
    else:
        l0, d0 = run(ids, a.off, SERVED)
        l1, d1 = run(ids, a.on, SERVED)
    k0, k1 = kl(ref, l0), kl(ref, l1)
    good = k1 <= k0 + a.tol and int(l1.argmax()) == int(ref.argmax())
    ok &= good
    t_off += d0
    t_on += d1
    print(f"prompt {i}: KL(ref||off) {k0:.2e} KL(ref||on) {k1:.2e} KL(off||on) {kl(l0, l1):.2e} top1 ref/off/on {int(ref.argmax())}/{int(l0.argmax())}/{int(l1.argmax())} "
          f"prefill {a.T / d0:.0f} -> {a.T / d1:.0f} tok/s {'ok' if good else 'FAIL'}", flush=True)
print(f"GATE {'PASS' if ok else 'FAIL'} {a.name}={a.on} vs {a.off}: prefill {a.n * a.T / t_off:.0f} -> {a.n * a.T / t_on:.0f} tok/s (x{t_off / t_on:.3f})", flush=True)
