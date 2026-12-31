"""Quality + speed gate of the persisted GEMM selection (kyojin_core.backends.gemm_tune): ONE load, each prompt prefilled three ways in the same process:
ref = fp32 residual stream + default GEMMs, def = served stream + default GEMMs, tun = served stream + the TunableOp results file.
PASS when, on every prompt, KL(ref||tun) <= KL(ref||def) + 1e-3 and the tuned last-row top-1 equals the reference top-1.
Usage: python tools/gemm_tune_gate.py PACK [--T 2048] [--n 4]   (file: KYOJIN_TUNABLE_FILE or ~/.cache/kyojin/tunableop_<arch>.csv)"""
import argparse
import os
import random
import sys
import time

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
ap = argparse.ArgumentParser()
ap.add_argument("pack")
ap.add_argument("--T", type=int, default=2048)
ap.add_argument("--n", type=int, default=4)
a = ap.parse_args()

import torch  # noqa: E402
from kyojin_core.backends import gemm_tune  # noqa: E402
from kyojin_core.server.batch_engine import BatchGraphEngine  # noqa: E402
from kyojin_core.server.graph_engine import load_pack  # noqa: E402

pk = load_pack(a.pack, "cuda", None)
eng = BatchGraphEngine.from_pack(pk, a.T + 64, slots=1)
pool = eng.pool
pool.close(eng.sid)
assert gemm_tune.active(), f"no usable results file at {gemm_tune.cache_path()}"
SERVED = os.environ.get("KYOJIN_TORCH_STREAM", "auto")
WORDS = "river stone garden light paper window market silver forest engine morning winter yellow story signal harbor violet number code function".split()


def run(ids, tuned, stream):
    gemm_tune._state["on"] = tuned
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


ok, t_def, t_tun = True, 0.0, 0.0
for i in range(a.n):
    rng = random.Random(i)
    ids = pk.tokenizer.encode(" ".join(rng.choice(WORDS) for _ in range(4 * a.T)))[:a.T]
    if i == 0:
        for tu_ in (False, True):
            run(ids[:256], tu_, SERVED)                         # warm both kernel sets
    ref, _ = run(ids, False, "fp32")
    if i % 2:                                                    # alternate the order: the second pass of a prompt runs faster
        lt, dt = run(ids, True, SERVED)
        ld, dd = run(ids, False, SERVED)
    else:
        ld, dd = run(ids, False, SERVED)
        lt, dt = run(ids, True, SERVED)
    kd, kt = kl(ref, ld), kl(ref, lt)
    good = kt <= kd + 1e-3 and int(lt.argmax()) == int(ref.argmax())
    ok &= good
    t_def += dd
    t_tun += dt
    print(f"prompt {i}: KL(ref||def) {kd:.2e} KL(ref||tun) {kt:.2e} KL(def||tun) {kl(ld, lt):.2e} top1 ref/def/tun {int(ref.argmax())}/{int(ld.argmax())}/{int(lt.argmax())} "
          f"prefill {a.T / dd:.0f} -> {a.T / dt:.0f} tok/s {'ok' if good else 'FAIL'}", flush=True)
print(f"GATE {'PASS' if ok else 'FAIL'}: prefill {a.n * a.T / t_def:.0f} -> {a.n * a.T / t_tun:.0f} tok/s (x{t_def / t_tun:.3f})", flush=True)
