"""Offline GEMM tuner: ONE load, prefill chunks of the given sizes with TunableOp tuning on, write the per-arch results file that
kyojin_core.backends.gemm_tune applies to prefill at run time (default ~/.cache/kyojin/tunableop_<arch>.csv, or KYOJIN_TUNABLE_FILE / --out).
Results of several packs accumulate in the same file (existing entries are read first).
Usage: python tools/gemm_tune.py PACK [--T 2048 512 128] [--out FILE] [--ctx 16384] [--check 1e-3]"""
import argparse
import os
import random
import sys

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
ap = argparse.ArgumentParser()
ap.add_argument("pack")
ap.add_argument("--T", type=int, nargs="+", default=[2048, 512])
ap.add_argument("--out")
ap.add_argument("--ctx", type=int, default=16384)
ap.add_argument("--check", type=float, default=0.0, help="atol = rtol of the TunableOp numerical check vs the default kernel (0 = off): candidates that deviate more are rejected")
a = ap.parse_args()
if a.out:
    os.environ["KYOJIN_TUNABLE_FILE"] = a.out
os.environ["KYOJIN_TUNABLEOP"] = "0"     # the engine must not apply a half-written file while we tune

import torch  # noqa: E402
import torch.cuda.tunable as tu  # noqa: E402
from kyojin_core.backends import gemm_tune  # noqa: E402
from kyojin_core.server.batch_engine import BatchGraphEngine  # noqa: E402
from kyojin_core.server.graph_engine import load_pack  # noqa: E402

path = gemm_tune.cache_path()
os.makedirs(os.path.dirname(path), exist_ok=True)
pk = load_pack(a.pack, "cuda", None)
eng = BatchGraphEngine.from_pack(pk, a.ctx, slots=1)
pool = eng.pool
pool.close(eng.sid)
tu.set_filename(path, insert_device_ordinal=False)
if os.path.isfile(path):
    tu.read_file()
tu.tuning_enable(True)
tu.enable(True)
tu.set_max_tuning_iterations(30)
tu.set_max_tuning_duration(60)
if a.check > 0:
    tu.set_numerical_check_tolerances(True, a.check, a.check)
rng = random.Random(0)
WORDS = "river stone garden light paper window market silver forest engine morning winter yellow story signal harbor violet number".split()
for T in a.T:
    ids = pk.tokenizer.encode(" ".join(rng.choice(WORDS) for _ in range(4 * T)))[:T]
    pool.chunk = max(pool.chunk, T)                 # a T-row chunk: the GEMMs see M = T (the served chunk 2048 otherwise)
    sid = pool.open()
    pool.prefill(sid, ids)
    torch.cuda.synchronize()
    pool.close(sid)
    print(f"tuned T={T}: {len(tu.get_results())} entries", flush=True)
print(f"results file {path} is written by torch at process exit", flush=True)
