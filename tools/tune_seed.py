"""Measure a kyojin_core.tune op on this machine for a set of keys and write the package seed (kyojin_core/tune/seed/<op>_<arch>.json).

    python tools/tune_seed.py fq_q8_0 --shapes 3072:16384 16384:3072 [--census CENSUS.json ...] [--max-m 4096] [--out-dir DIR]
    python tools/tune_seed.py dense_gemm --census CENSUS.json

Keys = every (N, K) class given (--shapes N:K, and/or the 2-D fp16 TN GEMM classes of tools/gemm_census.py census files; N is capped
at the op's weight tile) x every M bucket of the op up to --max-m; fq_q8_0 adds the exact-M 'tuned' keys of the row counts whose TN
shape the TunableOp file in use holds (--tuned-only: those keys only, to extend an existing seed; merge the JSON entries). Timing runs in 'first' mode into a scratch store (the user store is
not touched), under the same scope the served op uses; the seed is that store's file, validators included, so it applies only on a
machine whose backend / arch / torch / runtime / op version are equal. Seconds per key."""
from __future__ import annotations

import argparse
import json
import os
import shutil
import sys
import tempfile
import time

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))


def census_classes(paths: list) -> set:
    out = set()
    for p in paths:
        for r in json.load(open(p))["shapes"]:
            if r["op"] in ("mm", "addmm") and r["B"] == 1 and r["layout"] == "TN" and r["dtype"] == "Half":
                out.add((int(r["N"]), int(r["K"])))
    return out


def op_and_keys(name: str, dev, classes: set, max_m: int, tuned_only: bool = False):
    """-> (op, [key]) for an op name"""
    if name == "fq_q8_0":
        from kyojin_core.backends import foreign_quant_kernels as FQ
        from kyojin_core.backends import gemm_tune as GT
        op, b = FQ._route_op(dev), FQ.ROUTE_BUCKET
        cls = sorted({(min(n, FQ.DEQUANT_TILE_N), k) for n, k in classes if k % 32 == 0})
        tuned = [("q8_0", n, k, m, "tuned") for n, k in cls for m in range(1, max_m + 1) if GT.tuned_tn(n, m, k)]
        return op, tuned + ([] if tuned_only else [("q8_0", n, k, m) for n, k in cls for m in range(b, max_m + 1, b)])
    if name == "dense_gemm":
        from kyojin_core.tune import dense_gemm as DG
        op, b = DG.op_for(dev), DG.BUCKET
        return op, [("float16", n, k, m) for n, k in sorted(classes) for m in range(b, max_m + 1, b)]
    raise SystemExit(f"unknown op {name!r} (fq_q8_0 | dense_gemm)")


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("op")
    ap.add_argument("--shapes", nargs="*", default=[], help="N:K classes")
    ap.add_argument("--census", nargs="*", default=[])
    ap.add_argument("--max-m", type=int, default=4096)
    ap.add_argument("--device", default="cuda:0")
    ap.add_argument("--reps", type=int, default=5)
    ap.add_argument("--tuned-only", action="store_true", help="fq_q8_0: only the exact-M keys of TunableOp-tuned shapes")
    ap.add_argument("--out-dir", help="seed directory (default: the package's kyojin_core/tune/seed)")
    a = ap.parse_args(argv)
    import torch
    from kyojin_core.tune import Store, Tuner
    from kyojin_core.backends.torch_tune_hooks import TorchBackend
    from kyojin_core.tune.core import SEED_DIR, key_str, seed_file
    classes = census_classes(a.census) | {tuple(int(v) for v in s.split(":")) for s in a.shapes}
    if not classes:
        raise SystemExit("no (N, K) class: give --shapes and/or --census")
    dev = torch.device(a.device)
    op, keys = op_and_keys(a.op, dev, classes, a.max_m, a.tuned_only)
    be = TorchBackend(dev)
    scratch = tempfile.mkdtemp(prefix="tune_seed_")
    try:
        tu = Tuner(be, Store(be.validators(), dir=scratch, seed_dir=""), mode="first", reps=a.reps)
        t0, picks = time.perf_counter(), {}
        for i, k in enumerate(keys):
            e = tu.tune(op, k)
            picks[e["pick"]] = picks.get(e["pick"], 0) + 1
            print(f"[{i + 1}/{len(keys)}] {key_str(k)}: {e['pick']} {e['ms']}" + (f" invalid {e['invalid']}" if e["invalid"] else ""), flush=True)
        out_dir = a.out_dir or SEED_DIR
        os.makedirs(out_dir, exist_ok=True)
        dst = seed_file(out_dir, op.name, be.validators()["arch"])
        shutil.copyfile(os.path.join(scratch, f"{op.name}.json"), dst)
        print(f"seed: {len(keys)} keys ({', '.join(f'{p} {n}' for p, n in sorted(picks.items()))}) in {time.perf_counter() - t0:.0f}s -> {dst}")
    finally:
        shutil.rmtree(scratch, ignore_errors=True)


if __name__ == "__main__":
    main()
