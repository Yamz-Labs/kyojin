#!/usr/bin/env python3
"""Measurement scripts for the SSD-cold expert offload (kyojin_core/weights/expert_cache.py), CPU / disk only, no model needed.

  replay  --trace t.npz [--budgets 0.8,0.88,0.9,0.95]   replay a router trace through ExpertCache -> hit-rate curve per budget
          trace npz: ids int [L, T, k] (layer, token, top-k expert ids), optional n_experts; --synthetic L,T,k,E,skew makes a Zipf trace
          (decode order: one token at a time, the working set of a layer is its resident LRU; budget = fraction of E experts resident per layer)
  ssd     --dir D --record-mib 3.5 --records 512 [--threads 1,4]   random record reads through read_nocache: GB/s and ms per record, cold file
  gather  prints the router-trace recipe (what to dump at the Mac window)

Output: one JSON line per measurement (pipe to a file; cap with tail).
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import tempfile
import threading
import time

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
from kyojin_core.weights.expert_cache import ExpertCache, ExpertStore, write_store  # noqa: E402

RECIPE = """Router trace at the Mac window (one lane, solo, 3 prompts: chat 512 tok, long code 8K, passkey 32K):
  KYOJIN_TRACE_ROUTER=<file.npz> is NOT in the trunk: wrap the backend's moe_experts (sel [T,k]) with a recorder, np.asarray(sel) per layer per call,
  stack decode steps only (T == 1) into ids [L, T, k] and np.savez(file, ids=ids, n_experts=E). Then: tools/expert_offload_bench.py replay --trace file.npz"""


def synthetic(L, T, k, E, skew, seed=0):
    rng = np.random.default_rng(seed)
    p = 1.0 / np.arange(1, E + 1) ** skew
    ids = np.empty((L, T, k), dtype=np.int32)
    for layer in range(L):
        perm = rng.permutation(E)                                   # each layer has its own hot set
        pl = p / p.sum()
        for t in range(T):
            ids[layer, t] = perm[rng.choice(E, size=k, replace=False, p=pl)]
    return ids


def replay(ids, E, budgets, record=1024):
    """per layer ExpertCache over a dummy store of E records; returns [{budget, hit_rate, misses_per_token_layer, ...}]"""
    L, T, k = ids.shape
    out = []
    with tempfile.TemporaryDirectory() as d:
        path = os.path.join(d, "s.bin")
        write_store(path, (np.zeros(record, np.uint8) for _ in range(E)))
        store = ExpertStore(path, E, record)
        for b in budgets:
            cap = max(k, int(round(b * E)))
            hits = misses = 0
            for layer in range(L):
                c = ExpertCache(store, cap * record)
                for t in range(T):
                    c.get_many(ids[layer, t])
                hits += c.stats.hits
                misses += c.stats.misses
            n = hits + misses
            out.append({"budget": b, "capacity": cap, "hit_rate": round(hits / n, 6) if n else 0.0,
                        "misses_per_token_layer": round(misses / (T * L), 4), "tokens": T, "layers": L})
    return out


def ssd(dirpath, record_mib, records, threads):
    os.makedirs(dirpath, exist_ok=True)
    path = os.path.join(dirpath, "ssd_bench.bin")
    rec = int(record_mib * (1 << 20))
    try:
        blob = np.random.default_rng(0).integers(0, 256, rec, dtype=np.uint8)
        write_store(path, (blob for _ in range(records)))
        store = ExpertStore(path, records, rec)
        rng = np.random.default_rng(1)
        res = []
        for nt in threads:
            order = rng.permutation(records)[: max(nt * 16, 64)]
            parts = np.array_split(order, nt)
            t0 = time.perf_counter()
            ts = [threading.Thread(target=lambda p=p: [store.read(int(e)) for e in p]) for p in parts]
            [t.start() for t in ts]
            [t.join() for t in ts]
            dt = time.perf_counter() - t0
            res.append({"threads": nt, "gb_per_s": round(len(order) * rec / dt / 1e9, 3), "ms_per_record": round(dt / len(order) * 1e3 * nt, 3),
                        "record_mib": record_mib})
        return res
    finally:
        if os.path.exists(path):
            os.remove(path)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    r = sub.add_parser("replay")
    r.add_argument("--trace")
    r.add_argument("--synthetic", help="L,T,k,E,skew")
    r.add_argument("--budgets", default="0.8,0.88,0.9,0.95")
    s = sub.add_parser("ssd")
    s.add_argument("--dir", required=True)
    s.add_argument("--record-mib", type=float, default=3.5)
    s.add_argument("--records", type=int, default=512)
    s.add_argument("--threads", default="1,4")
    sub.add_parser("gather")
    a = ap.parse_args()
    if a.cmd == "gather":
        print(RECIPE)
        return 0
    if a.cmd == "ssd":
        for row in ssd(a.dir, a.record_mib, a.records, [int(x) for x in a.threads.split(",")]):
            print(json.dumps(row))
        return 0
    if a.synthetic:
        L, T, k, E, skew = a.synthetic.split(",")
        L, T, k, E, skew = int(L), int(T), int(k), int(E), float(skew)
        ids = synthetic(L, T, k, E, skew)
    elif a.trace:
        z = np.load(a.trace)
        ids = z["ids"]
        E = int(z["n_experts"]) if "n_experts" in z else int(ids.max()) + 1
    else:
        ap.error("replay needs --trace or --synthetic")
    for row in replay(ids, E, [float(b) for b in a.budgets.split(",")]):
        print(json.dumps(row))
    return 0


if __name__ == "__main__":
    sys.exit(main())
