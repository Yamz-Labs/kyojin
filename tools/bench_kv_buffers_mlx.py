"""Measure the MLX KV memory and live-buffer count of one DeepSeek-V4.1-shaped lane (MlaDsaCache) at 10k / 50k / 100k tokens.

Synthetic geometry of the shipped DS-V4.1 packs (text_config of models/ds41-*/config.json): 40 layers, compress_ratios [0, 0] + [2] * 18 + [1] * 20 + [0] * 3 (tail),
kv_source_layer_ids [2, 8, 14, 20] (the only layers that publish the pool and the index keys, every other layer reads them), window 128, latent 512, index key dim 128, fp16, fp4-grid values.
It drives the real cache code (`MlaDsaCache`, fp4pool slots, the engine's `snapshot_state_map`) with prefill chunks of --chunk rows and a short T=1 decode tail.
Usage: python tools/bench_kv_buffers_mlx.py [--snaps 0,3] [--chunk 8192] [--json OUT]
Buffers: MLX has no buffer-count API, so a lane is counted two ways: live `mx.array` objects reachable from the cache (deduplicated by id) and distinct data
buffers (arrays whose address intervals overlap are one buffer: slices and `[...]` aliases are views).
"""
import argparse, collections, gc, json, os, subprocess, sys
import numpy as np
import mlx.core as mx

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
from kyojin_core.backends.mlx_mla_dsa_cache import MlaDsaCache
from kyojin_core.backends.mlx_mla_dsa import _DSA
from kyojin_core.engine.stepper_ops import snapshot_state_map
from kyojin_core.ext.mlx import fp4pool as FP

RATIOS = [0, 0] + [2] * 18 + [1] * 20 + [0, 0, 0]
KV_SRC = (2, 8, 14, 20)
NL, WIN, LAT, IDX = 40, 128, 512, 128
RATIOS = RATIOS[:NL]
MiB = 2 ** 20


def arrays_of(obj, path, out, seen):
    """Depth-first walk of lists / tuples / dicts / slot objects / __dict__: out[path_key] = [mx.array, ...] (each array object once)."""
    if id(obj) in seen:
        return
    if isinstance(obj, mx.array):
        seen.add(id(obj))
        out.append((path, obj))
        return
    if isinstance(obj, (str, bytes, int, float, bool, type(None))):
        return
    seen.add(id(obj))
    if isinstance(obj, dict):
        for k, v in obj.items():
            arrays_of(v, f"{path}.{k}" if path else str(k), out, seen)
    elif isinstance(obj, (list, tuple)):
        items = list.__iter__(obj) if isinstance(obj, list) else obj
        for v in items:
            arrays_of(v, path + "[]", out, seen)
    else:
        names = list(getattr(obj, "__dict__", {}).keys()) + [s for c in type(obj).__mro__ for s in getattr(c, "__slots__", ())]
        for n in names:
            if hasattr(obj, n):
                arrays_of(getattr(obj, n), f"{path}.{n}" if path else n, out, seen)


def distinct_buffers(pairs):
    """Number of address-disjoint data buffers among arrays (views / aliases of one buffer count once); None for dtypes numpy cannot map."""
    spans = []
    for _, a in pairs:
        if a.size == 0 or a.dtype == mx.bfloat16:
            continue
        mx.eval(a)
        v = np.asarray(a)
        p = v.__array_interface__["data"][0]
        spans.append((p, p + a.nbytes))
    spans.sort(key=lambda s: (s[0], -s[1]))
    n, end = 0, -1
    for lo, hi in spans:
        if lo >= end:
            n += 1
        end = max(end, hi)
    return n


def report(roots, tag):
    pairs, seen = [], set()
    for name, o in roots.items():
        arrays_of(o, name, pairs, seen)
    by = collections.Counter(p.split(".", 1)[-1] if "." in p else p for p, _ in pairs)
    by = collections.Counter({k: v for k, v in by.items()})
    nbytes = collections.Counter()
    for p, a in pairs:
        nbytes[p.split(".", 1)[-1] if "." in p else p] += a.nbytes
    return {"arrays": len(pairs), "distinct_buffers": distinct_buffers(pairs), "top10": [(k, v, round(nbytes[k] / MiB, 2)) for k, v in by.most_common(10)]}


def metal_regions():
    """Real Metal buffer count of this process: one `IOAccelerator (graphics)` VM region per MTLBuffer (live + allocator-cached), read with vmmap (verified 1000 arrays -> 1140 regions)."""
    out = subprocess.run(["vmmap", "-summary", str(os.getpid())], capture_output=True, text=True).stdout
    for ln in out.splitlines():
        if ln.startswith("IOAccelerator (graphics)"):
            return int(ln.split()[-1])
    return None


def make_rows(n, d, quant, key):
    x = mx.random.normal((1, n, d), key=key).astype(mx.float16)
    return quant(x).astype(mx.float16)


def feed(cache, pos, n, key):
    """Publish rows [pos, pos + n) into every layer like a prefill chunk (or n == 1 token of decode, where a compressor only emits rows at ratio multiples)."""
    for i, r in enumerate(RATIOS):
        if cache.window[i] is None:
            cache.window[i] = mx.zeros((1, WIN, LAT), dtype=mx.float16)
        cache.window[i] = mx.random.normal((1, WIN, LAT), key=key).astype(mx.float16)
        if i in KV_SRC:
            if cache.kv_state[i] is None:
                cache.kv_state[i] = mx.zeros((1, r, LAT), dtype=mx.float32)
                cache.score_state[i] = mx.zeros((1, r, LAT), dtype=mx.float32)
            rows = (pos + n) // r - pos // r
            if rows:
                cache.append_compressed(i, make_rows(rows, LAT, _DSA.fq4_pool, key))
                cache.append_index_keys(i, make_rows(rows, IDX, _DSA.fq4_keys, key))
    cache.offset = pos + n
    mx.eval([w for w in cache.window if w is not None] + cache.compress.raw_arrays() + cache.keys.raw_arrays() + [s for s in cache.kv_state if s is not None])


def run(snaps, chunk, marks, decode=64):
    mx.clear_cache()
    base_active = mx.get_active_memory()
    base_regions = metal_regions()
    cache, keep, rows, pos = MlaDsaCache(NL, RATIOS, WIN), [], [], 0
    key = mx.random.key(0)
    for target in marks:
        while pos < target:
            n = min(chunk, target - pos)
            key = mx.random.split(key)[0]
            feed(cache, pos, n, key)
            pos += n
            if snaps and pos % chunk == 0:
                keep = (keep + [snapshot_state_map({"cache": cache})])[-snaps:]          # the engine's `Stepper.snapshot()` path (prefix-cache entry)
                mx.eval([a for s in keep for _, a in _pairs({"s": s})])
        for _ in range(decode):                                                           # T=1 decode tail
            key = mx.random.split(key)[0]
            feed(cache, pos, 1, key)
            pos += 1
        mx.eval(mx.zeros(1))
        gc.collect()
        act = mx.get_active_memory() - base_active
        roots = {"cache": cache}
        live = report(roots, "live")
        allr = report({"cache": cache, "pc_snapshots": keep}, "live+snaps")
        gl = sum(1 for o in gc.get_objects() if isinstance(o, mx.array))
        rows.append({"tokens": pos, "snaps": snaps, "active_mib": round(act / MiB, 2), "kib_per_token": round(act / 1024 / pos, 3), "cache_mib": round(mx.get_cache_memory() / MiB, 2),
                     "live_arrays": live["arrays"], "live_buffers": live["distinct_buffers"], "all_arrays": allr["arrays"], "all_buffers": allr["distinct_buffers"],
                     "gc_arrays": gl, "metal_regions": metal_regions() - base_regions, "top10_live+snaps": allr["top10"], "fp4_hits": dict(FP.HITS)})
    return rows


def _pairs(roots):
    out, seen = [], set()
    for k, o in roots.items():
        arrays_of(o, k, out, seen)
    return out


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--snaps", default="0,3")
    ap.add_argument("--chunk", type=int, default=8192)
    ap.add_argument("--marks", default="10000,50000,100000")
    ap.add_argument("--json")
    a = ap.parse_args()
    res = []
    for s in [int(x) for x in a.snaps.split(",")]:
        res += run(s, a.chunk, [int(x) for x in a.marks.split(",")])
    for r in res:
        print({k: v for k, v in r.items() if k not in ("top10_live+snaps", "fp4_hits")})
        for t in r["top10_live+snaps"]:
            print("    ", t)
    if a.json:
        json.dump(res, open(a.json, "w"), indent=1)
