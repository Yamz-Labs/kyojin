"""CPU microbench of the per-round host cost of CopyIndex (push of the accepted tokens + match_info), the spec copy path.
python tools/copy_index_bench.py [--ctx 32768 ...]  (prints us/round; --native uses the C core when built)"""
import argparse
import time

import numpy as np

from kyojin_core.spec.copy_index import CopyIndex


def corpus(L, seed=0):
    rng = np.random.default_rng(seed)
    base = rng.integers(0, 50000, size=max(64, L // 8))
    out = np.concatenate([base[rng.integers(0, len(base), size=64)] if False else base for _ in range(8)])[:L]
    noise = rng.random(L) < 0.03
    out = np.where(noise, rng.integers(0, 50000, size=L), out)
    return out.astype(np.int64)


def run(ctx, rounds, acc, ngrams):
    ids = corpus(ctx + rounds * acc)
    ix = CopyIndex(ngrams=ngrams, min_match=12)
    t0 = time.perf_counter()
    ix.reset(ids[:ctx])
    t_reset = time.perf_counter() - t0
    tp = tm = 0.0
    hits = 0
    pos = ctx
    for _ in range(rounds):
        t = time.perf_counter()
        ix.push(ids[pos:pos + acc])
        tp += time.perf_counter() - t
        pos += acc
        t = time.perf_counter()
        r = ix.match_info(8)
        tm += time.perf_counter() - t
        hits += r is not None
    return t_reset, tp / rounds * 1e6, tm / rounds * 1e6, hits


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--ctx", type=int, nargs="+", default=[4096, 32768, 131072])
    ap.add_argument("--rounds", type=int, default=300)
    ap.add_argument("--acc", type=int, default=4)
    a = ap.parse_args()
    for ctx in a.ctx:
        for ng in ((3,), (16, 4, 3)):
            rs, p, m, h = run(ctx, a.rounds, a.acc, ng)
            print(f"ctx={ctx:7d} ngrams={ng!s:10} reset={rs*1e3:8.1f} ms push={p:7.1f} us/round match_info={m:7.1f} us/round hits={h}")
