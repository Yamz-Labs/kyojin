#!/usr/bin/env python3
# SPDX-License-Identifier: MIT
"""Microbench of the sparse-attention selections over synthetic keys at long context (torch GPUs), one prefill chunk per cell.
Per op: `total` = ms until the device is done, `host` = ms until the call returns (a selection that reads a device value back blocks the host for
most of `total`). Run one tree at a time under the card's lock: PYTHONPATH=<tree> python tools/select_bench.py [rows] [keys ...]."""
import statistics
import sys
import time

import torch

from kyojin_core.backends import kpool_pf as KP, tokidx_stream as TS
from kyojin_core.graph.qsa_allow import PoolRows


def tm(f, n=5):
    f(), f()
    torch.cuda.synchronize()
    host, total = [], []
    for _ in range(n):
        t = time.perf_counter()
        f()
        host.append(time.perf_counter() - t)
        torch.cuda.synchronize()
        total.append(time.perf_counter() - t)
    return f"total {statistics.median(total) * 1e3:8.2f}  host {statistics.median(host) * 1e3:8.2f}  peak {torch.cuda.max_memory_allocated() / 2**20:6.0f} MiB"


def main():
    T = int(sys.argv[1]) if len(sys.argv) > 1 else 2048
    sizes = [int(a) for a in sys.argv[2:]] or [65536, 262144, 1048576]
    g = torch.Generator(device="cuda").manual_seed(0)
    r = lambda *s: torch.randn(*s, device="cuda", generator=g)
    for N in sizes:
        pos, ipos, K, k = torch.arange(N - T, N, device="cuda"), torch.arange(N, device="cuda"), 2048, 4
        q, ik, w = r(T, 4, 128), r(N, 128), torch.rand(T, 4, device="cuda", generator=g)
        torch.cuda.reset_peak_memory_stats()
        print(f"N {N:8d} token top-{K} [{T} rows]      {tm(lambda: TS.topk_rows(q, ik, w, pos, ipos, K))}", flush=True)
        del q, ik, w
        P, n = N // k, K // k - 1
        R = max(64, min(T, (1 << 27) // P))                            # the score block of a bounded chunk
        p = pos[-R:]
        sc = r(R, P).masked_fill_(~(torch.arange(P, device="cuda")[None] * k + k - 1 < p[:, None]), float("-inf"))
        torch.cuda.reset_peak_memory_stats()
        print(f"N {N:8d} block top-{n} [{R} rows, {P} blocks] {tm(lambda: KP.top_set(sc, n))}", flush=True)
        ids = KP.top_set(sc, n)
        take = torch.arange(n, device="cuda")[None] < torch.isfinite(sc).sum(1).clamp(max=n)[:, None]
        torch.cuda.reset_peak_memory_stats()
        print(f"N {N:8d} key lists [{R} rows]              {tm(lambda: PoolRows(ids, take, p, k, True, N).key_lists())}", flush=True)
        del sc, ids, take
        torch.cuda.empty_cache()


if __name__ == "__main__":
    main()
