# SPDX-License-Identifier: MIT
"""Device memory account of one served engine at a context (CUDA / HIP): where 24 GB go at the fitted max, so the biggest non-KV item is named.

Loads the pack as the server does (load_pack + BatchGraphEngine.from_pack, slots 1, the warm-up on this thread with the same warm prompt shape),
then one prompt of --prompt tokens (default ctx - 256) through the session; prints GiB per item:
  weights           allocated after load_pack (+ anything the loader keeps on device)
  state KV / other  bytes of the session's state tensors: row-growing attention buffers (kk / vv / packed rows) vs the rest (recurrent / conv)
  graph pools       segments of the CUDA-graph private pools (torch.cuda.memory._snapshot, pool id != (0, 0))
  persistent other  allocated after the request - weights - state - graph-pool allocations (scratch, lm_head buffers, drafter, ...)
  request peak      max allocated during the request - allocated before it (KV growth + the prefill transient)
  allocator cache   reserved - allocated;  non-torch: (total - free) - reserved (CUDA context, cuBLAS / NVRTC workspaces)
Usage: python tools/mem_account.py PACK --ctx N [--prompt N]   (KYOJIN_* env as served: the default KV unless KYOJIN_KV_BITS is set)"""
import argparse
import os
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

G = 2 ** 30


def state_bytes(state):
    import torch
    kv = other = 0
    for st in (state or {}).values():
        if not isinstance(st, dict):
            continue
        grow = set(("kk", "vv") + tuple(st.get("_kvx", ()))) if torch.is_tensor(st.get("kk")) else set()
        for k, t in st.items():
            if torch.is_tensor(t) and t.is_cuda:
                if k in grow:
                    kv += t.numel() * t.element_size()
                else:
                    other += t.numel() * t.element_size()
    return kv, other


def graph_pools():
    import torch
    tot = used = 0
    for seg in torch.cuda.memory._snapshot().get("segments", []):
        pid = seg.get("segment_pool_id")
        if pid is not None and tuple(pid) != (0, 0):
            tot += seg.get("total_size", 0)
            used += seg.get("allocated_size", 0)
    return tot, used


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("pack")
    ap.add_argument("--ctx", type=int, required=True)
    ap.add_argument("--prompt", type=int, default=0)
    ap.add_argument("--no-fit", action="store_true", help="skip the start-up context check (print its inputs) to measure the real request")
    a = ap.parse_args()
    import torch
    from kyojin_core.server.batch_engine import BatchGraphEngine
    from kyojin_core.server.graph_engine import load_pack
    free0, total = torch.cuda.mem_get_info()
    t0 = time.time()
    pk = load_pack(a.pack, "cuda", None)
    torch.cuda.synchronize()
    w = torch.cuda.memory_allocated()
    try:
        warm = list(pk.tokenizer.encode("Hello, world. " * 8))
    except Exception:                                                  # noqa: BLE001
        warm = list(range(100, 140))
    eng = BatchGraphEngine.from_pack(pk, a.ctx, slots=1, warm_ids=warm)
    plan_in = []
    if a.no_fit:
        def _record(self, n):
            r = self._plan_inputs(True)
            plan_in.append((n, r, dict(self.ctx_plan or {})))
            self._ctx_over(n, True)                                    # fills ctx_plan; never raises here
        BatchGraphEngine._kv_fit = _record
    eng._warm()
    if eng.warm_report is not None:
        print(f"warm-up report: {eng.warm_report}")
    torch.cuda.synchronize()
    after_warm = torch.cuda.memory_allocated()
    n = a.prompt or (eng.ctx - 256)
    ids = [warm[(i * 7 + i // len(warm)) % len(warm)] for i in range(n)]
    torch.cuda.reset_peak_memory_stats()
    t1 = time.time()
    err = ""
    try:
        eng.pool.stream(eng.sid, ids, 2)
    except Exception as exc:                                           # noqa: BLE001
        err = f"{type(exc).__name__}: {str(exc)[:160]}"
    torch.cuda.synchronize()
    peak = torch.cuda.max_memory_allocated()
    alloc, res = torch.cuda.memory_allocated(), torch.cuda.memory_reserved()
    free, _ = torch.cuda.mem_get_info()
    st = getattr((eng.pool.sess.get(eng.sid) or {}).get("ex"), "state", None)
    kv, other = state_bytes(st)
    gp_tot, gp_used = graph_pools()
    rows = [("device total", total), ("free before load", free0), ("weights (after load_pack)", w), ("state KV rows", kv),
            ("state other (recurrent / conv)", other), ("graph pools (reserved)", gp_tot), ("graph pools (allocated)", gp_used),
            ("persistent other", alloc - w - kv - other - gp_used), ("allocated after warm-up", after_warm), ("allocated after request", alloc),
            ("request peak - before", peak - after_warm), ("peak allocated", peak), ("allocator cache (reserved - allocated)", res - alloc),
            ("non-torch ((total - free) - reserved)", (total - free) - res), ("free now", free)]
    print(f"mem account {os.path.basename(os.path.normpath(a.pack))} ctx {eng.ctx} prompt {n} kv {os.environ.get('KYOJIN_KV_BITS', 'default')} "
          f"load+warm {t1 - t0:.0f}s request {time.time() - t1:.0f}s {('ERROR ' + err) if err else 'ok'}")
    for n, r, cp in plan_in:
        if r:
            print(f"  start-up plan inputs at ctx {n}: room {r[0] / G:.2f} GiB, KV {r[1] / 1024:.1f} KiB/token -> needs {r[1] * n / G:.2f} GiB; plan {cp}")
    for k, v in rows:
        print(f"  {k:42s} {v / G:7.2f} GiB")
    from kyojin_core.server.fit import kv_row_bytes, kv_rows_held
    print(f"  KV: {kv_rows_held(st)} rows held, {kv_row_bytes(st) / 1024:.1f} KiB per row")


if __name__ == "__main__":
    main()
