#!/usr/bin/env python3
"""Chunk-plan identity / memory / guard check for the SessionPool.chunk solo plan (PORTS row 13).

  chunk_check.py --pack P --mode identity   # logits digest + greedy 16 tokens, chunk 2048 vs 8192 vs 2048 repeat
  chunk_check.py --pack P --mode mem --ctx 131072 --n 126000   # peak memory of one prefill (--chunk 0 = default pool.chunk)
  chunk_check.py --pack P --mode guard --ctx 131072 # default pool.chunk (MemoryPlan) at that ctx
"""
import argparse
import hashlib
import time

import torch

from kyojin_core.server.batch_engine import BatchGraphEngine
from kyojin_core.server.graph_engine import load_pack


def _digest(t) -> str:
    a = t.detach().float().cpu().contiguous().numpy()
    return hashlib.sha256(a.tobytes()).hexdigest()[:16]

PROSE = (
    "A prefill pass over a long prompt splits the tokens into chunks whose size decides how many times the weights are "
    "streamed from memory. The engine reads the model once per chunk, writes the keys and values into the cache, and "
    "keeps the running recurrence state for the linear attention layers. When the prompt is far longer than the chunk, "
    "the same expert matrices are reconstructed and multiplied again for every piece of the text. A larger chunk "
    "amortizes that traffic, but the transient activations of the dense layers grow with the row count, so the memory "
    "plan has to choose the largest size that still fits beside the cache and the decoder rows. The comparison below "
    "feeds the same deterministic text at two chunk sizes and prints the greedy continuation together with the "
    "distance between the final logits, so a change in rounding or in the chunk boundaries shows up immediately. "
)


def make_ids(pk, n):
    out = []
    while len(out) < n:
        out.extend(pk.tokenizer.encode(PROSE))
    return out[:n]


def new_engine(pack, ctx):
    pk = load_pack(pack, "cuda", None)
    eng = BatchGraphEngine.from_pack(pk, ctx, slots=1)
    pool = eng.pool
    pool.close(eng.sid)
    return pk, pool


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--pack", required=True)
    ap.add_argument("--mode", choices=("identity", "mem", "guard", "invariants"), default="identity")
    ap.add_argument("--ctx", type=int, default=16384)
    ap.add_argument("--n", type=int, default=8000)
    ap.add_argument("--new", type=int, default=16)
    ap.add_argument("--chunk", type=int, default=0, help="mem: chunk to force (0 = default pool.chunk)")
    a = ap.parse_args()
    pk, pool = new_engine(a.pack, a.ctx)
    print(f"device {torch.cuda.get_device_name(0)} default_chunk {pool.chunk} free_gb {torch.cuda.mem_get_info()[0] / 2**30:.1f} ctx {a.ctx}", flush=True)
    ids = make_ids(pk, a.n)
    if a.mode == "guard":
        from kyojin_core.spec.graph_spec import rocm_solo_rows
        print(f"guard ctx {a.ctx} default_chunk {pool.chunk} free_gb {torch.cuda.mem_get_info()[0] / 2**30:.1f} rocm_solo_rows(2048)={rocm_solo_rows(2048)}", flush=True)
        return
    if a.mode == "invariants":
        # R15 GPU form: (b) the same prefill at two chunk sizes gives the same last-row logits; (c) prefill(ids[:-1]) + one T=1 step == prefill(ids) at the last row
        def prefill_last(chunk, seq):
            pool.chunk = chunk
            sid = pool.open()
            try:
                return pool.prefill(sid, seq).detach().float().cpu().clone()
            finally:
                pool.close(sid)

        def step_of(chunk, seq, tok):
            pool.chunk = chunk
            sid = pool.open()
            try:
                pool.prefill(sid, seq)
                return pool.decode_round({sid: tok})[sid].detach().float().cpu().clone()
            finally:
                pool.close(sid)

        def rep(name, x, y):
            dx = (x - y).abs()
            ok = bool(torch.equal(x, y))
            print(f"INVARIANT {name}: {'BITWISE PASS' if ok else 'FAIL'} max_abs {dx.max().item():.3e} mean_abs {dx.mean().item():.3e} "
                  f"top1_eq {bool((x.argmax() == y.argmax()).item())} top5_eq {[int(i) for i in torch.topk(x, 5).indices] == [int(i) for i in torch.topk(y, 5).indices]}", flush=True)
            return ok

        lA = prefill_last(2048, ids)
        lB = prefill_last(8192, ids)
        ok1 = rep("prefill_chunk(2048 vs 8192)", lA, lB)
        ok2 = rep("prefill_chunk(8192 vs 2048 repeat)", lB, prefill_last(2048, ids))
        l_step = step_of(2048, ids[:-1], ids[-1])
        ok3 = rep("t1_step_equals_prefill", l_step, lA)
        print("INVARIANTS_OK", bool(ok1 and ok2 and ok3), flush=True)
        return

    if a.mode == "identity":
        def run(chunk):
            pool.chunk = chunk
            sid = pool.open()
            try:
                torch.cuda.synchronize()
                t = time.time()
                lg = pool.prefill(sid, ids)
                lg0 = lg.detach().float().cpu().clone()
                torch.cuda.synchronize()
                tp = time.time() - t
                toks = [int(lg0.argmax())]
                for _ in range(a.new - 1):
                    lg = pool.decode_round({sid: toks[-1]})[sid]
                    toks.append(int(lg.argmax()))
                torch.cuda.synchronize()
                dt = time.time() - t
            finally:
                pool.close(sid)
            return toks, lg0, tp, dt
        r0, l0, p0, t0 = run(2048)
        r1, l1, p1, t1 = run(8192)
        r2, l2, p2, t2 = run(2048)
        print(f"prefill 2048 {p0:.2f}s 8192 {p1:.2f}s 2048b {p2:.2f}s | prefill+decode {t0:.2f} {t1:.2f} {t2:.2f} n={len(ids)} new={a.new}")
        print("tokens 2048  :", r0)
        print("tokens 8192  :", r1)
        print("tokens 2048 b:", r2)
        print(f"digest logits 2048a {_digest(l0)} 8192 {_digest(l1)} 2048b {_digest(l2)}")
        def d(x, y):
            return float((x - y).abs().max()), float((x - y).abs().mean()), int((x.argmax() == y.argmax()).item()), [int(i) for i in torch.topk(x, 5).indices] == [int(i) for i in torch.topk(y, 5).indices]
        print("logits 2048a vs 2048b: max_abs %.3e mean_abs %.3e top1_eq %s top5_eq %s" % d(l0, l2))
        print("logits 2048a vs 8192 : max_abs %.3e mean_abs %.3e top1_eq %s top5_eq %s" % d(l0, l1))
        print("IDENTICAL_LOGITS_2048_vs_8192", _digest(l0) == _digest(l1), "REPEAT_2048", _digest(l0) == _digest(l2))
        print("IDENTICAL_2048_vs_8192", r0 == r1)
        print("REPEAT_2048", r0 == r2, "flips", sum(x != y for x, y in zip(r0, r1)))
        return
    chunk = a.chunk or pool.chunk
    pool.chunk = chunk
    sid = pool.open()
    try:
        torch.cuda.synchronize()
        torch.cuda.reset_peak_memory_stats()
        f0 = torch.cuda.mem_get_info()[0]
        t = time.time()
        pool.prefill(sid, ids)
        torch.cuda.synchronize()
        dt = time.time() - t
        f1 = torch.cuda.mem_get_info()[0]
        print(f"T={len(ids)} ctx {a.ctx} chunk {chunk}: {dt:.2f} s ({len(ids) / dt:.0f} tok/s) peak_alloc_gb {torch.cuda.max_memory_allocated() / 2**30:.1f} "
              f"peak_reserved_gb {torch.cuda.max_memory_reserved() / 2**30:.1f} free_before_gb {f0 / 2**30:.1f} free_after_gb {f1 / 2**30:.1f} delta_gb {(f0 - f1) / 2**30:.1f}", flush=True)
    finally:
        pool.close(sid)


if __name__ == "__main__":
    main()
