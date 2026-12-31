#!/usr/bin/env python3
"""Chunk-invariance diagnostic (R15b): the same prompt at two chunk sizes must give the same result.

Runs the same ids through two fresh sessions with different pool.chunk and diffs
  - the last-row logits,
  - every session state slot (KV caches, GDN S / hist, ...), tensor by tensor,
so the first layer whose state diverges names the op to make exact.

  chunk_invar.py --pack P --ctx 16384 --n 4096 --chunk 2048 --chunk 4096
"""
import argparse

import torch

from kyojin_core.server.batch_engine import BatchGraphEngine
from kyojin_core.server.graph_engine import load_pack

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


def flat(obj, prefix=""):
    out = {}
    if torch.is_tensor(obj):
        if obj.numel():
            out[prefix] = obj
    elif isinstance(obj, dict):
        for k, v in obj.items():
            out.update(flat(v, f"{prefix}.{k}" if prefix else str(k)))
    elif isinstance(obj, (list, tuple)):
        for i, v in enumerate(obj):
            out.update(flat(v, f"{prefix}[{i}]"))
    elif isinstance(obj, (str, int, float, bool, type(None))):
        pass
    else:
        d = getattr(obj, "__dict__", None)
        if d:
            out.update(flat(d, prefix))
        else:
            for k in ("k", "v", "kc", "vc", "K", "V", "S", "hist", "s", "x"):
                if hasattr(obj, k):
                    out.update(flat(getattr(obj, k), f"{prefix}.{k}" if prefix else k))
    return out


def run(pool, ids, chunk):
    pool.chunk = chunk
    sid = pool.open()
    try:
        lg = pool.prefill(sid, ids)
        lgv = lg.detach().float().cpu().clone()
        ex = pool.sess[sid]["ex"]
        st = {slot: {k: t.detach().float().cpu().clone() for k, t in flat(obj).items()}
              for slot, obj in ex.state.items()}
    finally:
        pool.close(sid)
    return lgv, st


def diff(a, b):
    d = (a - b).abs()
    if a.shape == b.shape and a.dim() >= 1:
        per_row = d.reshape(a.shape[0], -1).amax(1)
        rows = int((per_row > 0).sum().item())
        first = int(torch.nonzero(per_row > 0)[0].item()) if rows else -1
        return float(d.max()), float(d.mean()), rows, first
    return float(d.max()), float(d.mean()), -1, -1


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--pack", required=True)
    ap.add_argument("--ctx", type=int, default=16384)
    ap.add_argument("--n", type=int, default=4096)
    ap.add_argument("--chunk", type=int, action="append", default=None)
    a = ap.parse_args()
    assert torch.cuda.is_available(), "no GPU"
    pk = load_pack(a.pack, "cuda", None)
    eng = BatchGraphEngine.from_pack(pk, a.ctx, slots=1)
    pool = eng.pool
    pool.close(eng.sid)
    print(f"device {torch.cuda.get_device_name(0)} ctx {a.ctx} n {a.n}", flush=True)
    ids = make_ids(pk, a.n)
    chunks = a.chunk or [2048, 4096]
    res = {}
    for ch in chunks:
        lg, st = run(pool, ids, ch)
        res[ch] = (lg, st)
        print(f"chunk {ch}: logits digest {lg.numpy().tobytes().__hash__():x} slots {len(st)}", flush=True)
    base = chunks[0]
    for ch in chunks[1:]:
        l0, s0 = res[base]
        l1, s1 = res[ch]
        mx, mn, rows, first = diff(l0, l1)
        print(f"\n== chunk {base} vs {ch}: logits max_abs {mx:.4e} mean_abs {mn:.4e}", flush=True)
        names = sorted(set(s0) | set(s1))
        ndiff = 0
        for slot in names:
            t0, t1 = s0.get(slot, {}), s1.get(slot, {})
            for k in sorted(set(t0) | set(t1)):
                if k not in t0 or k not in t1:
                    print(f"  {slot}.{k}: missing on one side", flush=True)
                    ndiff += 1
                    continue
                x0, x1 = t0[k], t1[k]
                if x0.shape != x1.shape:
                    print(f"  {slot}.{k}: shape {tuple(x0.shape)} vs {tuple(x1.shape)}", flush=True)
                    ndiff += 1
                    continue
                mx, mn, rows, first = diff(x0, x1)
                if mx > 0:
                    ndiff += 1
                    if ndiff <= 40:
                        print(f"  DIFF {slot}.{k} {tuple(x0.shape)} {x0.dtype if x0.dtype == x1.dtype else str(x0.dtype) + '/' + str(x1.dtype)} "
                              f"max_abs {mx:.3e} mean_abs {mn:.3e} rows {rows} first_row {first}", flush=True)
        print(f"  differing tensors: {ndiff} / {sum(len(v) for v in s0.values())}", flush=True)
    # small boundary probes: one extra chunk at a time
    base_ids = ids[:2048]
    for extra in (2, 32, 64):
        ii = ids[:2048 + extra]
        l1, _ = run(pool, ii, 2048)
        l2, _ = run(pool, ii, 2048 + extra)
        mx, mn, _, _ = diff(l1, l2)
        print(f"probe n={len(ii)} chunk 2048 vs {len(ii)}: logits max_abs {mx:.4e} mean_abs {mn:.4e}", flush=True)


if __name__ == "__main__":
    main()
