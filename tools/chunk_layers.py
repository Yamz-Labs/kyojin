#!/usr/bin/env python3
"""R15(b) chunk-invariance localization: capture the layer-0/1 node outputs for three runs and diff them row-wise.

  A: n=2048 chunk 2048 -> rows 0..2047 of every node (one chunk)
  B: n=4096 chunk 4096 -> rows 0..4095 (one forward)
  C: n=4096 chunk 2048 -> last capture = rows 2048..4095 (second chunk, state after 2048)
  cmp1 = A vs B[:2048]   (chunk 1: is a 2048-row prefill the same as the first half of a 4096-row forward)
  cmp2 = C vs B[2048:]   (chunk 2: is the second chunk the same as those rows inside one forward)
Prints one line per node output (graph order) that differs, then the logits.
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


def cmp(a, b):
    """a and b same shape/dtype: -> (equal, rows_diff, first_row, max_abs)"""
    if a.shape != b.shape:
        return False, -1, -1, float("nan")
    if torch.equal(a, b):
        return True, 0, -1, 0.0
    af, bf = a.float(), b.float()
    d = (af - bf).abs()
    if af.dim() >= 1:
        pr = d.reshape(af.shape[0], -1).amax(1)
        nz = (pr > 0) | torch.isnan(pr)
        rows = int(nz.sum().item())
        first = int(torch.nonzero(nz)[0].item()) if rows else -1
    else:
        rows, first = -1, -1
    return False, rows, first, float(d.max())


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--pack", required=True)
    ap.add_argument("--ctx", type=int, default=16384)
    a = ap.parse_args()
    assert torch.cuda.is_available(), "no GPU"
    pk = load_pack(a.pack, "cuda", None)
    eng = BatchGraphEngine.from_pack(pk, a.ctx, slots=1)
    pool = eng.pool
    ex0 = pool.sess[eng.sid]["ex"]
    g = ex0.g
    cap_nodes = [n for n in g.nodes if n.id.startswith("l0.") or n.id.startswith("l1.")]
    cap_names = [o for n in cap_nodes for o in n.outs if o not in ("pos", "tokens")]
    print(f"device {torch.cuda.get_device_name(0)} nodes {len(cap_nodes)} values {len(cap_names)}", flush=True)
    order = []
    for n in cap_nodes:
        order.append((n.id, n.block, list(n.outs)))
    pool.close(eng.sid)
    ids = make_ids(pk, 4096)

    def run_arm(ids_, chunk):
        pool.chunk = chunk
        sid = pool.open()
        try:
            ex = pool.sess[sid]["ex"]
            ex.capture = set(cap_names)
            lg = pool.prefill(sid, ids_)
            cap = {}
            for k, v in ex.captured.items():
                if torch.is_tensor(v):
                    cap[k] = v.detach().clone()
                else:
                    cap[k] = v
        finally:
            pool.close(sid)
        return lg.detach().float().cpu().clone(), cap

    lgA, capA = run_arm(ids[:2048], 2048)
    print("A done", flush=True)
    lgB, capB = run_arm(ids, 4096)
    print("B done", flush=True)
    lgC, capC = run_arm(ids, 2048)
    print("C done", flush=True)

    mB = lgB - lgA
    print(f"logits A vs B: max_abs {(lgB - lgA[None, :]).abs().max().item() if lgA.dim() == 1 and lgB.dim() == 1 else 0:.4e}", flush=True)
    print(f"logits shape A {tuple(lgA.shape)} B {tuple(lgB.shape)} C {tuple(lgC.shape)}", flush=True)

    def report(tag, capX, capY, sl):
        print(f"\n== {tag}", flush=True)
        nd = 0
        for nid, block, outs in order:
            for o in outs:
                if o not in capX or o not in capY:
                    continue
                x, y = capX[o], capY[o]
                if not torch.is_tensor(x) or not torch.is_tensor(y):
                    continue
                if x.dim() != y.dim():
                    print(f"  {o} ({block}): dim {x.dim()} vs {y.dim()}", flush=True)
                    nd += 1
                    continue
                if sl is not None:
                    if y.shape[0] < sl[1]:
                        print(f"  {o} ({block}): shape {tuple(y.shape)} slice {sl}", flush=True)
                        continue
                    y = y[sl[0]:sl[1]]
                if x.shape != y.shape:
                    print(f"  {o} ({block}): shape {tuple(x.shape)} vs {tuple(y.shape)} (B seg)", flush=True)
                    nd += 1
                    continue
                eq, rows, first, mx = cmp(x, y)
                if not eq:
                    nd += 1
                    dts = "" if x.dtype == y.dtype else f" dtype {x.dtype}/{y.dtype}"
                    print(f"  DIFF {o:14s} {block:18s} {str(tuple(x.shape)):18s} rows {rows}/{x.shape[0]} first_row {first} max_abs {mx:.3e}{dts}", flush=True)
        print(f"  differing: {nd}", flush=True)

    report("cmp1 A (n=2048 chunk 2048) vs B[:2048] (n=4096 chunk 4096)", capA, capB, (0, 2048))
    report("cmp2 C (n=4096 chunk 2048, 2nd chunk rows 2048:) vs B[2048:]", capC, capB, (2048, 4096))


if __name__ == "__main__":
    main()
