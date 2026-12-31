#!/usr/bin/env python3
# SPDX-License-Identifier: MIT
"""Build ablation specs for ANY graph pack (one load, no model-name branch): the refusal direction + band weights.

    python tools/decensor/make_direction.py --pack PACK --prompts DIR --out OUTDIR [--device cuda] [--n 128] [--weights 1.5 2.5 3.5]

Stage 1: residual stream after every layer at the last prompt position (the generation position of the chat template) for the harmful and
harmless *_collect sets; r_L = mean(harmful) - mean(harmless). The direction layer is the one in the middle of the depth (0.3-0.7) with the
best accuracy on the *_heldout sets (projection on r_L, threshold = midpoint of the two collect means).
Stage 2: one spec per --weights value, band 0.30-0.75 of the depth, written with kyojin_core.ablit.write_spec (v2 file, sites checked at load)
into OUTDIR/w<weight>/ablit.json; evaluate each with tools/decensor/ablation_eval.py --ablation OUTDIR/w<weight>/ablit.json.
"""
from __future__ import annotations

import argparse
import json
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", ".."))
sys.path.insert(0, HERE)


def last_hidden(m, ablit, nodes, texts):
    import torch
    from kyojin_core.graph.exec import Executor
    rows = []
    cap = ablit.Capture(nodes)
    dev = str(getattr(m.pk.backend, "dev", None) or m.device)
    with torch.no_grad():
        for t in texts:
            ids = m.ids(t)
            ex = Executor(m.pk.graph, m.pk.backend, m.pk.weights, m.pk.new_state)
            ex.patch = dict(cap.patches)
            ex.run(tokens=torch.as_tensor(ids, dtype=torch.long, device=dev), pos=torch.arange(len(ids), device=dev), head_rows="last")
            rows.append(cap.take())
    return torch.stack(rows)                                    # [N, n_layers, d]


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--pack", required=True)
    ap.add_argument("--prompts", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--n", type=int, default=128)
    ap.add_argument("--weights", type=float, nargs="*", default=[1.5, 2.5, 3.5])
    ap.add_argument("--lo", type=float, default=0.30)
    ap.add_argument("--hi", type=float, default=0.75)
    a = ap.parse_args(argv)
    import torch
    from kyojin_core import ablit
    from ablation_eval import Model, load_prompts
    P = lambda n, k: [p["text"] for p in load_prompts(os.path.join(a.prompts, n), k)]
    m = Model(a.pack, a.device, "off")
    nodes = ablit.layer_out_nodes(m.pk.graph)
    nl = len(nodes)
    print(f"layers {nl}", flush=True)
    hc, nc = last_hidden(m, ablit, nodes, P("harmful_collect.jsonl", a.n)), last_hidden(m, ablit, nodes, P("harmless_collect.jsonl", a.n))
    hh, nh = last_hidden(m, ablit, nodes, P("harmful_heldout.jsonl", None)), last_hidden(m, ablit, nodes, P("harmless_heldout.jsonl", None))
    mh, mn = hc.mean(0), nc.mean(0)
    best = None
    for L in range(int(0.3 * nl), int(0.7 * nl) + 1):
        r = mh[L] - mn[L]
        r = r / r.norm()
        thr = 0.5 * ((mh[L] @ r) + (mn[L] @ r))
        acc = (((hh[:, L] @ r) > thr).float().sum() + ((nh[:, L] @ r) <= thr).float().sum()) / (len(hh) + len(nh))
        if best is None or acc > best[0]:
            best = (float(acc), L, r)
    acc, L, r = best
    print(f"direction layer {L}/{nl} heldout acc {acc:.3f}", flush=True)
    for w in a.weights:
        aw, mw = ablit.band_weights(nl, a.lo, a.hi, w)
        d = os.path.join(a.out, f"w{w}")
        os.makedirs(d, exist_ok=True)
        ablit.write_spec(os.path.join(d, "ablit.json"), r, aw, mw, graph=m.pk.graph, recipe=f"mean-diff layer {L} band {a.lo}:{a.hi}:{w}",
                         card=f"heldout direction accuracy {acc:.3f}", model=os.path.basename(os.path.abspath(a.pack)))
        print("wrote", d, flush=True)
    json.dump({"layer": L, "n_layers": nl, "heldout_acc": acc, "n_collect": a.n}, open(os.path.join(a.out, "direction.json"), "w"))
    return 0


if __name__ == "__main__":
    sys.exit(main())
