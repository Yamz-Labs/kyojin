#!/usr/bin/env python3
"""Is a greedy flip a numerical near tie? Judges two decode_kl.py dumps (same ids fed, one per arm) and two greedy_hash.py text files.

  python tools/logit_margin.py cmp REF.pt VAR.pt [--tie 0.05]   per step where the argmax differs: margin (top1 - top2 log-prob) in REF and in VAR;
        a flip is a NEAR TIE when min(margin_ref, margin_var) < --tie (the arms' rounding noise decides it). exit 0 iff every flip is a near tie.
  python tools/logit_margin.py margins REF.pt [--tie 0.05]      how many steps of the dump sit within --tie of a tie (the exposure of a variant)
  python tools/logit_margin.py texts A.json B.json              first differing character per prompt of two greedy_hash.py outputs (-1 = equal)
Dumps: `KYOJIN_... python tools/decode_kl.py dump PACK OUT.pt`, one per arm (the knob under test set in the environment of the VAR arm)."""
import json
import sys


def margins(lp):
    """lp [steps, vocab] log-probs -> (argmax [steps], margin [steps])"""
    import torch
    top = torch.topk(lp.float(), 2, dim=-1)
    return top.indices[:, 0], top.values[:, 0] - top.values[:, 1]


def compare(ref, var, tie=0.05):
    """lists of [steps, vocab] log-prob tensors -> dict(steps, flips=[(prompt, step, margin_ref, margin_var, near_tie)], all_near_tie)"""
    flips, steps = [], 0
    for pi, (a, b) in enumerate(zip(ref, var)):
        ia, ma = margins(a)
        ib, mb = margins(b)
        steps += int(ia.shape[0])
        for s in (ia != ib).nonzero().reshape(-1).tolist():
            flips.append((pi, s, float(ma[s]), float(mb[s]), min(float(ma[s]), float(mb[s])) < tie))
    return {"steps": steps, "flips": flips, "all_near_tie": all(f[4] for f in flips)}


def first_diff(a: str, b: str) -> int:
    for i, (x, y) in enumerate(zip(a, b)):
        if x != y:
            return i
    return -1 if len(a) == len(b) else min(len(a), len(b))


def main(argv):
    mode = argv[1] if len(argv) > 1 else ""
    tie = float(argv[argv.index("--tie") + 1]) if "--tie" in argv else 0.05
    pos = [x for i, x in enumerate(argv[2:], 2) if not x.startswith("--") and argv[i - 1] != "--tie"]
    if mode == "cmp" and len(pos) == 2:
        import torch
        r = compare(torch.load(pos[0]), torch.load(pos[1]), tie)
        for pi, s, ma, mb, nt in r["flips"]:
            print(f"flip prompt {pi} step {s}: margin ref {ma:.4f} var {mb:.4f} -> {'NEAR TIE' if nt else 'REAL DIFFERENCE'}")
        print(f"LOGIT_MARGIN {'PASS' if r['all_near_tie'] else 'FAIL'}: {len(r['flips'])} flips / {r['steps']} steps, tie < {tie}")
        return 0 if r["all_near_tie"] else 2
    if mode == "margins" and len(pos) == 1:
        import torch
        n = t = 0
        for lp in torch.load(pos[0]):
            _, m = margins(lp)
            n += int((m < tie).sum())
            t += int(m.numel())
        print(f"steps within {tie} of a tie: {n}/{t}")
        return 0
    if mode == "texts" and len(pos) == 2:
        A, B = json.load(open(pos[0])), json.load(open(pos[1]))
        d = [first_diff(x["text"], y["text"]) for x, y in zip(A, B)]
        print("first diff per prompt:", d, "EQUAL" if all(x == -1 for x in d) else "DIFF")
        return 0 if all(x == -1 for x in d) else 2
    print(__doc__)
    return 64


if __name__ == "__main__":
    sys.exit(main(sys.argv))
