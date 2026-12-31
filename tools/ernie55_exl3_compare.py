"""usage: ernie55_exl3_compare.py <test.pt> <ref.pt> [orig_stages.pt]: per prompt / layer / stage relative error ||a-b|| / ||b||"""
import sys, torch
t, r = (torch.load(p, weights_only=False) for p in sys.argv[1:3])
o = torch.load(sys.argv[3], weights_only=False) if len(sys.argv) > 3 else None
rel = lambda a, b: float((a - b).norm() / b.norm())
print("test", t["meta"], "| ref", r["meta"])
for k in sorted(k for k in r if isinstance(k, tuple) and len(k) == 2):
    row = {s: f"{rel(t[k][s], r[k][s]):.2e}" for s in r[k] if s != "sel"}
    if "sel" in r[k]:
        row["sel_same_set"] = float((t[k]["sel"].sort(-1).values == r[k]["sel"].sort(-1).values).all(-1).double().mean())
    print(k, "vs ref:", row)
    if o:
        print(k, "ref vs original-weights fp64 chain (pack noise):", {s: f"{rel(r[k][s], o[k[0] + '_orig'][k[1]][s].double()):.2e}" for s in o[k[0] + '_orig'][k[1]] if s in r[k]})
