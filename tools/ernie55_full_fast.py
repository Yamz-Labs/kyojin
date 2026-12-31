"""Fast-tree run of the full-pack ERNIE job: runs ernie55_full_strix.py unchanged, then compares the greedy ids / text with another run's report.md.
usage: ernie55_full_fast.py <pack> <tokenizer.json> <out dir> --ref-report <04 report.md> [driver args...]
The comparison goes to <out dir>/cmp_vs_ref.md (first diverging token per prompt; fuse / grouped MoE change fp rounding, so a late divergence is normal)."""
import os, re, runpy, sys, ast
args = sys.argv[1:]
ref = None
if "--ref-report" in args:
    i = args.index("--ref-report"); ref = args[i + 1]; del args[i:i + 2]
out = args[2]
here = os.path.dirname(os.path.abspath(__file__))
sys.argv = [os.path.join(here, "ernie55_full_strix.py")] + args
rc = 0
try:
    runpy.run_path(sys.argv[0], run_name="__main__")
except SystemExit as e:
    rc = e.code if isinstance(e.code, int) else (0 if e.code is None else 1)

def parse(p):
    d, cur = {}, None
    for ln in open(p, errors="replace"):
        m = re.match(r"### (\w+):", ln)
        if m: cur = m.group(1); continue
        if cur and ln.startswith("ids "):
            try: d[cur] = ast.literal_eval(ln[4:].strip())
            except Exception: pass
    return d

new = os.path.join(out, "report.md"); L = ["# greedy comparison fast tree vs reference run", ""]
if rc not in (0, None):
    L.append("driver exit code %s" % rc)
if not os.path.exists(new):
    L.append("no report.md in %s" % out)
elif not ref or not os.path.exists(ref):
    L.append("reference report absent (%s): nothing to compare" % ref)
else:
    a, b = parse(ref), parse(new)
    for k in sorted(set(a) | set(b)):
        x, y = a.get(k), b.get(k)
        if x is None or y is None: L.append("- %s: missing in %s" % (k, "ref" if x is None else "fast")); continue
        n = min(len(x), len(y)); d = next((i for i in range(n) if x[i] != y[i]), None)
        L.append("- %s: %s (%d tokens)" % (k, "IDENTICAL" if d is None and len(x) == len(y) else ("first divergence at token %s" % d if d is not None else "length differs"), n))
open(os.path.join(out, "cmp_vs_ref.md"), "w").write("\n".join(L) + "\n")
sys.exit(rc or 0)
