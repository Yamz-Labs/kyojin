# Ideal-acceptance simulation: verify rounds needed to echo a file back (with edits) at copy-draft depth cap d, live CopyIndex. CPU only; regex tokens stand in for BPE. Run from the repo root.
import re, sys
sys.path.insert(0, ".")
from kyojin_core.spec.copy_index import CopyIndex
def toks(s): return re.findall(r"\w+|\s+|[^\w\s]", s)
src = open("kyojin_core/spec/policy.py").read().splitlines()[:230]
text = "\n".join(src)
def variants():
    yield "verbatim", text
    yield "rename/10 lines", "\n".join(l.replace("rate", "rte") if i % 10 == 0 else l for i, l in enumerate(src))
    yield "edit/3 lines", "\n".join(l + "  # x" if i % 3 == 0 else l for i, l in enumerate(src))
    yield "indent+4", "\n".join("    " + l for l in src)
vocab = {}
def ids(ts): return [vocab.setdefault(t, len(vocab)) for t in ts]
P = ids(toks("Here is the file:\n" + text + "\nReturn it with edits.\n"))
for name, ans in variants():
    A = ids(toks(ans))
    print(name, len(A), "tokens")
    for d in (7, 15, 31, 63):
        ci = CopyIndex(ngrams=(16, 4, 3), min_match=16, max_match=64, suffix_cap=64)
        ci.reset(P + A[:1]); pos = 1; rounds = 0; start_src = None
        while pos < len(A):
            rounds += 1
            mi = ci.match_info(d)
            if not mi or not mi[0]:
                ci.push([A[pos]]); pos += 1; ci.resume = -1; continue
            dr, age, m = mi; e = len(ci.ids) - age
            a = 0
            while a < len(dr) and pos + a < len(A) and dr[a] == A[pos + a]: a += 1
            ci.checkpoint(e, len(dr), a)
            adv = a + 1 if pos + a < len(A) else a
            ci.push(A[pos:pos + adv]); pos += adv
        print(f"  maxd {d:2d}: {rounds:4d} rounds, {len(A)/rounds:5.1f} tok/round")
