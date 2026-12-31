"""Equal scores: every pick of ids goes through one function (backends/torch_topk; MlxOps.top_idx on Metal), where the lower id wins. The stock top-k kernels promise
nothing on ties, and one of them settles them by an atomic add: another answer to the same prompt. A new topk / argpartition whose ids are used fails here.
Source scan only: no torch, no GPU."""
import ast
from pathlib import Path

PKG = Path(__file__).resolve().parents[1] / "kyojin_core"
STOCK = {"topk", "argpartition", "kthvalue", "msort"}
OWN = {"IT", "_IT", "idx_topk", "keys", "_km"}               # receivers with a topk of ours, lower id first
KNOWN = {("backends/torch_topk.py", "scan"),                 # the value of the cut; ids from the pass over the row
         ("backends/torch_topk.py", "cut_set"),              # rows with equal scores at the cut are rewritten by cut_ties
         ("spec/sampler.py", "_kth"),                        # values only
         ("weights/rowtable.py", "*")}                       # which cached rows to drop (host)


def _root(n):
    while isinstance(n, (ast.Attribute, ast.Subscript, ast.Call)):
        n = n.func if isinstance(n, ast.Call) else n.value
    return n.id if isinstance(n, ast.Name) else ""


def picks(src: str):
    """(function, line) of every stock top-k call that does not read .values alone"""
    tree = ast.parse(src)
    ok = {id(n.value) for n in ast.walk(tree) if isinstance(n, ast.Attribute) and n.attr == "values"}
    out = []

    def walk(n, fn):
        fn = n.name if isinstance(n, (ast.FunctionDef, ast.AsyncFunctionDef)) else fn
        if isinstance(n, ast.Call) and isinstance(n.func, ast.Attribute) and n.func.attr in STOCK and id(n) not in ok and _root(n.func.value) not in OWN:
            out.append((fn, n.lineno))
        for c in ast.iter_child_nodes(n):
            walk(c, fn)
    walk(tree, "")
    return out


def test_no_stock_topk_whose_ids_are_used():
    bad = []
    for p in sorted(PKG.rglob("*.py")):
        rel, src = p.relative_to(PKG).as_posix(), p.read_text()
        if "_build" in p.parts or not any(s in src for s in STOCK):
            continue
        bad += [f"kyojin_core/{rel}:{line} in {fn}" for fn, line in picks(src) if (rel, fn) not in KNOWN and (rel, "*") not in KNOWN]
    assert not bad, "take the ids from backends/torch_topk.top_ids / top_sorted (ops.top_any / top_idx / top_sorted):\n" + "\n".join(bad)


def test_the_scan_sees_what_it_must():
    src = "def f(x):\n v, i = x.topk(3)\n a = torch.topk(x, 3).indices\n b = x.topk(3).values\n c = torch.topk(x, 3)[1]\n d = mx.argpartition(x, 3)\n e = IT.topk(x, 3)\n"
    assert [n for _, n in picks(src)] == [2, 3, 5, 6]
