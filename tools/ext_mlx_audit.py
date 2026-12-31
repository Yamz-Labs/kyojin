"""Dead-file audit of kyojin_core/ext/mlx: python tools/ext_mlx_audit.py [REPO_ROOT] -> JSON.

A module is reachable when an importer outside ext/mlx (kyojin_core, tools, tests) reaches it through static imports (import / from-import,
absolute and relative inside the package) or through the two dynamic loaders: backends' _km("name") (importlib of kyojin_core.ext.mlx.name),
flags.py attrs=(("name", ATTR, fn), ...) (flags._mod). "dead_no_mention" = unreachable AND the
name appears as a word in no other text file; unreachable modules that are still mentioned are listed for a manual read."""
import ast
import json
import os
import re
import sys

ROOT = sys.argv[1] if len(sys.argv) > 1 else os.path.join(os.path.dirname(os.path.abspath(__file__)), "..")
PKG = os.path.join(ROOT, "kyojin_core", "ext", "mlx")
mods = sorted(f[:-3] for f in os.listdir(PKG) if f.endswith(".py") and f != "__init__.py")
others = [f for f in os.listdir(PKG) if not f.endswith(".py")]
MS = set(mods)


def imports_of(path, inside):
    """ext/mlx module names imported by a file (static)"""
    try:
        tree = ast.parse(open(path, encoding="utf-8", errors="replace").read())
    except SyntaxError:
        return set(), True
    out = set()
    for n in ast.walk(tree):
        if isinstance(n, ast.Import):
            for a in n.names:
                p = a.name.split(".")
                if p[:3] == ["kyojin_core", "ext", "mlx"] and len(p) > 3:
                    out.add(p[3])
        elif isinstance(n, ast.ImportFrom):
            m = n.module or ""
            p = m.split(".") if m else []
            if n.level == 0 and p[:3] == ["kyojin_core", "ext", "mlx"]:
                if len(p) > 3:
                    out.add(p[3])
                else:
                    out |= {a.name for a in n.names}
            elif n.level == 1 and inside:
                if p:
                    out.add(p[0])
                else:
                    out |= {a.name for a in n.names}
    return out & MS, False


files = []
for d, ds, fs in os.walk(ROOT):
    ds[:] = [x for x in ds if x not in (".git", "__pycache__", ".venv", ".venv-cpu", "node_modules")]
    for f in fs:
        files.append(os.path.join(d, f))
py = [f for f in files if f.endswith(".py")]
edges, roots, bad = {m: set() for m in mods}, set(), []
for f in py:
    inside = os.path.dirname(f) == PKG
    imp, err = imports_of(f, inside)
    if err:
        bad.append(f)
    if inside:
        name = os.path.basename(f)[:-3]
        if name == "__init__":
            roots |= imp
        else:
            edges[name] |= imp
    else:
        roots |= imp
# dynamic loaders: backends' _km("x") (importlib kyojin_core.ext.mlx.x), flags.py attrs=(("x", ATTR, fn),) (flags._mod: importlib)
dyn = {}
for f in py:
    t = open(f, encoding="utf-8", errors="replace").read()
    src = os.path.basename(f)[:-3] if os.path.dirname(f) == PKG else None
    got = set(re.findall(r'_km\(\s*"(\w+)"', t))
    if src == "flags":
        got |= set(re.findall(r'\(\(\s*"(\w+)",\s*"\w+"', t)) | set(re.findall(r'\),\s*\(\s*"(\w+)",\s*"\w+"', t))
        got |= set(re.findall(r'_GLUE = \(([^)]*)\)', t) and re.findall(r'"(\w+)"', re.findall(r'_GLUE = \(([^)]*)\)', t)[0]))
    got &= MS
    if src and src != "__init__":
        edges[src] |= got
    else:
        roots |= got
    if got:
        dyn[os.path.relpath(f, ROOT)] = sorted(got)
seen, stack = set(), list(roots)
while stack:
    m = stack.pop()
    if m in seen:
        continue
    seen.add(m)
    stack += list(edges[m])
unreach = [m for m in mods if m not in seen]
text = {}
for f in files:
    if f.endswith((".py", ".md", ".sh", ".toml", ".txt", ".json", ".cfg", ".yaml", ".yml", ".metal", ".h", ".c", ".cpp", ".mm")):
        try:
            text[f] = open(f, encoding="utf-8", errors="replace").read()
        except OSError:
            pass
mention = {}
for m in unreach:
    rx = re.compile(r"\b" + re.escape(m) + r"\b")
    hit = [os.path.relpath(f, ROOT) for f, t in text.items() if os.path.basename(f) != m + ".py" and rx.search(t)]
    mention[m] = hit
dead = [m for m in unreach if not mention[m]]
weak = {m: h for m, h in mention.items() if h}
print(json.dumps({"modules": len(mods), "non_py": others, "roots": len(roots), "reachable": len(seen), "unreachable": len(unreach),
                  "dead_no_mention": dead, "dynamic_loaders": dyn, "unreachable_but_mentioned": weak, "syntax_errors": bad}, indent=1))
