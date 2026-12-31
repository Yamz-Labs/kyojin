#!/usr/bin/env python3
"""Who has what on each engine backend, read from the code: `python tools/feature_parity.py [--all | --md]`.

Every section is {name: {column: present?}} built from the live registries, classes and syntax trees. A HOLE is a name present in one column and
absent from another. Each hole needs a written reason in tests/data/feature_parity_reasons.json:
  {"<section>": [{"verdict": "...", "why": "...", "names": [...]}]}
  refused   the user gets a clear message      machine   no meaning on the other machine
  same      the other side reaches the same result by another path             open      a known gap, not fixed yet
tests/tools/test_feature_parity.py fails on a hole without a reason and on a reason whose hole is gone. CPU only, no model, no kernel is built."""
from __future__ import annotations

import ast
import collections
import inspect
import json
import os
import sys
import textwrap

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)
PKG = os.path.join(ROOT, "kyojin_core")
REASONS = os.path.join(ROOT, "tests", "data", "feature_parity_reasons.json")
VERDICTS = ("refused", "machine", "same", "open")
KINDS = ("mlx", "cuda", "rocm")
MANY = ("_batch", "_sessions")                                            # hooks a walker calls for N sessions; absent = it loops over them


def sources() -> dict:
    """module name -> syntax tree, the whole package"""
    out = {}
    for d, _, fs in os.walk(PKG):
        for f in sorted(fs):
            if f.endswith(".py"):
                p = os.path.join(d, f)
                name = os.path.relpath(p, ROOT)[:-3].replace(os.sep, ".").removesuffix(".__init__")
                with open(p, encoding="utf-8") as fh:
                    out[name] = ast.parse(fh.read())
    return out


def classes() -> dict:
    from kyojin_core.backends import registry
    return {k: registry.backend_class(k, None) for k in KINDS}


def _own(cls, name):
    """`name` has a body on cls: not the stub of the base class"""
    from kyojin_core.backend import Backend
    f = getattr(cls, name, None)
    return f is not None and f is not getattr(Backend, name, None)


def _public(o) -> set:
    return {n for n in dir(o) if not n.startswith("_")}


def _ops() -> list:
    from kyojin_core.backend import Backend
    return sorted(n for n in vars(Backend) if not n.startswith("_") and callable(getattr(Backend, n)))


def ops(cls, src) -> dict:
    return {n: {k: _own(c, n) for k, c in cls.items()} for n in _ops()}


def many_hooks(cls, src) -> dict:
    names = {n for c in cls.values() for n in dir(c) if n.endswith(MANY) and not n.startswith("_")}
    return {n: {k: _own(c, n) for k, c in cls.items()} for n in names}


def op_stack(cls, src) -> dict:
    """a backend that keeps its ops in a separate object (be.fast) must pass every op and every N-session hook on"""
    from kyojin_core.backends.cuda.backend import _FastRef
    names = set(_ops()) | {n for n in dir(_FastRef) if n.endswith(MANY) and not n.startswith("_")}
    return {n: {"stack": True, "cuda": _own(cls["cuda"], n)} for n in names if _own(_FastRef, n)}


def _attributes(cls) -> set:
    """class attributes and the names its methods bind on self"""
    out = set(dir(cls))
    for b in cls.__mro__[:-1]:
        try:
            tree = ast.parse(textwrap.dedent(inspect.getsource(b)))
        except (OSError, TypeError, SyntaxError):
            continue
        out |= {n.attr for n in ast.walk(tree) if isinstance(n, ast.Attribute) and isinstance(n.ctx, ast.Store)
                and isinstance(n.value, ast.Name) and n.value.id == "self"}
    return out


def optional_attributes(cls, src) -> dict:
    """names the code asks with getattr(x, "name", default) / hasattr: absent = the default, silently"""
    asked = set()
    for tree in src.values():
        for n in ast.walk(tree):
            if (isinstance(n, ast.Call) and isinstance(n.func, ast.Name) and len(n.args) == {"getattr": 3, "hasattr": 2}.get(n.func.id)
                    and isinstance(n.args[1], ast.Constant) and isinstance(n.args[1].value, str)):
                asked.add(n.args[1].value)
    have = {k: _attributes(c) for k, c in cls.items()}
    seen = set(_ops()) | set(many_hooks(cls, src))
    return {a: {k: a in have[k] for k in have} for a in asked - seen if any(a in h for h in have.values())}


def op_table(cls, src) -> dict:
    from kyojin_core.graph.ops import get_ops
    t = {k: _public(get_ops(k)) for k in ("mlx", "torch")}
    return {n: {k: n in t[k] for k in t} for n in t["mlx"] | t["torch"]}


def runtime(cls, src) -> dict:
    from kyojin_core.engine.runtime_iface import get_runtime
    t = {k: _public(get_runtime(k)) for k in ("mlx", "torch")}
    return {n: {k: n in t[k] for k in t} for n in t["mlx"] | t["torch"]}


def vision(cls, src) -> dict:
    from kyojin_core.vision import base
    skipped = base.import_towers()
    assert not skipped, f"vision towers not imported: {skipped}"
    out = collections.defaultdict(lambda: dict(mlx=False, torch=False))
    for model_type, backend in base.towers():
        out[model_type][backend] = True
    return dict(out)


def engine_features(cls, src) -> dict:
    from kyojin_core.backends import registry
    feats = {k: registry.ENGINE_FEATURES.get(k, ()) for k in KINDS}
    out = {f: {k: f in feats[k] for k in KINDS} for f in set().union(*feats.values())}
    out["kv_caps"] = {k: k in registry.KV_CAPS for k in KINDS}
    return out


def plans(cls, src) -> dict:
    """fields of the two device plans and tables whose values differ (a value is a policy, not a presence: each one needs its reason)"""
    from kyojin_core.graph import device_policy as DP
    out = {}
    for tag, pair in (("plan", (DP.CUDA_PLAN, DP.ROCM_PLAN)), ("table", (cls["cuda"].DEVICE, cls["rocm"].DEVICE))):
        a, b = (vars(x) for x in pair)
        for f in sorted(set(a) | set(b)):
            same = f in a and f in b and (a[f] == b[f] or (callable(a[f]) and callable(b[f])))
            out[f"{tag}.{f}"] = {"cuda": True, "rocm": same}
    return out


def server_options(cls, src) -> dict:
    """command line fields each server path reads"""
    funcs = {n.name: n for n in src["kyojin_core.server.__main__"].body if isinstance(n, ast.FunctionDef)}

    def reads(fn):
        s = {n.attr for n in ast.walk(fn) if isinstance(n, ast.Attribute) and isinstance(n.value, ast.Name) and n.value.id == "a"}
        return s | {n.args[1].value for n in ast.walk(fn) if isinstance(n, ast.Call) and getattr(n.func, "id", "") == "getattr"
                    and getattr(n.args[0], "id", "") == "a"}
    mlx, both = reads(funcs["main_mlx"]), reads(funcs.get("_main", funcs["main"]))
    # main() parses for both paths before it hands over: a name main_mlx reads is known to main
    return {n: {"mlx": n in mlx, "torch": n in both} for n in mlx | both}


def health(cls, src) -> dict:
    """keys of /health each engine adds"""
    def keys(module):
        fn = next(n for n in ast.walk(src[module]) if isinstance(n, ast.FunctionDef) and n.name == "_status_extra")
        s = {k.value for n in ast.walk(fn) if isinstance(n, (ast.Assign, ast.AnnAssign)) and isinstance(n.value, ast.Dict)
             and getattr(n.targets[0] if isinstance(n, ast.Assign) else n.target, "id", "") == "out" for k in n.value.keys}
        return s | {n.slice.value for n in ast.walk(fn) if isinstance(n, ast.Subscript) and isinstance(n.ctx, ast.Store)
                    and getattr(n.value, "id", "") == "out" and isinstance(n.slice, ast.Constant)}
    t = {"mlx": keys("kyojin_core.engine.stepper_start"), "torch": keys("kyojin_core.server.batch_engine")}
    return {n: {k: n in t[k] for k in t} for n in t["mlx"] | t["torch"]}


# ---- settings: Setting.on against the modules that read the variable
_TORCH = ("torch", "cuda", "rocm", "triton")
# torch modules whose name does not say so
_TORCH_SERVER = (*("kyojin_core.server." + n for n in ("batch_engine", "graph_engine", "batch_slots")), "kyojin_core.ext.exl3_linear", "kyojin_core.backends.exl3_rows")
_LISTS = {"kyojin_core." + n for n in ("server.v1_flags", "settings", "ext.mlx.flags", "server.admin_flags", "engine.kv_disk", "backends.mlx_env")}


def _imports(name, tree, known) -> set:
    parts = name.split(".")
    pkg = parts if os.path.isdir(os.path.join(ROOT, *parts)) else parts[:-1]
    out = set()
    looked_up = {n.args[0] for n in ast.walk(tree) if isinstance(n, ast.Call) and n.args
                 and ast.unparse(n.func) == "sys.modules.get"}           # asks for a module somebody else imported: not an import
    for n in ast.walk(tree):
        if n in looked_up:
            continue
        if isinstance(n, ast.Import):
            out |= {a.name for a in n.names}
        elif isinstance(n, ast.ImportFrom):
            base = ".".join((pkg[:len(pkg) - n.level + 1] if n.level else []) + ([n.module] if n.module else []))
            out |= {base} | {f"{base}.{a.name}" for a in n.names}
        elif isinstance(n, ast.Constant) and isinstance(n.value, str) and n.value.startswith("kyojin_core."):
            out.add(n.value)                                              # a module named in a table
    return out & known


def settings(cls, src) -> dict:
    """a setting only one server path can reach (import closure) that Setting.on does not declare: it is ignored in silence on the other path"""
    from kyojin_core.ext.mlx.flags import FLAGS
    from kyojin_core.settings import SETTINGS
    known = set(src)
    deps = {m: _imports(m, t, known) for m, t in src.items()}
    is_mlx = lambda m: "mlx" in m and m not in ("kyojin_core.ext.mlx", "kyojin_core.ext.mlx.flags")      # noqa: E731
    is_torch = lambda m: any(x in m for x in _TORCH) or m in _TORCH_SERVER                               # noqa: E731

    def reach(roots, stop):
        seen, todo = set(), ["kyojin_core.server." + r for r in roots]
        while todo:
            m = todo.pop()
            if m not in seen and not stop(m):
                seen.add(m)
                todo += deps[m]
        return seen
    side = {"mlx": reach(("mlx_engine", "app", "mlx_batch"), is_torch), "torch": reach(("batch_engine", "graph_engine", "app"), is_mlx)}
    readers = collections.defaultdict(set)
    for m, tree in src.items():
        for n in ast.walk(tree):
            if isinstance(n, ast.Constant) and isinstance(n.value, str) and n.value in SETTINGS and m not in _LISTS:
                readers[n.value].add(m)
            if (isinstance(n, ast.Call) and n.args and isinstance(n.args[0], ast.Constant) and n.args[0].value in FLAGS
                    and (getattr(n.func, "attr", None) or getattr(n.func, "id", "")) in ("value", "_value", "flag", "on", "_on")):
                readers[FLAGS[n.args[0].value].env].add(m)
    out = {}
    for name, s in SETTINGS.items():
        got = {k: bool(readers[name] & side[k]) for k in side}
        on = "torch" if s.on in ("rocm", "cuda") else s.on
        if s.on and got != {k: k == on for k in got}:
            out[name] = {"declared": True, "measured": False}             # the column is wrong
        elif not s.on and any(got.values()):
            out[name] = got
    return out


def stored_formats(cls, src) -> dict:
    """work / weight format -> the cards with a kernel that reads the stored bytes (elsewhere: dequant + product). `claimed` is always true: a format no
    card reads in place is a hole too"""
    from kyojin_core.backends import linear_route as lr
    from kyojin_core.ext.mlx import moe_tile, tile_gemm
    from kyojin_core.graph.device_policy import RAW_EXPERT_FMTS
    from kyojin_core.weights import formats as F
    from kyojin_core.weights.fq_formats import KQ_FMT_ID, ROWS_ONLY_FMTS
    of = lambda unit, *tables: {f for t in tables for u, f in t if u == unit}
    prompt = (lr.PROMPT_ROWS_RANGE, lr.PACKED_GEMM_RANGE)
    work = {"few_rows": (set(tile_gemm.FORMATS), of(lr.TENSOR_CORE, lr.FEW_ROWS_RANGE), of(lr.WMMA, lr.FEW_ROWS_RANGE)),
            "prompt_rows": (set(tile_gemm.FORMATS), of(lr.TENSOR_CORE, *prompt), of(lr.WMMA, *prompt)),
            "experts": ({f.split("/")[0] for f in moe_tile.TileGrouped._FMTS}, set(RAW_EXPERT_FMTS), set(RAW_EXPERT_FMTS))}
    claimed = {*KQ_FMT_ID, *ROWS_ONLY_FMTS, F.NVFP4_FMT, F.MXFP4_FMT, F.FP8_FMT, F.FP8B_FMT, F.Q8_0_FMT}.union(*(c for w in work.values() for c in w))
    return {f"{w}/{f}": {"claimed": True, **{k: f in have for k, have in zip(KINDS, cols)}} for w, cols in work.items() for f in claimed}


SECTIONS = dict(ops=ops, many_hooks=many_hooks, op_stack=op_stack, optional_attributes=optional_attributes, op_table=op_table, runtime=runtime,
                vision=vision, engine_features=engine_features, plans=plans, server_options=server_options, health=health, settings=settings,
                stored_formats=stored_formats)


def table() -> dict:
    cls, src = classes(), sources()
    return {s: dict(sorted(f(cls, src).items())) for s, f in SECTIONS.items()}


def holes(t: dict) -> dict:
    return {s: {n: r for n, r in rows.items() if any(r.values()) and not all(r.values())} for s, rows in t.items()}


def reasons(path: str = REASONS) -> dict:
    """section -> name -> (verdict, why)"""
    with open(path, encoding="utf-8") as fh:
        raw = json.load(fh)
    out: dict = {}
    for s, groups in raw.items():
        for g in groups:
            if g["verdict"] not in VERDICTS or not g["why"].strip():
                raise ValueError(f"{s}: a reason needs a verdict of {VERDICTS} and a text: {g}")
            for n in g["names"]:
                if n in out.setdefault(s, {}):
                    raise ValueError(f"{s}.{n}: two reasons")
                out[s][n] = (g["verdict"], g["why"])
    return out


def check(h: dict, why: dict) -> tuple:
    """(holes without a reason, reasons without a hole)"""
    new = [f"{s}.{n} {r}" for s, rows in h.items() for n, r in rows.items() if n not in why.get(s, {})]
    stale = [f"{s}.{n}" for s, names in why.items() for n in names if n not in h.get(s, {})]
    return new, stale


def main() -> int:
    t = table()
    h, why = holes(t), reasons() if os.path.exists(REASONS) else {}
    if "--md" in sys.argv:
        print("| section | names | holes | refused | machine | same | open | no reason |\n|---|---|---|---|---|---|---|---|")
        for s, rows in t.items():
            c = collections.Counter(why.get(s, {}).get(n, ("none",))[0] for n in h[s])
            print(f"| {s} | {len(rows)} | {len(h[s])} | " + " | ".join(str(c[v]) for v in (*VERDICTS, "none")) + " |")
        return 0
    for s, rows in (t if "--all" in sys.argv else h).items():
        print(f"\n== {s}: {len(t[s])} names, {len(h[s])} holes")
        for n, r in rows.items():
            v = why.get(s, {}).get(n)
            print(f"  {n:34}", " ".join(f"{k}={'x' if p else '-'}" for k, p in r.items()), "" if v is None else f"  {v[0]}: {v[1]}")
    new, stale = check(h, why)
    print(f"\n{len(new)} holes without a reason, {len(stale)} stale reasons")
    return 1 if new or stale else 0


if __name__ == "__main__":
    raise SystemExit(main())
