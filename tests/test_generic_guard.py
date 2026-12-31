"""Generic-code guard (owner order 12-10, GENERIC FIRST): no new model-named optimization in the runtime.

Fails when kyojin_core, outside the places that legitimately know model families (graph/builders, weights/tables,
weights/ids, chat/ parsers), gains
  (a) a KYOJIN_<...MODEL...>_* knob (a string literal naming a model family in a KYOJIN_ env name), or
  (b) a model-name string compare in a branch (==, !=, in, not in, startswith/endswith against a model-family literal), or
  (c) a new key in an arch-keyed registry (a dict literal with model-family keys, a decorator / register / append / add / setdefault call or
      a REG["fam"] = ... assignment keyed by a model-family string).
Today's offenders are frozen in tests/data/generic_allowlist.txt; the list may only shrink: a new hit fails, and an
allowlisted entry that no longer exists fails too (delete its line in the same commit that removes it).
Pure text / AST scan: no torch, no import of kyojin_core, well under 2 s.
"""
from __future__ import annotations

import ast
import re
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
PKG = ROOT / "kyojin_core"
ALLOW = ROOT / "tests" / "data" / "generic_allowlist.txt"
EXEMPT = ("graph/builders/", "weights/tables/", "weights/ids/", "chat/")
SRC_EXT = (".cu", ".cuh", ".cpp", ".cc", ".h", ".hpp", ".metal", ".mm", ".c")

# model families (lowercase identifiers as they appear in arch names / pack configs / knob segments)
FAMILIES = ("glm", "chatglm", "hunyuan", "hy3", "hy4", "inkling", "ink2", "qwen", "qwen2", "qwen3", "qwen4", "ernie", "deepseek",
            "ds3", "ds4", "ds41", "mimo", "gemma", "gemma3", "gemma4", "llama", "llama4", "lfm", "lfm2", "flint", "kimi", "minimax",
            "mistral", "mixtral", "nemotron", "phi3", "phi4", "olmo", "granite", "gpt_oss", "gptoss", "falcon", "jamba", "step3",
            "glimmer", "muse", "nemochonk")
_FAM = "|".join(sorted(FAMILIES, key=len, reverse=True))
# a knob segment (between underscores) that is a family name, optionally followed by a version: KYOJIN_GLM_X, KYOJIN_KQ_GMM_GLM, KYOJIN_QWEN4_Y
KNOB_RE = re.compile(r"\bKYOJIN_[A-Z0-9_]+\b")
KNOB_SEG_RE = re.compile(rf"^(?:{_FAM})\d*(?:P\d+)?$", re.I)
# cheap prefilters: only files that may hit get an AST parse (parsing all 8 MB of kyojin_core takes seconds)
KNOB_ANY_RE = re.compile(rf"KYOJIN_(?:[A-Z0-9]+_)*?(?:{_FAM.upper()})\d*(?:P\d+)?(?:_|\b)")
QLIT_RE = re.compile(rf"""["'](?:{_FAM})""", re.I)
CMP_CTX_RE = re.compile(r"==|!=|\bin\b|startswith|endswith")


# a string literal that names a family: starts with the family token (glm4_moe, qwen3_5_moe, ernie4_5, hy4, deepseek_v3)
NAME_RE = re.compile(rf"^(?:{_FAM})(?:$|[\d_.\-v])", re.I)


def model_knob(name: str) -> bool:
    return any(KNOB_SEG_RE.match(s) for s in name.split("_")[1:])


def _scope_files():
    for p in sorted(PKG.rglob("*")):
        if not p.is_file() or "__pycache__" in p.parts or "_build" in p.parts:
            continue
        rel = p.relative_to(PKG).as_posix()
        if rel.startswith(EXEMPT):
            continue
        if p.suffix == ".py" or p.suffix in SRC_EXT:
            yield rel, p


def _docstring_ids(tree):
    ids = set()
    for n in ast.walk(tree):
        if isinstance(n, (ast.Module, ast.ClassDef, ast.FunctionDef, ast.AsyncFunctionDef)) and n.body:
            b = n.body[0]
            if isinstance(b, ast.Expr) and isinstance(b.value, ast.Constant) and isinstance(b.value.value, str):
                ids.add(id(b.value))
    return ids


def _strs(node):
    """string constants of a compare operand: 'x', ('x', 'y'), {'x'}, ['x']"""
    if isinstance(node, ast.Constant) and isinstance(node.value, str):
        return [node.value]
    if isinstance(node, (ast.Tuple, ast.List, ast.Set)):
        return [e.value for e in node.elts if isinstance(e, ast.Constant) and isinstance(e.value, str)]
    return []


def _qualname_map(tree):
    """node id -> enclosing def/class qualified name"""
    out = {}

    def walk(n, q):
        for c in ast.iter_child_nodes(n):
            cq = f"{q}.{c.name}" if q and isinstance(c, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)) else (
                c.name if isinstance(c, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)) else q)
            out[id(c)] = cq
            walk(c, cq)
    walk(tree, "")
    return out


def scan_text(rel: str, text: str, suffix: str, hits: Counter, knobs: set) -> None:
    """one source file: model-named knobs into `knobs`, model-name compares into `hits` ('compare <rel>::<scope>::<literal>')"""
    if suffix != ".py":
        for m in re.finditer(r'"(KYOJIN_[A-Z0-9_]+)"', text):
            if model_knob(m.group(1)):
                knobs.add(m.group(1))
        return
    if not KNOB_ANY_RE.search(text) and not QLIT_RE.search(text):
        return
    tree = ast.parse(text, filename=rel)
    docs = _docstring_ids(tree)
    qn = _qualname_map(tree)
    targets = {}                                   # id(dict / list value) -> the name it is assigned to
    for n in ast.walk(tree):
        if isinstance(n, (ast.Assign, ast.AnnAssign)) and n.value is not None:
            t = n.targets[0] if isinstance(n, ast.Assign) else n.target
            name = t.id if isinstance(t, ast.Name) else (t.attr if isinstance(t, ast.Attribute) else None)
            if name:
                targets[id(n.value)] = name
        if isinstance(n, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
            for d in n.decorator_list:
                targets[id(d)] = "@"                # a decorator call: counted once, by its def
    for n in ast.walk(tree):
        _registry_keys(rel, n, qn, targets, hits)
        if isinstance(n, ast.Constant) and isinstance(n.value, str) and id(n) not in docs:
            for k in KNOB_RE.findall(n.value):
                if model_knob(k):
                    knobs.add(k)
        lits = []
        if isinstance(n, ast.Compare) and any(isinstance(o, (ast.Eq, ast.NotEq, ast.In, ast.NotIn)) for o in n.ops):
            for side in [n.left, *n.comparators]:
                lits += _strs(side)
        elif isinstance(n, ast.Call) and isinstance(n.func, ast.Attribute) and n.func.attr in ("startswith", "endswith") and n.args:
            lits += _strs(n.args[0])
        for s in lits:
            if NAME_RE.match(s):
                hits[f"compare {rel}::{qn.get(id(n), '') or '<module>'}::{s}"] += 1


def _first_str(node):
    if isinstance(node, ast.Constant) and isinstance(node.value, str):
        return node.value
    if isinstance(node, (ast.Tuple, ast.List)) and node.elts:
        return _first_str(node.elts[0])
    return None


def _registry_keys(rel, n, qn, targets, hits):
    """arch-keyed registries: a dict literal with model-family string keys, a registration call (any decorator call, a call whose name contains
    'register', .append / .add / .setdefault) whose first argument (or the first item of its tuple) is a model-family string, and REG['fam'] = ...
    -> 'registry <rel>::<container>::<key>'"""
    keys, cont = [], None
    if isinstance(n, ast.Dict):
        keys = [k.value for k in n.keys if isinstance(k, ast.Constant) and isinstance(k.value, str)]
        cont = targets.get(id(n))
    elif isinstance(n, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
        for d in n.decorator_list:
            if isinstance(d, ast.Call):
                fn = d.func.attr if isinstance(d.func, ast.Attribute) else getattr(d.func, "id", "?")
                for a in d.args:
                    s = _first_str(a)
                    if s and NAME_RE.match(s):
                        hits[f"registry {rel}::@{fn}::{s}"] += 1
        return
    elif isinstance(n, ast.Call) and n.args and targets.get(id(n)) != "@":
        fn = n.func.attr if isinstance(n.func, ast.Attribute) else getattr(n.func, "id", "")
        if fn in ("append", "add", "setdefault") or "register" in fn.lower():
            s = _first_str(n.args[0])
            keys = [s] if s else []
            obj = n.func.value if isinstance(n.func, ast.Attribute) else None
            cont = (obj.id if isinstance(obj, ast.Name) else getattr(obj, "attr", None)) if obj is not None and fn in ("append", "add", "setdefault") else fn
    elif isinstance(n, ast.Assign):
        for t in n.targets:
            if isinstance(t, ast.Subscript) and isinstance(t.slice, ast.Constant) and isinstance(t.slice.value, str):
                keys.append(t.slice.value)
                cont = t.value.id if isinstance(t.value, ast.Name) else getattr(t.value, "attr", None)
    for k in keys:
        if NAME_RE.match(k):
            hits[f"registry {rel}::{cont or qn.get(id(n), '') or '<module>'}::{k}"] += 1


def scan():
    """-> Counter of entries 'knob <NAME>' (one per distinct knob) and 'compare <file>::<scope>::<literal>' (with multiplicity)"""
    hits, knobs = Counter(), set()
    for rel, p in _scope_files():
        scan_text(rel, p.read_text(encoding="utf-8", errors="replace"), p.suffix, hits, knobs)
    for k in knobs:
        hits[f"knob {k}"] = 1
    return hits


def load_allow():
    allow = Counter()
    for line in ALLOW.read_text().splitlines():
        line = line.split("#", 1)[0].rstrip()
        if not line:
            continue
        name, _, n = line.rpartition(" x")
        if name and n.isdigit():
            allow[name] = int(n)
        else:
            allow[line] = 1
    return allow


def test_no_new_model_named_knob_or_branch():
    hits, allow = scan(), load_allow()
    new = sorted(f"{k}" + (f" (x{v}, allowlisted x{allow[k]})" if allow[k] else "") for k, v in hits.items() if v > allow[k])
    assert not new, ("model-named knob / branch outside graph/builders, weights/tables, weights/ids, chat/ "
                     "(make the path a generic op keyed by op type / shape / format, default ON; no model name, no new knob):\n  "
                     + "\n  ".join(new))


def test_allowlist_only_shrinks():
    hits, allow = scan(), load_allow()
    stale = sorted(f"{k}" + (f" (x{allow[k]} allowlisted, x{hits[k]} left)" if hits[k] else "") for k in allow if hits[k] < allow[k])
    assert not stale, ("gone from the code, remove (or lower the xN count of) these lines in tests/data/generic_allowlist.txt "
                       "in the same commit:\n  " + "\n  ".join(stale))


def test_knob_classifier():
    assert model_knob("KYOJIN_GLM_DSA_FAST") and model_knob("KYOJIN_KQ_GMM_GLM") and model_knob("KYOJIN_QWEN4_MTP_STREAM_TAP")
    assert model_knob("KYOJIN_MLX_INK2_OPS_METAL") and model_knob("KYOJIN_GEMMA4_ROWS") and model_knob("KYOJIN_SERVE_ERNIE_ROCM")
    assert not model_knob("KYOJIN_MOE_PF_KEEP_BUFS") and not model_knob("KYOJIN_DSA_FUSED") and not model_knob("KYOJIN_HC_FAST")
    assert not model_knob("KYOJIN_GLUE_X") and not model_knob("KYOJIN_PHIL") and not model_knob("KYOJIN_LOOP_X")
    assert NAME_RE.match("glm4_moe") and NAME_RE.match("qwen3_5_moe") and NAME_RE.match("hy4") and NAME_RE.match("deepseek_v3")
    assert not NAME_RE.match("glue") and not NAME_RE.match("gemm") and not NAME_RE.match("mimetype") and not NAME_RE.match("phi")


def test_scanner_catches_knobs_and_branches_not_docs():
    hits, knobs = Counter(), set()
    src = ('''"""module doc: KYOJIN_GLM_DOC_ONLY is not read"""\nimport os\n'''
           '''def f(arch, cfg):\n    if arch == "glm4_moe" or cfg.model_type in ("qwen3_5_moe", "x"):\n        pass\n'''
           '''    if arch.startswith("deepseek"):\n        return os.environ.get("KYOJIN_HY4_NEW_PATH", "0")\n'''
           '''    if kind == "llamacpp" or arch == "glue":\n        pass\n''')
    scan_text("server/x.py", src, ".py", hits, knobs)
    assert knobs == {"KYOJIN_HY4_NEW_PATH"}
    assert set(hits) == {"compare server/x.py::f::glm4_moe", "compare server/x.py::f::qwen3_5_moe", "compare server/x.py::f::deepseek"}
    reg = ('''@_register("qwen3_vl", "x")\ndef v(): pass\n_SETS = {"lfm2moe": v, "plain": v}\n'''
           '''LOADERS.append(("ernie5_5", v, "K"))\nREG["gemma4"] = v\n''')
    scan_text("vision/r.py", reg, ".py", hits, knobs)
    assert {k for k in hits if k.startswith("registry")} == {"registry vision/r.py::@_register::qwen3_vl", "registry vision/r.py::_SETS::lfm2moe",
                                                            "registry vision/r.py::LOADERS::ernie5_5", "registry vision/r.py::REG::gemma4"}
    scan_text("ext/k.cu", 'getenv("KYOJIN_QWEN4_TAP"); getenv("KYOJIN_TILE_N")', ".cu", hits, knobs)
    assert "KYOJIN_QWEN4_TAP" in knobs and "KYOJIN_TILE_N" not in knobs
