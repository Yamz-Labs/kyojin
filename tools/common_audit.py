#!/usr/bin/env python3
"""Commonality audit (read-only). Usage: common_audit.py <tree> [--json]
Counts, per top-level kyojin_core area:
  model_files   files whose NAME contains a model/family name
  model_refs    code lines (comments/docstrings excluded, best effort) branching on a model name:
                string literals or identifiers naming a model family inside if/elif/==/in/dict keys
  machine_refs  in COMMON layers only (graph, server, engine, spec, weights, add, chat excluded? no: all non-kernel dirs):
                code lines branching on a machine/backend (mlx/rocm/cuda/hip/metal/gfx/strix/sm_)
  frozen_sizes  a size of the weights or of the KV (hidden, heads, head width, experts, top-k, vocabulary, a .shape) compared for equality with a fixed number,
                or a kernel source compiled for one: a model name in disguise. --sizes lists them. A real limit says so on its line: `size-ok: <why>`
                (alignment, block window, tile, format); anything else opens the kernel (ext/build.SIZED_LIBS) or uses a bound.
Kernel dirs (ext/*, backends/<device>/*) are allowed to be backend-specific; they are reported apart."""
import ast, os, re, sys, json, collections
MODEL = r"(?<![a-z])(ernie|hy4|hunyuan|inkling|ink2|ds4|dsv4|deepseek|glm|qwen|q27|q35|gemma|nanbeige|lfm|flash.?next|minicpm|gpt.?oss|mistral|nano(?!sleep)|ds41|ds_)"  # dspark is a drafter-head KIND (like mtp / eagle / dflash), not a model: its config keys come from the packs; __nanosleep is a CUDA intrinsic. left boundary: 'ds_' used to match needs_taps / rewinds_in_place
DEBT_LAYERS = ("backends/", "ext/", "server/", "engine/", "graph/", "spec/", "add/")  # model-named FILES here are debt even in kernel dirs
MACHINE = r"(\bmlx\b|is_mlx|rocm|\bhip\b|cuda|metal|gfx1\d\d\d|strix|sm_\d\d|apple|\bm5\b|\bmps\b)"
BRANCH = re.compile(r"^\s*(if|elif|while|case)\b.*|.*(==|!=|\bin\b)\s*[\(\[\{]?\s*['\"].*|^\s*['\"][A-Za-z0-9_.-]+['\"]\s*:.*")
KERNEL_PREFIX = ("ext/", "backends/cuda/", "backends/rocm/", "backends/mlx", "backends/torch_", "backends/triton", "backends/kpool",
                 "backends/fastops", "backends/exl3", "backends/attn_kernels", "backends/foreign_quant", "backends/gguf")
ID_TABLE_PREFIX = ("weights/ids/",)  # the ONLY place external model ids may appear (besides chat/ templates)
def code_lines(path):
    inq = False
    for line in open(path, errors="ignore"):
        s = line.strip()
        if path.endswith(".py"):
            if s.count('"""') % 2 == 1 or s.count("'''") % 2 == 1:
                inq = not inq; continue
            if inq or s.startswith("#"):
                continue
            line = line.split(" #")[0]
        elif s.startswith("//") or s.startswith("*") or s.startswith("/*"):
            continue
        yield line
SIZE_WORD = re.compile(r"(?i)^(n_?|num_|idx_|self_)?(shape|numel|hidden|hidden_size|dim|dims|d|e|k|h|ff|dk|dv|di|da|dr|d_c|vd|hd|nh|qb|p|heads?|n_?head|head_dim|"
                       r"n_?heads|kv_lora|rope_dim|vocab|vocab_size|top_k|topk|experts?|n_?experts?|expert_count|slots?|nslot|grp|width|rows_dim|n_embd)$")
C_SIZE = r"(?:D|E|K|FF|HD|NH|DK|DV|DI|NE|DIM|HIDDEN|VOCAB|HEADS?|TOPK|D_\w+|S\.K|S\.D)"
C_FROZEN = re.compile(r"constexpr\s+int\s[^;]*\b" + C_SIZE + r"\s*=\s*\d{2,}\b|\b" + C_SIZE + r"\s*[!=]=\s*\d{2,}\b|^\s*#define\s+" + C_SIZE + r"\s+\d{2,}\b")
SMALLEST = 6                                                    # below: flags, ranks, bit pairs


def int_literals(n, names):
    """the integers of a literal, of a tuple of them, or of a constant holding one (`names`: "NAME" or "alias.NAME" -> integers)"""
    if isinstance(n, ast.Constant):
        return [n.value] if type(n.value) is int else []
    if isinstance(n, (ast.Tuple, ast.List, ast.Set)):
        return [v for e in n.elts for v in int_literals(e, names)]
    return names.get(ast.unparse(n), []) if isinstance(n, (ast.Name, ast.Attribute)) else []


def sizes_in(n) -> bool:
    """the expression reads a size: a size word as a name, attribute, .get("...") key, or anything taken from .shape"""
    if isinstance(n, ast.BinOp) and isinstance(n.op, ast.Mod):
        return False                                            # x % 64 == r: an alignment
    if isinstance(n, ast.Name):
        return bool(SIZE_WORD.match(n.id))
    if isinstance(n, ast.Attribute):
        return bool(SIZE_WORD.match(n.attr)) or (n.attr != "ndim" and isinstance(n.value, ast.Attribute) and n.value.attr == "shape")
    if isinstance(n, ast.Constant):
        return isinstance(n.value, str) and bool(SIZE_WORD.match(n.value))
    if isinstance(n, ast.Call) and isinstance(n.func, ast.Name) and n.func.id == "len":
        return False                                            # a rank or a count of arguments
    return any(sizes_in(c) for c in ast.iter_child_nodes(n))


def constants(tree) -> dict:
    """NAME -> integers, for every module-level constant made of integers only (a tuple assigned to several names too)"""
    out = {}
    for a in tree.body:
        for tgt in a.targets if isinstance(a, ast.Assign) else ():
            pairs = zip(tgt.elts, a.value.elts) if isinstance(tgt, ast.Tuple) and isinstance(a.value, ast.Tuple) else [(tgt, a.value)]
            out.update({n.id: int_literals(v, {}) for n, v in pairs if isinstance(n, ast.Name) and n.id.isupper() and int_literals(v, {})})
    return out


def visible(tree, consts) -> dict:
    """the integer constants a module can name: its own, those it imports by name, those of the modules it imports (as "alias.NAME")"""
    out = {}
    for n in ast.walk(tree):
        if isinstance(n, ast.ImportFrom):
            for al in n.names:
                here = al.asname or al.name
                out.update({here: v for k, v in consts.get((n.module or "").split(".")[-1], {}).items() if k == al.name})
                out.update({f"{here}.{k}": v for k, v in consts.get(al.name, {}).items()})
    return {**out, **constants(tree)}


def frozen_py(tree, lines, names):
    def walk(n, names):
        if isinstance(n, (ast.FunctionDef, ast.AsyncFunctionDef, ast.Lambda)):         # a local of the same name hides the constant
            local = {a.arg for a in [*n.args.posonlyargs, *n.args.args, *n.args.kwonlyargs]}
            local |= {x.id for x in ast.walk(n) if isinstance(x, ast.Name) and isinstance(x.ctx, ast.Store)}
            names = {k: v for k, v in names.items() if k not in local}
        if isinstance(n, ast.Compare):
            ends = [n.left, *n.comparators]
            for op, a, b in zip(n.ops, ends, ends[1:]):
                if isinstance(op, (ast.Eq, ast.NotEq, ast.In, ast.NotIn)):
                    hit = [v for x, y in ((a, b), (b, a)) if sizes_in(x) for v in int_literals(y, names)]
                    if hit and max(hit) >= SMALLEST and "size-ok:" not in " ".join(lines[n.lineno - 1:n.end_lineno]):
                        yield n.lineno, ast.unparse(n)
                        break
        for c in ast.iter_child_nodes(n):
            yield from walk(c, names)
    yield from walk(tree, names)


root = os.path.join(sys.argv[1], "kyojin_core")
agg = collections.defaultdict(lambda: collections.Counter())
frozen, parsed = [], {}
for dp, dns, fns in os.walk(root):
    dns[:] = [d for d in dns if d not in ("__pycache__",)]
    for f in fns:
        if not f.endswith((".py", ".cu", ".cuh", ".hip", ".metal", ".cpp", ".h")):
            continue
        p = os.path.join(dp, f); rel = os.path.relpath(p, root)
        area = rel.split(os.sep)[0] if os.sep in rel else "(top)"
        kernel = rel.startswith(KERNEL_PREFIX)
        a = agg[("kernel:" if kernel else "common:") + area]
        a["files"] += 1
        text = open(p, errors="ignore").read()
        if f.endswith(".py"):
            parsed[rel] = (ast.parse(text), text.split("\n"), a)
        else:
            frozen += [(rel, i, l.strip(), a) for i, l in enumerate(text.split("\n"), 1) if C_FROZEN.search(l.split("//")[0]) and "size-ok:" not in l]
        if rel.startswith(ID_TABLE_PREFIX):
            # External-format id tables (HF model_type / architectures, GGUF arch + pre-tokenizer ids -> implied config):
            # data at the format boundary, applied once at config read. Counted apart, never hidden.
            a["id_table_lines"] += sum(1 for line in code_lines(p) if re.search(MODEL, line, re.I))
            continue
        if re.search(MODEL, f, re.I) and area != "chat":
            a["model_files"] += 1
            if rel.startswith(DEBT_LAYERS) and not f.startswith("llama_routes"):
                a["debt_files"] += 1
                a["debt_lines"] += sum(1 for _ in open(p, errors="ignore"))
        for line in code_lines(p):
            a["lines"] += 1
            if BRANCH.match(line):
                if re.search(MODEL, line, re.I) and area != "chat":
                    a["model_branch"] += 1
                if not kernel and re.search(MACHINE, line, re.I):
                    a["machine_branch"] += 1
consts = {os.path.basename(rel)[:-3]: constants(t) for rel, (t, _, _) in parsed.items()}
frozen += [(rel, i, l, a) for rel, (t, lines, a) in parsed.items() for i, l in dict(frozen_py(t, lines, visible(t, consts))).items()]
for *_, a in frozen:
    a["frozen_sizes"] += 1
if "--sizes" in sys.argv:
    print("\n".join(f"{rel}:{i}: {l[:170]}" for rel, i, l, _ in sorted(frozen, key=lambda x: x[:2]))); sys.exit()
rows = sorted(agg.items(), key=lambda kv: -(kv[1]["model_branch"] + kv[1]["machine_branch"]))
if "--json" in sys.argv:
    print(json.dumps({k: dict(v) for k, v in rows})); sys.exit()
tot = collections.Counter()
print(f"{'area':32s} {'files':>5s} {'lines':>7s} {'model_files':>11s} {'model_branch':>12s} {'machine_branch':>14s} {'id_table':>8s} {'frozen':>6s}")
for k, v in rows:
    tot.update(v)
    print(f"{k:32s} {v['files']:5d} {v['lines']:7d} {v['model_files']:11d} {v['model_branch']:12d} {v['machine_branch']:14d} {v['id_table_lines']:8d} {v['frozen_sizes']:6d}")
print(f"{'TOTAL':32s} {tot['files']:5d} {tot['lines']:7d} {tot['model_files']:11d} {tot['model_branch']:12d} {tot['machine_branch']:14d} {tot['id_table_lines']:8d} {tot['frozen_sizes']:6d}")
