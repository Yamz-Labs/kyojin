"""kyojin-fastpath <model_dir> [--backend mlx|cuda|rocm] [--phase decode|prefill|both]

Lists every graph node that would run a SLOW fallback instead of a FAST kernel on a backend. Seconds, no weights loaded:
  * graph      : the registry builder (kyojin_core.graph.builders), config + safetensors / GGUF headers only (names, dtype, shape);
  * resolution : STATIC. The backend class chain (base + registry extensions) is parsed with `ast` (nothing imported: no torch / mlx / GPU needed,
                 so it runs on any host). For each node block the defining method is found by MRO, its body (and the self.<helper> / self.ref.<m> /
                 super().<m> methods it calls) is analysed: kernel calls, reference fallbacks, per-expert loops, host syncs, rows guards (`shape[0] <= N`);
  * patterns   : the backend's fused patterns (graph/program.py compile_program) are matched on the graph; a pattern whose fn has no kernel is not FAST;
  * weights    : a quantised weight (header dtype not f32/f16/bf16) needs a kernel for that format in the backend chain, else the node is a dense fallback.
FAST  = served / vendor / fused quantised kernel (compiled or replayed), or a single native op with nothing to fuse.
SLOW  = CPU bridge, torch eager per-expert loop, generic unfused multi-op block, dense matmul where the weight is quantised, host sync per step,
        block with no implementation.
Decode = 1 row, prefill = PREFILL_ROWS rows. A rows guard that the code states (`x.shape[0] <= 8`) decides which phase takes the kernel.
Limits (said, not hidden): runtime dtype / head-dim guards are not evaluated (reported as "cond"); env switches (KYOJIN_*) are read at their default.
Exit code 1 when SLOW > 0 in a selected phase, 2 when the graph cannot be built."""
from __future__ import annotations

import argparse
import ast
import collections
import os
import re
import sys

from kyojin_core.backends.registry import REGISTRY as _REG
from kyojin_core.backends.registry import KERNEL_CALLS as _KERNEL_CALLS, SYNC_CALLS as _SYNC_CALLS
from kyojin_core.weights.formats import FLOAT_FORMATS, GGUF_FMT, is_exl3_fmt


def _is_kernel_call(d: str) -> bool:
    """d (a dotted call name) is a fused / vendor kernel call of some framework (backends/registry.KERNEL_CALLS)"""
    return any(d.startswith(k) if k.endswith(".") else d == k for k in _KERNEL_CALLS)


PKG = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(PKG)
PREFILL_ROWS = 2048
DECODE_ROWS = 1
DENSE_FMTS = {"f32", "f16", "bf16", "fp32", "fp16", "F32", "F16", "BF16", "i64", "i32", "i8", "u8?"}

# backend -> (base class file, class name, [extension modules], [fused pattern modules]): the fastpath rows of backends/registry.py
BACKENDS = {k: (e.path, e.cls, list(e.exts), list(e.patterns)) for k, e in _REG.items() if e.fastpath}
# blocks that are one native op (gather / add / gate / view): nothing to fuse, the generic implementation IS the fast one
TRIVIAL = {"embed", "add", "row_select", "sigmoid_gate", "split_gate", "expand_streams", "mean_streams", "pos_scale", "rel_bias_table", "kv_write", "kv_read"}
# blocks whose weight roles are matrices read by a (de)quantising kernel
MATMUL_BLOCKS = {"linear", "lm_head", "moe_experts", "dense_mlp", "moe_latent"}      # blocks that are matmuls over weight objects: calling the object IS the kernel
WEIGHTED = {"linear", "lm_head", "dense_mlp", "moe_experts", "attn_gqa", "attn_mla", "attn_mla_dsa", "gdn", "kda", "moe_latent", "attn_gqa_gated", "attn_gqa_bias_sink", "attn_linear"}
FMT_TOKENS = {"exl3": ("exl3", "trellis", "mul1"), "nvfp4": ("nvfp4", "fp4"), "q8_0": ("q8_0", "q8"),
              "q2_k": ("q2_k", "q2k"), "q3_k": ("q3_k", "q3k"), "q4_k": ("q4_k", "q4k"), "q5_k": ("q5_k", "q5k"), "q6_k": ("q6_k", "q6k"),
              "iq1_m": ("iq1_m",), "iq2_xxs": ("iq2_xxs",), "iq2_xs": ("iq2_xs",), "iq2_s": ("iq2_s",),
              "iq3_xxs": ("iq3_xxs",), "iq3_s": ("iq3_s",), "iq4_xs": ("iq4", "q4_k"), "iq4_nl": ("iq4_nl",),
              "f8_e4m3": ("e4m3", "fp8"), "f8_e8m0": ("e8m0", "ue8m0", "fp8"), "mxfp4": ("mxfp4",)}
# format handling that lives outside the parsed chain (evidence in the source docstrings)
FMT_EXTRA = {"mlx": {"gguf-any": "mlx.py:_linear: ForeignLinear / SplitLinear read any stored GGUF format; Mul1Gemv trellis"}}
KERNEL_IMPORT = re.compile(r"kernel|_ext\b|vendor|kyojin_mlx|triton|flashinfer|\bgs\b|attn_gs|\.device|replay|_k$")
SYNC_ATTRS = {"item", "cpu", "tolist", "numpy"}
GGUF_PREFIX = ("q", "iq", "tq", "mxfp", "bf", "f")


# ------------------------------------------------------------------------------------------------------------------ static class index
class Mod:
    def __init__(self, rel):
        self.rel, self.path = rel, os.path.join(PKG, rel)
        self.src = open(self.path).read()
        self.tree = ast.parse(self.src)
        self.classes, self.imports, self.funcs = {}, {}, {}
        pk = os.path.dirname(rel).replace("/", ".")
        for n in self.tree.body:
            if isinstance(n, ast.ClassDef):
                self.classes[n.name] = n
            elif isinstance(n, ast.FunctionDef):
                self.funcs[n.name] = n
        for n in ast.walk(self.tree):
            if isinstance(n, ast.ImportFrom):
                base = n.module or ""
                if n.level:
                    parts = ("kyojin_core." + pk).strip(".").split(".")
                    parts = parts[:len(parts) - (n.level - 1)]
                    base = ".".join(parts + ([n.module] if n.module else []))
                for a in n.names:
                    self.imports[a.asname or a.name] = (base, a.name)
            elif isinstance(n, ast.Import):
                for a in n.names:
                    self.imports[a.asname or a.name.split(".")[0]] = (a.name, None)

    def seg(self, node):
        return ast.get_source_segment(self.src, node) or ""


_MODS = {}


def mod(rel):
    if rel not in _MODS:
        _MODS[rel] = Mod(rel)
    return _MODS[rel]


def mod_path(dotted):
    """kyojin_core.backends.mlx_mla_dsa -> backends/mlx_mla_dsa.py (or package __init__) when it is inside this package, else None"""
    if not dotted.startswith("kyojin_core"):
        return None
    p = dotted.split(".", 1)[1].replace(".", "/") if "." in dotted else ""
    for c in (p + ".py", p + "/__init__.py"):
        if p and os.path.exists(os.path.join(PKG, c)):
            return c
    return None


def alias_path(m, name):
    """module alias `name` imported in module m -> its file inside this package, else None"""
    base, orig = m.imports.get(name, (None, None))
    return mod_path(base + "." + orig if orig else base) if base else None


def resolve_class(m, name):
    """base-class name used in module m -> (Mod, ClassDef) or None"""
    if name in m.classes:
        return m, m.classes[name]
    imp = m.imports.get(name)
    if imp:
        rel = mod_path(imp[0])
        if rel:
            mm = mod(rel)
            return resolve_class(mm, imp[1] or name)
    return None


def linearize(m, cls, seen=None):
    """C3-ish MRO as [(Mod, ClassDef)]: depth-first, left to right, duplicates keep their LAST position (Python MRO for the shapes used here)"""
    out = [(m, cls)]
    for b in cls.bases:
        r = resolve_class(m, b.id) if isinstance(b, ast.Name) else None
        if isinstance(b, ast.Attribute) and isinstance(b.value, ast.Name):       # `class X(_mod.X)`: the base lives in the aliased module, not in m
            rel = alias_path(m, b.value.id)
            r = resolve_class(mod(rel), b.attr) if rel else None
        if r:
            out += linearize(*r)
    res, seen = [], set()
    for mm, c in reversed(out):
        k = (mm.rel, c.name)
        if k not in seen:
            seen.add(k)
            res.append((mm, c))
    return list(reversed(res))


def chain(backend):
    rel, cname, exts, _ = BACKENDS[backend]
    if not os.path.exists(os.path.join(PKG, rel)):             # older trees (before the program backend / graph backend): the plain device class
        rel, cname = {"mlx": ("backends/mlx.py", "MLXBackend"), "cuda": ("backends/cuda/backend.py", "CudaBackend")}.get(backend, (rel, cname))
    base = linearize(mod(rel), mod(rel).classes[cname])
    mix = []
    for e in exts:
        if not os.path.exists(os.path.join(PKG, e)):
            continue
        em = mod(e)
        for n in ast.walk(em.tree):                            # Extension(mixin=Name, ...) -> the mixin class leads the MRO
            if isinstance(n, ast.Call) and getattr(n.func, "id", getattr(n.func, "attr", "")) == "Extension":
                for kw in n.keywords:
                    if kw.arg == "mixin" and isinstance(kw.value, ast.Name):
                        r = resolve_class(em, kw.value.id)
                        if r:
                            mix += linearize(*r)
        reg = em.funcs.get("register")                        # attach(cls): nested defs assigned onto the class
        if reg is not None:
            class _C(ast.ClassDef):
                pass
            fake = ast.ClassDef(name="attach:" + e, bases=[], keywords=[], body=[x for x in ast.walk(reg) if isinstance(x, ast.FunctionDef) and x is not reg], decorator_list=[])
            mix.append((em, fake))
    seen, out = set(), []
    for mm, c in mix + base:
        if (mm.rel, c.name) not in seen:
            seen.add((mm.rel, c.name))
            out.append((mm, c))
    return out


def find_method(ch, name, after=None):
    skip = after is not None
    for mm, c in ch:
        if skip:
            skip = c.name != after                               # by class: the body of a bound method can live in another module
            continue
        for n in c.body:
            if isinstance(n, ast.FunctionDef) and n.name == name:
                return mm, c, n
            value = bound_value(n, name)
            hit = (entry_method(mm, value, name) or resolve_alias(mm, value)) if value is not None else None
            if hit:
                return hit[0], c, hit[1]
            if isinstance(n, ast.Assign) and name in _delegated(n):      # served by another executor object
                return mm, c, ast.parse("def %s(self):\n    pass" % name).body[0]
    return None


def bound_value(n, name):
    """the expression a class-body assignment binds to `name` (`name = v`, `a, name = x, v`), else None"""
    if isinstance(n, ast.Assign):
        for t in n.targets:
            if isinstance(t, ast.Name) and t.id == name:
                return n.value
            if isinstance(t, ast.Tuple) and isinstance(n.value, ast.Tuple):
                for e, v in zip(t.elts, n.value.elts):
                    if isinstance(e, ast.Name) and e.id == name:
                        return v
    return None


def _delegated(n):
    """block names of a class-body `STACKED = ("a", "b", ..)`: served whole by the backend's op stack object"""
    if any(isinstance(t, ast.Name) and t.id == "STACKED" for t in n.targets) and isinstance(n.value, ast.Tuple):
        return {e.value for e in n.value.elts if isinstance(e, ast.Constant)}
    return set()


def resolve_alias(m, value):
    """class attribute `name = module.func` -> (Mod, FunctionDef) of a function of this package, else None"""
    if not (isinstance(value, ast.Attribute) and isinstance(value.value, ast.Name)):
        return None
    rel = alias_path(m, value.value.id)
    if not rel:
        return None
    fn = mod(rel).funcs.get(value.attr)
    if fn is None:                                               # `name = head_entry(Port)` at the top of that module
        return next((h for h in (entry_method(mod(rel), bound_value(n, value.attr), value.attr) for n in mod(rel).tree.body) if h), None)
    return mod(rel), fn


def never_declines(fn):
    """no `return None` in a port step: the op it overrides is never run after it"""
    return not any(isinstance(n, ast.Return) and (n.value is None or isinstance(n.value, ast.Constant) and n.value.value is None) for n in ast.walk(fn))


def entry_method(m, value, name):
    """the block built by `head_entry(Port)` / `route_entry(Port)` (graph/logits_op) or `experts_entry(TABLE, ..)` (graph/moe_block) -> (Mod, the
    FunctionDef it stands for: a run of that port over the op it overrides, or of that kernel table), else None"""
    kind = dotted(value.func).rsplit(".", 1)[-1] if isinstance(value, ast.Call) else ""
    if kind not in ("head_entry", "route_entry", "experts_entry") or not value.args:
        return None
    arg = value.args[0]
    if isinstance(arg, ast.Attribute):
        m, arg = mod(alias_path(m, dotted(arg.value))), arg.attr
    else:
        arg = arg.id
    own = kind != "experts_entry" and any(isinstance(f, ast.FunctionDef) and (f.name == "reference" or f.name == "dense" and never_declines(f)) for f in m.classes[arg].body)
    call = f"run_experts({arg})" if kind == "experts_entry" else f"{arg}(self)" if own else f"{arg}(self, super().{name})"
    return m, ast.parse(f"def {name}(self):\n    return {call}").body[0]


# ------------------------------------------------------------------------------------------------------------------ method analysis
def dotted(n):
    if isinstance(n, ast.Name):
        return n.id
    if isinstance(n, ast.Attribute):
        d = dotted(n.value)
        return (d + "." if d else "") + n.attr
    if isinstance(n, ast.Call):
        return dotted(n.func) + "()"
    if isinstance(n, ast.Subscript):
        return dotted(n.value)
    return ""


class Info:
    def __init__(self):
        self.wobj, self.kernels, self.refs, self.syncs, self.loops, self.dense = [], [], [], [], [], 0
        self.guard: "int | None" = None  # max rows for which the kernel branch is taken (from `shape[0] <= N`)
        self.cond = False
        self.where = ""
        self.stub = False
        self.prefill = False   # an `if rows > N` entry branch whose body calls a kernel: the method has prefill kernels above its rows ceiling
        self.served = set()    # mixin methods the analysis reached: the implementations behind a by-format route


def device_fn(m, fn, d, kind="funcs"):
    """`DD.name` called in function fn of module m, DD = a shared device dispatch module (graph/device_*) -> (Mod, its def in `kind`), else None"""
    root, _, name = d.partition(".")
    base, orig = m.imports.get(root, (None, None))
    for n in ast.walk(fn):                                      # function-local `from .. import device_x as DD`
        if isinstance(n, ast.ImportFrom):
            for a in n.names:
                if (a.asname or a.name) == root:
                    base, orig = n.module, a.name
    rel = mod_path(base + "." + orig if orig else base) if base and name else None
    f = getattr(mod(rel), kind).get(name) if rel and rel.startswith("graph/device_") else None
    return (mod(rel), f) if f else None


def _has_ports(m):
    return any(base in ("kyojin_core.graph.logits_op", "kyojin_core.graph.expert_pass") for base, _ in m.imports.values())


def port_methods(m, fn, d):
    """`DD.Port(be, ..)` / `Port(be, ..)` (a graph/logits_op or expert_pass port: every step it defines is the method's body) -> hits (Mod, ClassDef, FunctionDef)"""
    port = (m, m.classes[d]) if d in m.classes and _has_ports(m) else device_fn(m, fn, d, "classes")
    return [(m_, c_, f) for m_, c_ in linearize(*port) if m_ is port[0] for f in c_.body if isinstance(f, ast.FunctionDef)] if port else []


def as_self(m, d):
    """a dotted call name inside a shared graph/device_* body: the backend handle (`be` / `c.be` / a port's `self.be`) reads as `self`"""
    return re.sub(r"^(c\.be|self\.be|be)\.", "self.", d) if m.rel.startswith("graph/device_") or _has_ports(m) else d


def table_kernels(mm, name):
    """the kernels listed in the module-level table `name`: functions of the module and of the shared graph/device_* modules -> [(Mod, FunctionDef)]"""
    for node in ast.parse(mm.src).body:
        if isinstance(node, ast.Assign) and any(isinstance(t, ast.Name) and t.id == name for t in node.targets):
            hits = ((mm, mm.funcs[n.id]) if isinstance(n, ast.Name) and n.id in mm.funcs else
                    device_fn(mm, node, dotted(n)) if isinstance(n, ast.Attribute) else None for n in ast.walk(node.value))
            return [h for h in hits if h]
    return []


def mixin_of(ch, name):
    """(Mod, ClassDef) of the chain mixin that inherits class `name`, else None"""
    return next(((m, c) for m, c in ch if c.name.endswith("Mixin") and any(k.name == name for _, k in linearize(m, c)[1:])), None)


def analyze(ch, hit, backend, depth=0, info=None, seen=None):
    info = info or Info()
    seen = seen if seen is not None else set()
    mm, c, fn = hit
    key = (mm.rel, c.name, fn.name)
    if key in seen:
        return info
    seen.add(key)
    if depth == 0:
        info.where = "%s:%s.%s" % (mm.rel, c.name, fn.name)
    owner = (mm, c) if c.name.endswith("Mixin") else mixin_of(ch, c.name)
    if owner:                                                   # a body a mixin inherits from its neutral blocks is served by that mixin
        info.served.add("%s:%s.%s" % (owner[0].rel, owner[1].name, fn.name))
    body_src = mm.seg(fn)
    recv = fn.args.args[0].arg if fn.args.args else "self"      # an aliased module function takes the backend handle (`be`) as its receiver
    if mm.funcs.get(fn.name) is not fn or recv != "be":
        recv = "self"
    if re.search(r"raise\s+BlockUnsupported|_no\(", body_src) and len(fn.body) <= 3 and not re.search(r"\bK\.|mx\.", body_src):
        info.stub = True
    kn = {k for k, (mod_, _) in mm.imports.items() if KERNEL_IMPORT.search(mod_ or "") or KERNEL_IMPORT.search(k)} | {k for k, (mod_, orig) in mm.imports.items() if len(k) == 1 and k.isupper() and re.search(r"blocks|kernel|ext", orig or "") and re.search(r"cuda|rocm|kernel", mod_ or "")} | {"ext", "_ext"}      # one-letter aliases (B / K) of imported kernel modules
    locl = set()
    for n in ast.walk(fn):                                      # function-local imports (lazy kernel imports)
        if isinstance(n, ast.ImportFrom):
            names = {a.asname or a.name for a in n.names}
            locl |= names
            if KERNEL_IMPORT.search(n.module or ""):
                kn |= names
            else:
                kn |= {a.asname or a.name for a in n.names if KERNEL_IMPORT.search(a.name)}      # `from .. import fastops_triton as _ft`
        elif isinstance(n, ast.Import):
            names = {(a.asname or a.name).split(".")[0] for a in n.names}
            locl |= names
            kn |= {nm for nm in names if any(KERNEL_IMPORT.search(a.name) for a in n.names)}
    from kyojin_core.graph.spec import CATALOG
    roles = {r.rstrip("?") for sp in CATALOG.values() for r in sp.weights} | {"weight", "down", "gate_up", "gate", "up", "router", "table"}
    local = ({n.id for n in ast.walk(fn) if isinstance(n, ast.Name) and isinstance(n.ctx, ast.Store)} | {a.arg for a in fn.args.args + fn.args.kwonlyargs}) - locl
    kn -= local                                                 # a local variable named K (keys) is not the kernel module; an imported alias assigned again in a try/except stays an import
    for n in ast.walk(fn):                                      # `gs = be.kern("glue_small")` / `ft = fastops()`: a local that holds a kernel module
        if isinstance(n, ast.Assign) and isinstance(n.value, ast.Call) and re.match(r"((be|self|self\.be)\.kern(_shared)?|fastops)$", dotted(n.value.func)):
            kn |= {t.id for t in n.targets if isinstance(t, ast.Name)}
    params = {a.arg for a in fn.args.args + fn.args.kwonlyargs} & roles

    def _kernel_call(node):
        for m in ast.walk(node):
            if isinstance(m, ast.Call):
                dd = dotted(m.func)
                dd = as_self(mm, dd.split("()")[0])
                root = dd.split(".")[0]
                if dd.startswith("super().") or dd.startswith("self.ref.") or dd in ("torch.matmul", "F.linear", "mx.matmul", "torch.einsum", "torch.mm"):
                    continue
                if _is_kernel_call(dd) or (root in kn and root != "self") or dd.startswith("self._ext") or dd.startswith(("self.k.", "self.K.", "be.K.")) or re.match(r"self\.\w*(ext|kern|vendor)\w*\.", dd):
                    return True
        return False

    # a rows lower bound (`x.shape[0] > N`, `T >= N`) that guards a branch whose body calls a kernel: kernels for large rows exist,
    # the rows ceiling collected from the decode branch must not mark the prefill phase SLOW (rocm moe_route: prefill GEMM + top-k)
    for n in ast.walk(fn):
        if isinstance(n, ast.If) and _kernel_call(n):
            for m in ast.walk(n.test):
                if isinstance(m, ast.Compare) and len(m.ops) == 1 and isinstance(m.ops[0], (ast.Gt, ast.GtE)) and isinstance(m.comparators[0], ast.Constant) \
                        and isinstance(m.comparators[0].value, int) and re.search(r"shape\[0\]|\bT\b|\brows\b|\bn_tok\b|\bB\b", mm.seg(m.left)):
                    info.prefill = True
    for n in ast.walk(fn):
        if isinstance(n, ast.Call):
            d = dotted(n.func)
            ports = port_methods(mm, fn, d) if n.args and dotted(n.args[0]) in ("self", "be") else []
            for hit_ in ports:
                analyze(ch, hit_, backend, depth + 1, info, seen)
            # `ref_route=super().moe_route` handed to the shared dispatch, or a port's second argument: the method's fallback
            for v in [dotted(kw.value) for kw in n.keywords if (kw.arg or "").startswith("ref_")] + [dotted(a) for a in n.args[1:] if ports]:
                if v.startswith("super()."):
                    nxt = find_method(ch, v[8:], after=c.name)
                    if nxt and depth < 4:
                        if "torch_ref" in nxt[0].rel:
                            info.refs.append("super()->TorchRef." + v[8:])
                        analyze(ch, nxt, backend, depth + 1, info, seen)
            if recv != "self" and d.startswith(recv + "."):
                d = "self." + d[len(recv) + 1:]
            elif d.startswith("c.be."):                          # a kernel of a MoeCall table: c.be is the backend
                d = "self." + d[5:]
            d = "super()." + d[8:].split("()")[0].split(".")[0] if d.startswith("super().") else d.split("()")[0]
            d = as_self(mm, d)
            mix = re.match(r"(?:\w+\.)?(\w+Mixin)\.(\w+)$", d)
            if mix and n.args and dotted(n.args[0]) in ("self", "be", "self.be"):      # `Mixin.m(be, ...)`: a by-format route into a class of the chain
                cls = next(((m_, c_) for m_, c_ in ch if c_.name == mix[1]), None)
                nxt = cls and find_method(linearize(*cls), mix[2])          # not in the chain (exl3 without exl3 weights): route not taken
                if nxt and depth < 4:
                    analyze(ch, nxt, backend, depth + 1, info, seen)
                continue
            last = d.rsplit(".", 1)[-1]
            root = d.split(".")[0].split("(")[0]
            if d == "run_experts" and n.args and isinstance(n.args[0], ast.Name):      # graph/moe_block kernel table: every entry of it
                for km, kf in table_kernels(mm, n.args[0].id):
                    analyze(ch, (km, c, kf), backend, depth + 1, info, seen)
            elif re.match(r"(%s)\.(module|switch|mm_all|fwd)\b" % "|".join(sorted(params) or ["_"]), d):
                info.kernels.append("served / packed module %s()" % d)
            elif d in params:
                info.wobj.append(d)                              # weight is a callable kernel object (Mul1Gemv, MoeGather, ForeignLinear): a kernel only for pure matmul blocks
            elif _is_kernel_call(d):
                info.kernels.append(d)
            elif n.args and dotted(n.args[0]) in ("self", "be") and device_fn(mm, fn, d):     # the shared dispatch over this backend: its body is the method's
                sm, sf = device_fn(mm, fn, d)
                analyze(ch, (sm, c, sf), backend, depth + 1, info, seen)
            elif root in kn and root not in ("self",) or d.startswith("self._ext") or d.startswith(("self.k.", "self.K.")) or re.match(r"self\.\w*(ext|kern|vendor)\w*\.", d):
                info.kernels.append(d)
            elif d.startswith("self.ref."):
                info.refs.append(d)
                tr = [x for x in (mod("backends/torch_ref.py"),) if "TorchRef" in x.classes or True]
                trm = mod("backends/torch_ref.py")
                for cn, cc in trm.classes.items():
                    for fnn in cc.body:
                        if isinstance(fnn, ast.FunctionDef) and fnn.name == last and cn.endswith("Ref") and depth < 3:
                            sub = analyze([(trm, cc)], (trm, cc, fnn), backend, depth + 1, Info(), set())
                            info.loops += sub.loops
                            info.syncs += sub.syncs
                            info.dense += sub.dense
                            break
            elif d.startswith("super()."):
                nxt = find_method(ch, last, after=c.name)
                if nxt and depth < 4:
                    if "torch_ref" in nxt[0].rel:
                        info.refs.append("super()->TorchRef." + last)
                    analyze(ch, nxt, backend, depth + 1, info, seen)
            elif d.startswith("self.") and d.count(".") == 1 and depth < 3:
                h = find_method(ch, last)
                if h:
                    analyze(ch, h, backend, depth + 1, info, seen)
            if last in SYNC_ATTRS and isinstance(n.func, ast.Attribute):
                info.syncs.append("." + last + "()")
            elif d in ("int", "float", "bool") and n.args and isinstance(n.args[0], (ast.Subscript, ast.Attribute, ast.Call)) and "pos" in ast.dump(n.args[0]):
                info.syncs.append("int(pos[..])")
            elif d in _SYNC_CALLS:
                info.syncs.append(d)
            elif d in ("torch.matmul", "F.linear", "mx.matmul", "torch.einsum", "torch.mm"):
                info.dense += 1
        elif isinstance(n, ast.BinOp) and isinstance(n.op, ast.MatMult):
            info.dense += 1
        elif isinstance(n, ast.For):
            it = ast.dump(n.iter).lower()
            if any(k in it for k in ("expert", "sel", "topk", "range")) and re.search(r"\.mm\(|@|matmul|linear|_dq\(|\.dense\(", ast.get_source_segment(mm.src, n) or ""):
                info.loops.append("python loop at %s:%d" % (mm.rel, n.lineno))
        elif isinstance(n, ast.Compare) and len(n.ops) == 1 and isinstance(n.ops[0], (ast.LtE, ast.Lt, ast.Eq, ast.Gt, ast.GtE)) and isinstance(n.comparators[0], ast.Constant) \
                and isinstance(n.comparators[0].value, int):
            left = mm.seg(n.left)
            if re.search(r"shape\[0\]|\bT\b|\brows\b|\bn_tok\b|\bB\b", left):
                v = n.comparators[0].value - (1 if isinstance(n.ops[0], (ast.Lt, ast.GtE)) else 0)      # `T > 8` bails out of the kernel path: kernel for rows <= 8
                if isinstance(n.ops[0], ast.Eq) and n.comparators[0].value > 16:
                    continue
                info.guard = v if info.guard is None else max(info.guard, v)
    if info.refs or info.loops:
        info.cond = True
    return info


def fmt_has_kernel(backend, ch, fmt):
    """does the backend chain source mention a handler for this stored format?"""
    f = fmt.lower()
    if backend in FMT_EXTRA:
        ex = FMT_EXTRA[backend]
        if f in ex or (f not in FMT_TOKENS and f not in FLOAT_FORMATS and "gguf-any" in ex):
            return True
    text = "\n".join(mm.src.lower() for mm in {id(m): m for m, _ in ch}.values())
    toks = FMT_TOKENS.get(f, (f,))
    return any(t in text for t in toks)


# ------------------------------------------------------------------------------------------------------------------ patterns
def extract_patterns(backend):
    """[(name, blocks tuple, fn-analysis Info or None, module)] from the pattern modules: tuples (str name, (str block, ...)) over catalog blocks"""
    from kyojin_core.graph.spec import CATALOG
    out = []
    for rel in BACKENDS[backend][3]:
        if not os.path.exists(os.path.join(PKG, rel)):
            continue
        m = mod(rel)
        for n in ast.walk(m.tree):
            if isinstance(n, ast.Tuple) and len(n.elts) >= 2 and isinstance(n.elts[0], ast.Constant) and isinstance(n.elts[0].value, str) \
                    and isinstance(n.elts[1], (ast.Tuple, ast.List)) and n.elts[1].elts \
                    and all(isinstance(e, ast.Constant) and isinstance(e.value, str) and e.value.rstrip("+*") in CATALOG for e in n.elts[1].elts):
                name = n.elts[0].value
                fnid = n.elts[2].id if len(n.elts) > 2 and isinstance(n.elts[2], ast.Name) else None
                alls = [f for f in ast.walk(m.tree) if isinstance(f, ast.FunctionDef)]
                fn = next((f for f in alls if fnid and f.name == fnid), None) or next((f for f in alls if f.name.strip("_") == name), None) \
                    or next((f for f in alls if name in f.name), None)
                inf = None
                if fn is not None:
                    cls0 = ast.ClassDef(name="<mod>", bases=[], keywords=[], body=[], decorator_list=[])
                    inf = analyze([(m, cls0)], (m, cls0, fn), backend)
                    if re.search(r"return None", m.seg(fn)):
                        inf.refs.append("per-node fallback (fn returns None)")
                        inf.cond = True
                out.append((name, tuple(e.value for e in n.elts[1].elts), inf, rel))
    return out


# ------------------------------------------------------------------------------------------------------------------ graph loading (headers only)
def load_graph(path):
    from kyojin_core.add import source as S, wire as W
    if os.path.isfile(path) and path.endswith(".gguf"):         # one .gguf file (or the first shard)
        kv = S._gguf_kv(path)
        fmt, cfg = "gguf", {"model_type": kv.get("general.architecture"), "format": "gguf", "raw": kv, "path": path}
    else:
        fmt = S.detect_format(path)
        cfg = S.read_config(path, fmt)
    ws = W.open_ws(S.gguf_of(path) if fmt == GGUF_FMT else path, cfg)
    try:                                                         # packs whose tensor names are not the graph's: a header-only resolver of the family (exl3 packs)
        from kyojin_core.graph.config_strict import schema
        if schema(str(cfg.get("model_type", ""))).get("builder") == "hc_hybrid" and "exl3" in dict(ws.formats()):
            from kyojin_core.weights.hc_hybrid_exl3 import HcHybridFormatProbe
            ws.fmt_probe = HcHybridFormatProbe(path, cfg=cfg.get("raw") or cfg)
    except Exception:
        pass
    names = set(ws.names()) if fmt != "gguf" else None
    try:
        from kyojin_core.graph import builders as _b
        mt = cfg["model_type"]
        if mt not in _b.known() and mt.replace("_", "") in _b.known():            # HF spelling qwen3_moe vs registry key qwen3moe
            cfg = dict(cfg, model_type=mt.replace("_", ""))
        g = W.WiredCatalog(None, names)._graph(cfg)
    except Exception as e1:                                     # a builder that reads the raw HF config (no flat-key mapping)
        from kyojin_core.graph import builders
        if fmt == GGUF_FMT:
            raise
        try:
            g = builders.build(dict(cfg["raw"], model_type=cfg["model_type"]), names)
        except Exception:
            raise e1
    return cfg, ws, g


def node_fmts(ws, n):
    """role -> stored format (from headers); '?' when the name is not a single tensor (stacked experts: the first expert is looked up)"""
    out = {}
    for role, name in n.weights.items():
        f = "?"
        pr = getattr(ws, "fmt_probe", None)
        if pr is not None:
            try:
                out[role] = pr.fmt_of(name)
                continue
            except Exception:
                pass
        stem = re.sub(r"\.weight$", "", name)
        for cand in (name, re.sub(r"\.experts\.", ".experts.0.", name, count=1), stem + ".trellis", re.sub(r"\.experts\.", ".experts.0.", stem, count=1) + ".trellis"):     # EXL3 packs: <stem>.trellis (+ suh / svh), no <stem>.weight
            try:
                f = ws.get(cand).fmt
                if cand.endswith(".trellis") and not f:
                    f = "exl3"
                break
            except Exception:
                continue
        out[role] = f
    return out


# ------------------------------------------------------------------------------------------------------------------ classification
def classify_graph(graph, backend, fmts_of=None, compiled=False, rows=None):
    """-> {phase: [(node, impl, 'FAST'|'SLOW', reason)]} for both phases. fmts_of(node) -> {role: fmt} (None = every weight dense)."""
    rows = rows or {"decode": DECODE_ROWS, "prefill": PREFILL_ROWS}
    ch_all = chain(backend)
    ch = ch_all
    pats = extract_patterns(backend)
    from kyojin_core.graph.program import compile_program
    cache = {}
    res = {"decode": [], "prefill": []}

    def block_verdict(block, phase, fm):
        R = rows[phase]
        ch = ch_all if any(is_exl3_fmt(f) for f in fm.values()) else [x for x in ch_all if x[0].rel != "backends/exl3_kernels.py" and x[1].name != "DeviceExl3Blocks"]      # the exl3 mixin only serves exl3 weights
        hit = find_method(ch, block)
        if hit is None or "backend.py" == hit[0].rel.split("/")[-1] and hit[1].name == "Backend":
            return "none", "SLOW", "no implementation in the backend chain (BlockUnsupported at run)"
        k = (block, id(hit[2]), len(ch))
        if k not in cache:
            cache[k] = analyze(ch, hit, backend)
        a = cache[k]
        impl = a.where
        route = "backends/exl3_kernels.py:Exl3Mixin." + block
        if any(is_exl3_fmt(f) for f in fm.values()) and route in a.served:     # name the route these weights take, and its kernel
            impl = route
            a.kernels.sort(key=lambda k: "exl3" not in k)
        if a.stub:
            return impl, "SLOW", "base-class stub: BlockUnsupported"
        slow = []
        for role, f in fm.items():
            if f in ("?", "") or f in DENSE_FMTS or f.lower() in DENSE_FMTS:
                continue
            if block in WEIGHTED and not fmt_has_kernel(backend, ch, f):
                slow.append("%s weight '%s' (%s): no kernel in the backend chain -> dense dequant / unsupported" % (role, f, role))
        if slow:
            return impl, "SLOW", slow[0]
        if block not in MATMUL_BLOCKS and a.kernels and all(k in ("mx.quantized_matmul", "mx.gather_qmm", "mx.gather_mm") for k in a.kernels):
            a.kernels = []                                      # a projection matmul inside a composite block is not a fused kernel for the block
        if block in MATMUL_BLOCKS and a.wobj and not a.kernels:
            a.kernels = ["weight-object %s() (quantised matmul kernel)" % a.wobj[0]]
        if a.kernels:
            if (a.refs or a.loops) and a.guard is not None and R > a.guard and not (a.prefill and phase == "prefill") \
                    and not any(re.search(r"prefill|gemm|_rows|batched", k) for k in a.kernels):
                return impl, "SLOW", "kernel only for rows <= %d; %d rows fall back to %s" % (a.guard, R, (a.loops or a.refs)[0])
            if a.syncs and phase == "decode" and a.guard is None and not a.refs:
                return impl, "SLOW", "kernel + host sync per step (%s)" % a.syncs[0]
            return impl, "FAST", "kernel %s%s" % (a.kernels[0], " (cond: shape/dtype guards)" if a.cond else "")
        if block in TRIVIAL:
            return impl, "FAST", "single native op, nothing to fuse"
        if a.loops:
            return impl, "SLOW", "per-expert python loop (%s)" % a.loops[0]
        if a.refs:
            return impl, "SLOW", "delegates to TorchRef eager (%s)" % a.refs[0]
        if a.syncs and phase == "decode":
            return impl, "SLOW", "host sync per step (%s)" % a.syncs[0]
        if compiled and getattr(_REG.get(backend), "compiles", False):
            return impl, "FAST", "generic mx ops inside the mx.compile program (--compiled)"
        if any(f not in DENSE_FMTS and f not in ("?", "") for f in fm.values()) and a.dense:
            return impl, "SLOW", "dense matmul on a quantised weight"
        return impl, "SLOW", "generic unfused op (eager multi-op, no fused kernel)"

    for phase in ("decode", "prefill"):
        R = rows[phase]
        prog = compile_program(graph, [(nm, bl, None) for nm, bl, inf, rel in pats if inf is not None and inf.kernels
                                      and not ((inf.refs or inf.loops) and inf.guard is not None and R > inf.guard)])
        span_of = {}
        for st in prog.steps:
            if hasattr(st, "nodes"):
                for n in st.nodes:
                    span_of[n.id] = st.pattern
        for n in graph.nodes:
            fm = fmts_of(n) if fmts_of else {}
            if n.id in span_of:
                res[phase].append((n, "fused pattern " + span_of[n.id], "FAST", "fused span (compile_program)"))
                continue
            impl, v, why = block_verdict(n.block, phase, fm)
            res[phase].append((n, impl, v, why))
    return res


def table(res, phases):
    lines, tot = [], {}
    for phase in phases:
        grp = collections.OrderedDict()
        for n, impl, v, why in res[phase]:
            k = (n.block, impl, v, why)
            grp[k] = grp.get(k, 0) + 1
        tot[phase] = sum(c for (b, i, v, w), c in grp.items() if v == "SLOW")
        lines.append("[%s] node kind | count | impl | FAST/SLOW | reason" % phase)
        for (b, i, v, w), c in sorted(grp.items(), key=lambda x: (x[0][2] != "SLOW", -x[1])):
            lines.append("  %-16s %5d  %-52s %-4s %s" % (b, c, i[:52], v, w))
        lines.append("  SLOW total [%s] = %d of %d nodes" % (phase, tot[phase], len(res[phase])))
    return lines, tot


def main(argv=None):
    ap = argparse.ArgumentParser(prog="kyojin-fastpath", description=__doc__.split("\n")[0])
    ap.add_argument("model_dir")
    ap.add_argument("--backend", default="mlx", choices=sorted(BACKENDS) )
    ap.add_argument("--phase", default="both", choices=["decode", "prefill", "both"])
    ap.add_argument("--compiled", action="store_true", help="mlx: count generic mx ops inside the mx.compile program as FAST")
    a = ap.parse_args(argv)
    try:
        cfg, ws, g = load_graph(a.model_dir)
    except Exception as e:
        print("kyojin-fastpath: cannot build the graph of %s: %s: %s" % (a.model_dir, type(e).__name__, str(e)[:300]))
        return 2
    res = classify_graph(g, a.backend, lambda n: node_fmts(ws, n), a.compiled)
    phases = ["decode", "prefill"] if a.phase == "both" else [a.phase]
    print("model %s type %s format %s backend %s nodes %d weight formats %s" % (a.model_dir, cfg["model_type"], cfg["format"], a.backend, len(g.nodes),
                                                                              dict(ws.formats()) if hasattr(ws, "formats") else "?"))
    lines, tot = table(res, phases)
    print("\n".join(lines))
    print("SLOW " + " ".join("%s=%d" % (p, tot[p]) for p in phases))
    return 1 if any(tot.values()) else 0


if __name__ == "__main__":
    sys.exit(main())
