#!/usr/bin/env python3
"""Op matrix (read-only, AST only, no device import): per op class x backend x regime, the implementing callables and a TIER.
Usage: op_matrix.py [--json] [--md PATH]
Entry = (op class, backend, regime, module:callable, packs that take it). Regime = phase + quant kind / key layout, so two kernels for two quant kinds are NOT duplicates;
two kernels for the same (class, backend, regime) are. The callable must exist (checked by AST); the importers column is measured (files that name the module).
Tier = EVIDENCE of an AST call-graph closure (depth <= 3, inside backends/ext/kv/weights/graph/engine/spec) from the entry callable, best of: single = reaches a portable_* / gpu_port core | shared = reaches a Triton @jit kernel or the csrc binding (cuda + rocm) | kernel = reaches mx.fast.metal_kernel or a backend-only binding | fallback = only framework ops | missing = no implementation. The evidence column names the symbol and file:line. The closure follows self/super via class bases, module aliases, and unambiguous names; it says what the callable CAN reach, not which branch runs.
Ratchets: tests/data/op_matrix_ratchet.json (duplicate groups per backend, per class; may only go down) and tests/data/op_matrix_tier_ratchet.json (fallback + missing cells per backend; may only go down)."""
import ast, functools, json, os, re, sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
PKG = os.path.join(ROOT, "kyojin_core")
B, E = "backends", "ext/mlx"
# pack families: nano = mistral-nano wide-stream hybrid, ds41 = DeepSeek-V4.1 hc/mla-dsa, glm5 = GLM-5 mla_moe, qwen35 = qwen3.5 / next (gdn + moe_gqa), ernie55, any = every pack with the class
# (cls, backend, regime, "dir/module:callable", packs)
REG = [
    ("indexer_score", "mlx", "prefill/fp16-keys", f"{E}/idx_score:score_post", "nano,ds41"),
    ("indexer_score", "mlx", "prefill/fp16-keys/nax-fused", f"{E}/pf_idx_scores:fscore", "ds41"),
    ("indexer_score", "mlx", "prefill/fp16-keys/kpool", f"{E}/idx_scores16:scores", "ds41,glm5"),
    ("indexer_score", "mlx", "decode/fp16-keys", f"{E}/idx_score:score_rows", "nano,ds41,glm5"),
    ("indexer_score", "mlx", "decode/codes-keys", f"{E}/idx_score:score_rows", "ds41"),
    ("token_topk", "mlx", "prefill", f"{E}/idx_topk:topk", "nano,ds41,glm5"),
    ("token_topk", "mlx", "decode", f"{E}/idx_topk:topk", "nano,ds41,glm5"),
    ("sparse_attn", "mlx", "decode", f"{E}/sparse_attn:attend", "nano,ds41,glm5"),
    ("sparse_attn", "mlx", "prefill", f"{E}/sparse_attn:latent_attention", "nano,glm5"),
    ("moe_gather", "mlx", "any/packed", f"{B}/mlx_moe_experts:TileRows", "any,nano"),
    ("moe_gather", "mlx", "decode/exl3-stack", f"{E}/exl3_moe_experts:stack_experts", "qwen35"),
    ("moe_gather", "mlx", "decode/foreign-4bit", f"{E}/foreign_linear:SwitchRows", "qwen35"),
    ("gated_delta", "mlx", "prefill", f"{E}/gdn_pf:pre", "qwen35"),
    ("gated_delta", "mlx", "decode", f"{B}/mlx_gqa_gdn:GqaGdnBlocks.gdn", "qwen35,nano"),
    ("gated_delta", "mlx", "decode-sessions", f"{B}/mlx_gqa_gdn:GqaGdnBlocks.gdn_batch", "qwen35,nano"),
    ("norm_elementwise", "mlx", "any/rmsnorm", f"{B}/mlx:MLXBackend.rmsnorm", "any"),
    ("norm_elementwise", "mlx", "any/hc_residual", "graph/glue_ops:hc_residual", "any"),
    ("norm_elementwise", "mlx", "any/hc_collapse", f"{B}/mlx_hc_streams:MlxHcStreams.hc_collapse", "any"),
    ("norm_elementwise", "mlx", "any/hc_gates", f"{B}/mlx_mhc_fused:_MetalOps.launch", "ds41"),
    ("dense_linear", "mlx", "any/generic", f"{B}/mlx:MLXBackend.linear", "any"),
    ("dense_linear", "mlx", "decode/fp16", f"{E}/gemv16:gemv", "any"),
    ("dense_linear", "mlx", "decode/bf16-11bit", f"{E}/gemv_bx:gemv", "any"),
    ("dense_linear", "mlx", "decode/bf16-8bit", f"{E}/gemv_b8:gemv", "any"),
    ("dense_linear", "mlx", "rows/bf16-11bit", f"{E}/gemv_bx_rows:gemv", "any"),
    ("dense_linear", "mlx", "rows/16bit-nax", f"{E}/dense_rows:product", "any"),
    ("dense_linear", "mlx", "rows/4bit-block-nax", f"{E}/dense_rows:fp4_product", "any"),
    ("dense_linear", "mlx", "decode/fp32", f"{E}/gemv_rows32:gemv_rows", "ernie55"),
    ("dense_linear", "mlx", "decode/onebyte", f"{E}/gemv8sk:gemv", "any"),
    ("dense_linear", "mlx", "decode/group-fp32acc", f"{B}/mlx_gemv32:group_gemv_f32acc", "ernie55"),
    ("lm_head", "mlx", "any/generic", f"{B}/mlx:MLXBackend.lm_head", "any"),
]
# cuda / rocm rows: the callable is the one the backend class resolves to (defining module:class.method).
# "-" = the backend has no implementation for that (class, regime): tier missing, not an error.
C, R = f"{B}/cuda/backend", f"{B}/torch_rocm"
REG_BE = [
    ("norm_elementwise", "cuda", "any/rmsnorm", f"{C}:CudaBackend.rmsnorm", "any"),
    ("norm_elementwise", "rocm", "any/rmsnorm", f"{B}/torch_fuse:TorchFuse.rmsnorm", "any"),
    ("dense_linear", "cuda", "any/generic", f"{C}:CudaBackend.linear", "any"),
    ("dense_linear", "rocm", "any/generic", f"{R}:TorchRocmBackend.linear", "any"),
    ("dense_linear", "rocm", "decode/bf16-8bit", f"{B}/block_exp_triton:gemv", "any"),
    ("dense_mlp", "cuda", "any/generic", f"{C}:CudaBackend.dense_mlp", "any"),
    ("dense_mlp", "rocm", "any/generic", f"{B}/torch_fastops:TorchFastOps._mlp_act", "any"),
    ("lm_head", "cuda", "any/generic", f"{C}:CudaBackend.lm_head", "any"),
    ("lm_head", "rocm", "any/generic", f"{R}:TorchRocmBackend.lm_head", "any"),
    ("moe_route", "cuda", "any/generic", f"{C}:CudaBackend.moe_route", "any"),
    ("moe_route", "rocm", "any/generic", f"{R}:TorchRocmBackend.moe_route", "any"),
    ("moe_gather", "cuda", "any/packed", f"{C}:CudaBackend.moe_experts", "any"),
    ("moe_gather", "rocm", "any/packed", f"{R}:TorchRocmBackend.moe_experts", "any"),
    ("gated_delta", "cuda", "decode", f"{C}:CudaBackend.gdn", "qwen35,nano"),
    ("gated_delta", "rocm", "decode", f"{B}/torch_ref:TorchRef.gdn", "qwen35,nano"),
    ("gated_delta", "cuda", "decode-sessions", f"{C}:CudaBackend.gdn_batch", "qwen35,nano"),
    ("gated_delta", "rocm", "decode-sessions", f"{B}/torch_ref:TorchRef.gdn_batch", "qwen35,nano"),
    ("window_attention", "cuda", "any/relbias-window", f"{B}/torch_kernels:DeviceKernels.attention_relbias_window", "nano,glm5"),
    ("window_attention", "rocm", "any/gqa-bias-sink", f"{R}:TorchRocmBackend.attn_gqa_bias_sink", "nano,glm5"),
    ("token_topk", "cuda", "prefill", f"{B}/torch_tokidx:GrowKeys.stream", "nano,ds41,glm5"),
    ("token_topk", "rocm", "prefill", f"{R}:TorchRocmBackend.token_indexer_batch", "nano,ds41,glm5"),
    ("indexer_score", "cuda", "prefill/fp16-keys", f"{B}/torch_ref:TorchRef.qsa_indexer", "nano,ds41"),
    ("indexer_score", "rocm", "prefill/fp16-keys", f"{B}/torch_ref:TorchRef.qsa_indexer", "nano,ds41"),
    ("sparse_attn", "cuda", "prefill", f"{B}/torch_graph_ops:TorchOps.key_rows", "nano,ds41,glm5"),
    ("sparse_attn", "rocm", "decode", f"{B}/rocm/kernels/mla_dec_wmma:sparse_decode", "nano,ds41,glm5"),
    ("sparse_attn", "cuda", "decode", f"{B}/torch_graph_ops:TorchOps.key_rows", "nano,ds41,glm5"),
    ("window_attention", "mlx", "any/gqa", f"{B}/mlx_gqa_gdn:GqaGdnBlocks.attn_gqa", "nano,glm5"),
    ("dense_attention", "mlx", "any/gqa", f"{B}/mlx_gqa_gdn:GqaGdnBlocks.attn_gqa", "any"),
    ("dense_attention", "cuda", "any/gqa", f"{C}:CudaBackend.attn_gqa", "any"),
    ("dense_attention", "rocm", "any/gqa", f"{R}:TorchRocmBackend.attn_gqa", "any"),
    ("kda", "mlx", "any", f"{B}/mlx_kda:MlxKdaBlocks.kda", "any"),
    ("kda", "cuda", "any", f"{B}/torch_ref:TorchRef.kda", "any"),
    ("kda", "rocm", "any", f"{B}/torch_ref:TorchRef.kda", "any"),
    ("fp4_dequant", "cuda", "any", f"{B}/gguf_nvfp4_moe:dequant_gguf_nvfp4_experts", "any"),
    ("moe_prefill_gemm", "cuda", "prefill", "graph/exl3_experts:grouped_situ", "any"),
    ("moe_prefill_gemm", "rocm", "prefill", f"{B}/fq_moe_prefill:kq_kernels", "any"),
    ("moe_prefill_gemm", "cuda", "prefill/fp4", f"{B}/gguf_nvfp4_moe:moe_prefill_gguf", "any"),
    ("moe_prefill_gemm", "mlx", "prefill", f"{B}/mlx_moe_experts:MlxPacked.grouped", "any"),
    ("rope", "cuda", "any/heads", f"{B}/torch_ref:TorchRef.rope_launch", "any"),
    ("rope", "rocm", "any/heads", f"{B}/torch_ref:TorchRef.rope_launch", "any"),
    ("kv_write", "mlx", "any/tq", f"{B}/mlx:MLXBackend.kv_tq_write", "any"),
    ("kv_write", "cuda", "any/tq", f"{B}/torch_kv/tq_attn:write", "any"),
    ("kv_write", "rocm", "any/tq", f"{B}/torch_tq:TorchTq.kv_tq_write", "any"),
]
FLAG_RANK = {"ds41": 0, "nano": 1, "glm5": 2, "qwen35": 3, "ernie55": 4, "any": 5}
_ast = {}
_src = {}


# ---- evidence tiers: AST call-graph closure (depth <= DEPTH) from the entry callable, inside kyojin_core/backends + kyojin_core/ext (+ kv, weights, graph helpers they call)
DEPTH = 3
RANK = {"fallback": 0, "kernel": 1, "shared": 2, "single": 3}
_IDX = None


@functools.lru_cache(None)
def _walk(node):
    """ast.walk, kept: the closures of the cells cross the same bodies again and again"""
    return tuple(ast.walk(node))


_ALIAS: dict = {}          # (rel, "Cls.name") -> (rel, func): class attributes `name = module.func`


def _aliases(rel, cls, qn, al):
    """class attributes bound to a module function (`a = mod.f`, `a, b = mod.f, mod.g`): record them, return their names"""
    out = set()
    for n in cls.body:
        if not isinstance(n, ast.Assign):
            continue
        for t, v in ((t, n.value) for t in n.targets):
            for name, val in (zip(t.elts, v.elts) if isinstance(t, ast.Tuple) and isinstance(v, ast.Tuple) else [(t, v)]):
                if not (isinstance(name, ast.Name) and isinstance(val, ast.Attribute) and isinstance(val.value, ast.Name) and val.value.id in al):
                    continue
                base, orig = al[val.value.id]
                dotted = f"{base}.{orig}" if base and orig else orig or base
                target = dotted.split(".", 1)[1].replace(".", "/") if dotted.startswith("kyojin_core.") else os.path.join(os.path.dirname(rel), dotted.split(".")[-1])
                if not os.path.exists(os.path.join(PKG, target + ".py")):      # `from ..graph import rec_rows`: the module is package-relative, not a sibling
                    target = dotted.replace(".", "/")
                p = os.path.join(PKG, target + ".py")
                if not os.path.exists(p):
                    continue
                for f in ast.parse(open(p, errors="ignore").read()).body:
                    if (isinstance(f, ast.FunctionDef) and f.name == val.attr) or (isinstance(f, ast.Assign) and _factory(f.value)
                            and any(getattr(x, "id", None) == val.attr for x in f.targets)):
                        _ALIAS[(rel, qn + name.id)] = (target, val.attr)
                        out.add(name.id)
    return out


def _factory(value) -> bool:
    return isinstance(value, ast.Call) and getattr(value.func, "id", "") in ("head_entry", "route_entry") and bool(value.args)


def _port_of(rel, value):
    """`head_entry(Port)` / `route_entry(Port)` (graph/logits_op block factories) -> (rel, Port): the block runs that port class"""
    if not _factory(value):
        return None
    path = os.path.join(PKG, rel + ".py")
    _ast.get(path) or _ast.setdefault(path, ast.parse(open(path, errors="ignore").read()))
    return _class_of(rel, value.args[0])


def _forwarder(node):
    """a body that only hands its own arguments on (imports + `return call(..)`): a layer of naming, not of work, so it costs no depth"""
    body = [n for n in node.body if not isinstance(n, (ast.Import, ast.ImportFrom)) and not (isinstance(n, ast.Expr) and isinstance(n.value, ast.Constant))]
    if len(body) != 1 or not isinstance(body[0], ast.Return) or not isinstance(body[0].value, ast.Call):
        return False
    call = body[0].value
    return all(isinstance(getattr(a, "value", a), ast.Name) for a in [*call.args, *(k.value for k in call.keywords)])


def _unfactory(hit):
    """an alias of a module-level `name = head_entry(Port)` -> the port; any other alias unchanged"""
    rel, name = hit
    tree = _ast.get(os.path.join(PKG, rel + ".py"))
    for n in tree.body if tree else []:
        if isinstance(n, ast.Assign) and any(getattr(t, "id", None) == name for t in n.targets):
            return _port_of(rel, n.value) or hit
    return hit


def _injected(rel, cls, body, funcs):
    """what a neutral body reaches through its backend handle when class `cls` is injected: the primitives it names as `be.X`, a method of the
    class or a kit class bound to it (`X = staticmethod(Kit)`)"""
    used = {n.attr for n in _walk(body) if isinstance(n, ast.Attribute) and isinstance(n.value, ast.Name) and body.args.args and n.value.id == body.args.args[0].arg}
    tree = _ast[os.path.join(PKG, rel + ".py")]
    kits = set()
    for c in tree.body:
        if isinstance(c, ast.ClassDef) and c.name == cls:
            for n in c.body:
                if isinstance(n, ast.Assign) and isinstance(n.value, ast.Call) and getattr(n.value.func, "id", "") == "staticmethod" \
                        and any(isinstance(t, ast.Name) and t.id in used for t in n.targets) and isinstance(n.value.args[0], ast.Name):
                    kits.add(n.value.args[0].id)
    own = [f for fs in funcs.values() for f in fs if f[0] == rel and (f[1].split(".")[0] in kits or f[1] in {f"{cls}.{u}" for u in used})]
    inherited = {_resolve(rel, f"{cls}.{u}") for u in used}                          # or one it gets from a base class
    return own + [f for fs in funcs.values() for f in fs if (f[0], f[1]) in inherited and f not in own]


def _module_rel(rel, dotted):
    """a module imported by `rel` -> its path under kyojin_core (no suffix), else None"""
    if dotted.startswith("kyojin_core."):
        out = dotted.split(".", 1)[1].replace(".", "/")
    else:
        out = os.path.normpath(os.path.join(os.path.dirname(rel), dotted.replace(".", "/")))
    return out if os.path.exists(os.path.join(PKG, out + ".py")) else None


def _class_of(rel, expr):
    """a class named `expr` in module `rel` (a base, a constructor) -> (rel, name), else None"""
    imports = _index()[1].get(rel, {})
    if isinstance(expr, ast.Name):
        if any(isinstance(c, ast.ClassDef) and c.name == expr.id for c in _ast[os.path.join(PKG, rel + ".py")].body):
            return rel, expr.id
        base, orig = imports.get(expr.id, ("", None))
        target = _module_rel(rel, base) if orig and base else None
        return (target, orig) if target else None
    if isinstance(expr, ast.Attribute) and isinstance(expr.value, ast.Name) and expr.value.id in imports:
        base, orig = imports[expr.value.id]
        target = _module_rel(rel, f"{base}.{orig}" if base and orig else orig or base)
        return (target, expr.attr) if target else None
    return None


def _held(owners, attr, method, depth=0):
    """`self.<attr>.<method>` where one of the `owners` classes assigns `self.<attr> = Cls(...)` -> (rel, qualname) or None"""
    for r, c in owners:
        own = next((x for x in _ast[os.path.join(PKG, r + ".py")].body if isinstance(x, ast.ClassDef) and x.name == c), None)
        for s in _walk(own) if own else ():
            if isinstance(s, ast.Assign) and isinstance(s.value, ast.Call) and any(isinstance(x, ast.Attribute) and x.attr == attr for x in s.targets):
                k = _class_of(r, s.value.func)
                return _resolve(k[0], f"{k[1]}.{method}", depth + 1) if k else None
    return None


def _resolve(rel, qn, depth=0, leaf=None):
    """`Class.name` as Python would find it: own def, module-function alias, a name of the class-body `STACKED` (the op stack object `self.fast`), then the bases -> (rel, qualname) or None"""
    _index()
    path = os.path.join(PKG, rel + ".py")
    if depth > 8 or not os.path.exists(path):
        return None
    tree = _ast.get(path) or _ast.setdefault(path, ast.parse(open(path, errors="ignore").read()))      # also modules outside the indexed folders
    if "." not in qn:
        return (rel, qn) if any(getattr(n, "name", None) == qn for n in tree.body) else None
    cname, name = qn.split(".", 1)
    leaf = leaf or (rel, cname)                                             # the class looked up: `self` of an inherited delegate
    cls = next((c for c in tree.body if isinstance(c, ast.ClassDef) and c.name == cname), None)
    if cls is None:
        return None
    if any(isinstance(n, (ast.FunctionDef, ast.ClassDef)) and n.name == name for n in cls.body):
        return rel, qn
    if (rel, qn) in _ALIAS:
        return _unfactory(_ALIAS[(rel, qn)])
    for n in cls.body:
        if not isinstance(n, ast.Assign):
            continue
        if any(getattr(t, "id", None) == name for t in n.targets) and _port_of(rel, n.value):
            return _port_of(rel, n.value)
        if any(getattr(t, "id", None) == "STACKED" for t in n.targets) and name in {getattr(e, "value", None) for e in n.value.elts}:
            return _held([leaf, (rel, cname)], "fast", name, depth)
    for base in cls.bases:
        k = _class_of(rel, base)
        hit = _resolve(k[0], f"{k[1]}.{name}", depth + 1, leaf) if k else None
        if hit:
            return hit
    return None


def _behind(concrete, op):
    """`_ref_call("op", ..)` on a device backend: the op of the reference object it holds, else of the chain after the class named in its super()"""
    if concrete is None:
        return None
    at = _held([concrete], "ref", op)
    hook = _resolve(concrete[0], f"{concrete[1]}._ref_call")
    if at or not hook:
        return at
    body = next(c[2] for c in _index()[0]["_ref_call"] if (c[0], c[1]) == hook)
    after = next((n.args[0].id for n in _walk(body) if isinstance(n, ast.Call) and getattr(n.func, "id", "") == "super" and n.args), None)
    return _resolve(hook[0], f"{after}.{op}") if after else None


def _ancestors(rel, cname, depth=0):
    """(rel, class) of `cname` and of every base it inherits from"""
    _index()
    out = {(rel, cname)}
    tree = _ast.get(os.path.join(PKG, rel + ".py"))
    cls = next((c for c in tree.body if isinstance(c, ast.ClassDef) and c.name == cname), None) if tree else None
    for base in cls.bases if cls and depth <= 8 else []:
        k = _class_of(rel, base)
        if k:
            out |= _ancestors(k[0], k[1], depth + 1)
    return out


def _bound_class(rel, cname, attr, depth=0):
    """the class behind a class attribute `attr = Cls` of `cname` or of a base -> (rel, name), else None"""
    tree = _ast.get(os.path.join(PKG, rel + ".py"))
    cls = next((c for c in tree.body if isinstance(c, ast.ClassDef) and c.name == cname), None) if tree else None
    if cls is None or depth > 8:
        return None
    for n in cls.body:
        if isinstance(n, ast.FunctionDef) and n.name == attr:
            return None
        if not isinstance(n, ast.Assign):
            continue
        for t in n.targets:
            for key, val in (zip(t.elts, n.value.elts) if isinstance(t, ast.Tuple) and isinstance(n.value, ast.Tuple) else [(t, n.value)]):
                if getattr(key, "id", None) == attr:
                    return _class_of(rel, val)
    for base in cls.bases:
        k = _class_of(rel, base)
        hit = _bound_class(k[0], k[1], attr, depth + 1) if k else None
        if hit:
            return hit
    return None


def _methods(k, funcs):
    """every method class `k` defines or inherits"""
    mro = _ancestors(*k) if k else set()
    return [c for fs in funcs.values() for c in fs if (c[0], c[1].rsplit(".", 1)[0]) in mro]


def _family(rel):
    b = os.path.basename(rel)
    if "/ext/mlx/" in "/" + rel or b.startswith("mlx"):
        return "mlx"
    return "gpu"


def _index():
    # name -> [(relpath, qualname, node)], per-file import aliases, jit kernel names
    global _IDX
    if _IDX:
        return _IDX
    funcs, imports, jit = {}, {}, set()
    classes = {}
    for top in ("backends", "ext", "kv", "weights", "graph", "engine", "spec"):
        for d, _, fs in os.walk(os.path.join(PKG, top)):
            for f in fs:
                if not f.endswith(".py"):
                    continue
                fp = os.path.join(d, f)
                rel = os.path.relpath(fp, PKG)[:-3]
                try:
                    t = _ast.setdefault(fp, ast.parse(open(fp, errors="ignore").read()))
                except SyntaxError:
                    continue
                _src.setdefault(fp, open(fp, errors="ignore").read())
                al = imports.setdefault(rel, {})
                for n in _walk(t):
                    if isinstance(n, ast.ImportFrom):
                        for x in n.names:
                            al[x.asname or x.name] = (n.module or "", x.name)
                    elif isinstance(n, ast.Import):
                        for x in n.names:
                            al[x.asname or x.name.split(".")[0]] = (x.name, None)

                def walk(body, q):
                    for n in body:
                        if isinstance(n, (ast.FunctionDef, ast.AsyncFunctionDef)):
                            qn = q + n.name
                            funcs.setdefault(n.name, []).append((rel, qn, n))
                            if any("jit" in ast.dump(dc) for dc in n.decorator_list):
                                jit.add(n.name)
                            walk(n.body, qn + ".")
                        elif isinstance(n, ast.ClassDef):
                            meths = {m.name for m in n.body if isinstance(m, (ast.FunctionDef, ast.AsyncFunctionDef))} | _aliases(rel, n, q + n.name + ".", al)
                            classes.setdefault(n.name, []).append((rel, [b.id if isinstance(b, ast.Name) else getattr(b, "attr", "") for b in n.bases], meths))
                            walk(n.body, q + n.name + ".")
                walk(t.body, "")
    _IDX = (funcs, imports, jit, classes)
    return _IDX


def _own_evidence(rel, qn, node, jit):
    # evidence found in THIS function body (nested defs included): list of (tier, symbol, line)
    out = []
    for n in _walk(node):
        sym = None
        if isinstance(n, ast.Call):
            f = n.func
            if isinstance(f, ast.Subscript):
                nm = f.value.id if isinstance(f.value, ast.Name) else getattr(f.value, "attr", "")
                if nm in jit:
                    out.append(("shared", f"triton:{nm}", n.lineno))
            nm = f.id if isinstance(f, ast.Name) else getattr(f, "attr", "")
            if "portable_" in nm or "gpu_port" in nm:
                out.append(("single", nm, n.lineno))
            elif nm in ("load_ext", "get_ext") or nm == "kyojin_ext":
                out.append(("shared", "csrc:" + nm, n.lineno))
            elif nm in ("metal_kernel", "_kern"):
                out.append(("kernel", "mx.fast.metal_kernel", n.lineno))
            elif nm in ("load_inline", "load", "CDLL") and ("cpp_extension" in ast.dump(f) or "ctypes" in ast.dump(f)):
                out.append(("kernel", nm, n.lineno))
        elif isinstance(n, (ast.ImportFrom, ast.Import)):
            names = [x.name for x in n.names] + [getattr(n, "module", "") or ""]
            for nm in names:
                if nm.endswith("portable_glue") or nm.endswith("gpu_port_glue"):
                    out.append(("single", nm, n.lineno))
                elif nm.endswith("cuda_drv"):
                    out.append(("kernel", nm, n.lineno))
    return out


def _mro(cname, fam, classes, depth=0):
    out = []
    for rel, bases, meths in classes.get(cname, []):
        if _family(rel) != fam and "portable" not in rel:
            continue
        out.append((cname, rel, meths))
        if depth < 6:
            for b in bases:
                out += _mro(b, fam, classes, depth + 1)
        break
    return out


def _km_module(n):
    """`be.km("q4mma")`: the MLX backends' kernel loader for ext/mlx/q4mma, else None"""
    if isinstance(n, ast.Call) and getattr(n.func, "attr", getattr(n.func, "id", "")) in ("km", "_km") and n.args \
            and isinstance(n.args[0], ast.Constant) and isinstance(n.args[0].value, str):
        return "ext/mlx/" + n.args[0].value
    return None


def _tabled(rel, node, funcs, imports):
    """functions listed in a module-level dispatch table (`T = {key: ((rows, mod.kernel), ...)}`) that `node` names"""
    used = {n.id for n in _walk(node) if isinstance(n, ast.Name)}
    out = []
    for a in _ast[os.path.join(PKG, rel + ".py")].body:
        if not (isinstance(a, ast.Assign) and isinstance(a.value, ast.Dict) and any(getattr(t, "id", None) in used for t in a.targets)):
            continue
        for v in (x for val in a.value.values for x in _walk(val)):
            if isinstance(v, ast.Attribute) and isinstance(v.value, ast.Name) and v.value.id in imports.get(rel, {}):
                base, orig = imports[rel][v.value.id]
                target = _module_rel(rel, f"{base}.{orig}" if base and orig else orig or base)
                out += [c for c in funcs.get(v.attr, []) if c[0] == target and c[1] == v.attr]
            elif isinstance(v, ast.Name):
                out += [c for c in funcs.get(v.id, []) if c[0] == rel and c[1] == v.id]
    return out


def _port_methods(rel, call, funcs):
    """`DD.Port(self, ..).run(..)`: a graph/logits_op port built on the backend handle; every step it defines or inherits is reachable"""
    if not (call.args and isinstance(call.args[0], ast.Name) and call.args[0].id in ("self", "be")):
        return []
    k = _class_of(rel, call.func)
    mro = _ancestors(*k) if k else set()
    if ("graph/logits_op", "LogitsOp") not in mro:
        return []
    return [c for fs in funcs.values() for c in fs if (c[0], c[1].rsplit(".", 1)[0]) in mro]


def _callees(rel, qn, node, fam, funcs, imports, classes, concrete=None):
    parts = qn.split(".")
    cname = parts[0] if len(parts) > 1 and parts[0] in classes else ""
    seen = _tabled(rel, node, funcs, imports)
    loaded = {t.id: _km_module(n.value) for n in _walk(node) if isinstance(n, ast.Assign) and _km_module(n.value) for t in n.targets if isinstance(t, ast.Name)}
    for n in _walk(node):
        if concrete and isinstance(n, ast.Attribute) and isinstance(n.value, ast.Name) and n.value.id in ("self", "be"):
            seen += _methods(_bound_class(*concrete, n.attr), funcs)                  # `be.gqa_static_kern(..)`: the kernel set the class binds
        if not isinstance(n, ast.Call):
            continue
        f = n.func
        for a in n.args:                                                              # a kit class handed to a neutral body
            if isinstance(a, ast.Name) and any(r == rel for r, _, _ in classes.get(a.id, [])):
                seen += _methods((rel, a.id), funcs)
        nm = f.id if isinstance(f, ast.Name) else f.attr if isinstance(f, ast.Attribute) else None
        for kit in (a.id for a in n.args if isinstance(a, ast.Name)):                        # a kit class of this module handed over unbuilt
            if any(r == rel for r, _, _ in classes.get(kit, [])):
                seen += [c for ms in funcs.values() for c in ms if c[0] == rel and c[1].startswith(kit + ".")]
        seen += _port_methods(rel, n, funcs)
        if nm == "_ref_call":
            op = n.args[0].value if n.args and isinstance(n.args[0], ast.Constant) else None
            at = _behind(concrete, op) if op else None
            seen += [c for c in funcs.get(at[1].split(".")[-1], []) if (c[0], c[1]) == at] if at else []
            continue
        if isinstance(f, ast.Attribute):
            km = _km_module(f.value) or (loaded.get(f.value.id) if isinstance(f.value, ast.Name) else None)
            if km:
                seen += [c for c in funcs.get(nm, []) if c[0] == km and c[1] == nm]
                continue
        if isinstance(f, ast.Name) and any(r == rel for r, _, _ in classes.get(nm, [])):     # a primitive kit handed to a neutral body: its methods are reachable
            seen += [c for ms in funcs.values() for c in ms if c[0] == rel and c[1].startswith(nm + ".")]
            continue
        if not nm or (nm not in funcs and not any(k[1].endswith("." + nm) for k in _ALIAS)):
            continue
        cand = [c for c in funcs.get(nm, []) if (_family(c[0]) == fam or "portable" in c[0]) and (c[0], c[1]) != (rel, qn)]
        if isinstance(f, ast.Attribute) and isinstance(f.value, ast.Name) and f.value.id == "o":     # `o.x()`: the backend's op table, not the neutral base
            table = [c for c in cand if c[0].endswith("_graph_ops") and "." in c[1]]
            if table:
                seen += table
                continue
        if isinstance(f, ast.Attribute) and cname:
            v = f.value
            if isinstance(v, ast.Attribute) and isinstance(v.value, ast.Name) and v.value.id == "self":     # self.fast.x(): the held class, not a name guess
                at = _held([concrete or (rel, cname), (rel, cname)], v.attr, nm)
                if at:
                    seen += [c for c in funcs.get(at[1].split(".")[-1], []) if (c[0], c[1]) == at]
                    continue
            if isinstance(v, ast.Name) and v.id == "self" and concrete and (rel, cname) in _ancestors(*concrete):
                at = _resolve(concrete[0], f"{concrete[1]}.{nm}")        # inherited template method: self is the registered class
                if at:
                    seen += [c for c in funcs.get(at[1].split(".")[-1], []) if (c[0], c[1]) == at]
                    continue
            if isinstance(v, ast.Name) and v.id == "self" or (isinstance(v, ast.Call) and isinstance(v.func, ast.Name) and v.func.id == "super"):
                sup = isinstance(v, ast.Call)
                chain = _mro(cname, fam, classes)[1 if sup else 0:]
                hit = next(((cn, r) for cn, r, m in chain if nm in m), None)
                if hit:
                    at = _ALIAS.get((hit[1], hit[0] + "." + nm), (hit[1], hit[0] + "." + nm))
                    seen += [c for c in funcs.get(at[1].split(".")[-1], []) if (c[0], c[1]) == at]
                    continue
        if isinstance(f, ast.Attribute) and isinstance(f.value, ast.Name) and f.value.id in imports.get(rel, {}):
            mod = imports[rel][f.value.id]
            tail = (mod[1] or mod[0]).split(".")[-1]
            hit = [c for c in cand if c[0].rsplit("/", 1)[-1] == tail and "." not in c[1]]
            if hit:
                seen += hit
                continue
        if isinstance(f, ast.Name) and nm in imports.get(rel, {}):
            tail = imports[rel][nm][0].split(".")[-1]
            hit = [c for c in cand if c[0].rsplit("/", 1)[-1] == tail]
            cand = hit or cand
        d = rel.rsplit("/", 1)[0]
        for near in (lambda c: c[0] == rel, lambda c: c[0].rsplit("/", 1)[0] == d):
            hit = [c for c in cand if near(c)]
            if hit:
                cand = hit
                break
        if len(cand) > 6:
            continue  # ambiguous name: do not guess
        seen += cand
    return seen


def closure(mod, name, backend):
    # -> (tier, evidence "symbol file:line") ; tier = best evidence reached within DEPTH calls
    funcs, imports, jit, classes = _index()
    fam = "mlx" if backend == "mlx" else "gpu"
    at = _resolve(mod, name) or (mod, name)
    start = [c for c in funcs.get(at[1].split(".")[-1], []) if (c[0], c[1]) == at]
    port = any(isinstance(n, ast.ClassDef) and n.name == at[1] for n in _ast[os.path.join(PKG, at[0] + ".py")].body)
    if port:                                                    # a block factory: every step the port defines or inherits
        mro = _ancestors(*at)
        start = [c for fs in funcs.values() for c in fs if (c[0], c[1].rsplit(".", 1)[0]) in mro]
    elif at != (mod, name):                                     # an aliased neutral body runs with this class as its handle
        for _, _, body in list(start):
            start = start + _injected(mod, name.split(".")[0], body, funcs)
    concrete = (mod, name.split(".")[0]) if "." in name else None
    best, ev = "fallback", ""
    seen, front = set(), start
    for depth in range(DEPTH + 1):
        nxt = []
        for rel, qn, node in front:
            if (rel, qn) in seen:
                continue
            seen.add((rel, qn))
            for t, sym, ln in _own_evidence(rel, qn, node, jit):
                if RANK[t] > RANK[best]:
                    best, ev = t, f"{sym} {rel}.py:{ln}"
            found = _callees(rel, qn, node, fam, funcs, imports, classes, concrete)
            (front if _forwarder(node) else nxt).extend(found)    # `front` grows while iterated: same depth
        front = nxt
    return best, ev


def tier(mod, name="", backend="gpu"):
    p = os.path.join(PKG, mod + ".py")
    if not os.path.exists(p):
        return "missing", ""
    return closure(mod, name, backend)


def exists(mod, name):
    if not os.path.exists(os.path.join(PKG, mod + ".py")):
        return False
    return _resolve(mod, name) is not None


@functools.lru_cache(None)
def _words():
    """[(module name, every word of its source)], one read of the package"""
    return [(f[:-3], frozenset(re.findall(r"\w+", open(os.path.join(d, f), errors="ignore").read()))) for d, _, fs in os.walk(PKG) for f in fs if f.endswith(".py")]


def importers(mod):
    stem = os.path.basename(mod)
    return sorted({f for f, words in _words() if f != stem and stem in words})


def build():
    rows, missing = [], []
    for cls, be, reg, ref, packs in REG + REG_BE:
        if ref == "-":  # explicit: this backend has no callable for the cell
            rows.append(dict(cls=cls, backend=be, regime=reg, impl="-", packs=packs.split(","), exists=False, importers=0, tier="missing", evidence="", single=False))
            continue
        mod, name = ref.split(":")
        ok = exists(mod, name)
        if not ok:
            missing.append(ref)
        rows.append(dict(cls=cls, backend=be, regime=reg, impl=ref, packs=packs.split(","), exists=ok,
                         importers=len(importers(mod)) if ok else 0, **dict(zip(("tier", "evidence"), tier(mod, name, be) if ok else ("missing", ""))),
                         single=False))
        rows[-1]["single"] = rows[-1]["tier"] == "single"
    groups = {}
    for r in rows:
        groups.setdefault((r["cls"], r["backend"], r["regime"]), []).append(r)
    dups = {k: v for k, v in groups.items() if len(v) > 1}
    by_be, by_cls = {}, {}
    for (cls, be, reg) in dups:
        by_be[be] = by_be.get(be, 0) + 1
        by_cls[f"{be}:{cls}"] = by_cls.get(f"{be}:{cls}", 0) + 1
    return rows, groups, dups, by_be, by_cls, missing


def tiers(rows):
    # per backend: cells per tier; the tier ratchet tracks fallback + missing only (may only go down)
    out = {}
    for r in rows:
        d = out.setdefault(r["backend"], {})
        d[r["tier"]] = d.get(r["tier"], 0) + 1
    return out


def twins(rows):
    # op classes with a mlx kernel AND a cuda/rocm kernel for the same math: candidates for one gpu_port.h core. LOC = lines of the evidence files.
    def loc(rs):
        fs = {r["evidence"].rsplit(" ", 1)[-1].rsplit(":", 1)[0] for r in rs if r["evidence"]}
        return sum(len(open(os.path.join(PKG, f), errors="ignore").read().splitlines()) for f in fs if os.path.exists(os.path.join(PKG, f))), sorted(fs)
    out = []
    for cls in sorted({r["cls"] for r in rows}):
        m = [r for r in rows if r["cls"] == cls and r["backend"] == "mlx" and r["tier"] == "kernel"]
        g = [r for r in rows if r["cls"] == cls and r["backend"] != "mlx" and r["tier"] in ("shared", "kernel", "single")]
        if m and g and not all(r["tier"] == "single" for r in m + g):
            lm, fm = loc(m)
            lg, fg = loc(g)
            out.append(dict(cls=cls, loc=lm + lg, mlx_loc=lm, gpu_loc=lg, mlx_files=fm, gpu_files=fg))
    return sorted(out, key=lambda d: -d["loc"])


def md(rows, groups, dups, by_be, by_cls):
    t = tiers(rows)
    n_single = sum(1 for r in rows if r["single"])
    one = sorted({(r["cls"], r["backend"], r["regime"], r["packs"][0]) for r in rows if len(r["packs"]) == 1 and r["packs"][0] != "any"})
    o = ["# OP_MATRIX (generated by tools/op_matrix.py; AST-checked, one row per implementation)", "",
         "Tier per cell (heuristic, by defining module): kernel = backend-specific kernel; shared = Triton source used by cuda and rocm; fallback = framework ops only; missing = no implementation.", "",
         "Counts per backend: " + "; ".join(f"{be} {dict(sorted(v.items()))}" for be, v in sorted(t.items())), "",
         f"Duplicate groups (same op class + backend + regime, more than one implementation): {dict(by_be)}; per class {dict(by_cls)}", "",
         f"SINGLE-SOURCE cells (callable is a gpu_port.h core): {n_single} of {len(rows)} rows; ratchet may only go up.", "",
         "| op class | backend | regime | impl | packs | tier | evidence | importers | dup |", "|---|---|---|---|---|---|---|---|"]
    for r in rows:
        d = "DUP x%d" % len(groups[(r["cls"], r["backend"], r["regime"])]) if (r["cls"], r["backend"], r["regime"]) in dups else ""
        o.append(f"| {r['cls']} | {r['backend']} | {r['regime']} | {r['impl']}{'' if r['exists'] or r['impl'] == '-' else ' MISSING'} | {','.join(r['packs'])} | {r['tier']} | {r['evidence']} | {r['importers']} | {d} |")
    weak = [r for r in rows if r["tier"] in ("fallback", "missing")]
    weak.sort(key=lambda r: min(FLAG_RANK.get(p, 9) for p in r["packs"]))
    o += ["", "## One-pack-only rows (candidates to fold into a generic row)", ""]
    o += [f"- {c} {b} {g} -> only {p}" for c, b, g, p in one]
    o += ["", "## FALLBACK or MISSING cells (sorted by the flagship packs they serve: ds41, nano, glm5, qwen35, ernie55, any)", ""]
    o += [f"- {r['backend']} {r['cls']} {r['regime']}: {r['tier']} ({r['impl']}) packs={','.join(r['packs'])}" for r in weak]
    o += ["", "## TWINS (a Metal kernel AND a cuda / rocm kernel for the same op class; candidates for one gpu_port.h core; sorted by lines of the evidence files)", ""]
    o += [f"- {d['cls']}: {d['loc']} lines (mlx {d['mlx_loc']}: {', '.join(d['mlx_files'])}; gpu {d['gpu_loc']}: {', '.join(d['gpu_files'])})" for d in twins(rows)]
    return "\n".join(o) + "\n"


if __name__ == "__main__":
    rows, groups, dups, by_be, by_cls, missing = build()
    if "--md" in sys.argv:
        open(sys.argv[sys.argv.index("--md") + 1], "w").write(md(rows, groups, dups, by_be, by_cls))
    if "--json" in sys.argv:
        print(json.dumps(dict(by_backend=by_be, by_class=by_cls, missing=missing, rows=len(rows), tiers=tiers(rows), single=sum(1 for r in rows if r["single"]))))
    else:
        print(f"rows={len(rows)} missing={missing} duplicate groups per backend={by_be} per class={by_cls} tiers={tiers(rows)} single={sum(1 for r in rows if r['single'])}")
