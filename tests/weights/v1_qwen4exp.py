"""V1 qwen4exp GGUF loading run verbatim on CPU, for goldens: exllamav3/architecture/qwen4_exp.Qwen4ExpConfig._init_gguf and the helpers it calls
(architecture/minicpm_v47: _GGML_FMT, _fp_override, _alog_override, MiniCPMV47Config._load_embedding_override; loader/gguf_collection; loader/gguf_config;
foreign_quant/q8_0, k_quants). The V1 package does not import on a CPU box (its C++ extension builds on import), so the light modules are loaded by path and the
functions are taken from their source with `ast`, unchanged.

v1_overrides(gguf, workdir) -> (V1 config, {engine key: tensor}): what V1 serves in place of the stored bytes (norms - 1 except ssm_norm, conv [C,1,K], shexp gate,
hc mixers dequantised, A_log = log(-ssm_a), GDN a / b, the indexer qk = cat(q_proj, k_proj), the token embedding).
compare(ov, cfg, get, tab) -> [(key, max |diff|, note)]: each override against the tensor V2 binds under the canonical name of the same HF key. V1 keeps the GDN V heads
in the file's tiled order (its blocked GDN reads them so); V2 puts them back in the HF grouped order: the V1 value is regrouped before the compare."""
import ast
import importlib.util
import json
import os
import sys
import types

import numpy as np
import torch

V1 = os.environ.get("KYOJIN_V1_TREE", "")


def _load(name, rel):
    sp = importlib.util.spec_from_file_location(name, os.path.join(V1, "exllamav3", rel))
    m = importlib.util.module_from_spec(sp)
    sys.modules[name] = m
    sp.loader.exec_module(m)
    return m


def _from_source(name, rel, pick, classes=None):
    """a module holding only the top-level nodes `pick` (functions / assignments by target name) and, per class in `classes`, only the listed methods"""
    src = open(os.path.join(V1, "exllamav3", rel), encoding="utf8").read()
    tree = ast.parse(src)
    body = []
    for n in tree.body:
        if isinstance(n, (ast.Import, ast.ImportFrom)) and not (isinstance(n, ast.ImportFrom) and n.level):
            body.append(n)
        elif isinstance(n, ast.FunctionDef) and n.name in pick:
            body.append(n)
        elif isinstance(n, ast.Assign) and any(isinstance(t, ast.Name) and t.id in pick for t in n.targets):
            body.append(n)
        elif isinstance(n, ast.ClassDef) and classes and n.name in classes:
            meths = [m for m in n.body if isinstance(m, ast.FunctionDef) and m.name in classes[n.name]]
            body.append(ast.ClassDef(name=n.name, bases=[], keywords=[], body=meths, decorator_list=[], type_params=[]))
    mod = ast.Module(body=body, type_ignores=[])
    ast.fix_missing_locations(mod)
    m = types.ModuleType(name)
    m.__package__ = name.rpartition(".")[0]
    sys.modules[name] = m
    exec(compile(mod, os.path.join(V1, "exllamav3", rel), "exec"), m.__dict__)
    return m


class v1_modules:
    """context: the V1 modules installed in sys.modules (the extracted functions import their siblings when called), the previous entries restored on exit"""

    def __enter__(self):
        self.saved = {k: sys.modules.pop(k) for k in list(sys.modules) if k == "exllamav3" or k.startswith("exllamav3.")}
        for pkg in ("exllamav3", "exllamav3.loader", "exllamav3.architecture", "exllamav3.foreign_quant"):
            p = types.ModuleType(pkg)
            p.__path__ = []
            sys.modules[pkg] = p
        reg = types.ModuleType("exllamav3.loader.gguf_registry")
        reg.Block, reg.register, reg.class_block = (lambda *a, **k: None), (lambda *a, **k: None), (lambda *a, **k: None)
        sys.modules[reg.__name__] = reg
        gc = _load("exllamav3.loader.gguf_collection", "loader/gguf_collection.py")
        cfg = _load("exllamav3.loader.gguf_config", "loader/gguf_config.py")
        _load("exllamav3.foreign_quant.q8_0", "foreign_quant/q8_0.py")
        _load("exllamav3.foreign_quant.k_quants", "foreign_quant/k_quants.py")
        _from_source("exllamav3.architecture.minicpm_v47", "architecture/minicpm_v47.py", {"_GGML_FMT", "P", "_fp_override", "_alog_override"},
                     {"MiniCPMV47Config": {"_load_embedding_override"}})
        q4 = _from_source("exllamav3.architecture.qwen4_exp", "architecture/qwen4_exp.py", set(), {"Qwen4ExpConfig": {"_init_gguf"}})
        return gc, cfg, q4

    def __exit__(self, *exc):
        for k in [k for k in sys.modules if k == "exllamav3" or k.startswith("exllamav3.")]:
            sys.modules.pop(k)
        sys.modules.update(self.saved)
        return False


def v1_overrides(gguf_path, workdir, n_layers=None):
    """n_layers: V1 run on the first blocks only (its config.json truncated: name map and overrides cover those blocks; the real file has 48)"""
    with v1_modules() as (gc, C1, q4):
        os.makedirs(workdir, exist_ok=True)
        link = os.path.join(workdir, "model.gguf")
        if not os.path.lexists(link):
            os.symlink(os.path.realpath(gguf_path), link)
        g = gc.GGUFCollection(link)
        cfg = C1._hf_config_qwen4exp(g, g.meta)
        full_nm = C1.name_map_qwen4exp(cfg)
        if n_layers is not None:
            cfg["text_config"]["layer_types"] = cfg["text_config"]["layer_types"][:n_layers]
        json.dump(cfg, open(os.path.join(workdir, "config.json"), "w"))
        self = types.SimpleNamespace(layer_types=cfg["text_config"]["layer_types"])
        q4.Qwen4ExpConfig._init_gguf(self, workdir)
        return cfg, dict(self.gguf.new_tensors), full_nm


def _grouped(x, axis, nk, r, hd):
    """tiled [r, nk, hd] -> grouped [nk, r, hd] along `axis` (conversion/qwen.py _reorder_v_heads, undone)"""
    x = np.moveaxis(x, axis, 0)
    sh = x.shape
    return np.moveaxis(x.reshape(r, nk, hd, *sh[1:]).swapaxes(0, 1).reshape(sh), 0, axis)


def compare(ov, cfg, get, tab):
    tc = cfg["text_config"]
    nk, nv, kd, vd = tc["linear_num_key_heads"], tc["linear_num_value_heads"], tc["linear_key_head_dim"], tc["linear_value_head_dim"]
    r = nv // nk
    out = []
    for ek, v1 in sorted(ov.items()):
        canon = tab.map("hf", ek)
        assert canon is not None, ek
        w = get(canon)
        a = v1.detach().float().numpy()
        note = ""
        if ek.endswith(("linear_attn.in_proj_a.weight", "linear_attn.in_proj_b.weight", "indexer.index_qk_proj.weight")):
            a = a.T                                                         # V1 fp overrides are [in, out]
        if ek.endswith("shared_expert_gate.weight"):
            a = a.reshape(1, -1)
        if ek.endswith(("linear_attn.in_proj_a.weight", "linear_attn.in_proj_b.weight", "linear_attn.A_log")):
            a, note = _grouped(a, 0, nk, r, 1), "V regrouped"
        if ek.endswith("linear_attn.conv1d.weight"):
            a, note = np.concatenate([a[:2 * kd * nk], _grouped(a[2 * kd * nk:], 0, nk, r, vd)], 0), "V regrouped"
        b = w.detach()
        if tuple(b.shape) != a.shape:
            out.append((ek, float("inf"), f"shape V2 {tuple(b.shape)} V1 {a.shape}"))
            continue
        if v1.dtype != b.dtype and v1.dtype == torch.float16:                 # V1 serves the embedding in fp16, V2 in its dense dtype: same f32 dequant, two roundings
            d = float((torch.from_numpy(a) - b.float()).abs().max())
            out.append((ek, d, f"dtype V1 {v1.dtype} V2 {b.dtype}"))
            continue
        ref = torch.from_numpy(np.ascontiguousarray(a)).to(b.dtype).float()
        out.append((ek, float((ref - b.float()).abs().max()), note))
    return out


def names_vs_v1(nm, ws, tab):
    """V1 name_map_qwen4exp (engine / HF key -> GGUF name) against V2: each GGUF tensor is served under the canonical name of its HF key (V1 per-expert slices
    '<3d>.e<i>.weight' -> the stack). -> (checked, [mismatches])"""
    by_native = {ws.get(n).native: n for n in ws.names()}
    bad, seen = [], set()
    for hf_key, gname in nm.items():
        if ".experts." in hf_key:
            hf_key = hf_key.split(".experts.")[0] + ".experts." + hf_key.split(".experts.")[1].split(".", 1)[1]
            gname = gname.rsplit(".e", 1)[0] + ".weight"
        if (hf_key, gname) in seen:
            continue
        seen.add((hf_key, gname))
        canon = tab.map("hf", hf_key)
        if canon is None or by_native.get(gname) != canon:
            bad.append((hf_key, gname, by_native.get(gname), canon))
    return len(seen), bad
