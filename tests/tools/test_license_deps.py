"""License (owner decision: MIT, same as 1.x) and declared dependencies, static, no install needed."""
import ast
import os
import re
import subprocess
import sys
import tomllib

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
PROJ = tomllib.load(open(os.path.join(ROOT, "pyproject.toml"), "rb"))["project"]
DIST = {"PIL": "pillow", "mlx_lm": "mlx-lm", "mlx_vlm": "mlx-vlm", "cuda": "cuda-python", "llama_cpp": "llama-cpp-python",
        "huggingface_hub": "huggingface-hub", "triton": "torch", "yaml": "pyyaml"}  # triton: shipped with the torch wheels (CUDA and ROCm) on Linux
# Not on PyPI as imported here: optional interop with a V1 tree on sys.path / a sibling checkout. Allowed only lazily (inside a function or a
# try / if guard), never at module level, and never as the only path: the caller falls back when the import fails.
OPTIONAL_EXTERNAL = {"exllamav3", "exllamav3_ext", "kyojin_mlx", "cpu_env", "dspark_torch", "ink2_glue", "ink_batch"}
# Modules that import a backend extra at module level: only reached once that backend is chosen (the Mac server never imports them, the
# torch server never imports ext/mlx). prefix -> the extras that may appear at module level there.
BACKEND_MODULES = {
    "kyojin_core/backends/mlx": {"mlx", "mlx-lm", "mlx-vlm"}, "kyojin_core/ext/mlx/": {"mlx", "mlx-lm", "mlx-vlm"},
    "kyojin_core/backends/": {"torch"}, "kyojin_core/ext/": {"torch"}, "kyojin_core/spec/": {"torch"}, "kyojin_core/kv/": {"torch"},
    "kyojin_core/ref/": {"torch"}, "kyojin_core/graph/batch.py": {"torch"}, "kyojin_core/weights/gguf_common.py": {"torch"},
    "kyojin_core/ablit.py": {"torch"},
}


def _norm(n):
    return n.lower().replace("_", "-")


def _names(deps):
    return {_norm(re.split(r"[<>=!~ ;\[]", d)[0]) for d in deps}


def _imports(path):
    """(top-level third-party modules imported at module level, ... imported inside functions)"""
    tree = ast.parse(open(path, encoding="utf-8").read())
    top, lazy = set(), set()
    guards = [n for n in ast.walk(tree) if isinstance(n, (ast.FunctionDef, ast.AsyncFunctionDef, ast.Try, ast.If))]
    inner = {id(m) for g in guards for m in ast.walk(g) if m is not g}           # in a function, a try or an if: not an unconditional import
    here = {f[:-3] for f in os.listdir(os.path.dirname(path)) if f.endswith(".py")} | set(os.listdir(os.path.dirname(path)))
    for n in ast.walk(tree):
        mods = [a.name for a in n.names] if isinstance(n, ast.Import) else ([n.module] if isinstance(n, ast.ImportFrom) and n.module and n.level == 0 else [])
        for m in mods:
            r = m.split(".")[0]
            if r in sys.stdlib_module_names or r == "kyojin_core" or r in here:   # a sibling module (scripts run from their own dir)
                continue
            (lazy if id(n) in inner else top).add(r)
    return top, lazy


def _py_files():
    for dp, dn, fn in os.walk(os.path.join(ROOT, "kyojin_core")):
        dn[:] = [d for d in dn if d not in ("_build", "__pycache__")]
        for f in sorted(fn):
            if f.endswith(".py"):
                p = os.path.join(dp, f)
                yield os.path.relpath(p, ROOT).replace(os.sep, "/"), p


def _backend_extras(rel):
    for pre, ex in BACKEND_MODULES.items():
        if rel.startswith(pre):
            return ex
    if rel.startswith("kyojin_core/vision/"):                                   # a tower module: vision.import_towers skips it on ImportError,
        from kyojin_core.vision.base import CORE                                # so its backend at module level is the guard itself
        f = rel.rsplit("/", 1)[1][:-3]
        if f not in CORE and not f.startswith("_"):
            return {"torch", "mlx"}
    return set()


def test_every_third_party_import_is_declared():
    """kyojin_core (and so the [project.scripts] entry points, which live in it): an import is declared in the base or an extra; at module level
    only a base dependency, or a backend extra inside that backend's modules"""
    base = _names(PROJ["dependencies"])
    extras = set().union(*(_names(v) for v in PROJ["optional-dependencies"].values()))
    seen, bad = set(), []
    for rel, p in _py_files():
        top, lazy = _imports(p)
        for m in top | lazy:
            seen.add(m)
            d = _norm(DIST.get(m, m))
            if m in OPTIONAL_EXTERNAL:
                if m in top:
                    bad.append(f"{rel}: optional external {m} imported at module level")
                continue
            if d not in base | extras:
                bad.append(f"{rel}: {m} is not declared (add {d} to [project].dependencies or an extra)")
            elif m in top and d not in base and d not in _backend_extras(rel):
                bad.append(f"{rel}: {m} at module level outside its backend modules (move it into the function, or into the base)")
    assert not bad, "\n".join(bad)
    assert {"PIL", "safetensors", "torch", "mlx", "tokenizers", "jinja2"} <= seen                        # the scan reads real imports


def test_entry_points_live_in_the_scanned_package():
    for name, target in PROJ["scripts"].items():
        mod = target.split(":")[0]
        assert mod.startswith("kyojin_core.") and os.path.isfile(os.path.join(ROOT, *mod.split(".")) + ".py") or \
            os.path.isfile(os.path.join(ROOT, *mod.split("."), "__init__.py")), (name, target)


def test_extras_name_the_backend_wheels():
    ex = {k: _names(v) for k, v in PROJ["optional-dependencies"].items()}
    assert {"torch", "safetensors"} <= ex["torch"] and {"torch", "safetensors", "cuda-python"} <= ex["cuda"]
    assert "safetensors" in ex["rocm"] and "torch" not in ex["rocm"]            # the ROCm torch comes from the ROCm index, never PyPI's CUDA wheel
    assert {"mlx", "mlx-lm", "mlx-vlm"} <= ex["mlx"]


def test_project_license_is_mit_with_its_files():
    assert PROJ["license"] == "MIT"
    for f in PROJ["license-files"]:
        assert os.path.isfile(os.path.join(ROOT, f)), f
    lic = open(os.path.join(ROOT, "LICENSE"), encoding="utf-8").read()
    assert lic.startswith("MIT License") and "Permission is hereby granted, free of charge" in lic and "Apache" not in lic
    notice = open(os.path.join(ROOT, "NOTICE"), encoding="utf-8").read()
    assert "Copyright 2025-2026 Yamz Labs" in notice
    tpl = open(os.path.join(ROOT, "THIRD_PARTY_LICENSES"), encoding="utf-8").read()
    for who in ("Turboderp", "Songlin Yang", "Prince Canuma", "The ggml authors"):
        assert who in notice and who in tpl, who


def _sources():
    """every .py of kyojin_core/ and tools/ by walking the tree (no git: the nix sandbox and an sdist have no .git, and they are what ships)"""
    out = []
    for top in ("kyojin_core", "tools"):
        for dp, dn, fn in os.walk(os.path.join(ROOT, top)):
            dn[:] = sorted(d for d in dn if d not in ("__pycache__", "_build"))
            out += [os.path.relpath(os.path.join(dp, f), ROOT).replace(os.sep, "/") for f in sorted(fn) if f.endswith(".py")]
    return out


def test_every_spdx_header_is_mit():
    """V2 is MIT (owner decision, same as 1.x): no Apache-2.0 SPDX header anywhere in the shipped sources; a file derived from exllamav3 says MIT"""
    files = _sources()
    assert len(files) > 300 and "kyojin_core/ext/mlx/foreign_gguf.py" in files
    for f in files:
        head = open(os.path.join(ROOT, f), encoding="utf-8", errors="ignore").read(600)
        assert "SPDX-License-Identifier: Apache-2.0" not in head, f
        if re.search(r"Derived from turboderp-org/exllamav3", head):
            assert "SPDX-License-Identifier: MIT" in head, f


def test_server_chat_and_entry_points_import_with_no_backend_installed():
    """base dependencies only: torch, mlx (and their kin) blocked; the backend is picked at run time, never imported by these modules"""
    code = ("import sys\n"
            "for m in ('torch', 'triton', 'mlx', 'mlx_lm', 'mlx_vlm', 'safetensors'):\n"
            "    sys.modules[m] = None\n"
            "import kyojin_core.server, kyojin_core.server.__main__, kyojin_core.chat, kyojin_core.add.__main__, kyojin_core.fastpath\n"
            "print('ok')\n")
    r = subprocess.run([sys.executable, "-c", code], cwd=ROOT, capture_output=True, text=True)
    assert r.returncode == 0 and r.stdout.strip() == "ok", r.stderr[-2000:]
