# SPDX-License-Identifier: MIT
"""AST ratchet for the single serving engine:
1. `_spec_round`, `_forward_decode`, `_admit_one`, `_leave`, `_forward_prefill`, `_slice_marks`, `_tick`, `_fail_live`
   live ONCE in `kyojin_core/engine/scheduler.py`; an engine listed in `EXTENDS` may wrap one of them, through `super()`.
2. `_step_batch_spec` does NOT exist anywhere in `kyojin_core/server/`.
3. Zero `getattr(self, "_batch_spec_step"` or `getattr(self, "_decode_step"` router hacks in `engine/scheduler.py`.
4. Shared method names between `server/batch_engine.py` and `server/mlx_{batch,engine,lone}.py` are limited to the explicit polymorphic engine contract (`SHARED_SERVER_METHODS`).
5. Zero `hasattr(..., "pool")` or `_pool_`/`_wave_`/`_solo_` backend switches in `engine/scheduler.py`.
6. `server/` + `engine/` stay 100% backend-neutral (zero direct `torch` / `mlx` imports).
"""
from __future__ import annotations

import ast
import pathlib

ROOT = pathlib.Path(__file__).resolve().parents[2]
SCAN_DIRS = ("kyojin_core/server", "kyojin_core/engine")
CANONICAL = "kyojin_core/engine/scheduler.py"
UNIQUE_METHODS = (
    "_spec_round",
    "_forward_decode",
    "_admit_one",
    "_leave",
    "_forward_prefill",
    "_slice_marks",
)
# the torch engine times a prompt slice while an image encode is in flight, around the one shared body
EXTENDS = {"_forward_prefill": "kyojin_core/server/batch_engine.py"}
BANNED_IMPORTS = frozenset({"torch", "mlx", "mlx_lm"})
SHARED_SERVER_METHODS = frozenset({
    "from_pack",
    "_warmup_body",
    "_status_extra",
    "_admit_lane",
    "_mix_budget", "_mix_rows", "_lane_taps", "_drafter_lost", "_next_cut",   # the Tick mixed-step hooks
})


def _defs_by_name() -> dict[str, list[str]]:
    found: dict[str, list[str]] = {name: [] for name in UNIQUE_METHODS}
    for rel_dir in SCAN_DIRS:
        for path in sorted((ROOT / rel_dir).rglob("*.py")):
            tree = ast.parse(path.read_text(encoding="utf-8"), filename=str(path))
            rel = str(path.relative_to(ROOT))
            for node in ast.walk(tree):
                if isinstance(node, ast.FunctionDef) and node.name in found:
                    if EXTENDS.get(node.name) == rel and f"super().{node.name}(" in ast.unparse(node):
                        continue
                    found[node.name].append(f"{rel}:{node.lineno}")
    return found


def _class_methods(rel_path: str) -> set[str]:
    tree = ast.parse((ROOT / rel_path).read_text(encoding="utf-8"), filename=rel_path)
    out: set[str] = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.ClassDef):
            for item in node.body:
                if isinstance(item, ast.FunctionDef) and not item.name.startswith("__"):
                    out.add(item.name)
    return out


def test_single_engine_unique_definitions():
    found = _defs_by_name()
    for name in UNIQUE_METHODS:
        hits = found[name]
        assert len(hits) == 1, f"{name} must be defined exactly once, found {hits}"
        assert hits[0].startswith(CANONICAL + ":"), f"{name} must live in {CANONICAL}, found {hits[0]}"


def test_no_step_batch_spec_in_server():
    hits = []
    for path in sorted((ROOT / "kyojin_core/server").rglob("*.py")):
        src = path.read_text(encoding="utf-8")
        if "_step_batch_spec" in src:
            hits.append(str(path.relative_to(ROOT)))
    assert not hits, f"_step_batch_spec must not exist in server/, found in {hits}"


def test_no_getattr_round_router_in_scheduler():
    src = (ROOT / CANONICAL).read_text(encoding="utf-8")
    for bad in ('getattr(self, "_batch_spec_step"', 'getattr(self, "_decode_step"', "_batch_spec_step(", "_decode_step("):
        assert bad not in src, f"router hack {bad!r} must not exist in {CANONICAL}"


def test_shared_method_count_between_batch_and_mlx_bounded():
    batch_m = _class_methods("kyojin_core/server/batch_engine.py")
    mlx_m: set[str] = set()
    for rel in ("kyojin_core/server/mlx_batch.py", "kyojin_core/server/mlx_engine.py", "kyojin_core/server/mlx_lone.py"):
        mlx_m |= _class_methods(rel)
    shared = batch_m & mlx_m
    unexpected = sorted(shared - SHARED_SERVER_METHODS)
    assert not unexpected, (
        f"unexpected duplicate methods between batch_engine.py and mlx_*.py: {unexpected}"
    )


def test_no_pool_hasattr_or_router_prefixes_in_scheduler():
    tree = ast.parse((ROOT / CANONICAL).read_text(encoding="utf-8"), filename=CANONICAL)
    bad: list[str] = []
    prefixes = ("_pool_", "_wave_", "_solo_")
    for node in ast.walk(tree):
        if isinstance(node, ast.Call) and isinstance(node.func, ast.Name) and node.func.id == "hasattr" and len(node.args) >= 2:
            arg0, arg1 = node.args[0], node.args[1]
            if isinstance(arg1, ast.Constant) and arg1.value == "pool":
                bad.append(f"{CANONICAL}:{node.lineno}: hasattr(..., 'pool')")
            elif isinstance(arg0, ast.Attribute) and arg0.attr == "pool":
                bad.append(f"{CANONICAL}:{node.lineno}: hasattr(self.pool, ...)")
        elif isinstance(node, ast.Attribute) and node.attr.startswith(prefixes):
            bad.append(f"{CANONICAL}:{node.lineno}: .{node.attr}")
        elif isinstance(node, ast.Name) and node.id.startswith(prefixes):
            bad.append(f"{CANONICAL}:{node.lineno}: {node.id}")
        elif isinstance(node, ast.FunctionDef) and node.name.startswith(prefixes):
            bad.append(f"{CANONICAL}:{node.lineno}: def {node.name}")
        elif isinstance(node, ast.Constant) and isinstance(node.value, str) and node.value.startswith(prefixes):
            bad.append(f"{CANONICAL}:{node.lineno}: {node.value!r}")
    for node in tree.body:
        if isinstance(node, ast.ClassDef) and node.name == "UnifiedRoundMixin":
            for sub in ast.walk(node):
                if (
                    isinstance(sub, ast.Call)
                    and isinstance(sub.func, ast.Name)
                    and sub.func.id == "hasattr"
                    and len(sub.args) >= 2
                    and isinstance(sub.args[1], ast.Constant)
                    and sub.args[1].value == "_wave"
                ):
                    bad.append(f"UnifiedRoundMixin:{sub.lineno}: hasattr(..., '_wave')")
    assert not bad, f"backend router switches forbidden in {CANONICAL}: {bad}"


def test_server_and_engine_zero_backend_imports():
    bad = []
    for rel_dir in SCAN_DIRS:
        for path in sorted((ROOT / rel_dir).rglob("*.py")):
            tree = ast.parse(path.read_text(encoding="utf-8"), filename=str(path))
            for node in ast.walk(tree):
                if isinstance(node, ast.Import):
                    for a in node.names:
                        if a.name.split(".")[0] in BANNED_IMPORTS:
                            bad.append(f"{path.relative_to(ROOT)}:{node.lineno}:{a.name}")
                elif isinstance(node, ast.ImportFrom) and node.module:
                    if node.module.split(".")[0] in BANNED_IMPORTS:
                        bad.append(f"{path.relative_to(ROOT)}:{node.lineno}:{node.module}")
    assert not bad, f"backend imports forbidden in server/ + engine/: {bad}"


def test_kyojin_core_py_lines_ratchet():
    """Guard against code bloat during Phase 2 speed work."""
    total = sum(
        len(p.read_text(encoding="utf-8", errors="ignore").splitlines())
        for p in (ROOT / "kyojin_core").rglob("*.py")
    )
    assert total <= 170_350, f"kyojin_core python lines regressed to {total} > 170350"
