# SPDX-License-Identifier: MIT
"""Neutrality checks for the 3 largest `kyojin_core/spec/heads/` modules:
- `mtp_gqa.py`
- `block_drafter.py`
- `paired_mtp.py`
"""
from __future__ import annotations

import ast
from pathlib import Path
import subprocess
import sys

import pytest

ROOT = Path(__file__).resolve().parents[2]
TARGETS = (
    ROOT / "kyojin_core" / "spec" / "heads" / "mtp_gqa.py",
    ROOT / "kyojin_core" / "spec" / "heads" / "block_drafter.py",
    ROOT / "kyojin_core" / "spec" / "heads" / "paired_mtp.py",
)
FORBIDDEN_PREFIXES = ("torch", "mlx", "safetensors.torch")


def _backend_imports(path: Path) -> list[tuple[int, str]]:
    tree = ast.parse(path.read_text(encoding="utf-8"), filename=str(path))
    hits = []
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                name = alias.name
                if any(name == p or name.startswith(p + ".") for p in FORBIDDEN_PREFIXES):
                    hits.append((node.lineno, f"import {name}"))
        elif isinstance(node, ast.ImportFrom):
            mod = node.module or ""
            if any(mod == p or mod.startswith(p + ".") for p in FORBIDDEN_PREFIXES):
                hits.append((node.lineno, f"from {mod} import ..."))
    return hits


@pytest.mark.parametrize("path", TARGETS, ids=lambda p: p.name)
def test_zero_backend_imports(path: Path):
    hits = _backend_imports(path)
    assert hits == [], f"Forbidden backend imports in {path}: {hits}"


def test_import_cleanly_without_torch_or_mlx():
    code = r"""
import sys
sys.modules["torch"] = None
sys.modules["mlx"] = None
sys.modules["safetensors.torch"] = None

import kyojin_core.spec.heads.mtp_gqa as mtp_gqa
import kyojin_core.spec.heads.block_drafter as tbd
import kyojin_core.spec.heads.paired_mtp as gmtp

for name in (
    "PackMTPHead", "PackMTPDrafter", "with_taps", "tap_rows", "is_static_kv",
    "settle_warmup", "WARMUP_MAX_STEPS", "head_store_refusal",
    "pack_mtp_kind", "mtp_tap", "mtp_default_depth", "pack_mtp_drafter",
    "auto_drafter", "head_kv_growth", "head_kv_fp16_max", "head_kv_packed",
    "bind_spec_head",
):
    assert hasattr(mtp_gqa, name), f"mtp_gqa missing {name}"

for name in ("EMPTY", "tap_names", "BlockDraftHead"):
    assert hasattr(tbd, name), f"block_drafter missing {name}"

for name in (
    "head_capture_ok", "graph_states_ok",
    "MtpDrafter", "ConfMtpDrafter", "BatchMTPDraft",
):
    assert hasattr(gmtp, name), f"paired_mtp missing {name}"

assert "torch" not in sys.modules or sys.modules["torch"] is None
assert "mlx" not in sys.modules or sys.modules["mlx"] is None
"""
    res = subprocess.run([sys.executable, "-c", code], cwd=str(ROOT), capture_output=True, text=True)
    assert res.returncode == 0, f"stdout:\n{res.stdout}\nstderr:\n{res.stderr}"


def test_pure_python_helpers_work_without_torch():
    from types import SimpleNamespace

    from kyojin_core.spec.heads import paired_mtp as gmtp
    from kyojin_core.spec.heads import mtp_gqa
    from kyojin_core.spec.heads import block_drafter as tbd

    assert mtp_gqa.tap_rows(256) >= 4096
    assert mtp_gqa.is_static_kv({"kk": None, "vv": None, "n": 0}) is True
    assert mtp_gqa.is_static_kv({"kk": None, "vv": None}) is False
    assert mtp_gqa.mtp_tap("gqa") == "hn"
    assert mtp_gqa.mtp_tap("hc_qsa_moe") == "xr"
    assert mtp_gqa.mtp_tap("mla_moe") == "hn"
    assert mtp_gqa.mtp_default_depth("mla_moe") == "2"
    assert mtp_gqa.mtp_default_depth("gqa") == "3"
    assert mtp_gqa.head_kv_fp16_max() == 131072
    assert gmtp.graph_states_ok({}) is True
    assert gmtp.graph_states_ok({"a": {"kk": object(), "n": 0}}) is True
    assert gmtp.graph_states_ok({"a": {"bad": 1}}) is False

    # ContextDrafter operates purely via its head interface.
    from kyojin_core.spec.heads.context_drafter import ContextDrafter
    fake_head = SimpleNamespace(
        OPS="torch", drafter_name="block:argmax", bound_kind=None, taps=(), depth=3, draft_more=None, draft_conf_many=None,
        draft=lambda st, anchor, pos, depth: [1, 2][:depth],
        kind="argmax",
        desc={"block_size": 4, "max_draft": 3, "sample_from_anchor": False},
        max_draft=3,
        new_state=lambda: SimpleNamespace(n_ctx=0, p=[]),
        clear=lambda st: setattr(st, "n_ctx", 0),
        observe=lambda st, taps, pos0=None: None,
        draft_conf=lambda st, anchor, pos, depth, alts=False: (
            ([1, 2], [0.9, 0.8], [3, 4], [0.1, 0.2]) if alts else ([1, 2], [0.9, 0.8])
        ),
    )
    dr = ContextDrafter(fake_head)
    dr.reset([10, 11])
    assert dr.propose(2) == [1, 2]
