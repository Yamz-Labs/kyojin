# SPDX-License-Identifier: MIT
"""Neutrality tests for spec/kda_rec.py and spec/heads/{draft_vocab,head_prefix,block_head,mtp_head}.py:
assert zero torch/mlx imports (including function-level) and verify framework-neutral behavior."""
from __future__ import annotations

import ast
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[2]
NEUTRAL_FILES = (
    "kyojin_core/spec/kda_rec.py",
    "kyojin_core/spec/heads/draft_vocab.py",
    "kyojin_core/spec/heads/head_prefix.py",
    "kyojin_core/spec/heads/block_head.py",
    "kyojin_core/spec/heads/mtp_head.py",
)
FORBIDDEN_TOP = frozenset({"torch", "mlx"})


@pytest.mark.parametrize("relpath", NEUTRAL_FILES)
def test_zero_backend_imports(relpath: str):
    path = ROOT / relpath
    tree = ast.parse(path.read_text(encoding="utf-8"), filename=str(path))
    found = []
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                if alias.name.split(".")[0] in FORBIDDEN_TOP:
                    found.append((node.lineno, alias.name))
        elif isinstance(node, ast.ImportFrom) and node.module:
            if node.module.split(".")[0] in FORBIDDEN_TOP:
                found.append((node.lineno, node.module))
    assert found == [], f"{relpath} has forbidden backend imports: {found}"


def test_kda_rec_neutral_helpers():
    from kyojin_core.spec import kda_rec

    assert kda_rec.xrec_width(4, 8, 16) == 4 * (16 + 16 + 1)
    assert not kda_rec.armed({}, 2)


def test_head_prefix_neutral_checks():
    from kyojin_core.spec.heads import head_prefix as HP

    assert not HP.mla_static(None)
    assert not HP.mla_static({"k": [1, 2], "n": 0})
    assert not HP.kpool_static({})
    assert not HP.kpool_holds({}, 10, 5)


def test_draft_vocab_neutral_helpers():
    from kyojin_core.spec.heads import draft_vocab as DV

    assert DV.draft_head(object(), 1000)[1] == 1000
    assert DV.draft_rows(128, 128) == 0


def test_block_head_neutral_helpers():
    from kyojin_core.spec.heads import block_head as BH

    cfg = {"dspark_block_size": 4, "dspark_target_layer_ids": [1, 3]}
    assert BH.tap_names(cfg) == ("l1.out", "l3.out")
    assert BH.has_head(cfg)
    assert not BH.has_head({})
