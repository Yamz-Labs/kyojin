"""One-engine refactor guard: every scenario of tools/engine_parity.py on the toy model must reproduce the golden trace recorded on trunk db9413a48 (declared.json lists the trunk changes after it).
Token streams exactly; scheduling fields on every non-volatile path unless declared in tests/engine/golden/declared.json.
Re-record only on purpose: python tools/engine_parity.py record torch|mlx (then explain the change in the commit)."""
import copy
import importlib
import json
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "tools"))
EP = importlib.import_module("engine_parity")


def _engine_ok(name):
    try:
        if name == "torch":
            import torch  # noqa: F401
        else:
            import mlx.core  # noqa: F401
            import _pytest.monkeypatch  # noqa: F401
        return True
    except ImportError:
        return False


@pytest.mark.parametrize("engine", ["torch", "mlx"])
def test_engine_matches_golden_trace(engine):
    if not _engine_ok(engine):
        pytest.skip(f"{engine} not importable in this venv")
    diffs, _ = EP.compare(engine, declared=EP.load_declared(EP.GOLDEN / "declared.json"))
    assert not diffs, "\n".join(f"{p}: golden {json.dumps(w)[:200]} got {json.dumps(g)[:200]}" for p, w, g in diffs)


@pytest.mark.parametrize("engine", ["torch", "mlx"])
def test_harness_sees_a_changed_token_and_honours_declared(engine):
    """the guard itself: a golden with one token changed is reported, and a declared glob silences exactly that path"""
    if not _engine_ok(engine):
        pytest.skip(f"{engine} not importable in this venv")
    gold = json.loads((EP.GOLDEN / f"parity_{engine}.json").read_text())
    gold["scenarios"] = {"solo": copy.deepcopy(gold["scenarios"]["solo"])}
    vals = gold["scenarios"]["solo"]["values"]
    vals["solo/a/tokens"][3] += 1
    vals["solo/a/cached"] += 5
    diffs, _ = EP.compare(engine, gold=gold)
    assert {d[0] for d in diffs} == {"solo/a/tokens", "solo/a/cached"}
    diffs, hits = EP.compare(engine, gold=gold, declared={"solo/a/cached": "declared by the test"})
    assert {d[0] for d in diffs} == {"solo/a/tokens"} and hits == [("solo/a/cached", "declared by the test")]
