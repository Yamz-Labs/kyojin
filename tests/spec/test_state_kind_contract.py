# SPDX-License-Identifier: MIT
"""State-kind contract from the registry (no list by hand): every StateKind that any backend registers on kyojin_core.spec.state_iface is
parametrised here and must provide the hooks the engine calls (state_iface.snapshot_states / rewind_states / restore_states / arm_states /
mark_prefix / restore_prefix / clone_prefix): matches() returns a bool, the verify-round hooks (snapshot, snapshot_light, rewind, rewind_rows,
restore, arm, arm_bytes, disarm, reset) are callable, and a prompt-end mark either goes through the kind's own prefix_snapshot /
prefix_restore pair or is explicitly declared PREFIX = "generic" (state_iface tag rules) or "none" (the MLX stepper snapshots whole states).
A kind with no hook and no declaration silently resets on prefix reuse (the cuda GatedConv / CPU ConvHist gap: fork cached_tokens == 0) and
fails here. The registering modules are discovered from the tree (every file importing register from state_iface), so a new backend kind is
covered the day it lands."""
from __future__ import annotations

import importlib
import re
import sys
from pathlib import Path

import pytest

from kyojin_core.spec import state_iface as SI

REPO = Path(__file__).resolve().parents[2]
_REGS = re.compile(r"state_iface import[^\n]*\bregister\b")
HOOKS = ("matches", "snapshot", "snapshot_light", "rewind", "rewind_rows", "restore", "arm", "arm_bytes", "disarm", "reset")


def _registering_modules() -> list[str]:
    root = REPO / "kyojin_core"
    mods = []
    for p in sorted(root.rglob("*.py")):
        if "__pycache__" in p.parts:
            continue
        src = p.read_text(encoding="utf-8", errors="ignore")
        if p == Path(SI.__file__).resolve() or _REGS.search(src):
            mods.append(".".join(p.relative_to(REPO).with_suffix("").parts))
    return mods


def _kinds() -> list[tuple[str, str, object]]:
    """(module, kind name, kind) of every kind registered by each discovered module (a module that cannot import on this machine is skipped)"""
    out = []
    for modname in _registering_modules():
        try:
            importlib.import_module(modname)
        except Exception as e:                                        # noqa: BLE001  (framework absent: mlx / triton / torch)
            out.append((modname, f"<skip {type(e).__name__}: {str(e)[:60]}>", None))
            continue
        seen = set()
        for k in SI.KINDS:
            if type(k).__module__ == modname and k.name not in seen:
                seen.add(k.name)
                out.append((modname, k.name, k))
    return out


def contract_errors(kind) -> list[str]:
    errs = []
    if not isinstance(kind, SI.StateKind):
        errs.append(f"not a StateKind: {type(kind).__name__}")
    if not (isinstance(getattr(kind, "name", None), str) and kind.name and kind.name != "kind"):
        errs.append(f"bad name {getattr(kind, 'name', None)!r}")
    for h in HOOKS:
        if not callable(getattr(kind, h, None)):
            errs.append(f"hook {h} missing / not callable")
    ps, pr = getattr(kind, "prefix_snapshot", None), getattr(kind, "prefix_restore", None)
    if ps is not None or pr is not None:
        if not (callable(ps) and callable(pr)):
            errs.append("prefix_snapshot / prefix_restore must come as a callable pair")
    elif getattr(kind, "PREFIX", None) not in ("generic", "none"):
        errs.append("no prefix_snapshot/prefix_restore pair and no PREFIX = 'generic'|'none' (a prompt-end reuse would silently reset the slot)")
    if not errs:
        class Obj:
            pass
        try:
            if kind.matches(Obj()) not in (True, False):
                errs.append("matches(non-dict) returned a non-bool")
            if kind.matches({}) not in (True, False):
                errs.append("matches({}) returned a non-bool")
        except Exception as e:                                        # noqa: BLE001
            errs.append(f"matches raised {type(e).__name__}: {e}")
    return errs


CASES = _kinds()


@pytest.mark.parametrize("modname,kind_name,kind", CASES, ids=[f"{m.split('.')[-1]}:{n}" for m, n, _ in CASES])
def test_registered_state_kind_honours_the_contract(modname, kind_name, kind):
    if kind is None:
        pytest.skip(f"{modname}: {kind_name}")
    errs = contract_errors(kind)
    assert not errs, f"{modname}::{kind_name} {type(kind).__name__}: {'; '.join(errs)}"


def test_the_registry_is_not_empty_and_covers_every_registering_module():
    """no silent hole in the discovery: at least two registering modules loaded (state_iface + the running backend's kinds); conv_tail =
    the 35795dba5 gap's kind"""
    live = {m for m, _, k in CASES if k is not None}
    assert len(live) >= 2, sorted(live)
    assert any(n == "conv_tail" for _, n, k in CASES if k is not None)


def test_the_contract_rejects_a_kind_without_prefix_hooks_or_declaration():
    """the 35795dba5 gap: a registered kind matching its own state shape with no prefix hooks and no PREFIX declaration"""
    class Gap(SI.StateKind):
        name = "gap_conv"

        def matches(self, state):
            return isinstance(state, dict) and "conv" in state
    errs = contract_errors(Gap())
    assert any("PREFIX" in e for e in errs), errs
