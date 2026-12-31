# SPDX-License-Identifier: MIT
"""Contract tests for kyojin_core.engine.stepper (zero torch/mlx/numpy imports)."""
import subprocess
import sys

import pytest

from kyojin_core.engine.stepper import Stepper
from tests.engine.stepper_check import verify_stepper_contract


class FakeStepper:
    """Pure-Python in-memory Stepper implementation."""

    def __init__(self, cap: int = 128, chunk: int = 32):
        self._tokens: list[int] = []
        self._cap = cap
        self._chunk = chunk

    @property
    def pos(self) -> int:
        return len(self._tokens)

    @property
    def cap(self) -> int:
        return self._cap

    @property
    def chunk(self) -> int:
        return self._chunk

    def prefill_rows(self, ids):
        self._tokens.extend(ids)
        return list(self._tokens[-1:]) if self._tokens else []

    def decode_rows(self, ids):
        self._tokens.extend(ids)
        return list(ids)

    def verify_rows(self, ids):
        self._tokens.extend(ids)
        return list(ids)

    def rewind(self, keep: int) -> None:
        del self._tokens[keep:]

    def snapshot(self, light: bool = False):
        return (list(self._tokens), bool(light))

    def restore(self, snap) -> None:
        toks, _light = snap
        self._tokens = list(toks)


def test_stepper_imports_without_frameworks():
    code = (
        "import sys\n"
        "import kyojin_core.engine.stepper\n"
        "bad = [m for m in sys.modules if m.split('.')[0] in ('torch', 'mlx', 'mlx_lm', 'numpy')]\n"
        "assert not bad, bad\n"
    )
    r = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True)
    assert r.returncode == 0, r.stderr[-400:]


def test_fake_stepper_passes_contract():
    assert isinstance(FakeStepper(), Stepper)
    verify_stepper_contract(FakeStepper)


def test_contract_rejects_broken_rewind():
    class BrokenRewind(FakeStepper):
        def rewind(self, keep: int) -> None:
            pass  # intentionally fails to truncate

    with pytest.raises(AssertionError, match=r"rewind\(6\) expected pos=6, got 8"):
        verify_stepper_contract(BrokenRewind)


def test_contract_rejects_missing_method():
    class MissingVerify:
        pos = 0
        cap = 64
        chunk = 16

        def prefill_rows(self, ids):
            pass

        def decode_rows(self, ids):
            pass

        def rewind(self, keep: int) -> None:
            pass

        def snapshot(self, light: bool = False):
            return None

        def restore(self, snap) -> None:
            pass

    with pytest.raises(AssertionError, match=r"missing required methods: verify_rows"):
        verify_stepper_contract(MissingVerify)
