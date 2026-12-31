# SPDX-License-Identifier: MIT
"""rows of a compiled step: the least its state kinds take; rows past a store are refused before the pass"""
from types import SimpleNamespace as NS

import pytest

from kyojin_core.engine import stepper_ops as ops
from kyojin_core.graph.mla_state import STEP_ROWS, FixedMlaKV


def test_the_narrowest_state_sets_the_rows():
    kv, other = FixedMlaKV(64), NS()
    assert ops.program_rows({"a": kv}) == STEP_ROWS
    assert ops.program_rows({"a": kv, "b": other}) == 8 and ops.program_rows({}) == 8


def test_rows_past_the_store_are_refused():
    st = {"a": FixedMlaKV(64), "b": NS()}
    ops.fits(st, 64)
    ops.fits({"b": NS()}, 10 ** 6)
    with pytest.raises(ValueError, match="exceed the store"):
        ops.fits(st, 65)
