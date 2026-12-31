"""Test-side checker for the Stepper contract."""
from __future__ import annotations

from typing import Callable

from kyojin_core.engine.stepper import Stepper

STEPPER_PROPS = ("pos", "cap", "chunk")
STEPPER_METHODS = ("prefill_rows", "decode_rows", "verify_rows", "rewind", "snapshot", "restore")


def verify_stepper_contract(factory: Callable[[], Stepper]) -> None:
    """Exercise a fresh Stepper created by `factory` and raise AssertionError on contract violations."""
    s = factory()

    missing_props = [p for p in STEPPER_PROPS if not hasattr(s, p)]
    if missing_props:
        raise AssertionError(f"Stepper missing required properties: {', '.join(missing_props)}")

    missing_methods = [m for m in STEPPER_METHODS if not callable(getattr(s, m, None))]
    if missing_methods:
        raise AssertionError(f"Stepper missing required methods: {', '.join(missing_methods)}")

    if not isinstance(s.pos, int) or isinstance(s.pos, bool):
        raise AssertionError(f"Stepper.pos must be int, got {type(s.pos).__name__}")
    if not isinstance(s.cap, int) or isinstance(s.cap, bool) or s.cap < 0:
        raise AssertionError(f"Stepper.cap must be non-negative int, got {s.cap!r}")
    if not isinstance(s.chunk, int) or isinstance(s.chunk, bool) or s.chunk < 1:
        raise AssertionError(f"Stepper.chunk must be positive int, got {s.chunk!r}")
    if s.pos != 0:
        raise AssertionError(f"Fresh Stepper.pos must be 0, got {s.pos}")

    # Prefill advances pos by len(ids).
    s.prefill_rows([1, 2, 3, 4])
    if s.pos != 4:
        raise AssertionError(f"prefill_rows([1,2,3,4]) expected pos=4, got {s.pos}")

    snap_full = s.snapshot(light=False)
    snap_light = s.snapshot(light=True)

    # Decode advances pos by len(ids).
    s.decode_rows([5])
    if s.pos != 5:
        raise AssertionError(f"decode_rows([5]) expected pos=5, got {s.pos}")

    # Verify advances pos by len(ids).
    s.verify_rows([6, 7, 8])
    if s.pos != 8:
        raise AssertionError(f"verify_rows([6,7,8]) expected pos=8, got {s.pos}")

    # Rewind moves pos back to keep.
    s.rewind(6)
    if s.pos != 6:
        raise AssertionError(f"rewind(6) expected pos=6, got {s.pos}")

    s.rewind(5)
    if s.pos != 5:
        raise AssertionError(f"rewind(5) expected pos=5, got {s.pos}")

    # Restore from full snapshot.
    s.decode_rows([9, 10])
    if s.pos != 7:
        raise AssertionError(f"decode_rows([9,10]) expected pos=7, got {s.pos}")
    s.restore(snap_full)
    if s.pos != 4:
        raise AssertionError(f"restore(snap_full) expected pos=4, got {s.pos}")

    # Restore from light snapshot.
    s.decode_rows([11])
    if s.pos != 5:
        raise AssertionError(f"decode_rows([11]) expected pos=5, got {s.pos}")
    s.restore(snap_light)
    if s.pos != 4:
        raise AssertionError(f"restore(snap_light) expected pos=4, got {s.pos}")
