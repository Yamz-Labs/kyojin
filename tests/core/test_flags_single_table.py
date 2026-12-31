"""One flags table: ext/mlx/flags.py owns the flag names; no second lever table exists."""
import importlib.util


def test_no_second_lever_table():
    assert importlib.util.find_spec("kyojin_core.opflags") is None
