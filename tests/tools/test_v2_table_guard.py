"""tools/v2_table.py NOT-DECISIVE guard (API-AUDIT 12-10 14:37): a V2/V1 cell has a verdict only when both arms have
>= min_legs valid legs and each arm's spread (max - min) / median is <= max_spread. Pure python, no backend."""
import importlib.util
import os

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
_spec = importlib.util.spec_from_file_location("v2_table", os.path.join(ROOT, "tools", "v2_table.py"))
assert _spec is not None and _spec.loader is not None
v2_table = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(v2_table)


def _row(vals, col="pf8K"):
    return {col + "v": list(vals)}


def test_too_few_legs_is_not_decisive():
    why = v2_table.decisive(_row([100, 101]), _row([99, 100, 101]), "pf8K", 3, 0.10)
    assert why and "V1 n=2 < 3" in why
    why = v2_table.decisive(_row([100, 101, 102]), _row([99]), "pf8K", 3, 0.10)
    assert why and "V2 n=1 < 3" in why


def test_wide_spread_is_not_decisive():
    # spread (max - min) / median = (49.3 - 12.8) / 33.6 > 10 %: the mac q27 dec32K V1 case
    why = v2_table.decisive(_row([48.4, 49.3, 12.8, 33.6, 26.6], "dec32K"), _row([35.0, 35.5, 36.0], "dec32K"), "dec32K", 3, 0.10)
    assert why and "V1 spread" in why and "V2" not in why


def test_decisive_three_plus_three():
    assert v2_table.decisive(_row([100, 102, 104]), _row([98, 99, 101]), "pf8K", 3, 0.10) == ""


def test_spread_at_the_limit_is_decisive():
    # (110 - 100) / 100 = 10 % exactly: not above the limit
    assert v2_table.decisive(_row([100, 100, 110]), _row([100, 101, 102]), "pf8K", 3, 0.10) == ""


def test_thresholds_are_parameters():
    assert v2_table.decisive(_row([100, 101]), _row([100, 101]), "pf8K", 2, 0.10) == ""
    assert v2_table.decisive(_row([100, 120, 110]), _row([100, 101, 102]), "pf8K", 3, 0.25) == ""
